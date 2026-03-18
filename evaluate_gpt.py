#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Evaluate UniTraj on downstream tasks.

支持的任务：
1. 轨迹补全 (completion) —— 在真实点中随机 mask 一部分点，评估 MAE / RMSE（米）
2. 轨迹预测 (prediction) —— mask 每条轨迹最后 N 个真实点，评估 MAE / RMSE（米）
3. 轨迹分类 (classification) —— 提供 TrajectoryClassifier 封装 + 简单训练/评估骨架

示例：
测试补全任务
python evaluate_gpt.py \
    --task completion \
    --model_path ./model.pt\
    --test_data ./data/worldtrace_sample.pkl \
    --batch_size 1 \
    --mask_ratio 0.5 \
    --gpu 0

测试预测任务
python evaluate_gpt.py \
    --task prediction \
    --model_path ./model.pt \
    --test_data ./data/worldtrace_test.pkl \
    --batch_size 1 \
    --predict_len 5 \
    --mask_ratio 0.5 \
    --gpu 0

测试补全和预测任务
python evaluate_gpt.py \
    --task completion,prediction \
    --model_path ./model.pt \
    --test_data ./data/worldtrace_test.pkl \
    --batch_size 1 \
    --predict_len 5 \
    --mask_ratio 0.5 \
    --gpu 0

  # 如果要做分类，需要带 label 的数据集，见脚本底部说明。
"""

import os
import math
import json
import argparse
import datetime
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from geopy.distance import geodesic
from tqdm import tqdm

# --- toy: import for diffusion refinement dataset dumping ---
from utils.toy_io import ToyDumper

# -------------------------------------------------------------------------
# 兼容 utils/ 子目录或当前目录下直接运行
# -------------------------------------------------------------------------
try:
    from utils.unitraj import UniTraj
    from utils.dataset import TrajectoryDataset, Normalize
except ImportError:
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from unitraj import UniTraj        # type: ignore
    from dataset import TrajectoryDataset, Normalize  # type: ignore


# =========================================================================
#   Trajectory Classifier  (按照作者示例)
# =========================================================================

class TrajectoryClassifier(nn.Module):
    """
    下游分类任务的封装模型：
      - 直接复用预训练 UniTraj 的 encoder + interval_embedding
      - 使用 cls_token 作为全局表征，通过一个线性分类头输出类别
    """
    def __init__(self, pretrained_uni_traj: UniTraj, num_classes: int):
        super().__init__()
        self.encoder = pretrained_uni_traj.encoder
        self.interval_embedding = pretrained_uni_traj.interval_embedding
        self.embedding_dim = pretrained_uni_traj.encoder.cls_token.shape[-1]

        self.classifier = nn.Sequential(
            nn.BatchNorm1d(self.embedding_dim),
            nn.Linear(self.embedding_dim, num_classes),
        )

    def forward(self, trajectory: torch.Tensor,
                intervals: torch.Tensor = None,
                mask_indices=None):
        """
        trajectory: [B, 2, L]
        intervals:  [B, L]
        """
        B, _, L = trajectory.shape

        if intervals is not None:
            intervals = intervals.unsqueeze(-1)              # [B, L, 1]
            interval_embeddings = self.interval_embedding(intervals)  # [B, L, C]
        else:
            interval_embeddings = torch.zeros(
                B, L, self.embedding_dim, device=trajectory.device
            )

        # 编码器输出：[T+1, B, C]；第 0 个 token 是 cls_token
        features, _ = self.encoder(trajectory, interval_embeddings, mask_indices)
        cls_token = features[0]                           # [B, C]
        logits = self.classifier(cls_token)              # [B, num_classes]
        return logits


# =========================================================================
#   工具函数：mask 构造、反归一化、距离指标
# =========================================================================

def make_completion_masks(att_mask: torch.Tensor,
                          mask_ratio: float,
                          device: torch.device,
                          max_len: int = 200
                          ) -> Tuple[List[torch.Tensor], List[np.ndarray]]:
    """
    为补全任务生成：
      - 模型使用的 mask_indices（长度固定，保证 PatchShuffle 假设成立）
      - 评估使用的 eval_mask（只在真实被 mask 的点上算误差）

    att_mask: [B, L] 真实点为 1，padding 为 0
    """
    B, L = att_mask.shape
    assert L == max_len, "当前脚本假设固定长度 L=max_len"

    target_num = int(max_len * mask_ratio)  # 模型内部统一的 mask 数量
    indices_for_model: List[torch.Tensor] = []
    eval_masks: List[np.ndarray] = []

    att_mask_np = att_mask.cpu().numpy()

    for b in range(B):
        valid_idx = np.where(att_mask_np[b] > 0.5)[0]
        if len(valid_idx) == 0:
            # 这条轨迹全是 padding，直接跳过
            indices_for_model.append(
                torch.zeros(0, dtype=torch.long, device=device)
            )
            eval_masks.append(np.zeros(L, dtype=bool))
            continue

        # 在真实点里随机选一部分做“真正的”mask（评估只看这些点）
        num_real = max(1, int(len(valid_idx) * mask_ratio))
        num_real = min(num_real, len(valid_idx))
        real_mask_idx = np.random.choice(valid_idx, size=num_real, replace=False)

        eval_mask = np.zeros(L, dtype=bool)
        eval_mask[real_mask_idx] = True

        # 构造模型内部的 mask：还需要补足到 target_num
        mask_all = np.zeros(L, dtype=bool)
        mask_all[real_mask_idx] = True

        current = int(mask_all.sum())
        if current < target_num:
            candidates = np.where(~mask_all)[0]   # 剩余可选位置（含 padding）
            add_num = min(target_num - current, len(candidates))
            if add_num > 0:
                add_idx = np.random.choice(candidates, size=add_num, replace=False)
                mask_all[add_idx] = True

        model_idx = np.where(mask_all)[0]
        indices_for_model.append(
            torch.as_tensor(model_idx, dtype=torch.long, device=device)
        )
        eval_masks.append(eval_mask)

    return indices_for_model, eval_masks


def make_prediction_masks(att_mask: torch.Tensor,
                          predict_len: int,
                          mask_ratio: float,
                          device: torch.device,
                          max_len: int = 200
                          ) -> Tuple[List[torch.Tensor], List[np.ndarray]]:
    """
    为预测任务生成：
      - 模型使用的 mask_indices：包含最后 N 个真实点 + 额外随机点（补足到固定数量）
      - 评估使用的 eval_mask：只在“最后 N 个真实点”上算误差
    """
    B, L = att_mask.shape
    assert L == max_len
    target_num = int(max_len * mask_ratio)

    indices_for_model: List[torch.Tensor] = []
    eval_masks: List[np.ndarray] = []
    att_mask_np = att_mask.cpu().numpy()

    for b in range(B):
        valid_idx = np.where(att_mask_np[b] > 0.5)[0]
        if len(valid_idx) == 0:
            indices_for_model.append(
                torch.zeros(0, dtype=torch.long, device=device)
            )
            eval_masks.append(np.zeros(L, dtype=bool))
            continue

        n_real = min(predict_len, len(valid_idx))
        real_mask_idx = valid_idx[-n_real:]   # 最后 N 个真实点

        eval_mask = np.zeros(L, dtype=bool)
        eval_mask[real_mask_idx] = True

        mask_all = np.zeros(L, dtype=bool)
        mask_all[real_mask_idx] = True

        current = int(mask_all.sum())
        if current < target_num:
            candidates = np.where(~mask_all)[0]
            add_num = min(target_num - current, len(candidates))
            if add_num > 0:
                add_idx = np.random.choice(candidates, size=add_num, replace=False)
                mask_all[add_idx] = True

        model_idx = np.where(mask_all)[0]
        indices_for_model.append(
            torch.as_tensor(model_idx, dtype=torch.long, device=device)
        )
        eval_masks.append(eval_mask)

    return indices_for_model, eval_masks


def denormalise(pred: torch.Tensor,
                gt: torch.Tensor,
                origin: torch.Tensor,
                normaliser: Normalize) -> Tuple[np.ndarray, np.ndarray]:
    """
    反归一化 + 加回起点坐标（lon/lat），得到地理坐标序列。
      pred, gt: [B, 2, L]
      origin:   [B, 2]  (lon0, lat0)
    """
    pred_np = pred.permute(0, 2, 1).detach().cpu().numpy()  # [B, L, 2]
    gt_np = gt.permute(0, 2, 1).detach().cpu().numpy()

    mean = normaliser.mean.numpy()
    std = normaliser.std.numpy()

    pred_np = pred_np * std + mean
    gt_np = gt_np * std + mean

    origin_np = origin.detach().cpu().numpy()  # [B, 2]
    pred_np += origin_np[:, None, :]
    gt_np += origin_np[:, None, :]
    return pred_np, gt_np


def geodesic_mae_rmse(real: np.ndarray,
                      pred: np.ndarray,
                      mask: np.ndarray) -> Tuple[float, float]:
    """
    单条轨迹上，根据 mask（True 的位置）计算 MAE / RMSE（单位：米）

    real, pred: [L, 2]，存储 [lon, lat]
    """
    dis, dis_sq = [], []
    for r, p, m in zip(real, pred, mask):
        if not m:
            continue
        # geopy 接受 (lat, lon)，所以把 [lon, lat] 反过来
        d = geodesic((r[1], r[0]), (p[1], p[0])).m
        dis.append(d)
        dis_sq.append(d * d)

    if not dis:
        return math.nan, math.nan

    mae = float(np.mean(dis))
    rmse = float(np.sqrt(np.mean(dis_sq)))
    return mae, rmse


def aggregate_stats(values: List[float]) -> Dict[str, float]:
    series = pd.Series(values)
    return series.describe().to_dict()


# =========================================================================
#   轨迹补全 / 预测任务评估
# =========================================================================

def load_pretrained_unitraj(model_path: str,
                            device: torch.device,
                            mask_ratio: float = 0.0) -> UniTraj:
    """
    加载作者提供的预训练 UniTraj 权重。
    对下游任务，一般把 mask_ratio 设成 0.0（不启用随机 mask），
    这里我们在 forward 时显式传入 mask_indices，因此不会用到内部 mask_ratio。
    """
    model = UniTraj(
        trajectory_length=200,
        patch_size=1,
        embedding_dim=128,
        encoder_layers=8,
        encoder_heads=4,
        decoder_layers=8,
        decoder_heads=4,
        mask_ratio=mask_ratio,
    )
    state = torch.load(model_path, map_location="cpu")
    # 去掉 DataParallel 前缀
    new_state = {k[7:] if k.startswith("module.") else k: v
                 for k, v in state.items()}
    model.load_state_dict(new_state, strict=False)
    model.to(device)
    model.eval()
    return model


def evaluate_reconstruction_tasks(args):
    """
    评估轨迹补全 & 预测任务（可任选其一或两个都跑）。
    """
    # 修复CUDA初始化问题
    if torch.cuda.is_available() and args.gpu >= 0:
        device = torch.device(f"cuda:{args.gpu}")
        try:
            torch.cuda.set_device(args.gpu)
        except RuntimeError as e:
            print(f"Warning: Could not set CUDA device {args.gpu}: {e}")
            print("Trying to use default CUDA device...")
            device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Running on {device}")
    
    # --- toy: dumper for diffusion refinement dataset (enabled only if --toy_dump_dir is set) ---
    import atexit
    dumper = ToyDumper(
        dump_dir=getattr(args, 'toy_dump_dir', None),
        split=getattr(args, 'toy_dump_split', 'train'),
        shard_size=int(getattr(args, 'toy_dump_shard_size', 1024)),
        enabled=bool(getattr(args, 'toy_dump_dir', None)),
        note=f"task={getattr(args, 'task', '')}",
    )
    atexit.register(dumper.close)
    # ------------------------------------------------------------------------------------------

    # 数据集：关闭内部 mask，只做重采样 + 归一化 + padding
    normaliser = Normalize()
    dataset = TrajectoryDataset(
        data_path=args.test_data,
        max_len=200,
        transform=normaliser,
        mask_ratio=0.0,          # 关键：评估时不使用训练时的随机 mask
    )  # :contentReference[oaicite:1]{index=1}
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    model = load_pretrained_unitraj(args.model_path, device, mask_ratio=0.0)

    do_completion = "completion" in args.task
    do_prediction = "prediction" in args.task

    comp_mae, comp_rmse = [], []
    pred_mae, pred_rmse = [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating reconstruction tasks"):
            traj = batch["trajectory"].to(device)        # [B, 2, L]
            att_mask = batch["attention_mask"].to(device)  # [B, L]
            intervals = batch["intervals"].to(device)    # [B, L]
            origin = batch["original"].to(device)        # [B, 2]
            B, _, L = traj.shape

            assert L == 200, "当前脚本假设 max_len=200"

            # ---------- 构造两种任务的 mask ----------
            comp_indices, comp_eval_masks = (None, None)
            pred_indices, pred_eval_masks = (None, None)

            if do_completion:
                comp_indices, comp_eval_masks = make_completion_masks(
                    att_mask, args.mask_ratio, device, max_len=L
                )

            if do_prediction:
                pred_indices, pred_eval_masks = make_prediction_masks(
                    att_mask, args.predict_len, args.mask_ratio, device, max_len=L
                )

            # ---------- 模型前向 ----------
            pred_comp, pred_pred = None, None
            # context_comp, context_pred = None, None

            if do_completion:
                # Only need context if we were saving it here, but we reverted that.
                # However, for consistency with unitraj.py interface change, we can keep return_context=False (default)
                pred_comp, _ = model(traj, intervals, mask_indices=comp_indices)

            if do_prediction:
                pred_pred, _ = model(traj, intervals, mask_indices=pred_indices)

            # --- toy: dump pred/gt/mask for diffusion refinement training (no effect if disabled) ---
            dump_pred = None
            dump_mask = None
            dump_task = None
            # dump_context = None
            
            if do_completion:
                dump_pred = pred_comp
                dump_mask = torch.as_tensor(
                    np.stack(comp_eval_masks, axis=0),
                    device=device,
                    dtype=torch.bool,
                )
                dump_task = "completion"
                # dump_context = context_comp
            elif do_prediction:
                dump_pred = pred_pred
                dump_mask = torch.as_tensor(
                    np.stack(pred_eval_masks, axis=0),
                    device=device,
                    dtype=torch.bool,
                )
                dump_task = "prediction"
                # dump_context = context_pred

            # 🔧 修复问题1：验证mask有效性，确保每个样本至少有一个需要预测的点
            if dump_pred is not None and dump_mask is not None:
                # 检查mask是否有效（每个样本至少有一个True）
                valid_samples_mask = dump_mask.any(dim=1)
                if not valid_samples_mask.all():
                    print(f"⚠️ Warning: { (~valid_samples_mask).sum().item() } samples have empty masks, skipping them")

                # 只导出mask有效的样本
                if valid_samples_mask.any():
                    valid_indices = valid_samples_mask.nonzero(as_tuple=True)[0]

                    extra_dict = {
                        "intervals": intervals[valid_indices] if valid_indices.numel() < intervals.shape[0] else intervals,
                        "task": dump_task,
                    }
                    # Context is saved separately using generate_context.py, so we don't save it here to keep files small and clean
                    # if dump_context is not None:
                    #     extra_dict["context"] = dump_context[valid_indices] if valid_indices.numel() < dump_context.shape[0] else dump_context

                    dumper.add_batch(
                        sample_ids=batch["sample_id"] if isinstance(batch, dict) and "sample_id" in batch else None,
                        pred=dump_pred[valid_indices] if valid_indices.numel() < dump_pred.shape[0] else dump_pred,
                        gt=traj[valid_indices] if valid_indices.numel() < traj.shape[0] else traj,
                        mask=dump_mask[valid_indices] if valid_indices.numel() < dump_mask.shape[0] else dump_mask,
                        attention_mask=att_mask[valid_indices] if valid_indices.numel() < att_mask.shape[0] else att_mask,
                        extra=extra_dict,
                    )
            # -------------------------------------------------------------------------------------

            if args.skip_metrics:
                continue

            # ---------- 反归一化 ----------
            # gt 是同一个，直接复用
            _, gt_dn = denormalise(traj, traj, origin, normaliser)

            if do_completion:
                pred_comp_dn, _ = denormalise(pred_comp, traj, origin, normaliser)

            if do_prediction:
                pred_pred_dn, _ = denormalise(pred_pred, traj, origin, normaliser)

            # ---------- 累积指标 ----------
            for b in range(B):
                if do_completion:
                    mae, rmse = geodesic_mae_rmse(
                        gt_dn[b], pred_comp_dn[b], comp_eval_masks[b]
                    )
                    if not math.isnan(mae):
                        comp_mae.append(mae)
                        comp_rmse.append(rmse)

                if do_prediction:
                    mae, rmse = geodesic_mae_rmse(
                        gt_dn[b], pred_pred_dn[b], pred_eval_masks[b]
                    )
                    if not math.isnan(mae):
                        pred_mae.append(mae)
                        pred_rmse.append(rmse)

    if args.skip_metrics:
        print("\n[Skip Metrics] Data dumping finished. Skipping MAE/RMSE calculation.")
        return

    results = {}

    if do_completion:
        print("\n=== Trajectory Completion (random {:.0f}% of REAL points) ===".format(
            args.mask_ratio * 100
        ))
        comp_mae_stats = pd.Series(comp_mae).describe()
        comp_rmse_stats = pd.Series(comp_rmse).describe()
        print("MAE stats (m):\n", comp_mae_stats)
        print("\nRMSE stats (m):\n", comp_rmse_stats)
        results["completion"] = {
            "MAE": comp_mae_stats.to_dict(),
            "RMSE": comp_rmse_stats.to_dict(),
        }

    if do_prediction:
        print("\n=== Trajectory Prediction (last {} REAL points) ===".format(
            args.predict_len
        ))
        pred_mae_stats = pd.Series(pred_mae).describe()
        pred_rmse_stats = pd.Series(pred_rmse).describe()
        print("MAE stats (m):\n", pred_mae_stats)
        print("\nRMSE stats (m):\n", pred_rmse_stats)
        results["prediction"] = {
            "MAE": pred_mae_stats.to_dict(),
            "RMSE": pred_rmse_stats.to_dict(),
        }

    # 保存 json 结果，便于之后对比
    if results:
        os.makedirs(args.results_dir, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(args.results_dir, f"reconstruction_{ts}.json")
        with open(out_path, "w") as f:
            json.dump(results, f, indent=4)
        print(f"\nReconstruction results saved to: {out_path}")


# =========================================================================
#   分类任务（示意骨架）
# =========================================================================

class ClassificationTrajectoryDataset(torch.utils.data.Dataset):
    """
    一个简单的“带 label 的轨迹数据集”封装：
      - 复用 TrajectoryDataset 做预处理（重采样/归一化/padding）
      - 要求原始 DataFrame 里有 'label' 列（int 或可转成 int）
    """
    def __init__(self, data_path: str, max_len: int = 200, transform=None):
        self.base = TrajectoryDataset(
            data_path=data_path,
            max_len=max_len,
            transform=transform,
            mask_ratio=0.0,      # 分类任务不需要预训练式 mask
        )
        if "label" not in self.base.data.columns:
            raise ValueError(
                "Classification dataset must contain a 'label' column in the pickle DataFrame."
            )
        self.labels = self.base.data["label"].values

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        item = self.base[idx]
        item["label"] = int(self.labels[idx])
        return item


def train_and_eval_classifier(args):
    """
    一个非常简化的分类任务训练+评估骨架：
    - 需要带 label 的数据（pkl 里有 'label' 列）
    - 实际使用时你大概率要根据具体任务改数据划分、优化器、epoch 数等
    """
    torch.cuda.set_device(args.gpu)
    device = torch.device(
        f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu"
    )
    print(f"Running classification on {device}")

    normaliser = Normalize()
    dataset = ClassificationTrajectoryDataset(
        args.train_data, max_len=200, transform=normaliser
    )
    num_classes = int(dataset.labels.max()) + 1

    # 简单划分 train/val
    n = len(dataset)
    n_train = int(n * 0.8)
    n_val = n - n_train
    train_set, val_set = torch.utils.data.random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    # 预训练模型 + 分类头
    backbone = load_pretrained_unitraj(args.model_path, device, mask_ratio=0.0)
    clf = TrajectoryClassifier(backbone, num_classes=num_classes).to(device)

    if args.freeze_encoder:
        for p in clf.encoder.parameters():
            p.requires_grad = False
        for p in clf.interval_embedding.parameters():
            p.requires_grad = False
        print("Encoder parameters frozen.")

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, clf.parameters()),
        lr=args.lr
    )
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    for epoch in range(args.cls_epochs):
        clf.train()
        total_loss, total_correct, total_samples = 0.0, 0, 0
        for batch in tqdm(train_loader, desc=f"[CLS] Epoch {epoch} train"):
            traj = batch["trajectory"].to(device)
            intervals = batch["intervals"].to(device)
            labels = batch["label"].to(device)

            logits = clf(traj, intervals)
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            pred = logits.argmax(dim=1)
            total_correct += (pred == labels).sum().item()
            total_samples += labels.size(0)

        train_loss = total_loss / total_samples
        train_acc = total_correct / total_samples
        print(f"[CLS] Epoch {epoch} Train loss={train_loss:.4f}, acc={train_acc:.4f}")

        # 简单验证
        clf.eval()
        val_correct, val_samples = 0, 0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"[CLS] Epoch {epoch} val"):
                traj = batch["trajectory"].to(device)
                intervals = batch["intervals"].to(device)
                labels = batch["label"].to(device)

                logits = clf(traj, intervals)
                pred = logits.argmax(dim=1)
                val_correct += (pred == labels).sum().item()
                val_samples += labels.size(0)

        val_acc = val_correct / val_samples if val_samples > 0 else 0.0
        print(f"[CLS] Epoch {epoch} Val acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            os.makedirs(args.results_dir, exist_ok=True)
            save_path = os.path.join(
                args.results_dir, f"best_classifier_epoch{epoch}.pt"
            )
            torch.save(clf.state_dict(), save_path)
            print(f"[CLS] New best val acc, model saved to {save_path}")

    print(f"[CLS] Best validation accuracy: {best_val_acc:.4f}")


# =========================================================================
#   主入口
# =========================================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--task", type=str, default="completion,prediction",
                        help="要跑的任务，用逗号分隔：completion,prediction,classification")
    parser.add_argument("--model_path", type=str, default="./UniTraj/worldtrace_bs=1024/12-02-11-34-07/models/best_model_epoch_43.pt")
    parser.add_argument("--test_data", type=str, default="./data/worldtrace_sample.pkl",
                        help="无 label 下游任务的数据（WorldTrace/GeoLife 等）")
    parser.add_argument("--results_dir", type=str, default="./results")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--predict_len", type=int, default=5,
                        help="预测任务中，最后 N 个点")
    parser.add_argument("--mask_ratio", type=float, default=0.5,
                        help="补全任务中，对真实点的 mask 比例")
    parser.add_argument("--gpu", type=int, default=6)
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--skip_metrics", action="store_true", 
                        help="Skip MAE/RMSE calculation to speed up data generation (useful when dumping data).")

    # ---------------- toy dump (for diffusion refinement) ----------------
    parser.add_argument("--toy_dump_dir", type=str, default=None,
                        help="If set, save UniTraj outputs + GT for diffusion training.")
    parser.add_argument("--toy_dump_split", type=str, default="train",
                        help="Split name written into shard file name, e.g. train/val/test.")
    parser.add_argument("--toy_dump_shard_size", type=int, default=1024,
                        help="Samples per shard. Smaller => more files, lower memory.")
    # --------------------------------------------------------------------

    # 分类任务相关
    parser.add_argument("--train_data", type=str, default="./data/cls_dataset.pkl",
                        help="带 label 的分类数据（DataFrame 中需要有 'label' 列）")
    parser.add_argument("--cls_epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--freeze_encoder", action="store_true",
                        help="是否冻结 encoder，只训练分类头")

    args = parser.parse_args()
    args.task = [t.strip() for t in args.task.split(",") if t.strip()]
    return args


if __name__ == "__main__":
    args = parse_args()

    if any(t in ("completion", "prediction") for t in args.task):
        evaluate_reconstruction_tasks(args)

    if "classification" in args.task:
        train_and_eval_classifier(args)
