import os
import math
import json
import argparse
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# 导入 UniTraj 相关
from utils.unitraj import UniTraj
from utils.dataset import TrajectoryDataset, Normalize
from evaluate_gpt import load_pretrained_unitraj, make_completion_masks, denormalise, geodesic_mae_rmse

# 导入 Diffusion 相关
from diffusion_train import TrajectoryUNet, make_beta_schedule


def sample_loop(model, coarse, mask, attention, T_steps, betas, alphas, abar, device):
    """
    标准 DDPM 采样循环，用于残差精修。
    只对 masked tokens 进行去噪，known tokens 保持残差为 0。
    """

    B, L, _ = coarse.shape

    # 预计算采样所需的系数
    sqrt_alphas = torch.sqrt(alphas)
    sqrt_1m_abar = torch.sqrt(1 - abar)

    if not torch.is_tensor(mask):
        mask = torch.as_tensor(mask, device=device)
    if not torch.is_tensor(attention):
        attention = torch.as_tensor(attention, device=device)

    attention = attention.float()
    mask = mask.float() * attention

    unknown_mask = mask.unsqueeze(-1)  # [B, L, 1]

    # 🔧 修复问题1：使用标准 DDPM 初始化（std=1.0）
    # 原始错误：使用 coarse.std() * 0.1 导致初始化噪声尺度错误（约 0.003 而非 1.0）
    # 正确做法：标准 DDPM 从 N(0, I) 开始采样
    x = torch.randn_like(coarse) * unknown_mask  # [B, L, 2], std=1.0

    model.eval()
    with torch.no_grad():
        for t_idx in reversed(range(T_steps)):
            t_batch = torch.full((B,), t_idx, device=device, dtype=torch.long)

            # 模型预测噪声
            eps_hat = model(
                x,
                coarse,
                t_batch,
                mask=mask,
                attention=attention,
            )

            # 🔧 修复问题2：使用正确的 DDPM 采样公式
            # Step 1: 从 x_t 预测 x_0
            sqrt_abar_t = torch.sqrt(abar[t_idx])
            x_0_pred = (x - sqrt_1m_abar[t_idx] * eps_hat) / sqrt_abar_t

            # Step 2: 计算后验均值
            if t_idx > 0:
                # 后验均值公式（参考 Ho et al. 2020）
                sqrt_alpha_t = sqrt_alphas[t_idx]
                sqrt_abar_prev = torch.sqrt(abar[t_idx - 1])
                beta_t = betas[t_idx]

                mean = (
                    sqrt_alpha_t * (1 - abar[t_idx - 1]) * x +
                    sqrt_abar_prev * beta_t * x_0_pred
                ) / (1 - abar[t_idx])

                # Step 3: 添加噪声
                posterior_var = beta_t * (1 - abar[t_idx - 1]) / (1 - abar[t_idx])
                sigma = torch.sqrt(posterior_var)
                noise = torch.randn_like(x) * unknown_mask
                x = mean + sigma * noise
            else:
                # 最后一步直接使用 x_0_pred
                x = x_0_pred

            # 关键：known tokens 的残差始终保持为 0
            x = x * unknown_mask

    return coarse + x

def main():
    parser = argparse.ArgumentParser()
    # 模型路径
    parser.add_argument("--unitraj_path", type=str, required=True, help="Path to UniTraj model (.pt)")
    parser.add_argument("--refiner_path", type=str, required=True, help="Path to Diffusion Refiner model (.pt)")
    # 数据路径
    parser.add_argument("--test_data", type=str, default="/vol/zc/UniTraj-main/data/worldtrace_testfull.pkl")
    # 参数
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--mask_ratio", type=float, default=0.5)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--num_samples_to_show", type=int, default=1000)
    
    args = parser.parse_args()
    
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. 加载 UniTraj (Base Model)
    print("Loading UniTraj...")
    unitraj = load_pretrained_unitraj(args.unitraj_path, device, mask_ratio=0.0)
    
    # 2. 加载 Diffusion Refiner
    print("Loading Diffusion Refiner...")
    refiner_ckpt = torch.load(args.refiner_path, map_location=device)
    T_steps = refiner_ckpt.get("T_steps", 100)
    refiner = TrajectoryUNet(T_steps=T_steps).to(device)
    refiner.load_state_dict(refiner_ckpt["model"])
    refiner.eval()
    
    betas, alphas, abar = make_beta_schedule(T_steps, device=device)

    # 3. 准备数据
    normaliser = Normalize()
    dataset = TrajectoryDataset(data_path=args.test_data, max_len=200, transform=normaliser, mask_ratio=0.0)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    results = []
    
    print("Running full comparison...")
    with torch.no_grad():
        for batch in tqdm(loader):
            traj = batch["trajectory"].to(device)        # [B, 2, L]
            att_mask = batch["attention_mask"].to(device)  # [B, L]
            intervals = batch["intervals"].to(device)    # [B, L]
            origin = batch["original"].to(device)        # [B, 2]
            B, _, L = traj.shape

            # 生成 Mask
            comp_indices, comp_eval_masks = make_completion_masks(
                att_mask, args.mask_ratio, device, max_len=L
            )

            # --- Base Model (UniTraj) Inference ---
            # UniTraj 输出是 [B, 2, L]
            pred_coarse, _ = unitraj(traj, intervals, mask_indices=comp_indices)
            
            # --- Refiner (Diffusion) Inference ---
            # Refiner 输入需要是 [B, L, 2]
            coarse_for_refiner = pred_coarse.permute(0, 2, 1).clone() # [B, L, 2]

            # 使用 Inpainting 采样
            # 重要：Diffusion 的 mask 必须只包含"真实被遮挡的点"（评估 mask），
            # 不要用 comp_indices（里面包含为了补足固定 mask 数量而额外 mask 的 padding/非真实点）。
            refiner_mask = torch.as_tensor(
                np.stack(comp_eval_masks, axis=0), device=device
            ).bool()

            attention_bool = att_mask.bool()
            
            refined_traj = sample_loop(
                refiner, 
                coarse_for_refiner, 
                refiner_mask,
                attention_bool,
                T_steps, betas, alphas, abar, device
            )
            pred_refined = refined_traj.permute(0, 2, 1) # [B, 2, L]

            # --- Metrics Calculation (MAE/RMSE in meters) ---
            # 反归一化得到地理坐标 [B, L, 2] (lon, lat)
            _, gt_dn = denormalise(traj, traj, origin, normaliser)
            pred_coarse_dn, _ = denormalise(pred_coarse, traj, origin, normaliser)
            pred_refined_dn, _ = denormalise(pred_refined, traj, origin, normaliser)

            for b in range(B):
                mae_base, _ = geodesic_mae_rmse(gt_dn[b], pred_coarse_dn[b], comp_eval_masks[b])
                mae_ref, _ = geodesic_mae_rmse(gt_dn[b], pred_refined_dn[b], comp_eval_masks[b])
                
                if not math.isnan(mae_base) and not math.isnan(mae_ref):
                    results.append({
                        'base_mae': mae_base,
                        'refined_mae': mae_ref,
                        'improved': mae_ref < mae_base
                    })

    # --- Final Analysis ---
    df = pd.DataFrame(results)
    avg_base = df['base_mae'].mean()
    avg_ref = df['refined_mae'].mean()
    win_rate = df['improved'].mean() * 100

    print("\n" + "="*60)
    print("SUMMARY PERFORMANCE (Full Test Set)")
    print(f"Average MAE (Base UniTraj): {avg_base:.2f} meters")
    print(f"Average MAE (Refined):      {avg_ref:.2f} meters")
    print(f"Overall Win Rate:           {win_rate:.1f}%")
    print("="*60)

    # 挑选 1000 个样本展示
    show_num = min(len(df), args.num_samples_to_show)
    sample_df = df.sample(show_num, random_state=42).reset_index(drop=True)
    
    print(f"\nDETAILED COMPARISON (Random {show_num} Samples)")
    print(f"{'Sample ID':<10} | {'Base MAE(m)':<15} | {'Refined MAE(m)':<15} | {'Status'}")
    print("-" * 60)
    
    # 为了终端不刷屏，我们打印前 50 条，但统计是 1000 条的
    for i in range(min(50, show_num)):
        row = sample_df.iloc[i]
        status = "✅" if row['improved'] else "❌"
        print(f"{i:<10} | {row['base_mae']:>15.2f} | {row['refined_mae']:>15.2f} | {status}")
    
    if show_num > 50:
        print(f"... (and {show_num - 50} more samples) ...")
        
    print("-" * 60)
    win_count_1000 = sample_df['improved'].sum()
    print(f"Refiner win rate in these {show_num} samples: {win_count_1000}/{show_num} ({win_count_1000/show_num*100:.1f}%)")
    print("="*60)

if __name__ == "__main__":
    main()
