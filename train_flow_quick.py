#!/usr/bin/env python
"""
快速训练流匹配模型
支持使用部分数据进行快速验证
"""

import os
# 设置CUDA设备（必须在导入torch之前）
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '6')

import argparse
import torch
import numpy as np
from torch.utils.data import DataLoader, Subset
from diffusion_dit_flow import train_flow, TrajectoryDiT
from diffusion_train import PairDataset


def main():
    parser = argparse.ArgumentParser(description="快速训练流匹配模型")
    parser.add_argument("--data_path", type=str, required=True, help="训练数据路径")
    parser.add_argument("--output_ckpt", type=str, default="dit_flow_quick.pt", help="输出checkpoint路径")
    parser.add_argument("--device", type=str, default="cuda", help="设备")
    parser.add_argument("--steps", type=int, default=5000, help="训练步数")
    parser.add_argument("--batch_size", type=int, default=256, help="批次大小")
    parser.add_argument("--lr", type=float, default=1e-4, help="学习率")
    parser.add_argument("--data_fraction", type=float, default=1.0, help="使用数据的比例 (0.0-1.0)")
    parser.add_argument("--hidden_size", type=int, default=256, help="模型隐藏层维度")
    parser.add_argument("--depth", type=int, default=6, help="Transformer深度")
    
    args = parser.parse_args()
    
    print(f"\n{'='*60}")
    print(f"快速训练流匹配模型")
    print(f"数据比例: {args.data_fraction*100:.0f}%")
    print(f"训练步数: {args.steps}")
    print(f"{'='*60}\n")
    
    if "cuda" in args.device:
        torch.cuda.empty_cache()
    
    print("加载数据集...")
    full_dataset = PairDataset(args.data_path)
    
    if args.data_fraction < 1.0:
        total_samples = len(full_dataset)
        subset_size = int(total_samples * args.data_fraction)
        indices = np.random.choice(total_samples, subset_size, replace=False)
        
        class SubsetDataset:
            def __init__(self, dataset, indices):
                self.dataset = dataset
                self.indices = indices
                self.total_len = len(indices)
                
            def __len__(self):
                return self.total_len
                
            def __getitem__(self, i):
                return self.dataset[self.indices[i]]
        
        dataset = SubsetDataset(full_dataset, indices)
        print(f"使用 {len(dataset)} / {total_samples} 样本")
    else:
        dataset = full_dataset
        print(f"使用全部 {len(dataset)} 样本")
    
    dl = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, drop_last=True)
    
    print(f"初始化模型 (hidden_size={args.hidden_size}, depth={args.depth})...")
    model = TrajectoryDiT(hidden_size=args.hidden_size, depth=args.depth).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    
    print(f"开始训练...")
    it = iter(dl)
    model.train()
    
    for step in range(1, args.steps + 1):
        try:
            coarse, gt, mask, attn, context = next(it)
        except StopIteration:
            it = iter(dl)
            coarse, gt, mask, attn, context = next(it)
        
        coarse = coarse.to(args.device)
        gt = gt.to(args.device)
        mask = mask.to(args.device)
        context = context.to(args.device)
        
        B = gt.shape[0]
        
        t = torch.rand(B, device=args.device)
        
        x_0 = coarse
        x_1 = gt
        
        t_expand = t.view(B, 1, 1)
        x_t = (1 - t_expand) * x_0 + t_expand * x_1
        
        target_v = x_1 - x_0
        
        unknown_mask = mask.unsqueeze(-1)
        
        pred_v = model(x_t, t, coarse, context=context)
        
        loss_mse = ((pred_v - target_v) ** 2 * unknown_mask).mean()
        
        from diffusion_dit_flow import compute_spectral_loss
        loss_spectral = compute_spectral_loss(pred_v * unknown_mask, target_v * unknown_mask)
        
        loss = loss_mse + 0.1 * loss_spectral
        
        opt.zero_grad()
        loss.backward()
        opt.step()
        
        if step % 100 == 0:
            print(f"Step {step}/{args.steps}: Loss = {loss.item():.6f} (MSE={loss_mse.item():.6f}, Spectral={loss_spectral.item():.6f})")
        
        if step % 1000 == 0:
            ckpt_name = args.output_ckpt.replace(".pt", f"_step{step}.pt")
            torch.save(model.state_dict(), ckpt_name)
            print(f"保存checkpoint: {ckpt_name}")
    
    torch.save(model.state_dict(), args.output_ckpt)
    print(f"\n训练完成！最终模型保存到: {args.output_ckpt}")


if __name__ == "__main__":
    main()
