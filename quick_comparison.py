#!/usr/bin/env python
"""
快速比较两阶段扩散模型和流匹配方法
使用10%的数据进行快速验证
"""

import os
import sys
import argparse
import torch
import numpy as np
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from utils.dataset import TrajectoryDataset, Normalize
from utils.unitraj import UniTraj
from evaluate_gpt import make_completion_masks, denormalise, geodesic_mae_rmse
from diffusion_train import TrajectoryUNet, make_beta_schedule
from diffusion_dit_flow import TrajectoryDiT, sample_flow


def load_unitraj(model_path, device):
    """加载UniTraj基础模型"""
    print(f"Loading UniTraj from {model_path}...")
    checkpoint = torch.load(model_path, map_location=device)
    
    config = checkpoint.get('config', {})
    # Map old config keys to new UniTraj args if necessary
    # Assuming config might use old keys, we map them.
    # If config uses new keys, we should use them.
    
    # Try to deduce args from config or use defaults that match evaluate_gpt.py
    embedding_dim = config.get('encoder_dim', config.get('embedding_dim', 128))
    encoder_layers = config.get('encoder_depth', config.get('encoder_layers', 8))
    encoder_heads = config.get('encoder_heads', 4)
    trajectory_length = config.get('max_len', config.get('trajectory_length', 200))
    
    model = UniTraj(
        trajectory_length=trajectory_length,
        embedding_dim=embedding_dim,
        encoder_layers=encoder_layers,
        encoder_heads=encoder_heads,
        patch_size=config.get('patch_size', 1), # Default to 1 as in evaluate_gpt.py
        decoder_layers=config.get('decoder_layers', 8),
        decoder_heads=config.get('decoder_heads', 4),
    ).to(device)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    else:
        model.load_state_dict(checkpoint, strict=False)
    
    model.eval()
    return model


def sample_diffusion(model, coarse, mask, attention, T_steps, betas, alphas, abar, device):
    """DDPM采样循环"""
    from diffusion_full_compare import sample_loop
    return sample_loop(model, coarse, mask, attention, T_steps, betas, alphas, abar, device)


def evaluate_model(model, refiner, refiner_type, test_loader, device, args, unitraj_model=None):
    """
    评估模型性能
    Args:
        model: 基础模型
        refiner: 精修模型
        refiner_type: 'diffusion' 或 'flow'
        test_loader: 测试数据加载器
        device: 设备
        args: 参数
        unitraj_model: 如果refiner_type是diffusion，需要传入unitraj模型
    """
    results = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc=f"Evaluating {refiner_type}"):
            traj = batch["trajectory"].to(device)
            att_mask = batch["attention_mask"].to(device)
            intervals = batch["intervals"].to(device)
            origin = batch["original"].to(device)
            B, _, L = traj.shape
            
            comp_indices, comp_eval_masks = make_completion_masks(
                att_mask, args.mask_ratio, device, max_len=L
            )
            
            if refiner_type == 'diffusion':
                pred_coarse, _ = unitraj_model(traj, intervals, mask_indices=comp_indices)
                coarse_for_refiner = pred_coarse.permute(0, 2, 1).clone()
                
                refiner_mask = torch.as_tensor(
                    np.stack(comp_eval_masks, axis=0), device=device
                ).bool()
                attention_bool = att_mask.bool()
                
                T_steps = refiner_ckpt.get("T_steps", 100) if 'refiner_ckpt' in dir() else 100
                betas, alphas, abar = make_beta_schedule(T_steps, device=device)
                
                refined_traj = sample_diffusion(
                    refiner, coarse_for_refiner, refiner_mask, attention_bool,
                    T_steps, betas, alphas, abar, device
                )
                pred_refined = refined_traj.permute(0, 2, 1)
                
            elif refiner_type == 'flow':
                pred_coarse, _, context = model(traj, intervals, mask_indices=comp_indices, return_context=True)
                coarse_input = pred_coarse.permute(0, 2, 1).clone()
                
                refined_traj_flow, _ = sample_flow(
                    refiner, coarse_input, steps=args.flow_steps, device=device, context=context
                )
                
                unknown_mask_np = np.stack(comp_eval_masks, axis=0)
                unknown_mask = torch.tensor(unknown_mask_np, device=device).unsqueeze(-1)
                gt_permuted = traj.permute(0, 2, 1)
                final_pred = refined_traj_flow * unknown_mask + gt_permuted * (1 - unknown_mask)
                pred_refined = final_pred.permute(0, 2, 1)
            
            normaliser = Normalize()
            _, gt_dn = denormalise(traj, traj, origin, normaliser)
            pred_coarse_dn, _ = denormalise(pred_coarse, traj, origin, normaliser)
            pred_refined_dn, _ = denormalise(pred_refined, traj, origin, normaliser)
            
            for b in range(B):
                mae_base, _ = geodesic_mae_rmse(gt_dn[b], pred_coarse_dn[b], comp_eval_masks[b])
                mae_ref, _ = geodesic_mae_rmse(gt_dn[b], pred_refined_dn[b], comp_eval_masks[b])
                
                if not np.isnan(mae_base) and not np.isnan(mae_ref):
                    results.append({
                        'base_mae': mae_base,
                        'refined_mae': mae_ref,
                        'improved': mae_ref < mae_base
                    })
    
    return results


def main():
    parser = argparse.ArgumentParser(description="快速比较扩散模型和流匹配方法")
    parser.add_argument("--unitraj_path", type=str, required=True, help="UniTraj模型路径")
    parser.add_argument("--test_data", type=str, required=True, help="测试数据路径")
    parser.add_argument("--diffusion_ckpt", type=str, default=None, help="扩散模型checkpoint路径")
    parser.add_argument("--flow_ckpt", type=str, default=None, help="流匹配模型checkpoint路径")
    parser.add_argument("--data_fraction", type=float, default=0.1, help="使用数据的比例")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--mask_ratio", type=float, default=0.5)
    parser.add_argument("--flow_steps", type=int, default=10, help="流匹配采样步数")
    parser.add_argument("--diffusion_steps", type=int, default=100, help="扩散模型采样步数")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="./quick_comparison_results")
    
    args = parser.parse_args()
    
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"快速验证比较 - 使用 {args.data_fraction*100:.0f}% 数据")
    print(f"{'='*60}\n")
    
    print("加载测试数据...")
    normaliser = Normalize()
    full_dataset = TrajectoryDataset(
        data_path=args.test_data, 
        max_len=200, 
        transform=normaliser, 
        mask_ratio=0.0
    )
    
    total_samples = len(full_dataset)
    subset_size = int(total_samples * args.data_fraction)
    indices = np.random.choice(total_samples, subset_size, replace=False)
    test_dataset = Subset(full_dataset, indices)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    
    print(f"测试集大小: {len(test_dataset)} / {total_samples}")
    
    results_summary = {}
    
    if args.diffusion_ckpt and os.path.exists(args.diffusion_ckpt):
        print("\n" + "="*60)
        print("评估两阶段扩散模型")
        print("="*60)
        
        unitraj = load_unitraj(args.unitraj_path, device)
        
        print(f"加载扩散模型: {args.diffusion_ckpt}")
        refiner_ckpt = torch.load(args.diffusion_ckpt, map_location=device)
        T_steps = refiner_ckpt.get("T_steps", 100)
        diffusion_model = TrajectoryUNet(T_steps=T_steps).to(device)
        diffusion_model.load_state_dict(refiner_ckpt["model"])
        diffusion_model.eval()
        
        betas, alphas, abar = make_beta_schedule(T_steps, device=device)
        
        results_diff = evaluate_model(
            None, diffusion_model, 'diffusion', test_loader, device, args, 
            unitraj_model=unitraj
        )
        
        if results_diff:
            import pandas as pd
            df_diff = pd.DataFrame(results_diff)
            results_summary['diffusion'] = {
                'avg_base_mae': df_diff['base_mae'].mean(),
                'avg_refined_mae': df_diff['refined_mae'].mean(),
                'improvement_rate': df_diff['improved'].mean() * 100,
                'num_samples': len(df_diff)
            }
            
            print(f"\n扩散模型结果:")
            print(f"  基础模型 MAE: {results_summary['diffusion']['avg_base_mae']:.2f} m")
            print(f"  精修后 MAE:   {results_summary['diffusion']['avg_refined_mae']:.2f} m")
            print(f"  改进率:       {results_summary['diffusion']['improvement_rate']:.1f}%")
    
    if args.flow_ckpt and os.path.exists(args.flow_ckpt):
        print("\n" + "="*60)
        print("评估流匹配方法")
        print("="*60)
        
        unitraj = load_unitraj(args.unitraj_path, device)
        
        print(f"加载流匹配模型: {args.flow_ckpt}")
        flow_model = TrajectoryDiT(hidden_size=256, depth=6).to(device)
        flow_model.load_state_dict(torch.load(args.flow_ckpt, map_location=device))
        flow_model.eval()
        
        results_flow = evaluate_model(
            unitraj, flow_model, 'flow', test_loader, device, args
        )
        
        if results_flow:
            import pandas as pd
            df_flow = pd.DataFrame(results_flow)
            results_summary['flow'] = {
                'avg_base_mae': df_flow['base_mae'].mean(),
                'avg_refined_mae': df_flow['refined_mae'].mean(),
                'improvement_rate': df_flow['improved'].mean() * 100,
                'num_samples': len(df_flow)
            }
            
            print(f"\n流匹配方法结果:")
            print(f"  基础模型 MAE: {results_summary['flow']['avg_base_mae']:.2f} m")
            print(f"  精修后 MAE:   {results_summary['flow']['avg_refined_mae']:.2f} m")
            print(f"  改进率:       {results_summary['flow']['improvement_rate']:.1f}%")
    
    if results_summary:
        print("\n" + "="*60)
        print("总结对比")
        print("="*60)
        
        for method, stats in results_summary.items():
            print(f"\n{method.upper()}:")
            print(f"  样本数:       {stats['num_samples']}")
            print(f"  基础MAE:      {stats['avg_base_mae']:.2f} m")
            print(f"  精修MAE:      {stats['avg_refined_mae']:.2f} m")
            print(f"  改进率:       {stats['improvement_rate']:.1f}%")
            print(f"  相对改进:     {(stats['avg_base_mae'] - stats['avg_refined_mae']) / stats['avg_base_mae'] * 100:.2f}%")
        
        if 'diffusion' in results_summary and 'flow' in results_summary:
            print("\n对比:")
            diff_improvement = results_summary['diffusion']['avg_base_mae'] - results_summary['diffusion']['avg_refined_mae']
            flow_improvement = results_summary['flow']['avg_base_mae'] - results_summary['flow']['avg_refined_mae']
            
            print(f"  扩散模型改进: {diff_improvement:.2f} m")
            print(f"  流匹配改进:   {flow_improvement:.2f} m")
            
            if flow_improvement > diff_improvement:
                print(f"  ✅ 流匹配方法表现更好 (多改进 {flow_improvement - diff_improvement:.2f} m)")
            else:
                print(f"  ✅ 扩散模型表现更好 (多改进 {diff_improvement - flow_improvement:.2f} m)")
        
        import json
        with open(os.path.join(args.output_dir, 'comparison_results.json'), 'w') as f:
            json.dump(results_summary, f, indent=2)
        
        print(f"\n结果已保存到: {args.output_dir}/comparison_results.json")


if __name__ == "__main__":
    main()
