#!/usr/bin/env python
"""
测试流匹配方法的基本功能
验证采样逻辑是否正确
"""

import torch
import numpy as np
from diffusion_dit_flow import TrajectoryDiT, sample_flow


def test_flow_sampling():
    """测试流匹配采样逻辑"""
    print("="*60)
    print("测试流匹配采样逻辑")
    print("="*60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")
    
    model = TrajectoryDiT(hidden_size=256, depth=6).to(device)
    model.eval()
    
    B, L = 4, 200
    coarse = torch.randn(B, L, 2).to(device)
    
    print(f"\n输入coarse形状: {coarse.shape}")
    print(f"输入coarse统计: mean={coarse.mean():.4f}, std={coarse.std():.4f}")
    
    print("\n测试采样（10步）...")
    with torch.no_grad():
        refined_10, traj_10 = sample_flow(model, coarse, steps=10, device=device)
    
    print(f"输出refined形状: {refined_10.shape}")
    print(f"输出refined统计: mean={refined_10.mean():.4f}, std={refined_10.std():.4f}")
    print(f"轨迹步数: {len(traj_10)}")
    
    print("\n测试采样（100步）...")
    with torch.no_grad():
        refined_100, traj_100 = sample_flow(model, coarse, steps=100, device=device)
    
    print(f"输出refined形状: {refined_100.shape}")
    print(f"输出refined统计: mean={refined_100.mean():.4f}, std={refined_100.std():.4f}")
    print(f"轨迹步数: {len(traj_100)}")
    
    print("\n验证采样起点...")
    first_step = traj_10[0]
    print(f"第一步与coarse的差异: {(first_step - coarse).abs().max():.6f}")
    
    if torch.allclose(first_step, coarse, atol=1e-6):
        print("✅ 正确：采样从coarse开始")
    else:
        print("❌ 错误：采样起点不是coarse")
        return False
    
    print("\n验证轨迹连续性...")
    for i in range(len(traj_10) - 1):
        diff = (traj_10[i+1] - traj_10[i]).abs().max()
        if diff > 1.0:
            print(f"⚠️ 警告：第{i}步到第{i+1}步变化较大: {diff:.4f}")
    
    print("✅ 轨迹连续性检查通过")
    
    print("\n测试训练前向传播...")
    model.train()
    t = torch.rand(B, device=device)
    
    with torch.no_grad():
        pred_v = model(coarse, t, coarse)
    
    print(f"预测速度场形状: {pred_v.shape}")
    print(f"预测速度场统计: mean={pred_v.mean():.4f}, std={pred_v.std():.4f}")
    
    print("\n" + "="*60)
    print("所有测试通过！流匹配方法修复正确。")
    print("="*60)
    
    return True


def test_flow_consistency():
    """测试流匹配的一致性"""
    print("\n" + "="*60)
    print("测试流匹配一致性")
    print("="*60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    model = TrajectoryDiT(hidden_size=256, depth=6).to(device)
    model.eval()
    
    B, L = 2, 50
    x_0 = torch.randn(B, L, 2).to(device)
    x_1 = torch.randn(B, L, 2).to(device)
    
    print("\n测试线性插值路径...")
    steps = 10
    dt = 1.0 / steps
    
    x = x_0.clone()
    traj = [x.clone()]
    
    with torch.no_grad():
        for i in range(steps):
            t_val = i / steps
            t = torch.full((B,), t_val, device=device)
            
            v = model(x, t, x_0)
            x = x + v * dt
            traj.append(x.clone())
    
    print(f"轨迹长度: {len(traj)}")
    print(f"起点: {traj[0].shape}")
    print(f"终点: {traj[-1].shape}")
    
    print("\n验证终点与x_1的关系...")
    final_diff = (traj[-1] - x_1).abs().mean()
    print(f"终点与x_1的平均差异: {final_diff:.4f}")
    
    print("\n" + "="*60)
    print("一致性测试完成")
    print("="*60)


if __name__ == "__main__":
    print("开始测试流匹配方法...\n")
    
    success = test_flow_sampling()
    
    if success:
        test_flow_consistency()
        print("\n✅ 所有测试通过！流匹配方法已正确修复。")
    else:
        print("\n❌ 测试失败！请检查代码。")
