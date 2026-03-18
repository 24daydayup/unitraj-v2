#!/usr/bin/env python
"""
使用GPU6运行训练流程
"""

import os
import sys
import subprocess

# 设置环境变量
os.environ['CUDA_VISIBLE_DEVICES'] = '6'

# 验证CUDA
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Device: {torch.cuda.get_device_name(0)}")

WORK_DIR = "/vol/zc/Unitraj-copy/quick_validation"
UNITRAJ_MODEL = "/vol/zc/UniTraj-main/UniTraj/worldtrace_bs=1024/12-03-16-24-11/models/best_model_epoch_50.pt"

def run_command(cmd, description):
    print(f"\n{'='*60}")
    print(f"{description}")
    print(f"{'='*60}")
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=False)
    if result.returncode != 0:
        print(f"Error: Command failed with return code {result.returncode}")
        sys.exit(1)
    return result

# 步骤1: 训练流匹配模型
run_command([
    sys.executable, "train_flow_quick.py",
    "--data_path", f"{WORK_DIR}/toy_dump",
    "--output_ckpt", f"{WORK_DIR}/models/flow_model.pt",
    "--device", "cuda:0",
    "--steps", "2000",
    "--batch_size", "2048",
    "--lr", "1e-4",
    "--hidden_size", "256",
    "--depth", "6"
], "步骤1: 训练流匹配模型")

# 步骤2: 训练扩散模型
run_command([
    sys.executable, "diffusion_train.py",
    "--data", f"{WORK_DIR}/toy_dump",
    "--out", f"{WORK_DIR}/models/diff_model.pt",
    "--device", "cuda:0",
    "--steps", "2000",
    "--bs", "128",
    "--T", "100",
    "--lr", "1e-4"
], "步骤2: 训练扩散模型")

# 步骤3: 比较两种方案
run_command([
    sys.executable, "quick_comparison.py",
    "--unitraj_path", UNITRAJ_MODEL,
    "--test_data", f"{WORK_DIR}/data/test_subset.pkl",
    "--diffusion_ckpt", f"{WORK_DIR}/models/diff_model.pt",
    "--flow_ckpt", f"{WORK_DIR}/models/flow_model.pt",
    "--data_fraction", "1.0",
    "--batch_size", "64",
    "--mask_ratio", "0.5",
    "--flow_steps", "10",
    "--gpu", "0",
    "--output_dir", f"{WORK_DIR}/results"
], "步骤3: 比较两种方案")

print("\n" + "="*60)
print("所有步骤完成！")
print(f"结果保存在: {WORK_DIR}/results/")
print("="*60)
