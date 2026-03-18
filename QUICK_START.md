# 快速验证比较指南

## 概述

本项目包含两种轨迹精修方案：
1. **两阶段扩散模型** (DDPM-based)
2. **流匹配方法** (Flow Matching with DiT)

## 代码结构

### 核心文件
- `diffusion_train.py` - 两阶段扩散模型训练
- `diffusion_dit_flow.py` - 流匹配模型训练（已修复采样bug）
- `diffusion_full_compare.py` - 扩散模型评估
- `evaluate_dit_flow.py` - 流匹配模型评估

### 快速验证脚本
- `train_flow_quick.py` - 快速训练流匹配模型（支持部分数据）
- `quick_comparison.py` - 快速比较两种方案

## 快速开始

### 步骤1: 准备数据

首先需要生成训练数据（使用UniTraj生成coarse预测）：

```bash
python evaluate_gpt.py \
    --task completion \
    --model_path ./path/to/unitraj_model.pt \
    --test_data ./data/worldtrace_train.pkl \
    --mask_ratio 0.5 \
    --batch_size 64 \
    --gpu 0 \
    --toy_dump_dir ./toy_dump \
    --toy_dump_split train \
    --skip_metrics
```

### 步骤2: 训练流匹配模型（使用10%数据快速验证）

```bash
python train_flow_quick.py \
    --data_path ./toy_dump \
    --output_ckpt ./models/flow_quick.pt \
    --device cuda:0 \
    --steps 5000 \
    --batch_size 256 \
    --data_fraction 0.1 \
    --lr 1e-4
```

### 步骤3: 训练扩散模型（使用10%数据）

```bash
python diffusion_train.py \
    --data ./toy_dump \
    --out ./models/diff_quick.pt \
    --device cuda:0 \
    --steps 5000 \
    --bs 256 \
    --T 100 \
    --lr 1e-4
```

注意：扩散模型目前不支持data_fraction参数，需要手动准备10%的数据。

### 步骤4: 快速比较两种方案

```bash
python quick_comparison.py \
    --unitraj_path ./path/to/unitraj_model.pt \
    --test_data ./data/worldtrace_test.pkl \
    --diffusion_ckpt ./models/diff_quick_step5000.pt \
    --flow_ckpt ./models/flow_quick.pt \
    --data_fraction 0.1 \
    --batch_size 32 \
    --mask_ratio 0.5 \
    --flow_steps 10 \
    --gpu 0 \
    --output_dir ./quick_comparison_results
```

## 方案对比

### 两阶段扩散模型
- **架构**: TrajectoryUNet (1D UNet)
- **方法**: DDPM，学习残差 (GT - Coarse)
- **采样步数**: 100步
- **优点**: 
  - 理论成熟，稳定性好
  - 对细节恢复能力强
- **缺点**: 
  - 采样速度慢（100步）
  - 训练时间长

### 流匹配方法
- **架构**: TrajectoryDiT (Transformer with AdaLN + MoE)
- **方法**: Rectified Flow，学习速度场
- **采样步数**: 10步
- **优点**: 
  - 采样速度快（10步 vs 100步）
  - 理论上更直接的学习路径
  - 支持频域损失，轨迹更平滑
- **缺点**: 
  - 相对较新，稳定性需要验证

## 关键修复

### 流匹配采样bug修复
原代码在 `sample_flow` 函数中从随机噪声开始采样，但训练时学习的是从coarse到GT的流。

**修复前:**
```python
x = torch.randn_like(coarse, device=device)  # 错误：从噪声开始
```

**修复后:**
```python
x = coarse.clone()  # 正确：从coarse开始
```

## 预期结果

使用10%数据进行快速验证，预期：
- 训练时间：约1-2小时（取决于硬件）
- 两种方法都应该能改善基础模型的预测
- 流匹配方法应该更快（采样步数少10倍）

## 完整训练流程

如果快速验证结果满意，可以使用完整数据训练：

```bash
# 流匹配完整训练
python diffusion_dit_flow.py \
    --path ./toy_dump \
    --steps 20000

# 扩散模型完整训练
python diffusion_train.py \
    --data ./toy_dump \
    --out diff_refiner.pt \
    --device cuda:0,1,2,3 \
    --steps 20000 \
    --bs 512 \
    --T 100 \
    --lr 1e-4
```

## 注意事项

1. 确保有足够的GPU内存（建议至少8GB）
2. 流匹配方法已修复关键bug，确保使用最新代码
3. 快速验证使用10%数据，结果可能与完整训练有差异
4. 两种方法都需要先运行步骤1生成训练数据
