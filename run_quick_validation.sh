#!/bin/bash
# 完整的快速验证流程
# 使用10%数据进行训练和测试

set -e

# 配置
FRACTION=0.05
SEED=42
GPU=0
BATCH_SIZE=64
STEPS=2000

# 路径
DATA_DIR="/vol/zc/UniTraj-main/data"
UNITRAJ_MODEL="/vol/zc/UniTraj-main/UniTraj/worldtrace_bs=1024/12-03-16-24-11/models/best_model_epoch_50.pt"
WORK_DIR="/vol/zc/Unitraj-copy/quick_validation"

# 创建工作目录
mkdir -p ${WORK_DIR}/data
mkdir -p ${WORK_DIR}/toy_dump
mkdir -p ${WORK_DIR}/models
mkdir -p ${WORK_DIR}/results

echo "============================================================"
echo "快速验证流程 - 使用 10% 数据"
echo "============================================================"

# 激活环境
source /vol/zc/anaconda3/bin/activate unitraj

# 步骤1: 提取部分数据
echo ""
echo "步骤1: 提取部分训练和测试数据..."
echo "------------------------------------------------------------"

python extract_subset.py \
    --input ${DATA_DIR}/worldtrace_train.pkl \
    --output ${WORK_DIR}/data/train_subset.pkl \
    --fraction ${FRACTION} \
    --seed ${SEED}

python extract_subset.py \
    --input ${DATA_DIR}/worldtrace_testfull.pkl \
    --output ${WORK_DIR}/data/test_subset.pkl \
    --fraction ${FRACTION} \
    --seed ${SEED}

# 步骤2: 生成训练数据 (coarse predictions)
echo ""
echo "步骤2: 生成训练数据 (UniTraj coarse predictions)..."
echo "------------------------------------------------------------"

python evaluate_gpt.py \
    --task completion \
    --model_path ${UNITRAJ_MODEL} \
    --test_data ${WORK_DIR}/data/train_subset.pkl \
    --mask_ratio 0.5 \
    --batch_size ${BATCH_SIZE} \
    --gpu ${GPU} \
    --toy_dump_dir ${WORK_DIR}/toy_dump \
    --toy_dump_split train \
    --skip_metrics

# 步骤3: 训练流匹配模型
echo ""
echo "步骤3: 训练流匹配模型..."
echo "------------------------------------------------------------"

python train_flow_quick.py \
    --data_path ${WORK_DIR}/toy_dump \
    --output_ckpt ${WORK_DIR}/models/flow_model.pt \
    --device cuda:${GPU} \
    --steps ${STEPS} \
    --batch_size 128 \
    --lr 1e-4 \
    --hidden_size 256 \
    --depth 6

# 步骤4: 训练扩散模型
echo ""
echo "步骤4: 训练扩散模型..."
echo "------------------------------------------------------------"

python diffusion_train.py \
    --data ${WORK_DIR}/toy_dump \
    --out ${WORK_DIR}/models/diff_model.pt \
    --device cuda:${GPU} \
    --steps ${STEPS} \
    --bs 128 \
    --T 100 \
    --lr 1e-4

# 步骤5: 比较两种方案
echo ""
echo "步骤5: 比较两种方案..."
echo "------------------------------------------------------------"

python quick_comparison.py \
    --unitraj_path ${UNITRAJ_MODEL} \
    --test_data ${WORK_DIR}/data/test_subset.pkl \
    --diffusion_ckpt ${WORK_DIR}/models/diff_model.pt \
    --flow_ckpt ${WORK_DIR}/models/flow_model.pt \
    --data_fraction 1.0 \
    --batch_size ${BATCH_SIZE} \
    --mask_ratio 0.5 \
    --flow_steps 10 \
    --gpu ${GPU} \
    --output_dir ${WORK_DIR}/results

echo ""
echo "============================================================"
echo "快速验证完成！"
echo "结果保存在: ${WORK_DIR}/results/"
echo "============================================================"
