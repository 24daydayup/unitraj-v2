#!/bin/bash
# GPU版本的快速验证流程
# 使用5%数据进行训练和测试

set -e

# 配置
FRACTION=0.05
SEED=42
GPUS="1,2,3,6"
BATCH_SIZE=2048
FLOW_BATCH_SIZE=128
DIFF_BATCH_SIZE=96
STEPS=2000

# 路径
DATA_DIR="/vol/zc/UniTraj-main/data"
UNITRAJ_MODEL="/vol/zc/UniTraj-main/UniTraj/worldtrace_bs=1024/12-03-16-24-11/models/best_model_epoch_50.pt"
WORK_DIR="/vol/zc/Unitraj-copy/quick_validation"

# 创建工作目录
mkdir -p ${WORK_DIR}/toy_dump
mkdir -p ${WORK_DIR}/models
mkdir -p ${WORK_DIR}/results

echo "============================================================"
echo "快速验证流程 (GPU ${GPUS}) - 使用 5% 数据"
echo "============================================================"

# 激活环境
source /vol/zc/anaconda3/bin/activate unitraj

# 设置CUDA设备 - 设置后，PyTorch内部看到的设备是cuda:0
export CUDA_VISIBLE_DEVICES=${GPUS}

# 步骤1: 数据已经生成，跳过
echo ""
echo "步骤1: 使用已生成的数据"
echo "------------------------------------------------------------"
echo "训练数据: ${WORK_DIR}/data/train_subset.pkl"
echo "测试数据: ${WORK_DIR}/data/test_subset.pkl"

# 步骤2: 生成训练数据 (coarse predictions)
# echo ""
# echo "步骤2: 生成训练数据 (UniTraj coarse predictions)..."
# echo "------------------------------------------------------------"

# python evaluate_gpt.py \
#     --task completion \
#     --model_path ${UNITRAJ_MODEL} \
#     --test_data ${WORK_DIR}/data/train_subset.pkl \
#     --mask_ratio 0.5 \
#     --batch_size ${BATCH_SIZE} \
#     --gpu 0 \
#     --toy_dump_dir ${WORK_DIR}/toy_dump \
#     --toy_dump_split train \
#     --skip_metrics

# 步骤3: 训练流匹配模型
echo ""
echo "步骤3: 训练流匹配模型..."
echo "------------------------------------------------------------"

python train_flow_quick.py \
    --data_path ${WORK_DIR}/toy_dump \
    --output_ckpt ${WORK_DIR}/models/flow_model.pt \
    --device cuda:0 \
    --steps ${STEPS} \
    --batch_size ${FLOW_BATCH_SIZE} \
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
    --device cuda:0,1,2 \
    --steps ${STEPS} \
    --bs ${DIFF_BATCH_SIZE} \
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
    --gpu 0 \
    --output_dir ${WORK_DIR}/results

echo ""
echo "============================================================"
echo "快速验证完成！"
echo "结果保存在: ${WORK_DIR}/results/"
echo "============================================================"
