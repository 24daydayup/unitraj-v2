#!/bin/bash
# CPU版本的快速验证流程
# 使用5%数据进行训练和测试

set -e

# 配置
STEPS=1000
BATCH_SIZE=32

# 路径
UNITRAJ_MODEL="/vol/zc/UniTraj-main/UniTraj/worldtrace_bs=1024/12-03-16-24-11/models/best_model_epoch_50.pt"
WORK_DIR="/vol/zc/Unitraj-copy/quick_validation"

# 创建工作目录
mkdir -p ${WORK_DIR}/models
mkdir -p ${WORK_DIR}/results

echo "============================================================"
echo "快速验证流程 (CPU模式) - 使用 5% 数据"
echo "============================================================"

# 激活环境
source /vol/zc/anaconda3/bin/activate unitraj

echo ""
echo "步骤1: 训练流