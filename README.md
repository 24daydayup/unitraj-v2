# UniTraj: Learning a Universal Trajectory Foundation Model from Billion-Scale Worldwide Traces

## Overview
This repository contains the implementation of the NeurIPS 2025 accepted paper UniTraj. It is a universal trajectory foundation model designed to overcome the limitations of existing methods, such as task specificity, regional dependency, and data sensitivity. 


### Project Structure
```bash
.
├── data/                           # Data storage directory
│   └── worldtrace_sample.pkl      # WorldTrace dataset sample 
├── utils/                          # Utility modules and model components
│   ├── __init__.py                # Package initialization file
│   ├── unitraj.py                 # UniTraj model core implementation
│   ├── dataset.py                 # Dataset processing and loading, containing masking and resampling strategies
│   ├── config.py                  # Model and training configuration parameters
│   ├── logger.py                  # Colored logging system
│   ├── toy_io.py                  # Dump UniTraj outputs for diffusion refinement training
│   └── EMA.py                     # Exponential Moving Average (EMA) helper
├── main.py                        # Main training script
├── evaluate_gpt.py                # Evaluation script (completion/prediction) + optional toy dump
├── diffusion_train.py             # Toy diffusion refiner training script (stage-2)
├── load_see_data.ipynb           # Data loading and visualization notebook
├── requirements.txt              # Python dependency list
├── LICENSE                       # Open source license
└── README.md                     # Project documentation
```

### Requirements

This code is implemented in Python and based on the PyTorch framework. To ensure compatibility, please install the following dependencies:

#### Basic Environment
- **Python**: 3.8+
- **PyTorch**: 1.8.0+

#### Core Dependencies
- **numpy** (>=1.19.0): Numerical computation
- **pandas** (>=1.1.0): Data processing
- **matplotlib** (>=3.3.0): Data visualization
- **einops**: Simplified tensor operations
- **timm**: Vision Transformer model library
- **rdp**: Ramer-Douglas-Peucker algorithm (trajectory simplification)
- **colored**: Colored log output
- **folium**: Map visualization (for data display)


#### Running
you can run the code by running the following command:

```python

python main.py

```

## 📁 Dataset

<img src="./Logo.png" alt="Logo" style="zoom:10%;" />

The full WorldTrace dataset is released in 🤗 [Huggingface](https://huggingface.co/datasets/OpenTrace/WorldTrace) and  [Modelscope](https://www.modelscope.cn/datasets/opentrace/WorldTrace).

We also provide a sample of the WorldTrace dataset in the *data/directory* to help you get started quickly.

- data/worldtrace_sample.pkl: A subset of the dataset containing 1,000 trajectories.

- load_see_data.ipynb: A Jupyter Notebook that demonstrates how to load the sample data and visualize the trajectories.

## 📝 Citation
If you find our work useful in your research, please consider citing our paper:
```ini
@article{unitraj2025,
  title={UniTraj: Learning a Universal Trajectory Foundation Model from Billion-Scale Worldwide Traces},
  author={Zhu, Yuanshao and Yu, James Jianqiao and Zhao, Xiangyu and Zhou, Xun and Han, Liang and Wei, Xuetao and Liang, Yuxuan},
  journal={Advances in Neural Information Processing Systems},
  volume={38},
  year={2025}
}
```


### 测试补全任务
```bash
python evaluate_gpt.py \
    --task completion \
    --model_path ./UniTraj/worldtrace_bs=1024/12-03-16-24-11/models/best_model_epoch_50.pt\
    --test_data ./data/worldtrace_train.pkl \
    --batch_size 1 \
    --mask_ratio 0.5 \
    --gpu 0
```

### 测试预测任务
```bash
python evaluate_gpt.py \
    --task prediction \
    --model_path ./UniTraj/worldtrace_bs=1024/12-03-16-24-11/models/best_model_epoch_50.pt \
    --test_data ./data/worldtrace_test.pkl \
    --batch_size 1 \
    --predict_len 5 \
    --mask_ratio 0.5 \
    --gpu 3
```


### 测试补全和预测任务
```bash
python evaluate_gpt.py \
    --task completion,prediction \
    --model_path ./UniTraj/worldtrace_bs=1024/12-03-16-24-11/models/best_model_epoch_50.pt \
    --test_data ./data/worldtrace_test.pkl \
    --batch_size 8 \
    --predict_len 5 \
    --mask_ratio 0.5 \
    --gpu 3
```

### 两阶段训练（UniTraj → Diffusion Refinement）

#### 阶段 1：生成 diffusion refinement 训练数据（toy_dump）
```bash
python evaluate_gpt.py \
    --task completion \
    --model_path ./UniTraj/worldtrace_bs=1024/12-03-16-24-11/models/best_model_epoch_50.pt \
    --test_data ./data/worldtrace_train.pkl \
    --mask_ratio 0.5 \
    --batch_size 64 \
    --gpu 6 \
    --toy_dump_dir ./toy_dump \
    --toy_dump_split train \
    --skip_metrics
```

#### 阶段 2：训练扩散精炼模型
```bash
# 单卡训练
python diffusion_train.py --data ./toy_dump --out diff_refiner.pt --device cuda:2 --steps 10000 --bs 128 --T 100 --lr 1e-4

# 4卡训练 (使用 DataParallel)
python diffusion_train.py --data ./toy_dump --out diff_refiner.pt --device cuda:0,1,2,3,4,5,6,7 --steps 10000 --bs 512 --T 100 --lr 1e-4
```
#### 阶段 3：对比 UniTraj 与 Diffusion Refinement 模型
```bash
python diffusion_full_compare.py \
    --unitraj_path ./UniTraj/worldtrace_bs=1024/12-03-16-24-11/models/best_model_epoch_50.pt \
    --refiner_path ./diff_refiner_step10000.pt \
    --test_data ./data/worldtrace_testfull.pkl \
    --mask_ratio 0.5 \
    --gpu 2 \
    --num_samples_to_show 1000
```

> 提示：上述流程假设 Stage-1 重新导出 toy_dump（其中包含逐样本 mask/attention 信息），否则 Stage-2 的残差扩散精炼将无法工作。