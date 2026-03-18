#!/usr/bin/env python
"""
从原始数据集中提取部分样本并生成训练数据
"""

import os
import pickle
import argparse
import numpy as np
from tqdm import tqdm


def extract_subset(input_pkl, output_pkl, fraction=0.1, seed=42):
    """
    从原始数据集中提取部分样本
    
    Args:
        input_pkl: 输入pkl文件路径
        output_pkl: 输出pkl文件路径
        fraction: 提取比例 (0.0-1.0)
        seed: 随机种子
    """
    print(f"加载数据集: {input_pkl}")
    with open(input_pkl, 'rb') as f:
        data = pickle.load(f)
    
    print(f"原始数据集大小: {len(data)}")
    print(f"数据类型: {type(data)}")
    
    np.random.seed(seed)
    total_samples = len(data)
    subset_size = int(total_samples * fraction)
    
    if hasattr(data, 'iloc'):
        subset_data = data.sample(n=subset_size, random_state=seed)
    else:
        indices = np.random.choice(total_samples, subset_size, replace=False)
        subset_data = [data[i] for i in indices]
    
    print(f"提取样本数: {len(subset_data)} ({fraction*100:.0f}%)")
    
    os.makedirs(os.path.dirname(output_pkl), exist_ok=True)
    with open(output_pkl, 'wb') as f:
        pickle.dump(subset_data, f)
    
    print(f"保存到: {output_pkl}")
    return subset_data


def main():
    parser = argparse.ArgumentParser(description="提取部分数据样本")
    parser.add_argument("--input", type=str, required=True, help="输入pkl文件路径")
    parser.add_argument("--output", type=str, required=True, help="输出pkl文件路径")
    parser.add_argument("--fraction", type=float, default=0.1, help="提取比例")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    
    args = parser.parse_args()
    
    extract_subset(args.input, args.output, args.fraction, args.seed)


if __name__ == "__main__":
    main()
