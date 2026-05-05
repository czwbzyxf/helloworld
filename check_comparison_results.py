# -*- coding: utf-8 -*-
"""
检查 comparison 目录下的结果文件
"""

import numpy as np
import os

RESULTS_DIR = "results/comparison"

result_files = [f for f in os.listdir(RESULTS_DIR) if f.endswith('_result.npy') and not os.path.isdir(os.path.join(RESULTS_DIR, f))]

print("="*80)
print("Comparison 结果文件检查")
print("="*80)

for file in sorted(result_files)[:10]:  # 只显示前 10 个
    file_path = os.path.join(RESULTS_DIR, file)
    try:
        result = np.load(file_path, allow_pickle=True).item()
        print(f"\n{file}:")
        print(f"  数据集：{result.get('dataset', 'N/A')}")
        print(f"  模型：{result.get('model', 'N/A')}")
        print(f"  mAP: {result.get('avg_map', 'N/A')}")
        print(f"  I2T: {result.get('i2t_map', 'N/A')}")
        print(f"  T2I: {result.get('t2i_map', 'N/A')}")
    except Exception as e:
        print(f"\n{file}: 读取失败 - {e}")

print("\n" + "="*80)
