# -*- coding: utf-8 -*-
"""
检查 ProposedV2Enhanced 的结果
"""

import numpy as np
import os

RESULTS_DIR = "results/comparison"

models = ['ProposedV2Enhanced', 'ProposedV2', 'Proposed']
datasets = ['mirflickr25k', 'nuswide_tc10', 'wikipedia', 'coco']

print("="*80)
print("Proposed 模型结果检查")
print("="*80)

for model in models:
    print(f"\n{model}:")
    print("-" * 60)
    for ds in datasets:
        file = f"{model}_{ds}_result.npy"
        file_path = os.path.join(RESULTS_DIR, file)
        if os.path.exists(file_path):
            try:
                result = np.load(file_path, allow_pickle=True).item()
                print(f"  {ds:20s}: mAP={result.get('avg_map', 0):.4f}, I2T={result.get('i2t_map', 0):.4f}, T2I={result.get('t2i_map', 0):.4f}")
            except Exception as e:
                print(f"  {ds:20s}: 读取失败 - {e}")
        else:
            print(f"  {ds:20s}: 文件不存在")

print("\n" + "="*80)
