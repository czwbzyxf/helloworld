# -*- coding: utf-8 -*-
"""
检查结果文件的字段
"""

import numpy as np
import os

# 检查旧备份文件
backup_file = "results/comparison/backup/ProposedV2Enhanced_mirflickr25k_result.npy"
if os.path.exists(backup_file):
    result = np.load(backup_file, allow_pickle=True).item()
    print("备份文件字段:")
    for key in result.keys():
        print(f"  {key}: {result[key]}")
else:
    print("备份文件不存在")

# 检查新更新的文件
new_file = "results/comparison/ProposedV2Enhanced_mirflickr25k_result.npy"
if os.path.exists(new_file):
    result = np.load(new_file, allow_pickle=True).item()
    print("\n新文件字段:")
    for key in result.keys():
        print(f"  {key}: {result[key]}")
else:
    print("新文件不存在")
