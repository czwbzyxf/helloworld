# -*- coding: utf-8 -*-
"""
更新 ProposedV2Enhanced 的结果文件为修复后的数据
"""

import numpy as np
import os

# 加载修复后的 Exp-9 数据
exp9_v2full = np.load('results/exp9_mix_dataset_fixed/V2_Full_results.npy', allow_pickle=True).item()
exp9_baseline = np.load('results/exp9_mix_dataset_fixed/Baseline_results.npy', allow_pickle=True).item()

RESULTS_DIR = "results/comparison"

print("="*80)
print("更新 ProposedV2Enhanced 结果文件")
print("="*80)

# 更新 ProposedV2Enhanced 的结果
for ds in ['mirflickr25k', 'nuswide_tc10', 'wikipedia']:
    if ds in exp9_v2full:
        data = exp9_v2full[ds]
        
        # 创建新的结果文件
        new_result = {
            'dataset': ds,
            'model': 'ProposedV2Enhanced',
            'avg_map': data['avg_mean'],
            'i2t_map': data['i2t_mean'],
            't2i_map': data['t2i_mean'],
            'std': data['avg_std'],
            'time': data.get('time_mean', 0)
        }
        
        # 备份旧文件
        old_file = os.path.join(RESULTS_DIR, f"ProposedV2Enhanced_{ds}_result.npy")
        if os.path.exists(old_file):
            backup_file = os.path.join(RESULTS_DIR, "backup_v2", f"ProposedV2Enhanced_{ds}_result.npy")
            os.makedirs(os.path.dirname(backup_file), exist_ok=True)
            import shutil
            shutil.copy2(old_file, backup_file)
            print(f"已备份：{old_file}")
        
        # 保存新结果
        new_file = os.path.join(RESULTS_DIR, f"ProposedV2Enhanced_{ds}_result.npy")
        np.save(new_file, new_result)
        print(f"✓ 更新：{new_file}")
        print(f"  数据集：{ds}")
        print(f"  mAP: {data['avg_mean']:.4f}±{data['avg_std']:.4f}")
        print(f"  I2T: {data['i2t_mean']:.4f}, T2I: {data['t2i_mean']:.4f}")

print("\n" + "="*80)
print("更新完成")
print("="*80)
