# -*- coding: utf-8 -*-
"""
最终实验结果综合检查 - Exp-3, Exp-9, 域适应
"""

import numpy as np
import os

print("="*80)
print("最终实验结果综合检查")
print("="*80)

# ============================================================================
# Exp-3: 哈希长度敏感性
# ============================================================================
print("\n" + "="*80)
print("Exp-3: 哈希长度敏感性实验")
print("="*80)

exp3 = np.load('results/exp3_hash_length/exp3_summary.npy', allow_pickle=True).item()

for ds in exp3['results']:
    print(f"\n{ds.upper()}:")
    for method in exp3['results'][ds]:
        print(f"  {method}:")
        for hl in exp3['results'][ds][method]:
            stats = exp3['results'][ds][method][hl]
            print(f"    {hl}位：{stats['avg_mean']:.4f}±{stats['avg_std']:.4f}")

# ============================================================================
# Exp-9: 混合数据集训练
# ============================================================================
print("\n" + "="*80)
print("Exp-9: 混合数据集训练实验")
print("="*80)

exp9_dir = 'results/exp9_mix_dataset'

# 加载 Baseline
baseline_file = os.path.join(exp9_dir, 'Baseline_results.npy')
if os.path.exists(baseline_file):
    baseline = np.load(baseline_file, allow_pickle=True).item()
    print("\nBaseline:")
    for ds in baseline:
        stats = baseline[ds]
        print(f"  {ds}: {stats['avg_mean']:.4f}±{stats['avg_std']:.4f}")

# 加载 V2_Full
v2full_file = os.path.join(exp9_dir, 'V2_Full_results.npy')
if os.path.exists(v2full_file):
    v2full = np.load(v2full_file, allow_pickle=True).item()
    print("\nV2_Full:")
    for ds in v2full:
        stats = v2full[ds]
        print(f"  {ds}: {stats['avg_mean']:.4f}±{stats['avg_std']:.4f}")
else:
    print("\nV2_Full: 结果文件不存在")

# ============================================================================
# 域适应实验
# ============================================================================
print("\n" + "="*80)
print("域适应实验 - MMD")
print("="*80)

da = np.load('results/domain_adaptation/domain_adaptation_summary.npy', allow_pickle=True).item()

for target_ds in da['results']:
    print(f"\n{target_ds.upper()}:")
    
    # 显示 MMD 值
    for method in da['results'][target_ds]:
        stats = da['results'][target_ds][method]
        mmd_img = stats.get('mmd_img_mean', 0)
        mmd_txt = stats.get('mmd_txt_mean', 0)
        print(f"  {method}:")
        print(f"    MMD: 图像={mmd_img:.4f}, 文本={mmd_txt:.4f}")
        print(f"    mAP: {stats['avg_mean']:.4f}±{stats['avg_std']:.4f}")

print("\n" + "="*80)
print("检查完成!")
print("="*80)
