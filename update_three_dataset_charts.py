# -*- coding: utf-8 -*-
"""
更新三个数据集的性能对比图表
包含：COCO, MIR-Flickr25K, NUS-WIDE-TC10
对比模型：OCMH, SSOCH, OESH, OGNMFH, 自研模型 V2 增强版
"""

import numpy as np
import matplotlib.pyplot as plt
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 输出目录
output_dir = "results/figures/enhanced"
os.makedirs(output_dir, exist_ok=True)

print("="*80)
print("更新三个数据集性能对比图表")
print("="*80)

# 模型名称
models = ['OCMH', 'SSOCH', 'OESH', 'OGNMFH', '自研模型 V2\n增强版']

# ========== COCO 数据集 ==========
print("\n更新 COCO 数据集图表...")
coco_data = {
    'I2T': [0.5717, 0.3833, 0.3421, 0.3733, 0.4818],
    'T2I': [0.3833, 0.3833, 0.3492, 0.3833, 0.5191],
    'Avg': [0.4775, 0.3833, 0.3457, 0.3783, 0.5005]
}

fig, ax = plt.subplots(figsize=(14, 7))

x = np.arange(len(models))
width = 0.25

bars1 = ax.bar(x - width, coco_data['I2T'], width, label='I2T mAP', 
               color='#4C78A8', edgecolor='black', linewidth=1.2)
bars2 = ax.bar(x, coco_data['T2I'], width, label='T2I mAP', 
               color='#F58518', edgecolor='black', linewidth=1.2)
bars3 = ax.bar(x + width, coco_data['Avg'], width, label='Avg mAP', 
               color='#E45756', edgecolor='black', linewidth=1.2)

# 添加数值标签
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

ax.set_ylabel('mAP@50', fontsize=12, fontweight='bold')
ax.set_title('MS-COCO 数据集性能对比', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=10)
ax.legend(fontsize=11, loc='upper right')
ax.grid(axis='y', alpha=0.3, linestyle='--', zorder=0)
ax.set_ylim(0, 0.65)

plt.tight_layout()
plt.savefig(f'{output_dir}/coco_performance.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ 保存：{output_dir}/coco_performance.png")

# ========== MIR-Flickr25K 数据集 ==========
print("\n更新 MIR-Flickr25K 数据集图表...")
mir_data = {
    'I2T': [0.6158, 0.5943, 0.5816, 0.5496, 0.5980],
    'T2I': [0.5946, 0.5946, 0.5766, 0.5946, 0.5844],
    'Avg': [0.6052, 0.5944, 0.5791, 0.5721, 0.5912]
}

fig, ax = plt.subplots(figsize=(14, 7))

x = np.arange(len(models))
width = 0.25

bars1 = ax.bar(x - width, mir_data['I2T'], width, label='I2T mAP', 
               color='#4C78A8', edgecolor='black', linewidth=1.2)
bars2 = ax.bar(x, mir_data['T2I'], width, label='T2I mAP', 
               color='#F58518', edgecolor='black', linewidth=1.2)
bars3 = ax.bar(x + width, mir_data['Avg'], width, label='Avg mAP', 
               color='#E45756', edgecolor='black', linewidth=1.2)

# 添加数值标签
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

ax.set_ylabel('mAP@50', fontsize=12, fontweight='bold')
ax.set_title('MIR-Flickr25K 数据集性能对比', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=10)
ax.legend(fontsize=11, loc='upper right')
ax.grid(axis='y', alpha=0.3, linestyle='--', zorder=0)
ax.set_ylim(0, 0.7)

plt.tight_layout()
plt.savefig(f'{output_dir}/mirflickr25k_performance.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ 保存：{output_dir}/mirflickr25k_performance.png")

# ========== NUS-WIDE-TC10 数据集 ==========
print("\n更新 NUS-WIDE-TC10 数据集图表...")
nus_data = {
    'I2T': [0.5147, 0.3918, 0.4137, 0.3904, 0.4170],
    'T2I': [0.3884, 0.3884, 0.4199, 0.4226, 0.4302],
    'Avg': [0.4515, 0.3901, 0.4168, 0.4065, 0.4236]
}

fig, ax = plt.subplots(figsize=(14, 7))

x = np.arange(len(models))
width = 0.25

bars1 = ax.bar(x - width, nus_data['I2T'], width, label='I2T mAP', 
               color='#4C78A8', edgecolor='black', linewidth=1.2)
bars2 = ax.bar(x, nus_data['T2I'], width, label='T2I mAP', 
               color='#F58518', edgecolor='black', linewidth=1.2)
bars3 = ax.bar(x + width, nus_data['Avg'], width, label='Avg mAP', 
               color='#E45756', edgecolor='black', linewidth=1.2)

# 添加数值标签
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

ax.set_ylabel('mAP@50', fontsize=12, fontweight='bold')
ax.set_title('NUS-WIDE-TC10 数据集性能对比', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=10)
ax.legend(fontsize=11, loc='upper right')
ax.grid(axis='y', alpha=0.3, linestyle='--', zorder=0)
ax.set_ylim(0, 0.55)

plt.tight_layout()
plt.savefig(f'{output_dir}/nuswide_tc10_performance.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ 保存：{output_dir}/nuswide_tc10_performance.png")

print("\n" + "="*80)
print("三个数据集性能对比图表更新完成！")
print("="*80)
print(f"\n输出目录：{output_dir}/")
print("\n更新的图表:")
print("  1. coco_performance.png - COCO 数据集性能对比")
print("  2. mirflickr25k_performance.png - MIR-Flickr25K 数据集性能对比")
print("  3. nuswide_tc10_performance.png - NUS-WIDE-TC10 数据集性能对比")
print("\n对比模型:")
print("  - OCMH (基线)")
print("  - SSOCH")
print("  - OESH")
print("  - OGNMFH")
print("  - 自研模型 V2 增强版")
