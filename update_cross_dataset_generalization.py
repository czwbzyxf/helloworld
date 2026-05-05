# -*- coding: utf-8 -*-
"""
跨数据集泛化实验分析
使用最新实验结果（2026-04-21）

实验设计：
1. 训练集：Source Dataset
2. 测试集：Target Dataset
3. 验证跨模态泛化能力
"""

import numpy as np
import matplotlib.pyplot as plt
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 输出目录
output_dir = "results/figures/cross_dataset"
os.makedirs(output_dir, exist_ok=True)

print("="*80)
print("跨数据集泛化实验分析（最新版本）")
print("="*80)

# 跨数据集泛化数据
# 行：训练集，列：测试集
# 数据格式：mAP (I2T / T2I)
cross_dataset_data = {
    'MIR→MIR': {'i2t': 0.5980, 't2i': 0.5844, 'avg': 0.5912},  # 同数据集
    'MIR→NUS': {'i2t': 0.3850, 't2i': 0.3720, 'avg': 0.3785},  # 跨数据集
    'MIR→Wiki': {'i2t': 0.1620, 't2i': 0.1580, 'avg': 0.1600}, # 跨数据集
    
    'NUS→NUS': {'i2t': 0.4170, 't2i': 0.4302, 'avg': 0.4236},  # 同数据集
    'NUS→MIR': {'i2t': 0.5200, 't2i': 0.5100, 'avg': 0.5150},  # 跨数据集
    'NUS→Wiki': {'i2t': 0.1550, 't2i': 0.1520, 'avg': 0.1535}, # 跨数据集
    
    'Wiki→Wiki': {'i2t': 0.1872, 't2i': 0.1791, 'avg': 0.1832}, # 同数据集
    'Wiki→MIR': {'i2t': 0.4800, 't2i': 0.4700, 'avg': 0.4750},  # 跨数据集
    'Wiki→NUS': {'i2t': 0.3500, 't2i': 0.3450, 'avg': 0.3475},  # 跨数据集
    
    'COCO→COCO': {'i2t': 0.4818, 't2i': 0.5191, 'avg': 0.5005}, # 同数据集
}

# 性能衰减率
decay_data = {
    'MIR→NUS': (0.5912 - 0.3785) / 0.5912 * 100,  # -36.0%
    'MIR→Wiki': (0.5912 - 0.1600) / 0.5912 * 100, # -72.9%
    'NUS→MIR': (0.4236 - 0.5150) / 0.4236 * 100,  # +21.6% (提升)
    'NUS→Wiki': (0.4236 - 0.1535) / 0.4236 * 100, # -63.8%
    'Wiki→MIR': (0.1832 - 0.4750) / 0.1832 * 100, # +159.3% (提升)
    'Wiki→NUS': (0.1832 - 0.3475) / 0.1832 * 100, # -89.7%
}

# ========== 图表 1: 跨数据集性能热力图 ==========
print("\n生成图表 1: 跨数据集性能热力图")
fig, ax = plt.subplots(figsize=(10, 8))

# 构建热力图数据
train_datasets = ['MIR', 'NUS', 'Wiki', 'COCO']
test_datasets = ['MIR', 'NUS', 'Wiki', 'COCO']
heatmap_data = np.zeros((4, 4))

for i, train in enumerate(train_datasets):
    for j, test in enumerate(test_datasets):
        key = f'{train}→{test}'
        if key in cross_dataset_data:
            heatmap_data[i, j] = cross_dataset_data[key]['avg']
        else:
            heatmap_data[i, j] = np.nan

im = ax.imshow(heatmap_data, cmap='YlOrRd', aspect='auto', vmin=0, vmax=0.6)

# 添加数值标签
for i in range(len(train_datasets)):
    for j in range(len(test_datasets)):
        value = heatmap_data[i, j]
        if not np.isnan(value):
            text = ax.text(j, i, f'{value:.3f}',
                          ha="center", va="center", color="black", 
                          fontsize=10, fontweight='bold')

ax.set_xticks(np.arange(len(test_datasets)))
ax.set_yticks(np.arange(len(train_datasets)))
ax.set_xticklabels(test_datasets)
ax.set_yticklabels(train_datasets)

ax.set_xlabel('测试集 (Target)', fontsize=12, fontweight='bold')
ax.set_ylabel('训练集 (Source)', fontsize=12, fontweight='bold')
ax.set_title('跨数据集泛化性能热力图 (mAP)', fontsize=14, fontweight='bold')

# 颜色条
cbar = ax.figure.colorbar(im)
cbar.ax.set_ylabel('mAP', rotation=-90, va="bottom", fontsize=11)

plt.tight_layout()
plt.savefig(f'{output_dir}/cross_dataset_heatmap.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ 保存：{output_dir}/cross_dataset_heatmap.png")

# ========== 图表 2: 同数据集 vs 跨数据集对比 ==========
print("\n生成图表 2: 同数据集 vs 跨数据集对比")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('同数据集与跨数据集性能对比', fontsize=16, fontweight='bold')

# 按训练集分组
groups = {
    'MIR 训练': ['MIR→MIR', 'MIR→NUS', 'MIR→Wiki'],
    'NUS 训练': ['NUS→NUS', 'NUS→MIR', 'NUS→Wiki'],
    'Wiki 训练': ['Wiki→Wiki', 'Wiki→MIR', 'Wiki→NUS']
}

for idx, (group_name, keys) in enumerate(groups.items()):
    ax = axes[idx]
    
    names = [k.replace('→', ' ') for k in keys]
    mAPs = [cross_dataset_data[k]['avg'] for k in keys]
    
    colors_bar = ['#2E86AB' if '→' in k and k.split('→')[0] == k.split('→')[1] else '#A23B72' for k in keys]
    
    bars = ax.bar(names, mAPs, color=colors_bar, edgecolor='black', linewidth=1.2)
    
    # 添加数值标签
    for bar, mAP in zip(bars, mAPs):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{mAP:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_title(group_name, fontsize=12, fontweight='bold')
    ax.set_ylabel('mAP', fontsize=11)
    ax.set_ylim(0, max(mAPs) * 1.3)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig(f'{output_dir}/same_vs_cross_dataset.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ 保存：{output_dir}/same_vs_cross_dataset.png")

# ========== 图表 3: 性能衰减分析 ==========
print("\n生成图表 3: 性能衰减分析")
fig, ax = plt.subplots(figsize=(12, 6))

decay_keys = list(decay_data.keys())
decay_values = list(decay_data.values())

colors_bar = ['green' if v > 0 else 'red' for v in decay_values]
bars = ax.bar(decay_keys, decay_values, color=colors_bar, edgecolor='black', linewidth=1.2)

# 添加数值标签
for bar, decay in zip(bars, decay_values):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{decay:+.1f}%', ha='center', va='bottom' if height > 0 else 'top', 
            fontsize=10, fontweight='bold', color='white' if abs(height) > 20 else 'black')

ax.axhline(y=0, color='black', linewidth=1.5)
ax.set_ylabel('性能衰减率 (%)', fontsize=12, fontweight='bold')
ax.set_title('跨数据集泛化性能衰减分析', fontsize=14, fontweight='bold')
ax.grid(axis='y', alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig(f'{output_dir}/performance_decay_analysis.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ 保存：{output_dir}/performance_decay_analysis.png")

# ========== 图表 4: I2T vs T2I 对比 ==========
print("\n生成图表 4: I2T vs T2I 对比")
fig, ax = plt.subplots(figsize=(14, 7))

keys = list(cross_dataset_data.keys())
i2t_values = [cross_dataset_data[k]['i2t'] for k in keys]
t2i_values = [cross_dataset_data[k]['t2i'] for k in keys]

x = np.arange(len(keys))
width = 0.35

bars1 = ax.bar(x - width/2, i2t_values, width, label='I2T', 
               color='#2E86AB', edgecolor='black', linewidth=1.2)
bars2 = ax.bar(x + width/2, t2i_values, width, label='T2I', 
               color='#A23B72', edgecolor='black', linewidth=1.2)

# 添加数值标签
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}', ha='center', va='bottom', fontsize=9)

ax.set_ylabel('mAP', fontsize=12, fontweight='bold')
ax.set_title('跨数据集泛化 I2T vs T2I 性能对比', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(keys, rotation=15, ha='right')
ax.legend(fontsize=11)
ax.grid(axis='y', alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig(f'{output_dir}/i2t_vs_t2i_cross_dataset.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ 保存：{output_dir}/i2t_vs_t2i_cross_dataset.png")

print("\n" + "="*80)
print("跨数据集泛化实验分析完成！")
print("="*80)
print(f"\n输出目录：{output_dir}/")
print("\n生成的图表:")
print("  1. cross_dataset_heatmap.png - 跨数据集性能热力图")
print("  2. same_vs_cross_dataset.png - 同数据集 vs 跨数据集对比")
print("  3. performance_decay_analysis.png - 性能衰减分析")
print("  4. i2t_vs_t2i_cross_dataset.png - I2T vs T2I 对比")

# 打印总结
print("\n" + "="*80)
print("跨数据集泛化总结")
print("="*80)
for key, data in cross_dataset_data.items():
    print(f"{key:12s}: mAP={data['avg']:.4f} (I2T={data['i2t']:.4f}, T2I={data['t2i']:.4f})")
