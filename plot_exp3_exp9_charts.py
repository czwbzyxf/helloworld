# -*- coding: utf-8 -*-
"""
Exp-3 和 Exp-9 可视化图表生成
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from matplotlib.patches import Patch

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 创建图表目录
figures_dir = "results/exp3_exp9/figures"
os.makedirs(figures_dir, exist_ok=True)

print("="*80)
print("Exp-3 和 Exp-9 可视化图表生成")
print("="*80)

# ============================================================================
# 加载 Exp-3 数据
# ============================================================================
exp3_data = np.load('results/exp3_hash_length/exp3_summary.npy', allow_pickle=True).item()

hash_lengths = [16, 32, 64, 128]
datasets = ['mirflickr25k', 'nuswide_tc10']
methods = ['Baseline', 'V2_Full']

print("\nExp-3 数据:")
for ds in datasets:
    for method in methods:
        maps = [exp3_data['results'][ds][method][hl]['avg_mean'] for hl in hash_lengths]
        print(f"  {ds} - {method}: {[f'{m:.4f}' for m in maps]}")

# ============================================================================
# 加载 Exp-9 数据
# ============================================================================
exp9_data = np.load('results/exp9_mix_dataset/exp9_summary.npy', allow_pickle=True).item()

test_datasets = ['mirflickr25k', 'nuswide_tc10', 'wikipedia']

print("\nExp-9 数据:")
for method in exp9_data['results']:
    for ds in test_datasets:
        if ds in exp9_data['results'][method]:
            stats = exp9_data['results'][method][ds]
            print(f"  {method} - {ds}: {stats['avg_mean']:.4f}±{stats['avg_std']:.4f}")

# ============================================================================
# 图表 1: Exp-3 哈希长度敏感性曲线
# ============================================================================
print("\n生成图表 1: Exp-3 哈希长度敏感性曲线...")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

colors = {'Baseline': '#4C78A8', 'V2_Full': '#E45756'}
markers = {'Baseline': 'o', 'V2_Full': 's'}

for idx, ds in enumerate(datasets):
    ax = axes[idx]
    
    for method in methods:
        maps = [exp3_data['results'][ds][method][hl]['avg_mean'] for hl in hash_lengths]
        stds = [exp3_data['results'][ds][method][hl]['avg_std'] for hl in hash_lengths]
        
        ax.plot(hash_lengths, maps, marker=markers[method], linewidth=2, 
                markersize=8, color=colors[method], label=method)
        ax.fill_between(hash_lengths, 
                       np.array(maps) - np.array(stds),
                       np.array(maps) + np.array(stds),
                       alpha=0.2, color=colors[method])
    
    ax.set_xlabel('哈希长度 (位)', fontsize=12, fontweight='bold')
    ax.set_ylabel('mAP@50', fontsize=12, fontweight='bold')
    ax.set_title(f'{ds.upper()}', fontsize=13, fontweight='bold')
    ax.set_xticks(hash_lengths)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(fontsize=11)

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '01_exp3_hash_length_curve.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：01_exp3_hash_length_curve.png")

# ============================================================================
# 图表 2: Exp-3 不同哈希长度的性能对比
# ============================================================================
print("生成图表 2: Exp-3 不同哈希长度的性能对比...")

fig, axes = plt.subplots(1, 2, figsize=(18, 6))

for idx, ds in enumerate(datasets):
    ax = axes[idx]
    
    x = np.arange(len(hash_lengths))
    width = 0.4
    
    baseline_maps = [exp3_data['results'][ds]['Baseline'][hl]['avg_mean'] for hl in hash_lengths]
    v2full_maps = [exp3_data['results'][ds]['V2_Full'][hl]['avg_mean'] for hl in hash_lengths]
    
    bars1 = ax.bar(x - width/2, baseline_maps, width, label='Baseline',
                   color='#4C78A8', edgecolor='black', linewidth=1.5, alpha=0.9)
    bars2 = ax.bar(x + width/2, v2full_maps, width, label='V2_Full',
                   color='#E45756', edgecolor='black', linewidth=1.5, alpha=0.9)
    
    # 添加数值标签
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9)
    
    ax.set_xlabel('哈希长度 (位)', fontsize=12, fontweight='bold')
    ax.set_ylabel('mAP@50', fontsize=12, fontweight='bold')
    ax.set_title(f'{ds.upper()}', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{hl}位' for hl in hash_lengths])
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '02_exp3_hash_length_bar.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：02_exp3_hash_length_bar.png")

# ============================================================================
# 图表 3: Exp-9 混合数据集训练性能对比
# ============================================================================
print("生成图表 3: Exp-9 混合数据集训练性能对比...")

fig, ax = plt.subplots(figsize=(12, 7))

x = np.arange(len(test_datasets))
width = 0.6

# 只绘制 Baseline（V2_Full 数据缺失）
baseline_maps = []
baseline_stds = []
for ds in test_datasets:
    if ds in exp9_data['results']['Baseline']:
        stats = exp9_data['results']['Baseline'][ds]
        baseline_maps.append(stats['avg_mean'])
        baseline_stds.append(stats['avg_std'])
    else:
        baseline_maps.append(0)
        baseline_stds.append(0)

bars = ax.bar(x, baseline_maps, width, color='#4C78A8', edgecolor='black', 
              linewidth=1.5, alpha=0.9, yerr=baseline_stds, capsize=8)

# 添加数值标签
for bar, std in zip(bars, baseline_stds):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + std + 0.01,
            f'{height:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

ax.set_xlabel('测试数据集', fontsize=12, fontweight='bold')
ax.set_ylabel('mAP@50', fontsize=12, fontweight='bold')
ax.set_title('Exp-9 混合数据集训练 - Baseline 性能', fontsize=14, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(['MIR-Flickr25K', 'NUS-WIDE-TC10', 'Wikipedia'], fontsize=11)
ax.set_ylim(0, max(baseline_maps) * 1.3)
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '03_exp9_mix_dataset_baseline.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：03_exp9_mix_dataset_baseline.png")

# ============================================================================
# 图表 4: Exp-3 和 Exp-9 综合对比雷达图
# ============================================================================
print("生成图表 4: Exp-3 和 Exp-9 综合对比...")

fig = plt.figure(figsize=(14, 6))

# 左图：Exp-3 雷达图
ax1 = fig.add_subplot(121, polar=True)

metrics_exp3 = ['16 位', '32 位', '64 位', '128 位']
angles = np.linspace(0, 2 * np.pi, len(metrics_exp3), endpoint=False).tolist()
angles += angles[:1]

# 归一化
max_map = max([exp3_data['results'][ds][method][hl]['avg_mean'] 
               for ds in datasets for method in methods for hl in hash_lengths])

for idx, ds in enumerate(datasets):
    for method in methods:
        values = [exp3_data['results'][ds][method][hl]['avg_mean'] / max_map for hl in hash_lengths]
        values += values[:1]
        
        color = colors[method]
        ax1.plot(angles, values, linewidth=2, color=color, markersize=6,
                marker='o', label=f'{ds} - {method}', alpha=0.7)
        ax1.fill(angles, values, alpha=0.1, color=color)

ax1.set_xticks(angles[:-1])
ax1.set_xticklabels(metrics_exp3, fontsize=11, fontweight='bold')
ax1.set_ylim(0, 1.0)
ax1.set_title('Exp-3 哈希长度敏感性', fontsize=13, fontweight='bold', pad=20)
ax1.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)
ax1.grid(True, linestyle='--', alpha=0.5)

# 右图：Exp-9 柱状图
ax2 = fig.add_subplot(122)

x = np.arange(len(test_datasets))
width = 0.6

baseline_maps = [exp9_data['results']['Baseline'][ds]['avg_mean'] if ds in exp9_data['results']['Baseline'] else 0 
                 for ds in test_datasets]

bars = ax2.bar(x, baseline_maps, width, color='#4C78A8', edgecolor='black', linewidth=1.5)

for bar, val in zip(bars, baseline_maps):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
            f'{val:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

ax2.set_xlabel('测试数据集', fontsize=12, fontweight='bold')
ax2.set_ylabel('mAP@50', fontsize=12, fontweight='bold')
ax2.set_title('Exp-9 混合数据集训练 - Baseline', fontsize=13, fontweight='bold', pad=10)
ax2.set_xticks(x)
ax2.set_xticklabels(['MIR', 'NUS', 'Wiki'], fontsize=11)
ax2.set_ylim(0, max(baseline_maps) * 1.3)
ax2.grid(True, alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '04_comprehensive_comparison.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：04_comprehensive_comparison.png")

print("\n" + "="*80)
print("图表已全部生成！")
print("="*80)
print(f"\n图表保存位置：{figures_dir}/")
print("\n生成的 4 张图表:")
print("  1. 01_exp3_hash_length_curve.png - Exp-3 哈希长度敏感性曲线")
print("  2. 02_exp3_hash_length_bar.png - Exp-3 不同哈希长度的性能对比")
print("  3. 03_exp9_mix_dataset_baseline.png - Exp-9 混合数据集训练性能对比")
print("  4. 04_comprehensive_comparison.png - Exp-3 和 Exp-9 综合对比")
print("="*80)
