# -*- coding: utf-8 -*-
"""
全面可视化图表生成 - 综合所有实验结果（数据泄露修复版）
包含 Exp-3、Exp-9（修复版）、域适应实验的完整可视化
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from matplotlib.patches import Patch

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 创建图表目录
figures_dir = "results/final_comprehensive/figures"
os.makedirs(figures_dir, exist_ok=True)

print("="*80)
print("全面可视化图表生成（数据泄露修复版）")
print("="*80)

# ============================================================================
# 加载所有实验数据
# ============================================================================
print("\n加载实验数据...")

# Exp-3: 哈希长度敏感性
exp3 = np.load('results/exp3_hash_length/exp3_summary.npy', allow_pickle=True).item()
print("✓ Exp-3 数据加载完成")

# Exp-9: 混合数据集训练（修复版）
exp9_baseline = np.load('results/exp9_mix_dataset_fixed/Baseline_results.npy', allow_pickle=True).item()
exp9_v2full = np.load('results/exp9_mix_dataset_fixed/V2_Full_results.npy', allow_pickle=True).item()
print("✓ Exp-9（修复版）数据加载完成")

# 域适应实验
da = np.load('results/domain_adaptation/domain_adaptation_summary.npy', allow_pickle=True).item()
print("✓ 域适应数据加载完成")

# 配置
hash_lengths = [16, 32, 64, 128]
datasets_exp3 = ['mirflickr25k', 'nuswide_tc10']
methods = ['Baseline', 'V2_Full']
datasets_exp9 = ['mirflickr25k', 'nuswide_tc10', 'wikipedia']
target_datasets = ['nuswide_tc10', 'wikipedia']
da_methods = ['Baseline_NoAdapt', 'Baseline_MMD']

print("\n数据配置:")
print(f"  哈希长度：{hash_lengths}")
print(f"  Exp-3 数据集：{datasets_exp3}")
print(f"  Exp-9 数据集：{datasets_exp9}")
print(f"  域适应目标域：{target_datasets}")

# ============================================================================
# 图表 1: Exp-3 哈希长度敏感性 - 多子图对比
# ============================================================================
print("\n生成图表 1: Exp-3 哈希长度敏感性多子图对比...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

colors = {'Baseline': '#4C78A8', 'V2_Full': '#E45756'}
markers = {'Baseline': 'o', 'V2_Full': 's'}

for idx, ds in enumerate(datasets_exp3):
    ax = axes[idx // 2, idx % 2]
    
    for method in methods:
        maps = [exp3['results'][ds][method][hl]['avg_mean'] for hl in hash_lengths]
        stds = [exp3['results'][ds][method][hl]['avg_std'] for hl in hash_lengths]
        
        ax.plot(hash_lengths, maps, marker=markers[method], linewidth=2.5, 
                markersize=10, color=colors[method], label=method, zorder=5)
        ax.fill_between(hash_lengths, 
                       np.array(maps) - np.array(stds),
                       np.array(maps) + np.array(stds),
                       alpha=0.2, color=colors[method])
    
    # 标注最佳点
    best_idx = np.argmax([exp3['results'][ds]['Baseline'][hl]['avg_mean'] for hl in hash_lengths])
    best_hl = hash_lengths[best_idx]
    best_map = exp3['results'][ds]['Baseline'][best_hl]['avg_mean']
    ax.annotate(f'最佳：{best_hl}位\nmAP={best_map:.4f}', 
                xy=(best_hl, best_map), xytext=(best_hl+10, best_map-0.05),
                fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7),
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
    
    ax.set_xlabel('哈希长度 (位)', fontsize=12, fontweight='bold')
    ax.set_ylabel('mAP@50', fontsize=12, fontweight='bold')
    ax.set_title(f'{ds.upper()}', fontsize=13, fontweight='bold')
    ax.set_xticks(hash_lengths)
    ax.set_xticklabels([f'{hl}位' for hl in hash_lengths])
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(fontsize=11, loc='lower right')
    ax.set_ylim(0, 0.7)

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '01_exp3_hash_length_comprehensive.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：01_exp3_hash_length_comprehensive.png")

# ============================================================================
# 图表 2: Exp-9 混合数据集训练 - 分组柱状图
# ============================================================================
print("生成图表 2: Exp-9 混合数据集训练对比...")

fig, ax = plt.subplots(figsize=(14, 8))

x = np.arange(len(datasets_exp9))
width = 0.35

baseline_maps = [exp9_baseline[ds]['avg_mean'] for ds in datasets_exp9]
baseline_stds = [exp9_baseline[ds]['avg_std'] for ds in datasets_exp9]
v2full_maps = [exp9_v2full[ds]['avg_mean'] for ds in datasets_exp9]
v2full_stds = [exp9_v2full[ds]['avg_std'] for ds in datasets_exp9]

# 计算性能保持率（相对于同域）
baseline_retention = [(m / baseline_maps[0]) * 100 for m in baseline_maps]
v2full_retention = [(m / v2full_maps[0]) * 100 for m in v2full_maps]

bars1 = ax.bar(x - width/2, baseline_maps, width, yerr=baseline_stds, capsize=8,
               label='Baseline', color='#4C78A8', edgecolor='black', linewidth=1.5, alpha=0.9)
bars2 = ax.bar(x + width/2, v2full_maps, width, yerr=v2full_stds, capsize=8,
               label='V2_Full', color='#E45756', edgecolor='black', linewidth=1.5, alpha=0.9)

# 添加数值标签
for bars, retention in zip([bars1, bars2], [baseline_retention, v2full_retention]):
    for bar, rate in zip(bars, retention):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{height:.4f}\n({rate:.1f}%)', ha='center', va='bottom', 
                fontsize=10, fontweight='bold')

ax.set_xlabel('测试数据集', fontsize=12, fontweight='bold')
ax.set_ylabel('mAP@50', fontsize=12, fontweight='bold')
ax.set_title('Exp-9 混合数据集训练 - Baseline vs V2_Full (修复版)', fontsize=14, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(['MIR-Flickr25K\n(同域)', 'NUS-WIDE-TC10\n(跨域)', 'Wikipedia\n(跨域)'], fontsize=10)
ax.set_ylim(0, max(baseline_maps) * 1.3)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '02_exp9_mix_dataset_comparison_fixed.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：02_exp9_mix_dataset_comparison_fixed.png")

# ============================================================================
# 图表 3: 域适应实验 - MMD 对比
# ============================================================================
print("生成图表 3: 域适应实验 MMD 对比...")

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

for idx, target_ds in enumerate(target_datasets):
    ax = axes[idx]
    
    x = np.arange(len(da_methods))
    width = 0.6
    
    maps = [da['results'][target_ds][method]['avg_mean'] for method in da_methods]
    stds = [da['results'][target_ds][method]['avg_std'] for method in da_methods]
    mmd_imgs = [da['results'][target_ds][method]['mmd_img_mean'] for method in da_methods]
    mmd_txts = [da['results'][target_ds][method]['mmd_txt_mean'] for method in da_methods]
    
    # mAP 柱状图
    bars = ax.bar(x, maps, width, yerr=stds, capsize=8,
                  color=['#4C78A8', '#72B7B2'], edgecolor='black', linewidth=1.5, alpha=0.9)
    
    # 添加数值标签
    for bar, m in zip(bars, maps):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{m:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # 计算提升百分比
    improvement = ((maps[1] - maps[0]) / maps[0]) * 100
    ax.text(len(da_methods)-0.5, max(maps) * 0.3, 
            f'MMD 提升：{improvement:+.1f}%', 
            fontsize=12, fontweight='bold', color='#E45756',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8))
    
    # MMD 值标注
    ax.text(0, -0.03, f'MMD(图像): {mmd_imgs[0]:.4f}\nMMD(文本): {mmd_txts[0]:.4f}',
            fontsize=9, ha='center', va='top', style='italic')
    
    ax.set_xlabel('方法', fontsize=12, fontweight='bold')
    ax.set_ylabel('mAP@50', fontsize=12, fontweight='bold')
    ax.set_title(f'{target_ds.upper()}', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(['无适应', 'MMD 适应'], fontsize=11)
    ax.set_ylim(0, max(maps) * 1.3)
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '03_domain_adaptation_mmd.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：03_domain_adaptation_mmd.png")

# ============================================================================
# 图表 4: 综合性能雷达图 - 多维度对比
# ============================================================================
print("生成图表 4: 综合性能雷达图...")

fig = plt.figure(figsize=(14, 7))

# 左图：Exp-3 雷达图
ax1 = fig.add_subplot(121, polar=True)

metrics_exp3 = ['16 位', '32 位', '64 位', '128 位']
angles = np.linspace(0, 2 * np.pi, len(metrics_exp3), endpoint=False).tolist()
angles += angles[:1]

# 归一化
max_map_all = max([exp3['results'][ds][method][hl]['avg_mean'] 
                   for ds in datasets_exp3 for method in methods for hl in hash_lengths])

for idx, ds in enumerate(datasets_exp3):
    for method in methods:
        values = [exp3['results'][ds][method][hl]['avg_mean'] / max_map_all for hl in hash_lengths]
        values += values[:1]
        
        color = colors[method]
        label = f'{ds.split("_")[0]} - {method}'
        ax1.plot(angles, values, linewidth=2, color=color, markersize=6,
                marker='o', label=label, alpha=0.7)
        ax1.fill(angles, values, alpha=0.1, color=color)

ax1.set_xticks(angles[:-1])
ax1.set_xticklabels(metrics_exp3, fontsize=11, fontweight='bold')
ax1.set_ylim(0, 1.0)
ax1.set_title('Exp-3 哈希长度敏感性', fontsize=13, fontweight='bold', pad=20)
ax1.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)
ax1.grid(True, linestyle='--', alpha=0.5)

# 右图：Exp-9 雷达图
ax2 = fig.add_subplot(122, polar=True)

metrics_exp9 = ['同域\nMIR', '跨域\nNUS', '跨域\nWiki']
angles_exp9 = np.linspace(0, 2 * np.pi, len(metrics_exp9), endpoint=False).tolist()
angles_exp9 += angles_exp9[:1]

# 归一化
max_map_exp9 = max([exp9_baseline[ds]['avg_mean'] for ds in datasets_exp9])

for method, data, color in [('Baseline', exp9_baseline, '#4C78A8'), 
                             ('V2_Full', exp9_v2full, '#E45756')]:
    values = [data[ds]['avg_mean'] / max_map_exp9 for ds in datasets_exp9]
    values += values[:1]
    
    ax2.plot(angles_exp9, values, linewidth=2.5, color=color, markersize=8,
            marker='s', label=method, alpha=0.8)
    ax2.fill(angles_exp9, values, alpha=0.15, color=color)

ax2.set_xticks(angles_exp9[:-1])
ax2.set_xticklabels(metrics_exp9, fontsize=11, fontweight='bold')
ax2.set_ylim(0, 1.0)
ax2.set_title('Exp-9 混合数据集训练 (修复版)', fontsize=13, fontweight='bold', pad=20)
ax2.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)
ax2.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '04_comprehensive_radar_fixed.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：04_comprehensive_radar_fixed.png")

# ============================================================================
# 图表 5: V2_Full vs Baseline 性能对比散点图
# ============================================================================
print("生成图表 5: V2_Full vs Baseline 性能对比...")

fig, ax = plt.subplots(figsize=(12, 10))

# 收集所有对比点
all_comparisons = []

# Exp-3 数据
for ds in datasets_exp3:
    for hl in hash_lengths:
        baseline_val = exp3['results'][ds]['Baseline'][hl]['avg_mean']
        v2full_val = exp3['results'][ds]['V2_Full'][hl]['avg_mean']
        all_comparisons.append({
            'dataset': ds,
            'hash_length': hl,
            'baseline': baseline_val,
            'v2full': v2full_val,
            'experiment': 'Exp-3'
        })

# Exp-9 数据
for ds in datasets_exp9:
    baseline_val = exp9_baseline[ds]['avg_mean']
    v2full_val = exp9_v2full[ds]['avg_mean']
    all_comparisons.append({
        'dataset': ds,
        'hash_length': 64,
        'baseline': baseline_val,
        'v2full': v2full_val,
        'experiment': 'Exp-9'
    })

# 绘制散点
baseline_vals = [c['baseline'] for c in all_comparisons]
v2full_vals = [c['v2full'] for c in all_comparisons]
colors_scatter = ['#4C78A8' if c['experiment'] == 'Exp-3' else '#E45756' for c in all_comparisons]

ax.scatter(baseline_vals, v2full_vals, s=150, c=colors_scatter, alpha=0.7, 
           edgecolors='black', linewidth=1.5, zorder=5)

# 添加对角线
min_val = min(min(baseline_vals), min(v2full_vals))
max_val = max(max(baseline_vals), max(v2full_vals))
ax.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=2, alpha=0.5, label='Baseline = V2_Full')

# 标注点
for i, c in enumerate(all_comparisons):
    if c['experiment'] == 'Exp-3':
        label = f"E3-{c['dataset'].split('_')[0]}-{c['hash_length']}位"
    else:
        label = f"E9-{c['dataset'].split('_')[0]}"
    
    ax.annotate(label, (c['baseline'], c['v2full']), 
                fontsize=8, ha='center', va='bottom',
                xytext=(5, 5), textcoords='offset points')

ax.set_xlabel('Baseline mAP', fontsize=12, fontweight='bold')
ax.set_ylabel('V2_Full mAP', fontsize=12, fontweight='bold')
ax.set_title('V2_Full vs Baseline 性能对比 (修复版)', fontsize=14, fontweight='bold', pad=15)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3, linestyle='--')

# 添加图例说明
legend_elements = [
    Patch(facecolor='#4C78A8', edgecolor='black', label='Exp-3 数据点'),
    Patch(facecolor='#E45756', edgecolor='black', label='Exp-9 数据点')
]
ax.legend(handles=legend_elements, fontsize=11, loc='lower right')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '05_v2full_vs_baseline_scatter_fixed.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：05_v2full_vs_baseline_scatter_fixed.png")

# ============================================================================
# 图表 6: 实验统计汇总图
# ============================================================================
print("生成图表 6: 实验统计汇总...")

fig, axes = plt.subplots(2, 2, figsize=(18, 14))

# 子图 1: 实验完成率
ax1 = axes[0, 0]
experiments = ['Exp-3', 'Exp-9', '域适应', '总计']
planned = [80, 30, 20, 130]
completed = [80, 30, 20, 130]
completion_rates = [100, 100, 100, 100]

colors_bar = ['#4C78A8', '#E45756', '#72B7B2', '#2CA02C']
bars = ax1.bar(experiments, completion_rates, color=colors_bar, edgecolor='black', linewidth=1.5, alpha=0.9)

for bar, val, planned_val in zip(bars, completion_rates, planned):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 2,
            f'{val:.0f}%\n({planned_val}个)', ha='center', va='bottom', 
            fontsize=11, fontweight='bold')

ax1.set_ylabel('完成率 (%)', fontsize=12, fontweight='bold')
ax1.set_title('实验完成率统计', fontsize=13, fontweight='bold')
ax1.set_ylim(0, 110)
ax1.grid(True, alpha=0.3, linestyle='--', axis='y')

# 子图 2: 最佳性能对比
ax2 = axes[0, 1]
categories = ['Exp-3\nMIR-128 位', 'Exp-3\nNUS-128 位', 'Exp-9\n同域', 'Exp-9\n跨域-NUS', 'Exp-9\n跨域-Wiki']
best_maps = [
    exp3['results']['mirflickr25k']['Baseline'][128]['avg_mean'],
    exp3['results']['nuswide_tc10']['Baseline'][128]['avg_mean'],
    exp9_baseline['mirflickr25k']['avg_mean'],
    exp9_baseline['nuswide_tc10']['avg_mean'],
    exp9_baseline['wikipedia']['avg_mean']
]

bars = ax2.bar(categories, best_maps, color='#4C78A8', edgecolor='black', linewidth=1.5, alpha=0.9)

for bar, val in zip(bars, best_maps):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
            f'{val:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

ax2.set_ylabel('mAP@50', fontsize=12, fontweight='bold')
ax2.set_title('各实验最佳性能对比', fontsize=13, fontweight='bold')
ax2.set_ylim(0, max(best_maps) * 1.3)
ax2.grid(True, alpha=0.3, linestyle='--', axis='y')

# 子图 3: V2_Full 性能差距
ax3 = axes[1, 0]
gaps = []
labels = []

for ds in datasets_exp3:
    for hl in [64, 128]:
        gap = exp3['results'][ds]['V2_Full'][hl]['avg_mean'] - exp3['results'][ds]['Baseline'][hl]['avg_mean']
        gaps.append(gap * 100)
        labels.append(f'E3-{ds.split("_")[0]}-{hl}位')

for ds in datasets_exp9:
    gap = exp9_v2full[ds]['avg_mean'] - exp9_baseline[ds]['avg_mean']
    gaps.append(gap * 100)
    labels.append(f'E9-{ds.split("_")[0]}')

colors_gap = ['#E45756' if g < 0 else '#72B7B2' for g in gaps]
bars = ax3.bar(range(len(gaps)), gaps, color=colors_gap, edgecolor='black', linewidth=1.5, alpha=0.9)

for bar, gap in zip(bars, gaps):
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height + (2 if gap >= 0 else -4),
            f'{gap:+.1f}%', ha='center', va='bottom' if gap >= 0 else 'top', 
            fontsize=8, fontweight='bold')

ax3.set_ylabel('V2_Full 相对 Baseline 差距 (%)', fontsize=12, fontweight='bold')
ax3.set_title('V2_Full 性能差距分析', fontsize=13, fontweight='bold')
ax3.axhline(y=0, color='black', linestyle='-', linewidth=1.5)
ax3.grid(True, alpha=0.3, linestyle='--', axis='y')

# 子图 4: 域适应效果
ax4 = axes[1, 1]
x = np.arange(len(target_datasets))
width = 0.35

noadapt_maps = [da['results'][ds]['Baseline_NoAdapt']['avg_mean'] for ds in target_datasets]
mmd_maps = [da['results'][ds]['Baseline_MMD']['avg_mean'] for ds in target_datasets]

bars1 = ax4.bar(x - width/2, noadapt_maps, width, label='无适应',
                color='#4C78A8', edgecolor='black', linewidth=1.5, alpha=0.9)
bars2 = ax4.bar(x + width/2, mmd_maps, width, label='MMD 适应',
                color='#72B7B2', edgecolor='black', linewidth=1.5, alpha=0.9)

for bars in [bars1, bars2]:
    for bar, val in zip(bars, noadapt_maps if bars == bars1 else mmd_maps):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{val:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

ax4.set_ylabel('mAP@50', fontsize=12, fontweight='bold')
ax4.set_title('域适应效果对比', fontsize=13, fontweight='bold')
ax4.set_xticks(x)
ax4.set_xticklabels(['NUS-WIDE', 'Wikipedia'], fontsize=11)
ax4.set_ylim(0, max(max(noadapt_maps), max(mmd_maps)) * 1.3)
ax4.legend(fontsize=11)
ax4.grid(True, alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '06_experiments_statistics_fixed.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：06_experiments_statistics_fixed.png")

print("\n" + "="*80)
print("全面可视化图表生成完成（数据泄露修复版）!")
print("="*80)
print(f"\n图表保存位置：{figures_dir}/")
print("\n生成的 6 张综合图表:")
print("  1. 01_exp3_hash_length_comprehensive.png - Exp-3 哈希长度敏感性多子图")
print("  2. 02_exp9_mix_dataset_comparison_fixed.png - Exp-9 混合数据集训练对比（修复版）")
print("  3. 03_domain_adaptation_mmd.png - 域适应实验 MMD 对比")
print("  4. 04_comprehensive_radar_fixed.png - 综合性能雷达图（修复版）")
print("  5. 05_v2full_vs_baseline_scatter_fixed.png - V2_Full vs Baseline 散点图（修复版）")
print("  6. 06_experiments_statistics_fixed.png - 实验统计汇总（修复版）")
print("="*80)
