"""
多维度性能对比实验 - 中文版可视化图表
使用 SimHei 字体显示中文
"""
import numpy as np
import matplotlib.pyplot as plt
import os

# 设置中文字体（与其他图表一致）
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 创建图表目录
figures_dir = "results/multi_dimension/figures_chinese_fixed"
os.makedirs(figures_dir, exist_ok=True)

# 加载数据
data = np.load('results/multi_dimension/multi_dimension_summary.npy', allow_pickle=True).item()

# 配置
methods = ['Baseline', 'V2_Full', 'V2_Fusion']
method_labels = ['Baseline', 'V2 完整版', 'V2 融合版']
colors = ['#4472C4', '#ED7D31', '#A5A5A5']

print("="*80)
print("多维度性能对比实验 - 图表生成（英文标签版）")
print("="*80)

# ============================================================================
# 图表 1: COCO 多指标对比
# ============================================================================
print("\n生成图表 1: COCO 多指标对比（中文标签版）...")
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

coco_data = data['coco']
x = np.arange(len(methods))
bar_width = 0.6

# mAP@50
ax = axes[0]
means = [coco_data[m]['statistics']['map_50']['mean'] for m in methods]
stds = [coco_data[m]['statistics']['map_50']['std'] for m in methods]

for i, method in enumerate(methods):
    ax.bar(i, means[i], yerr=stds[i], capsize=8, color=colors[i], 
           edgecolor='black', linewidth=1.5, width=bar_width, alpha=0.9)
    ax.text(i, means[i] + stds[i] + 0.015, f'{means[i]:.4f}', 
            ha='center', va='bottom', fontsize=11, fontweight='bold')
    if i > 0:
        improvement = (means[i] - means[0]) / means[0] * 100
        color = '#2ca02c' if improvement > 0 else '#d62728'
        ax.text(i, means[i] * 0.6, f'{improvement:+.1f}%', ha='center', va='center', 
                fontsize=12, fontweight='bold', color=color, 
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=color, linewidth=1.5))

ax.set_ylabel('mAP@50', fontsize=13, fontweight='bold')
ax.set_title('mAP@50 对比（COCO）', fontsize=15, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(method_labels, fontsize=12)
ax.set_ylim(0, max(means) * 1.25)
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

# Precision@50
ax = axes[1]
means = [coco_data[m]['statistics']['precision_50']['mean'] for m in methods]
stds = [coco_data[m]['statistics']['precision_50']['std'] for m in methods]

for i, method in enumerate(methods):
    ax.bar(i, means[i], yerr=stds[i], capsize=8, color=colors[i], 
           edgecolor='black', linewidth=1.5, width=bar_width, alpha=0.9)
    ax.text(i, means[i] + stds[i] + 0.0003, f'{means[i]:.4f}', 
            ha='center', va='bottom', fontsize=11, fontweight='bold')

ax.set_ylabel('Precision@50', fontsize=13, fontweight='bold')
ax.set_title('Precision@50 对比（COCO）', fontsize=15, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(method_labels, fontsize=12)
ax.set_ylim(0, max(means) * 1.25)
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

# F1-Score@50
ax = axes[2]
means = [coco_data[m]['statistics']['f1_50']['mean'] for m in methods]
stds = [coco_data[m]['statistics']['f1_50']['std'] for m in methods]

for i, method in enumerate(methods):
    ax.bar(i, means[i], yerr=stds[i], capsize=8, color=colors[i], 
           edgecolor='black', linewidth=1.5, width=bar_width, alpha=0.9)
    ax.text(i, means[i] + stds[i] + 0.0003, f'{means[i]:.4f}', 
            ha='center', va='bottom', fontsize=11, fontweight='bold')
    if i > 0:
        baseline = [coco_data[m]['statistics']['f1_50']['mean'] for m in methods][0]
        improvement = (means[i] - baseline) / baseline * 100 if baseline > 0 else 0
        color = '#2ca02c' if improvement > 0 else '#d62728'
        ax.text(i, means[i] * 0.6, f'{improvement:+.1f}%', ha='center', va='center', 
                fontsize=12, fontweight='bold', color=color, 
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=color, linewidth=1.5))

ax.set_ylabel('F1-Score@50', fontsize=13, fontweight='bold')
ax.set_title('F1-Score@50 对比（COCO）', fontsize=15, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(method_labels, fontsize=12)
ax.set_ylim(0, max(means) * 1.25)
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '01_coco_multi_metrics.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：01_coco_multi_metrics.png")

# ============================================================================
# 图表 2: 训练时间对比
# ============================================================================
print("生成图表 2: 训练时间对比...")
fig, ax = plt.subplots(figsize=(12, 7))

x = np.arange(len(methods))
times = [coco_data[m]['statistics']['train_time']['mean'] for m in methods]
stds = [coco_data[m]['statistics']['train_time']['std'] for m in methods]

for i, method in enumerate(methods):
    ax.bar(i, times[i], yerr=stds[i], capsize=8, color=colors[i], 
           edgecolor='black', linewidth=1.5, width=bar_width, alpha=0.9)
    ax.text(i, times[i] + stds[i] + 5, f'{times[i]:.1f}±{stds[i]:.1f}s', 
            ha='center', va='bottom', fontsize=11, fontweight='bold')
    if i > 0:
        change = (times[i] - times[0]) / times[0] * 100
        color = '#2ca02c' if change < 0 else '#d62728'
        ax.text(i, times[i] * 0.3, f'{change:+.0f}%', ha='center', va='center', 
                fontsize=12, fontweight='bold', color=color, 
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=color, linewidth=1.5))

ax.set_ylabel('Training Time (seconds)', fontsize=13, fontweight='bold')
ax.set_title('训练时间对比（COCO）', fontsize=15, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(method_labels, fontsize=12)
ax.set_ylim(0, max(times) * 1.2)
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '02_training_time.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：02_training_time.png")

# ============================================================================
# 图表 3: 雷达图
# ============================================================================
print("生成图表 3: 综合性能雷达图...")
fig = plt.figure(figsize=(12, 12))
ax = fig.add_subplot(111, polar=True)

metrics = ['mAP@50', 'Precision', 'Recall', 'F1-Score', '效率']
angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
angles += angles[:1]

for i, method in enumerate(methods):
    stats = coco_data[method]['statistics']
    map_val = stats['map_50']['mean'] / 0.6
    prec_val = stats['precision_50']['mean'] / 0.01
    rec_val = stats['recall_50']['mean'] / 0.15
    f1_val = stats['f1_50']['mean'] / 0.02
    time_val = min(1.0, 1 / (stats['train_time']['mean'] / 100))
    
    values = [map_val, prec_val, rec_val, f1_val, time_val]
    values += values[:1]
    
    ax.plot(angles, values, linewidth=2.5, color=colors[i], markersize=10, 
            marker='o', markerfacecolor='white', markeredgewidth=2, 
            markeredgecolor=colors[i], label=method_labels[i])
    ax.fill(angles, values, alpha=0.15, color=colors[i])

ax.set_xticks(angles[:-1])
ax.set_xticklabels(metrics, fontsize=12, fontweight='bold')
ax.set_ylim(0, 1.0)
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=10, color='gray')
ax.grid(True, linestyle='--', linewidth=1.5, alpha=0.5)
ax.set_title('综合性能雷达图（COCO）', fontsize=16, fontweight='bold', pad=30)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '03_radar_chart.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：03_radar_chart.png")

# ============================================================================
# 图表 4: 多数据集对比
# ============================================================================
print("生成图表 4: 多数据集 mAP 对比...")
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

datasets = ['coco', 'mirflickr25k']
dataset_labels = ['COCO', 'MIR-Flickr25K 中文']

for idx, dataset in enumerate(datasets):
    ax = axes[idx]
    ds_data = data[dataset]
    
    x = np.arange(len(methods))
    means = [ds_data[m]['statistics']['map_50']['mean'] for m in methods]
    stds = [ds_data[m]['statistics']['map_50']['std'] for m in methods]
    
    for i, method in enumerate(methods):
        ax.bar(x[i], means[i], yerr=stds[i], capsize=8, color=colors[i], 
               edgecolor='black', linewidth=1.5, width=bar_width, alpha=0.9)
        ax.text(x[i], means[i] + stds[i] + 0.01, f'{means[i]:.4f}', 
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_ylabel('mAP@50', fontsize=13, fontweight='bold')
    ax.set_title(f'{dataset_labels[idx]} mAP@50 对比', fontsize=15, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(method_labels, fontsize=12, rotation=45, ha='right')
    ax.set_ylim(0, max(means) * 1.15 if dataset == 'coco' else 1.0)
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '04_multi_dataset_map.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：04_multi_dataset_map.png")

# ============================================================================
# 图表 5: 性能 - 时间权衡
# ============================================================================
print("生成图表 5: 性能 - 时间权衡散点图...")
fig, ax = plt.subplots(figsize=(12, 10))

for i, method in enumerate(methods):
    stats = coco_data[method]['statistics']
    map_val = stats['map_50']['mean']
    time_val = stats['train_time']['mean']
    
    ax.scatter(time_val, map_val, s=300, c=colors[i], alpha=0.7, 
               edgecolors='black', linewidth=2, zorder=5)
    ax.annotate(method_labels[i], (time_val, map_val), fontsize=13, fontweight='bold', 
                ha='center', va='bottom',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='white', 
                         edgecolor=colors[i], linewidth=2), zorder=10)

ax.axvline(x=100, color='#2ca02c', linestyle='--', linewidth=2, alpha=0.6)
ax.axhline(y=0.45, color='#2ca02c', linestyle='--', linewidth=2, alpha=0.6)
ax.fill_between([0, 100], [0.45, 0.45], [1, 1], alpha=0.1, color='#2ca02c')
ax.text(50, 0.55, 'Ideal Region\n(High Performance + Low Time)', fontsize=12, fontweight='bold', 
        color='#2ca02c', ha='center', va='center',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='#2ca02c', linewidth=2))

ax.set_xlabel('Training Time (seconds)', fontsize=13, fontweight='bold')
ax.set_ylabel('mAP@50', fontsize=13, fontweight='bold')
ax.set_title('性能 - 时间权衡（COCO）', fontsize=15, fontweight='bold', pad=15)
ax.grid(True, alpha=0.3, linestyle='--', linewidth=1)

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '05_performance_time_tradeoff.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：05_performance_time_tradeoff.png")

print("\n" + "="*80)
print("图表已全部生成（中文标签，SimHei 字体）！")
print("="*80)
print(f"\n图表保存位置：{figures_dir}/")
print("\n生成的 5 张图表:")
print("  1. 01_coco_multi_metrics.png - COCO 多指标对比（中文）")
print("  2. 02_training_time.png - 训练时间对比（中文）")
print("  3. 03_radar_chart.png - 综合性能雷达图（中文）")
print("  4. 04_multi_dataset_map.png - 多数据集 mAP 对比（中文）")
print("  5. 05_performance_time_tradeoff.png - 性能 - 时间权衡（中文）")
print("="*80)
