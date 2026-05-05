"""
多维度性能对比实验 - 可视化图表生成
"""
import numpy as np
import matplotlib.pyplot as plt
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 创建图表目录
figures_dir = "results/multi_dimension/figures"
os.makedirs(figures_dir, exist_ok=True)

# 加载数据
data = np.load('results/multi_dimension/multi_dimension_summary.npy', allow_pickle=True).item()

# 配置
datasets = ['coco', 'mirflickr25k']
dataset_names = {'coco': 'COCO', 'mirflickr25k': 'MIR-Flickr25K'}
methods = ['Baseline', 'V2_Full', 'V2_Fusion']
method_labels = ['Baseline', 'V2 Full', 'V2 Fusion']
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

print("="*80)
print("多维度性能对比实验 - 可视化图表生成")
print("="*80)

# ============================================================================
# 图表 1: COCO 数据集多指标对比柱状图
# ============================================================================
print("\n生成图表 1: COCO 数据集多指标对比...")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

coco_data = data['coco']
x = np.arange(len(methods))

# mAP@50 对比
ax = axes[0]
means = [coco_data[m]['statistics']['map_50']['mean'] for m in methods]
stds = [coco_data[m]['statistics']['map_50']['std'] for m in methods]
bars = ax.bar(x, means, yerr=stds, capsize=5, color=colors, edgecolor='black', linewidth=1.5)
ax.set_ylabel('mAP@50', fontsize=12, fontweight='bold')
ax.set_title('mAP@50 对比', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(method_labels, fontsize=11)
ax.set_ylim(0, max(means) * 1.2)

# 添加数值标签
for i, (mean, std) in enumerate(zip(means, stds)):
    ax.text(i, mean + std + 0.01, f'{mean:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

# 添加提升百分比
baseline = means[0]
for i in range(1, len(methods)):
    improvement = (means[i] - baseline) / baseline * 100
    ax.text(i, mean * 0.5, f'{improvement:+.1f}%', ha='center', va='center', 
            fontsize=11, fontweight='bold', color='red', bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

ax.grid(True, alpha=0.3, linestyle='--', axis='y')

# Precision@50 对比
ax = axes[1]
means = [coco_data[m]['statistics']['precision_50']['mean'] for m in methods]
stds = [coco_data[m]['statistics']['precision_50']['std'] for m in methods]
bars = ax.bar(x, means, yerr=stds, capsize=5, color=colors, edgecolor='black', linewidth=1.5)
ax.set_ylabel('Precision@50', fontsize=12, fontweight='bold')
ax.set_title('Precision@50 对比', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(method_labels, fontsize=11)
ax.set_ylim(0, max(means) * 1.2)

for i, (mean, std) in enumerate(zip(means, stds)):
    ax.text(i, mean + std + 0.001, f'{mean:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

ax.grid(True, alpha=0.3, linestyle='--', axis='y')

# F1-Score@50 对比
ax = axes[2]
means = [coco_data[m]['statistics']['f1_50']['mean'] for m in methods]
stds = [coco_data[m]['statistics']['f1_50']['std'] for m in methods]
bars = ax.bar(x, means, yerr=stds, capsize=5, color=colors, edgecolor='black', linewidth=1.5)
ax.set_ylabel('F1-Score@50', fontsize=12, fontweight='bold')
ax.set_title('F1-Score@50 对比', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(method_labels, fontsize=11)
ax.set_ylim(0, max(means) * 1.2)

for i, (mean, std) in enumerate(zip(means, stds)):
    ax.text(i, mean + std + 0.001, f'{mean:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

# 添加提升百分比
baseline = means[0]
for i in range(1, len(methods)):
    improvement = (means[i] - baseline) / baseline * 100 if baseline > 0 else 0
    ax.text(i, mean * 0.5, f'{improvement:+.1f}%', ha='center', va='center', 
            fontsize=11, fontweight='bold', color='red', bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

ax.grid(True, alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '01_coco_multi_metrics.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：01_coco_multi_metrics.png")

# ============================================================================
# 图表 2: 训练时间对比
# ============================================================================
print("生成图表 2: 训练时间对比...")
fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(len(methods))
times = [coco_data[m]['statistics']['train_time']['mean'] for m in methods]
stds = [coco_data[m]['statistics']['train_time']['std'] for m in methods]

bars = ax.bar(x, times, yerr=stds, capsize=5, color=colors, edgecolor='black', linewidth=1.5)
ax.set_ylabel('训练时间 (秒)', fontsize=12, fontweight='bold')
ax.set_title('COCO 数据集 - 训练时间对比', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(method_labels, fontsize=11)
ax.set_ylim(0, max(times) * 1.2)

# 添加数值标签
for i, (time, std) in enumerate(zip(times, stds)):
    ax.text(i, time + std + 5, f'{time:.1f}±{std:.1f}s', ha='center', va='bottom', fontsize=10, fontweight='bold')

# 添加相对时间百分比
baseline = times[0]
for i in range(1, len(methods)):
    change = (times[i] - baseline) / baseline * 100
    ax.text(i, time * 0.3, f'{change:+.0f}%', ha='center', va='center', 
            fontsize=11, fontweight='bold', color='red' if change > 0 else 'green',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

ax.grid(True, alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '02_training_time.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：02_training_time.png")

# ============================================================================
# 图表 3: 综合性能雷达图
# ============================================================================
print("生成图表 3: 综合性能雷达图...")
fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(111, polar=True)

# 指标
metrics = ['mAP@50', 'Precision', 'Recall', 'F1-Score', '效率']
angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
angles += angles[:1]

# 数据归一化
coco_data = data['coco']
for i, method in enumerate(methods):
    stats = coco_data[method]['statistics']
    
    # 归一化到 0-1（使用 COCO 最大值）
    map_val = stats['map_50']['mean'] / 0.6  # 假设上限 0.6
    prec_val = stats['precision_50']['mean'] / 0.01
    rec_val = stats['recall_50']['mean'] / 0.15
    f1_val = stats['f1_50']['mean'] / 0.02
    # 效率：时间越短越好，取倒数
    time_val = 1 / (stats['train_time']['mean'] / 100)  # 归一化
    
    values = [map_val, prec_val, rec_val, f1_val, time_val]
    values += values[:1]
    
    ax.plot(angles, values, 'o-', linewidth=2, color=colors[i], 
            markersize=8, markerfacecolor='white', markeredgewidth=2, label=method_labels[i])
    ax.fill(angles, values, alpha=0.15, color=colors[i])

ax.set_xticks(angles[:-1])
ax.set_xticklabels(metrics, fontsize=11, fontweight='bold')
ax.set_ylim(0, 1.0)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)
ax.set_title('COCO 数据集 - 综合性能雷达图', fontsize=15, fontweight='bold', pad=20)
ax.grid(True, alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '03_radar_chart.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：03_radar_chart.png")

# ============================================================================
# 图表 4: 多数据集 mAP 对比
# ============================================================================
print("生成图表 4: 多数据集 mAP 对比...")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for idx, dataset in enumerate(datasets):
    ax = axes[idx]
    ds_data = data[dataset]
    
    x = np.arange(len(methods))
    means = [ds_data[m]['statistics']['map_50']['mean'] for m in methods]
    stds = [ds_data[m]['statistics']['map_50']['std'] for m in methods]
    
    bars = ax.bar(x, means, yerr=stds, capsize=5, color=colors, edgecolor='black', linewidth=1.5)
    ax.set_ylabel('mAP@50', fontsize=12, fontweight='bold')
    ax.set_title(f'{dataset_names[dataset]} - mAP@50 对比', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(method_labels, fontsize=11, rotation=45, ha='right')
    ax.set_ylim(0, max(means) * 1.15 if dataset == 'coco' else 1.0)
    
    # 添加数值标签
    for i, (mean, std) in enumerate(zip(means, stds)):
        ax.text(i, mean + std + 0.01, f'{mean:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '04_multi_dataset_map.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：04_multi_dataset_map.png")

# ============================================================================
# 图表 5: 性能 - 时间权衡散点图
# ============================================================================
print("生成图表 5: 性能 - 时间权衡散点图...")
fig, ax = plt.subplots(figsize=(10, 8))

coco_data = data['coco']

for i, method in enumerate(methods):
    stats = coco_data[method]['statistics']
    map_val = stats['map_50']['mean']
    time_val = stats['train_time']['mean']
    
    ax.scatter(time_val, map_val, s=200, c=colors[i], alpha=0.6, 
               edgecolors='black', linewidth=2, label=method_labels[i])
    
    # 添加方法标签
    ax.annotate(method_labels[i], (time_val, map_val), 
                fontsize=11, fontweight='bold', ha='center', va='bottom')

ax.set_xlabel('训练时间 (秒)', fontsize=12, fontweight='bold')
ax.set_ylabel('mAP@50', fontsize=12, fontweight='bold')
ax.set_title('COCO 数据集 - 性能与时间权衡', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3, linestyle='--')

# 添加理想区域标注
ax.axvline(x=100, color='green', linestyle='--', alpha=0.5, label='理想区域边界')
ax.axhline(y=0.45, color='green', linestyle='--', alpha=0.5)
ax.text(50, 0.52, '理想区域:\n高性能 + 短时间', fontsize=11, fontweight='bold', 
        color='green', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

ax.legend(fontsize=11)

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '05_performance_time_tradeoff.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：05_performance_time_tradeoff.png")

print("\n" + "="*80)
print("多维度性能对比实验可视化图表已全部生成！")
print("="*80)
print(f"\n图表保存位置：{figures_dir}/")
print("\n生成的 5 张图表:")
print("  1. 01_coco_multi_metrics.png - COCO 多指标对比（mAP、Precision、F1）")
print("  2. 02_training_time.png - 训练时间对比")
print("  3. 03_radar_chart.png - 综合性能雷达图")
print("  4. 04_multi_dataset_map.png - 多数据集 mAP 对比")
print("  5. 05_performance_time_tradeoff.png - 性能 - 时间权衡散点图")
print("="*80)
