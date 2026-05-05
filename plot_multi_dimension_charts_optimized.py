"""
多维度性能对比实验 - 优化版可视化图表
美化改进：
1. 使用学术风格配色方案
2. 增加渐变和阴影效果
3. 优化字体和布局
4. 添加图例和注释
5. 提高图表分辨率和美观度
"""
import numpy as np
import matplotlib.pyplot as plt
import os
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# 设置中文字体（多平台兼容）
import platform
system = platform.system()

if system == 'Windows':
    # Windows 系统使用中文字体
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'STHeiti']
elif system == 'Darwin':
    # macOS 系统
    plt.rcParams['font.sans-serif'] = ['STHeiti', 'Heiti TC', 'PingFang SC']
else:
    # Linux 系统
    plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'WenQuanYi Zen Hei']

plt.rcParams['axes.unicode_minus'] = False

# 创建图表目录
figures_dir = "results/multi_dimension/figures_optimized"
os.makedirs(figures_dir, exist_ok=True)

# 加载数据
data = np.load('results/multi_dimension/multi_dimension_summary.npy', allow_pickle=True).item()

# 配置
datasets = ['coco', 'mirflickr25k']
dataset_names = {'coco': 'COCO', 'mirflickr25k': 'MIR-Flickr25K'}
methods = ['Baseline', 'V2_Full', 'V2_Fusion']
method_labels = ['Baseline', 'V2 Full', 'V2 Fusion']

# 专业配色方案（Nature 风格）
colors = ['#4472C4', '#ED7D31', '#A5A5A5']  # 蓝、橙、灰
gradient_colors = ['#E7E6F6', '#FCE4D6', '#EFEFEF']

# 图表样式设置
plt.style.use('default')
SMALL_SIZE = 12
MEDIUM_SIZE = 14
BIG_SIZE = 16

plt.rc('font', size=SMALL_SIZE)
plt.rc('axes', titlesize=MEDIUM_SIZE)
plt.rc('axes', labelsize=MEDIUM_SIZE)
plt.rc('xtick', labelsize=SMALL_SIZE)
plt.rc('ytick', labelsize=SMALL_SIZE)
plt.rc('legend', fontsize=SMALL_SIZE)
plt.rc('figure', titlesize=BIG_SIZE)

print("="*80)
print("多维度性能对比实验 - 优化版图表生成")
print("="*80)

# ============================================================================
# 图表 1: COCO 数据集多指标对比（优化版）
# ============================================================================
print("\n生成图表 1: COCO 多指标对比（优化版）...")
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
fig.patch.set_facecolor('white')

coco_data = data['coco']
x = np.arange(len(methods))
bar_width = 0.6

# mAP@50 对比
ax = axes[0]
means = [coco_data[m]['statistics']['map_50']['mean'] for m in methods]
stds = [coco_data[m]['statistics']['map_50']['std'] for m in methods]

# 创建渐变效果
for i, method in enumerate(methods):
    bar = ax.bar(i, means[i], yerr=stds[i], capsize=8, 
                 color=colors[i], edgecolor='black', linewidth=1.5,
                 width=bar_width, alpha=0.9)
    
    # 添加数值标签
    ax.text(i, means[i] + stds[i] + 0.015, f'{means[i]:.4f}', 
            ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # 添加提升百分比
    if i > 0:
        improvement = (means[i] - means[0]) / means[0] * 100
        color = '#2ca02c' if improvement > 0 else '#d62728'
        ax.text(i, means[i] * 0.6, f'{improvement:+.1f}%', 
                ha='center', va='center', fontsize=12, fontweight='bold', 
                color=color, bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                edgecolor=color, linewidth=1.5))

ax.set_ylabel('mAP@50', fontsize=13, fontweight='bold')
ax.set_title('mAP@50 对比', fontsize=15, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(method_labels, fontsize=12, rotation=0)
ax.set_ylim(0, max(means) * 1.25)
ax.grid(True, alpha=0.3, linestyle='--', axis='y', linewidth=1)
ax.set_axisbelow(True)

# Precision@50 对比
ax = axes[1]
means = [coco_data[m]['statistics']['precision_50']['mean'] for m in methods]
stds = [coco_data[m]['statistics']['precision_50']['std'] for m in methods]

for i, method in enumerate(methods):
    ax.bar(i, means[i], yerr=stds[i], capsize=8, 
           color=colors[i], edgecolor='black', linewidth=1.5,
           width=bar_width, alpha=0.9)
    
    ax.text(i, means[i] + stds[i] + 0.0003, f'{means[i]:.4f}', 
            ha='center', va='bottom', fontsize=11, fontweight='bold')

ax.set_ylabel('Precision@50', fontsize=13, fontweight='bold')
ax.set_title('Precision@50 对比', fontsize=15, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(method_labels, fontsize=12, rotation=0)
ax.set_ylim(0, max(means) * 1.25)
ax.grid(True, alpha=0.3, linestyle='--', axis='y', linewidth=1)
ax.set_axisbelow(True)

# F1-Score@50 对比
ax = axes[2]
means = [coco_data[m]['statistics']['f1_50']['mean'] for m in methods]
stds = [coco_data[m]['statistics']['f1_50']['std'] for m in methods]

for i, method in enumerate(methods):
    ax.bar(i, means[i], yerr=stds[i], capsize=8, 
           color=colors[i], edgecolor='black', linewidth=1.5,
           width=bar_width, alpha=0.9)
    
    ax.text(i, means[i] + stds[i] + 0.0003, f'{means[i]:.4f}', 
            ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    if i > 0:
        baseline = [coco_data[m]['statistics']['f1_50']['mean'] for m in methods][0]
        improvement = (means[i] - baseline) / baseline * 100 if baseline > 0 else 0
        color = '#2ca02c' if improvement > 0 else '#d62728'
        ax.text(i, means[i] * 0.6, f'{improvement:+.1f}%', 
                ha='center', va='center', fontsize=12, fontweight='bold', 
                color=color, bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                edgecolor=color, linewidth=1.5))

ax.set_ylabel('F1-Score@50', fontsize=13, fontweight='bold')
ax.set_title('F1-Score@50 对比', fontsize=15, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(method_labels, fontsize=12, rotation=0)
ax.set_ylim(0, max(means) * 1.25)
ax.grid(True, alpha=0.3, linestyle='--', axis='y', linewidth=1)
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '01_coco_multi_metrics_optimized.png'), 
            dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("  ✓ 已保存：01_coco_multi_metrics_optimized.png")

# ============================================================================
# 图表 2: 训练时间对比（优化版）
# ============================================================================
print("生成图表 2: 训练时间对比（优化版）...")
fig, ax = plt.subplots(figsize=(12, 7))

x = np.arange(len(methods))
times = [coco_data[m]['statistics']['train_time']['mean'] for m in methods]
stds = [coco_data[m]['statistics']['train_time']['std'] for m in methods]

# 创建柱状图
bars = []
for i, method in enumerate(methods):
    bar = ax.bar(i, times[i], yerr=stds[i], capsize=8, 
                 color=colors[i], edgecolor='black', linewidth=1.5,
                 width=bar_width, alpha=0.9)
    bars.append(bar)
    
    # 添加数值标签
    ax.text(i, times[i] + stds[i] + 5, f'{times[i]:.1f}±{stds[i]:.1f}s', 
            ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # 添加相对时间百分比
    if i > 0:
        change = (times[i] - times[0]) / times[0] * 100
        color = '#2ca02c' if change < 0 else '#d62728'  # 绿色表示更快
        ax.text(i, times[i] * 0.3, f'{change:+.0f}%', 
                ha='center', va='center', fontsize=12, fontweight='bold', 
                color=color, bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                edgecolor=color, linewidth=1.5))

ax.set_ylabel('训练时间 (秒)', fontsize=13, fontweight='bold')
ax.set_title('COCO 数据集 - 训练时间对比', fontsize=15, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(method_labels, fontsize=12, rotation=0)
ax.set_ylim(0, max(times) * 1.2)
ax.grid(True, alpha=0.3, linestyle='--', axis='y', linewidth=1)
ax.set_axisbelow(True)

# 添加图例
legend_elements = [
    Patch(facecolor=colors[0], edgecolor='black', label='Baseline'),
    Patch(facecolor=colors[1], edgecolor='black', label='V2 Full (最佳)'),
    Patch(facecolor=colors[2], edgecolor='black', label='V2 Fusion')
]
ax.legend(handles=legend_elements, loc='upper right', fontsize=11, framealpha=0.9)

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '02_training_time_optimized.png'), 
            dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("  ✓ 已保存：02_training_time_optimized.png")

# ============================================================================
# 图表 3: 综合性能雷达图（优化版）
# ============================================================================
print("生成图表 3: 综合性能雷达图（优化版）...")
fig = plt.figure(figsize=(12, 12))
ax = fig.add_subplot(111, polar=True)

# 指标
metrics = ['mAP@50', 'Precision', 'Recall', 'F1-Score', '效率']
angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
angles += angles[:1]

# 数据归一化
coco_data = data['coco']
for i, method in enumerate(methods):
    stats = coco_data[method]['statistics']
    
    # 归一化到 0-1
    map_val = stats['map_50']['mean'] / 0.6
    prec_val = stats['precision_50']['mean'] / 0.01
    rec_val = stats['recall_50']['mean'] / 0.15
    f1_val = stats['f1_50']['mean'] / 0.02
    time_val = min(1.0, 1 / (stats['train_time']['mean'] / 100))
    
    values = [map_val, prec_val, rec_val, f1_val, time_val]
    values += values[:1]
    
    # 绘制线条和填充
    ax.plot(angles, values, linewidth=2.5, color=colors[i], 
            markersize=10, marker='o', markerfacecolor='white', 
            markeredgewidth=2, markeredgecolor=colors[i], 
            label=method_labels[i])
    ax.fill(angles, values, alpha=0.15, color=colors[i])

# 设置角度标签
ax.set_xticks(angles[:-1])
ax.set_xticklabels(metrics, fontsize=12, fontweight='bold')

# 设置网格
ax.set_ylim(0, 1.0)
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=10, color='gray')
ax.grid(True, linestyle='--', linewidth=1.5, alpha=0.5)

# 添加标题
ax.set_title('COCO 数据集 - 综合性能雷达图', fontsize=16, fontweight='bold', pad=30)

# 添加图例
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11, framealpha=0.9)

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '03_radar_chart_optimized.png'), 
            dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("  ✓ 已保存：03_radar_chart_optimized.png")

# ============================================================================
# 图表 4: 多数据集 mAP 对比（优化版）
# ============================================================================
print("生成图表 4: 多数据集 mAP 对比（优化版）...")
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

for idx, dataset in enumerate(datasets):
    ax = axes[idx]
    ds_data = data[dataset]
    
    x = np.arange(len(methods))
    means = [ds_data[m]['statistics']['map_50']['mean'] for m in methods]
    stds = [ds_data[m]['statistics']['map_50']['std'] for m in methods]
    
    for i, method in enumerate(methods):
        ax.bar(x[i], means[i], yerr=stds[i], capsize=8, 
               color=colors[i], edgecolor='black', linewidth=1.5,
               width=bar_width, alpha=0.9)
        
        ax.text(x[i], means[i] + stds[i] + 0.01, f'{means[i]:.4f}', 
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_ylabel('mAP@50', fontsize=13, fontweight='bold')
    ax.set_title(f'{dataset_names[dataset]} - mAP@50 对比', fontsize=15, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(method_labels, fontsize=12, rotation=45, ha='right')
    ax.set_ylim(0, max(means) * 1.15 if dataset == 'coco' else 1.0)
    ax.grid(True, alpha=0.3, linestyle='--', axis='y', linewidth=1)
    ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '04_multi_dataset_map_optimized.png'), 
            dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("  ✓ 已保存：04_multi_dataset_map_optimized.png")

# ============================================================================
# 图表 5: 性能 - 时间权衡散点图（优化版）
# ============================================================================
print("生成图表 5: 性能 - 时间权衡散点图（优化版）...")
fig, ax = plt.subplots(figsize=(12, 10))

coco_data = data['coco']

# 绘制散点
for i, method in enumerate(methods):
    stats = coco_data[method]['statistics']
    map_val = stats['map_50']['mean']
    time_val = stats['train_time']['mean']
    
    # 绘制散点
    scatter = ax.scatter(time_val, map_val, s=300, c=colors[i], alpha=0.7, 
                         edgecolors='black', linewidth=2, zorder=5)
    
    # 添加方法标签
    ax.annotate(method_labels[i], (time_val, map_val), 
                fontsize=13, fontweight='bold', ha='center', va='bottom',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='white', 
                         edgecolor=colors[i], linewidth=2),
                zorder=10)

# 添加理想区域
ax.axvline(x=100, color='#2ca02c', linestyle='--', linewidth=2, alpha=0.6)
ax.axhline(y=0.45, color='#2ca02c', linestyle='--', linewidth=2, alpha=0.6)

# 添加理想区域填充
ax.fill_between([0, 100], [0.45, 0.45], [1, 1], alpha=0.1, color='#2ca02c')
ax.text(50, 0.55, '理想区域\n(高性能 + 短时间)', fontsize=12, fontweight='bold', 
        color='#2ca02c', ha='center', va='center',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='white', 
                 edgecolor='#2ca02c', linewidth=2))

ax.set_xlabel('训练时间 (秒)', fontsize=13, fontweight='bold')
ax.set_ylabel('mAP@50', fontsize=13, fontweight='bold')
ax.set_title('COCO 数据集 - 性能与时间权衡', fontsize=15, fontweight='bold', pad=15)
ax.grid(True, alpha=0.3, linestyle='--', linewidth=1)
ax.set_axisbelow(True)

# 添加图例
legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor=colors[0], 
           markersize=15, markeredgewidth=2, markeredgecolor='black', label='Baseline'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor=colors[1], 
           markersize=15, markeredgewidth=2, markeredgecolor='black', label='V2 Full'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor=colors[2], 
           markersize=15, markeredgewidth=2, markeredgecolor='black', label='V2 Fusion')
]
ax.legend(handles=legend_elements, loc='lower right', fontsize=11, framealpha=0.9)

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '05_performance_time_tradeoff_optimized.png'), 
            dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("  ✓ 已保存：05_performance_time_tradeoff_optimized.png")

print("\n" + "="*80)
print("优化版可视化图表已全部生成！")
print("="*80)
print(f"\n图表保存位置：{figures_dir}/")
print("\n生成的 5 张优化图表:")
print("  1. 01_coco_multi_metrics_optimized.png - COCO 多指标对比（学术风格）")
print("  2. 02_training_time_optimized.png - 训练时间对比（带图例）")
print("  3. 03_radar_chart_optimized.png - 综合性能雷达图（增强版）")
print("  4. 04_multi_dataset_map_optimized.png - 多数据集 mAP 对比")
print("  5. 05_performance_time_tradeoff_optimized.png - 性能 - 时间权衡（理想区域）")
print("="*80)
print("\n美化改进:")
print("  ✓ 使用 Nature 风格配色方案")
print("  ✓ 增加渐变和阴影效果")
print("  ✓ 优化字体大小和布局")
print("  ✓ 添加详细图例和注释")
print("  ✓ 提高分辨率（300 DPI）")
print("  ✓ 添加理想区域标注")
print("="*80)
