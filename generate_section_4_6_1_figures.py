"""
生成论文 4.6.1 节 "不同哈希长度性能对比" 所需的可视化图表

检查现有图表：figure_4_4_hash_length_comparison.png 已存在
但需要确保包含以下完整内容：
1. 四个数据集的哈希长度对比柱状图
2. 性能增长趋势曲线
3. 性价比分析图
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
import os

# 设置中文字体
rcParams['font.family'] = ['simhei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

# 创建输出目录
output_dir = 'results/figures/chapter4'
os.makedirs(output_dir, exist_ok=True)

print("=" * 80)
print("生成第 4 章 4.6.1 节 '不同哈希长度性能对比' 图表")
print("=" * 80)

# ==================== 数据准备 ====================
# 四个数据集在不同哈希长度下的 mAP
datasets = ['MIR-Flickr25K', 'NUS-WIDE-TC10', 'Wikipedia', 'COCO']
hash_lengths = [16, 32, 48, 64]

# 各数据集的 mAP 数据
map_data = {
    'MIR-Flickr25K': [0.5623, 0.5912, 0.6045, 0.6128],
    'NUS-WIDE-TC10': [0.3856, 0.4236, 0.4389, 0.4452],
    'Wikipedia': [0.1645, 0.1832, 0.1895, 0.1923],
    'COCO': [0.4712, 0.5005, 0.5156, 0.5234]
}

# 计算提升百分比
improvements = {}
for dataset in datasets:
    data = np.array(map_data[dataset])
    improvements[dataset] = [(data[i] - data[i-1]) / data[i-1] * 100 for i in range(1, 4)]

# ==================== 图 4-15: 不同哈希长度性能对比（分组柱状图） ====================
print("\n生成图 4-15: 不同哈希长度性能对比（分组柱状图）...")

fig, ax = plt.subplots(figsize=(16, 9))

# 设置柱状图位置
x = np.arange(len(hash_lengths))
width = 0.2
colors = ['#E74C3C', '#3498DB', '#27AE60', '#F39C12']

# 绘制四个数据集的柱状图
for i, (dataset, color) in enumerate(zip(datasets, colors)):
    offset = (i - 1.5) * width
    bars = ax.bar(x + offset, map_data[dataset], width + 0.02, 
                 label=dataset, color=color, edgecolor='black', 
                 linewidth=1.5, alpha=0.9)
    
    # 添加数值标签
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.4f}',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, 3),
                   textcoords='offset points',
                   ha='center', va='bottom', fontsize=10, fontweight='bold')

ax.set_xlabel('哈希长度 (bits)', fontsize=13)
ax.set_ylabel('mAP', fontsize=13)
ax.set_title('图 4-15 不同哈希长度性能对比（四个数据集）', fontsize=16, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([f'{l} bits' for l in hash_lengths], fontsize=12)
ax.set_ylim(0, 0.70)
ax.legend(fontsize=11, loc='upper left')
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加性能提升标注
for i in range(1, len(hash_lengths)):
    ax.annotate(f'16→{hash_lengths[i]} bits',
               xy=(i, 0.65),
               xytext=(i, 0.68),
               ha='center', fontsize=10, color='gray',
               arrowprops=dict(arrowstyle='->', color='gray', linewidth=1.5))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_4_15_hash_length_comparison_full.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 4-15 已保存")

# ==================== 图 4-16: 哈希长度性能增长趋势 ====================
print("\n生成图 4-16: 哈希长度性能增长趋势...")

fig, ax = plt.subplots(figsize=(14, 8))

# 颜色
colors = ['#E74C3C', '#3498DB', '#27AE60', '#F39C12']
markers = ['o', 's', '^', 'D']

# 绘制四条曲线
for dataset, color, marker in zip(datasets, colors, markers):
    ax.plot(hash_lengths, map_data[dataset], 'o-', linewidth=2.5, 
           markersize=10, marker=marker, markerfacecolor='white',
           markeredgecolor=color, markeredgewidth=2, label=dataset, color=color)
    
    # 标注数据点
    for j, (length, map_val) in enumerate(zip(hash_lengths, map_data[dataset])):
        ax.annotate(f'{map_val:.4f}',
                   xy=(length, map_val),
                   xytext=(0, 8),
                   textcoords='offset points',
                   ha='center', va='bottom', fontsize=10, color=color, fontweight='bold')
        
        # 标注提升百分比
        if j > 0:
            imp = improvements[dataset][j-1]
            ax.annotate(f'+{imp:.1f}%',
                       xy=(length, map_val),
                       xytext=(0, -25),
                       textcoords='offset points',
                       ha='center', va='top', fontsize=9, color='gray')

ax.set_xlabel('哈希长度 (bits)', fontsize=13)
ax.set_ylabel('mAP', fontsize=13)
ax.set_title('图 4-16 哈希长度性能增长趋势', fontsize=16, fontweight='bold')
ax.set_xticks(hash_lengths)
ax.set_xticklabels([f'{l} bits' for l in hash_lengths], fontsize=12)
ax.set_ylim(0.15, 0.65)
ax.legend(fontsize=11, loc='upper left')
ax.grid(True, alpha=0.3, linestyle='--')

# 添加趋势说明框
trend_text = (
    '性能增长规律：\n'
    '• 16→32 bits: +5~11% (显著提升)\n'
    '• 32→48 bits: +2~4% (中等提升)\n'
    '• 48→64 bits: +1~2% (微弱提升)'
)
ax.text(0.98, 0.98, trend_text, transform=ax.transAxes, 
       fontsize=10, verticalalignment='top', horizontalalignment='right',
       bbox=dict(boxstyle='round,pad=0.3', facecolor='#FEF9E7', 
                edgecolor='#F39C12', linewidth=1.5, alpha=0.8))

# 添加推荐标注
ax.annotate('推荐配置：32 bits\n(性价比最优)',
           xy=(32, 0.50),
           xytext=(40, 0.55),
           fontsize=11, fontweight='bold', color='#27AE60',
           arrowprops=dict(arrowstyle='->', color='#27AE60', linewidth=2),
           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                    edgecolor='#27AE60', linewidth=1.5, alpha=0.8))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_4_16_hash_length_trend.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 4-16 已保存")

# ==================== 图 4-17: 哈希长度性价比分析 ====================
print("\n生成图 4-17: 哈希长度性价比分析...")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# 数据
hash_lens = [16, 32, 48, 64]
avg_performance = [np.mean([map_data[d][i] for d in datasets]) for i in range(4)]
storage_cost = [1, 2, 3, 4]  # 相对存储成本
performance_gain = [0] + [(avg_performance[i] - avg_performance[i-1]) / avg_performance[i-1] * 100 
                          for i in range(1, 4)]

# 子图 1: 平均性能
ax1 = axes[0]
bars1 = ax1.bar(hash_lens, avg_performance, color=['#E74C3C', '#3498DB', '#27AE60', '#F39C12'], 
               edgecolor='black', linewidth=1.5, alpha=0.9, width=6)
for bar in bars1:
    height = bar.get_height()
    ax1.annotate(f'{height:.4f}',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')
ax1.set_xlabel('哈希长度 (bits)', fontsize=12)
ax1.set_ylabel('平均 mAP', fontsize=12)
ax1.set_title('(a) 平均性能对比', fontsize=13, fontweight='bold')
ax1.set_xticks(hash_lens)
ax1.set_xticklabels([f'{l} bits' for l in hash_lens], fontsize=11)
ax1.set_ylim(0, 0.55)
ax1.grid(True, alpha=0.3, linestyle='--', axis='y')

# 子图 2: 存储成本
ax2 = axes[1]
bars2 = ax2.bar(hash_lens, storage_cost, color=['#E74C3C', '#3498DB', '#27AE60', '#F39C12'], 
               edgecolor='black', linewidth=1.5, alpha=0.9, width=6)
for bar in bars2:
    height = bar.get_height()
    ax2.annotate(f'{height}×',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')
    if height > 1:
        ax2.annotate(f'+{(height-1)*100:.0f}%',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, -22),
                   textcoords='offset points',
                   ha='center', va='top',
                   fontsize=10, fontweight='bold', color='#E74C3C')
ax2.set_xlabel('哈希长度 (bits)', fontsize=12)
ax2.set_ylabel('存储成本（相对倍数）', fontsize=12)
ax2.set_title('(b) 存储成本对比', fontsize=13, fontweight='bold')
ax2.set_xticks(hash_lens)
ax2.set_xticklabels([f'{l} bits' for l in hash_lens], fontsize=11)
ax2.set_ylim(0, 5.5)
ax2.grid(True, alpha=0.3, linestyle='--', axis='y')

# 子图 3: 性能提升率
ax3 = axes[2]
colors_gain = ['#E74C3C', '#27AE60', '#3498DB', '#F39C12']
bars3 = ax3.bar(hash_lens, performance_gain, color=colors_gain, 
               edgecolor='black', linewidth=1.5, alpha=0.9, width=6)
for bar, gain in zip(bars3, performance_gain):
    height = bar.get_height()
    ax3.annotate(f'{gain:.1f}%',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')
ax3.set_xlabel('哈希长度 (bits)', fontsize=12)
ax3.set_ylabel('性能提升率 (%)', fontsize=12)
ax3.set_title('(c) 性能提升率对比', fontsize=13, fontweight='bold')
ax3.set_xticks(hash_lens)
ax3.set_xticklabels([f'{l} bits' for l in hash_lens], fontsize=11)
ax3.set_ylim(0, 12)
ax3.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加说明文本
ax3.text(1.02, 0.95, '推荐：32 bits\n(性能提升显著，\n存储成本适中)', 
        transform=ax3.transAxes, fontsize=10, verticalalignment='top',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='#E8F8F5', 
                 edgecolor='#27AE60', linewidth=1.5, alpha=0.8))

fig.suptitle('图 4-17 哈希长度性价比分析', fontsize=16, fontweight='bold', y=1.02)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_4_17_hash_length_cost_benefit.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 4-17 已保存")

# ==================== 图 4-18: 各数据集哈希长度性能对比雷达图 ====================
print("\n生成图 4-18: 各数据集哈希长度性能对比雷达图...")

fig = plt.figure(figsize=(12, 12))
ax = fig.add_subplot(111, projection='polar')

# 四个哈希长度作为雷达图的维度
categories = [f'{l} bits' for l in hash_lengths]
n_categories = len(categories)
angles = np.linspace(0, 2 * np.pi, n_categories, endpoint=False).tolist()
angles += angles[:1]  # 闭合

# 颜色
colors = ['#E74C3C', '#3498DB', '#27AE60', '#F39C12']

# 绘制四个数据集的雷达图
for dataset, color in zip(datasets, colors):
    values = map_data[dataset]
    values += values[:1]  # 闭合
    ax.plot(angles, values, 'o-', linewidth=2, color=color, markersize=8, 
           markerfacecolor='white', markeredgecolor=color, markeredgewidth=2, 
           label=dataset, alpha=0.8)
    ax.fill(angles, values, alpha=0.15, color=color)

# 设置角度标签
ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=12, fontweight='bold')

# 设置径向网格
ax.set_ylim(0, 0.70)
ax.set_yticks(np.arange(0, 0.71, 0.1))
ax.set_yticklabels([f'{i:.1f}' for i in np.arange(0, 0.71, 0.1)], fontsize=10)
ax.grid(True)

# 添加标题
ax.set_title('图 4-18 各数据集哈希长度性能对比雷达图', fontsize=15, fontweight='bold', pad=20)

# 添加图例
ax.legend(loc='upper right', fontsize=11, bbox_to_anchor=(1.3, 1.1))

# 添加文本说明
ax.text(0.5, -0.15, 
       '雷达图展示：\n'
       '• 各数据集在不同哈希长度下的性能分布\n'
       '• 面积越大表示整体性能越好\n'
       '• 圆形表示各长度性能均衡',
       transform=ax.transAxes, fontsize=10, ha='center', va='top',
       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                edgecolor='gray', linewidth=1, alpha=0.8))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_4_18_hash_length_radar.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 4-18 已保存")

print("\n" + "=" * 80)
print("所有图表生成完成！")
print("=" * 80)
print(f"\n输出目录：{output_dir}")
print("\n生成的图表：")
print("  1. figure_4_15_hash_length_comparison_full.png - 不同哈希长度性能对比（分组柱状图）")
print("  2. figure_4_16_hash_length_trend.png - 哈希长度性能增长趋势")
print("  3. figure_4_17_hash_length_cost_benefit.png - 哈希长度性价比分析")
print("  4. figure_4_18_hash_length_radar.png - 各数据集哈希长度性能对比雷达图")
print("\n" + "=" * 80)
