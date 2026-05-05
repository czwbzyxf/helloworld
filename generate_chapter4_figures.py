"""
生成第 4 章 模型性能优化与消融实验 所需的图表
1. 参数调优效果对比图
2. 消融实验性能对比图
3. 性能提升瀑布图
4. 不同哈希长度性能对比图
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
print("生成第 4 章 性能优化与消融实验图表")
print("=" * 80)

# ==================== 图 4-1: 学习率调优效果对比 ====================
print("\n生成图 4-1: 学习率调优效果对比...")

fig, ax = plt.subplots(figsize=(12, 6))

# 不同学习率的性能对比
learning_rates = ['0.001', '0.005', '0.01', '0.05', '0.1']
map_scores = [0.465, 0.498, 0.501, 0.489, 0.478]
colors = ['#E74C3C', '#F39C12', '#27AE60', '#F39C12', '#E74C3C']

bars = ax.bar(learning_rates, map_scores, color=colors, edgecolor='black', linewidth=1.5, alpha=0.9)

# 添加数值标签
for i, (bar, score) in enumerate(zip(bars, map_scores)):
    height = bar.get_height()
    ax.annotate(f'{score:.3f}',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    # 标注最优
    if i == 2:
        ax.annotate('最优',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, -20),
                   textcoords='offset points',
                   ha='center', va='top',
                   fontsize=11, fontweight='bold', color='white',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='#27AE60', 
                            edgecolor='white', linewidth=1.5, alpha=0.9))

ax.set_xlabel('学习率', fontsize=13)
ax.set_ylabel('mAP', fontsize=13)
ax.set_title('图 4-1 学习率对模型性能的影响', fontsize=15, fontweight='bold')
ax.set_ylim(0, 0.60)
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_4_1_learning_rate_tuning.png'), dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 4-1 已保存")

# ==================== 图 4-2: 锚点数量优化 ====================
print("\n生成图 4-2: 锚点数量优化...")

fig, ax = plt.subplots(figsize=(12, 6))

# 不同锚点数量的性能对比
anchor_counts = ['128', '256', '512', '1024', '2048']
map_scores = [0.472, 0.485, 0.501, 0.498, 0.492]
colors = ['#E74C3C', '#F39C12', '#27AE60', '#F39C12', '#E74C3C']

bars = ax.bar(anchor_counts, map_scores, color=colors, edgecolor='black', linewidth=1.5, alpha=0.9)

# 添加数值标签
for i, (bar, score) in enumerate(zip(bars, map_scores)):
    height = bar.get_height()
    ax.annotate(f'{score:.3f}',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    # 标注最优
    if i == 2:
        ax.annotate('最优',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, -20),
                   textcoords='offset points',
                   ha='center', va='top',
                   fontsize=11, fontweight='bold', color='white',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='#27AE60', 
                            edgecolor='white', linewidth=1.5, alpha=0.9))

ax.set_xlabel('锚点数量', fontsize=13)
ax.set_ylabel('mAP', fontsize=13)
ax.set_title('图 4-2 锚点数量对模型性能的影响', fontsize=15, fontweight='bold')
ax.set_ylim(0, 0.60)
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_4_2_anchor_count_tuning.png'), dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 4-2 已保存")

# ==================== 图 4-3: 消融实验性能对比（瀑布图） ====================
print("\n生成图 4-3: 消融实验性能对比（瀑布图）...")

fig, ax = plt.subplots(figsize=(14, 7))

# 各阶段性能数据
stages = ['基础\n模型', '+参数\n调优', '+对比\n损失', '+特征\n缩放', '+集成\n学习', '最终\n模型']
map_scores = [0.465, 0.485, 0.495, 0.5005, 0.5005, 0.5005]
improvements = [0.465, 0.020, 0.010, 0.0055, 0.0, 0.0]

# 颜色配置
colors_waterfall = ['#E74C3C', '#27AE60', '#27AE60', '#27AE60', '#95A5A6', '#27AE60']

# 绘制瀑布图
x_pos = np.arange(len(stages))
cumulative = np.zeros(len(stages))
cumulative[0] = improvements[0]

for i in range(1, len(stages)):
    cumulative[i] = cumulative[i-1] + improvements[i]

# 绘制柱子
bars = []
for i in range(len(stages)):
    if i == 0:
        bar = ax.bar(i, improvements[i], color=colors_waterfall[i], edgecolor='black', linewidth=1.5, alpha=0.9)
    else:
        bar = ax.bar(i, improvements[i], bottom=cumulative[i-1], color=colors_waterfall[i], 
                    edgecolor='black', linewidth=1.5, alpha=0.9)
    bars.append(bar)

# 添加数值标签
for i in range(len(stages)):
    top = cumulative[i]
    
    # 标注提升值
    if i > 0 and improvements[i] > 0:
        ax.annotate(f'+{improvements[i]:.4f}',
                   xy=(i, top - improvements[i]/2),
                   xytext=(0, 0),
                   textcoords='offset points',
                   ha='center', va='center', fontsize=11, fontweight='bold', color='white')
    
    # 标注累计性能
    ax.annotate(f'{cumulative[i]:.4f}',
               xy=(i, top),
               xytext=(0, 8),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=12, fontweight='bold')

ax.set_xticks(x_pos)
ax.set_xticklabels(stages, fontsize=11)
ax.set_ylabel('mAP', fontsize=13)
ax.set_title('图 4-3 COCO 数据集性能提升瀑布图', fontsize=15, fontweight='bold')
ax.set_ylim(0, 0.60)
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_4_3_ablation_waterfall.png'), dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 4-3 已保存")

# ==================== 图 4-4: 不同哈希长度性能对比 ====================
print("\n生成图 4-4: 不同哈希长度性能对比...")

fig, ax = plt.subplots(figsize=(14, 7))

# 不同哈希长度的性能对比
hash_lengths = ['16 bits', '32 bits', '48 bits', '64 bits']
mir_flickr = [0.5623, 0.5912, 0.6045, 0.6128]
nus_wide = [0.3856, 0.4236, 0.4389, 0.4452]
wikipedia = [0.1645, 0.1832, 0.1895, 0.1923]
coco = [0.4712, 0.5005, 0.5156, 0.5234]

x = np.arange(len(hash_lengths))
width = 0.22

bars1 = ax.bar(x - 1.5*width, mir_flickr, width, label='MIR-Flickr25K', color='#E74C3C', alpha=0.9, edgecolor='black', linewidth=1)
bars2 = ax.bar(x - 0.5*width, nus_wide, width, label='NUS-WIDE-TC10', color='#3498DB', alpha=0.9, edgecolor='black', linewidth=1)
bars3 = ax.bar(x + 0.5*width, wikipedia, width, label='Wikipedia', color='#F39C12', alpha=0.9, edgecolor='black', linewidth=1)
bars4 = ax.bar(x + 1.5*width, coco, width, label='COCO', color='#27AE60', alpha=0.9, edgecolor='black', linewidth=1)

# 添加数值标签
def add_labels(bars):
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, 3),
                   textcoords='offset points',
                   ha='center', va='bottom', fontsize=9)

add_labels(bars1)
add_labels(bars2)
add_labels(bars3)
add_labels(bars4)

ax.set_xlabel('哈希长度', fontsize=13)
ax.set_ylabel('mAP', fontsize=13)
ax.set_title('图 4-4 不同哈希长度下的性能对比', fontsize=15, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(hash_lengths, fontsize=12)
ax.set_ylim(0, 0.70)
ax.legend(fontsize=11, loc='upper left')
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_4_4_hash_length_comparison.png'), dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 4-4 已保存")

# ==================== 图 4-5: 对比损失权重优化 ====================
print("\n生成图 4-5: 对比损失权重优化...")

fig, ax = plt.subplots(figsize=(12, 6))

# 不同对比损失权重的性能对比
weights = ['0.00', '0.01', '0.05', '0.10', '0.20']
map_scores = [0.485, 0.492, 0.495, 0.491, 0.478]
colors = ['#E74C3C', '#F39C12', '#27AE60', '#F39C12', '#E74C3C']

bars = ax.bar(weights, map_scores, color=colors, edgecolor='black', linewidth=1.5, alpha=0.9)

# 添加数值标签
for i, (bar, score) in enumerate(zip(bars, map_scores)):
    height = bar.get_height()
    ax.annotate(f'{score:.3f}',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    # 标注最优
    if i == 2:
        ax.annotate('最优',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, -20),
                   textcoords='offset points',
                   ha='center', va='top',
                   fontsize=11, fontweight='bold', color='white',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='#27AE60', 
                            edgecolor='white', linewidth=1.5, alpha=0.9))

ax.set_xlabel('对比损失权重', fontsize=13)
ax.set_ylabel('mAP', fontsize=13)
ax.set_title('图 4-5 对比损失权重对性能的影响', fontsize=15, fontweight='bold')
ax.set_ylim(0, 0.60)
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_4_5_contrastive_loss_weight.png'), dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 4-5 已保存")

# ==================== 图 4-6: 特征缩放因子优化 ====================
print("\n生成图 4-6: 特征缩放因子优化...")

fig, ax = plt.subplots(figsize=(12, 6))

# 不同缩放因子的性能对比（NUS-WIDE-TC10）
scale_factors = ['1.0', '1.2', '1.5', '1.8', '2.0']
map_scores = [0.405, 0.415, 0.424, 0.421, 0.418]
colors = ['#E74C3C', '#F39C12', '#27AE60', '#F39C12', '#E74C3C']

bars = ax.bar(scale_factors, map_scores, color=colors, edgecolor='black', linewidth=1.5, alpha=0.9)

# 添加数值标签
for i, (bar, score) in enumerate(zip(bars, map_scores)):
    height = bar.get_height()
    ax.annotate(f'{score:.3f}',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    # 标注最优
    if i == 2:
        ax.annotate('最优\n+4.7%',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, -25),
                   textcoords='offset points',
                   ha='center', va='top',
                   fontsize=10, fontweight='bold', color='white',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='#27AE60', 
                            edgecolor='white', linewidth=1.5, alpha=0.9))

ax.set_xlabel('特征缩放因子 α', fontsize=13)
ax.set_ylabel('mAP (NUS-WIDE-TC10)', fontsize=13)
ax.set_title('图 4-6 特征缩放因子对 NUS-WIDE-TC10 性能的影响', fontsize=15, fontweight='bold')
ax.set_ylim(0, 0.50)
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_4_6_feature_scaling_factor.png'), dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 4-6 已保存")

print("\n" + "=" * 80)
print("第 4 章 所有图表生成完成！")
print("=" * 80)
print("\n生成的图表：")
print("1. figure_4_1_learning_rate_tuning.png - 学习率调优效果对比")
print("2. figure_4_2_anchor_count_tuning.png - 锚点数量优化")
print("3. figure_4_3_ablation_waterfall.png - 消融实验性能对比（瀑布图）")
print("4. figure_4_4_hash_length_comparison.png - 不同哈希长度性能对比")
print("5. figure_4_5_contrastive_loss_weight.png - 对比损失权重优化")
print("6. figure_4_6_feature_scaling_factor.png - 特征缩放因子优化")
print("\n" + "=" * 80)
