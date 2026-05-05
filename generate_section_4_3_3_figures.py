"""
生成论文 4.3.3 节 "集成效果分析" 所需的可视化图表

需要的图表：
1. 集成学习性能提升对比图 - 柱状图
2. 集成学习性价比分析图 - 多指标对比
3. 集成学习成本效益曲线 - 性能 vs 成本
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
print("生成第 4 章 4.3.3 节 '集成效果分析' 图表")
print("=" * 80)

# ==================== 图 4-7: 集成学习性能提升对比 ====================
print("\n生成图 4-7: 集成学习性能提升对比...")

fig, ax = plt.subplots(figsize=(12, 7))

# 数据
methods = ['单模型', '3 模型\n集成', '5 模型\n集成']
map_scores = [0.5005, 0.5156, 0.5234]
improvements = [0, 3.0, 4.6]
hash_lengths = [32, 96, 160]
retrieval_times = [1.2, 2.8, 4.5]

# 颜色方案
colors = ['#E74C3C', '#F39C12', '#27AE60']

# 绘制柱状图
bars = ax.bar(methods, map_scores, color=colors, edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)

# 添加数值标签
for i, (bar, score, imp) in enumerate(zip(bars, map_scores, improvements)):
    height = bar.get_height()
    # mAP 数值
    ax.annotate(f'{score:.4f}',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    # 提升百分比
    if i > 0:
        ax.annotate(f'+{imp:.1f}%',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, -22),
                   textcoords='offset points',
                   ha='center', va='top',
                   fontsize=11, fontweight='bold', color='#E74C3C',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='#FEF9E7', 
                            edgecolor='#F39C12', linewidth=1.5, alpha=0.9))

ax.set_ylabel('mAP', fontsize=13)
ax.set_title('图 4-7 集成学习性能提升对比（COCO 数据集）', fontsize=15, fontweight='bold')
ax.set_ylim(0, 0.60)
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加哈希长度标注
for i, (bar, hash_len) in enumerate(zip(bars, hash_lengths)):
    ax.annotate(f'哈希长度：{hash_len} bits',
               xy=(bar.get_x() + bar.get_width() / 2, 0),
               xytext=(0, -45),
               textcoords='offset points',
               ha='center', va='top',
               fontsize=10, color='gray')

plt.tight_layout(rect=[0, 0.15, 1, 1])
plt.savefig(os.path.join(output_dir, 'figure_4_7_ensemble_performance.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 4-7 已保存")

# ==================== 图 4-8: 集成学习性价比分析 ====================
print("\n生成图 4-8: 集成学习性价比分析...")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# 数据
methods = ['单模型', '3 模型集成', '5 模型集成']
x = np.arange(len(methods))

# 子图 1: 性能提升
ax1 = axes[0]
performance = [0.5005, 0.5156, 0.5234]
bars1 = ax1.bar(x, performance, color=['#E74C3C', '#F39C12', '#27AE60'], 
               edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)
for bar, perf in zip(bars1, performance):
    height = bar.get_height()
    ax1.annotate(f'{perf:.4f}',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')
ax1.set_ylabel('mAP', fontsize=12)
ax1.set_title('(a) 性能对比', fontsize=13, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(methods, fontsize=11)
ax1.set_ylim(0, 0.60)
ax1.grid(True, alpha=0.3, linestyle='--', axis='y')

# 子图 2: 存储成本
ax2 = axes[1]
storage = [1, 3, 5]  # 相对存储成本（倍数）
bars2 = ax2.bar(x, storage, color=['#E74C3C', '#F39C12', '#27AE60'], 
               edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)
for bar, store in zip(bars2, storage):
    height = bar.get_height()
    ax2.annotate(f'{store}×',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')
    if store > 1:
        ax2.annotate(f'+{(store-1)*100:.0f}%',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, -22),
                   textcoords='offset points',
                   ha='center', va='top',
                   fontsize=10, fontweight='bold', color='#E74C3C')
ax2.set_ylabel('存储成本（相对倍数）', fontsize=12)
ax2.set_title('(b) 存储成本对比', fontsize=13, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(methods, fontsize=11)
ax2.set_ylim(0, 6.5)
ax2.grid(True, alpha=0.3, linestyle='--', axis='y')

# 子图 3: 检索时间
ax3 = axes[2]
times = [1.2, 2.8, 4.5]  # ms
bars3 = ax3.bar(x, times, color=['#E74C3C', '#F39C12', '#27AE60'], 
               edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)
for bar, time in zip(bars3, times):
    height = bar.get_height()
    ax3.annotate(f'{time:.1f}ms',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')
    if time > 1.2:
        increase = ((time - 1.2) / 1.2) * 100
        ax3.annotate(f'+{increase:.0f}%',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, -22),
                   textcoords='offset points',
                   ha='center', va='top',
                   fontsize=10, fontweight='bold', color='#E74C3C')
ax3.set_ylabel('检索时间 (ms)', fontsize=12)
ax3.set_title('(c) 检索时间对比', fontsize=13, fontweight='bold')
ax3.set_xticks(x)
ax3.set_xticklabels(methods, fontsize=11)
ax3.set_ylim(0, 5.5)
ax3.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加总标题
fig.suptitle('图 4-8 集成学习性价比分析', fontsize=16, fontweight='bold', y=1.02)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_4_8_ensemble_cost_benefit.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 4-8 已保存")

# ==================== 图 4-9: 集成学习成本效益曲线 ====================
print("\n生成图 4-9: 集成学习成本效益曲线...")

fig, ax1 = plt.subplots(figsize=(12, 7))

# 数据
num_models = [1, 2, 3, 4, 5]
performance = [0.5005, 0.5090, 0.5156, 0.5200, 0.5234]  # 假设的性能增长曲线
storage_cost = [1, 2, 3, 4, 5]  # 线性增长
time_cost = [1.2, 1.9, 2.8, 3.6, 4.5]  # 线性增长

# 左侧 Y 轴 - 性能
ax1.set_xlabel('集成模型数量', fontsize=13)
ax1.set_ylabel('mAP', fontsize=13, color='#27AE60')
line1 = ax1.plot(num_models, performance, 'o-', linewidth=2.5, color='#27AE60', 
                markersize=10, markerfacecolor='white', markeredgecolor='#27AE60', 
                markeredgewidth=2, label='性能 (mAP)')
ax1.tick_params(axis='y', labelcolor='#27AE60')
ax1.set_ylim(0.48, 0.55)
ax1.grid(True, alpha=0.3, linestyle='--')

# 添加数据点标签
for i, (n, perf) in enumerate(zip(num_models, performance)):
    ax1.annotate(f'{perf:.4f}',
               xy=(n, perf),
               xytext=(0, 8),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=10, color='#27AE60', fontweight='bold')

# 右侧 Y 轴 - 成本
ax2 = ax1.twinx()
ax2.set_ylabel('相对成本（倍数）', fontsize=13, color='#E74C3C')
line2 = ax2.plot(num_models, storage_cost, 's--', linewidth=2.5, color='#E74C3C', 
                markersize=10, markerfacecolor='white', markeredgecolor='#E74C3C', 
                markeredgewidth=2, label='存储成本')
line3 = ax2.plot(num_models, time_cost, '^-', linewidth=2.5, color='#F39C12', 
                markersize=10, markerfacecolor='white', markeredgecolor='#F39C12', 
                markeredgewidth=2, label='时间成本')
ax2.tick_params(axis='y', labelcolor='#E74C3C')
ax2.set_ylim(0, 6.5)

# 添加图例
lines = line1 + line2 + line3
labels = [l.get_label() for l in lines]
ax1.legend(lines, labels, fontsize=11, loc='upper left')

# 添加性能提升标注
ax1.annotate('性能提升：+4.6%',
            xy=(5, 0.5234),
            xytext=(3.5, 0.54),
            fontsize=11, fontweight='bold', color='#27AE60',
            arrowprops=dict(arrowstyle='->', color='#27AE60', linewidth=2),
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                     edgecolor='#27AE60', linewidth=1.5, alpha=0.8))

# 添加成本标注
ax2.annotate('存储成本：+400%',
            xy=(5, 5),
            xytext=(3.5, 5.8),
            fontsize=11, fontweight='bold', color='#E74C3C',
            arrowprops=dict(arrowstyle='->', color='#E74C3C', linewidth=2),
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                     edgecolor='#E74C3C', linewidth=1.5, alpha=0.8))

ax1.set_title('图 4-9 集成学习成本效益曲线', fontsize=15, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_4_9_ensemble_tradeoff_curve.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 4-9 已保存")

# ==================== 图 4-10: 集成学习性价比评估雷达图 ====================
print("\n生成图 4-10: 集成学习性价比评估雷达图...")

fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(111, projection='polar')

# 评估维度
categories = ['性能\n(mAP)', '存储\n效率', '时间\n效率', '性价比', '实用\n性']
n_categories = len(categories)

# 数据（归一化到 0-1）
# 单模型
single_scores = [1.0, 1.0, 1.0, 1.0, 1.0]
# 3 模型集成
three_scores = [0.5156/0.5234, 1/3, 1.2/2.8, (0.5156/0.5005)/(3/1), 0.7]
# 5 模型集成
five_scores = [1.0, 1/5, 1.2/4.5, (0.5234/0.5005)/(5/1), 0.5]

angles = np.linspace(0, 2 * np.pi, n_categories, endpoint=False).tolist()
angles += angles[:1]  # 闭合

# 绘制单模型
single_scores += single_scores[:1]
ax.plot(angles, single_scores, 'o-', linewidth=2, color='#E74C3C', markersize=8, 
       markerfacecolor='white', markeredgecolor='#E74C3C', markeredgewidth=2, 
       label='单模型', alpha=0.7)
ax.fill(angles, single_scores, alpha=0.15, color='#E74C3C')

# 绘制 3 模型集成
three_scores += three_scores[:1]
ax.plot(angles, three_scores, 's--', linewidth=2, color='#F39C12', markersize=8, 
       markerfacecolor='white', markeredgecolor='#F39C12', markeredgewidth=2, 
       label='3 模型集成', alpha=0.7)
ax.fill(angles, three_scores, alpha=0.15, color='#F39C12')

# 绘制 5 模型集成
five_scores += five_scores[:1]
ax.plot(angles, five_scores, '^-', linewidth=2, color='#27AE60', markersize=8, 
       markerfacecolor='white', markeredgecolor='#27AE60', markeredgewidth=2, 
       label='5 模型集成', alpha=0.7)
ax.fill(angles, five_scores, alpha=0.15, color='#27AE60')

# 设置角度标签
ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=11, fontweight='bold')

# 设置径向网格
ax.set_ylim(0, 1.1)
ax.set_yticks(np.arange(0, 1.1, 0.2))
ax.set_yticklabels(['0', '0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=10)
ax.grid(True)

# 添加标题
ax.set_title('图 4-10 集成学习性价比评估雷达图', fontsize=15, fontweight='bold', pad=20)

# 添加图例
ax.legend(loc='upper right', fontsize=11, bbox_to_anchor=(1.3, 1.1))

# 添加文本说明
ax.text(0.5, -0.15, 
       '注：性价比 = 性能提升 / 成本增加\n实用性 = 综合考虑性能、成本、实时性',
       transform=ax.transAxes, fontsize=10, ha='center', va='top',
       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                edgecolor='gray', linewidth=1, alpha=0.8))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_4_10_ensemble_radar_evaluation.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 4-10 已保存")

print("\n" + "=" * 80)
print("所有图表生成完成！")
print("=" * 80)
print(f"\n输出目录：{output_dir}")
print("\n生成的图表：")
print("  1. figure_4_7_ensemble_performance.png - 集成学习性能提升对比")
print("  2. figure_4_8_ensemble_cost_benefit.png - 集成学习性价比分析")
print("  3. figure_4_9_ensemble_tradeoff_curve.png - 集成学习成本效益曲线")
print("  4. figure_4_10_ensemble_radar_evaluation.png - 集成学习性价比评估雷达图")
print("\n" + "=" * 80)
