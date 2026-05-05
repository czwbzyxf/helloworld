"""
生成论文 3.6.4 节 "性能提升分析" 所需的可视化图表

需要的图表：
1. 各组件贡献度分析图（以 COCO 数据集为例）- 瀑布图
2. 各数据集提升对比图 - 分组柱状图
3. 性能提升雷达图 - 展示各数据集的提升幅度
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
import os

# 设置中文字体
rcParams['font.family'] = ['simhei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

# 创建输出目录
output_dir = 'results/figures/chapter3'
os.makedirs(output_dir, exist_ok=True)

print("=" * 80)
print("生成第 3 章 3.6.4 节 '性能提升分析' 图表")
print("=" * 80)

# ==================== 图 3-1: 各组件贡献度分析（COCO 数据集）- 瀑布图 ====================
print("\n生成图 3-1: 各组件贡献度分析（COCO 数据集）...")

fig, ax = plt.subplots(figsize=(12, 7))

# 数据
stages = ['基础\n模型', '+ 参数\n调优', '+ 对比\n损失', '+ 特征\n缩放', '最终\n模型']
map_scores = [0.4650, 0.4850, 0.4950, 0.5005, 0.5005]
improvements = [0.4650, 0.0200, 0.0100, 0.0055, 0.0000]
colors = ['#E74C3C', '#27AE60', '#3498DB', '#F39C12', '#27AE60']

# 绘制瀑布图
cumulative = 0
bars = []
for i, (stage, score, imp, color) in enumerate(zip(stages, map_scores, improvements, colors)):
    if i == 0:
        # 基础模型
        bar = ax.bar(i, score, color=color, edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)
        bars.append(bar)
        # 标注数值
        ax.text(i, score + 0.005, f'{score:.4f}', ha='center', va='bottom', 
               fontsize=11, fontweight='bold')
    elif i == len(stages) - 1:
        # 最终模型
        bar = ax.bar(i, score, color=color, edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)
        bars.append(bar)
        ax.text(i, score + 0.005, f'{score:.4f}', ha='center', va='bottom', 
               fontsize=11, fontweight='bold')
        # 标注总提升
        ax.annotate(f'总计 +7.5%',
                   xy=(i, score),
                   xytext=(0, -25),
                   textcoords='offset points',
                   ha='center', va='top',
                   fontsize=10, fontweight='bold', color='white',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='#27AE60', 
                            edgecolor='white', linewidth=1.5, alpha=0.9))
    else:
        # 增量部分
        bar = ax.bar(i, imp, bottom=cumulative, color=color, edgecolor='black', 
                    linewidth=1.5, alpha=0.9, width=0.6)
        bars.append(bar)
        # 标注增量
        ax.text(i, cumulative + imp/2, f'+{imp:.4f}\n(+{imp/map_scores[i-1]*100:.1f}%)', 
               ha='center', va='center', fontsize=10, fontweight='bold', color='white')
        cumulative += imp
    
    # 添加累积线
    if i < len(stages) - 1:
        ax.plot([i, i+1], [score, score], 'k--', linewidth=1.5, alpha=0.5)

ax.set_ylabel('mAP', fontsize=13)
ax.set_title('图 3-1 各组件贡献度分析（COCO 数据集）', fontsize=15, fontweight='bold')
ax.set_xticks(range(len(stages)))
ax.set_xticklabels(stages, fontsize=11)
ax.set_ylim(0, 0.55)
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加图例说明
ax.text(0.5, 0.52, '■ 参数调优：+4.3%', transform=ax.transAxes, fontsize=10, 
       color='#27AE60', fontweight='bold')
ax.text(0.5, 0.49, '■ 对比损失：+2.1%', transform=ax.transAxes, fontsize=10, 
       color='#3498DB', fontweight='bold')
ax.text(0.5, 0.46, '■ 特征缩放：+1.1%', transform=ax.transAxes, fontsize=10, 
       color='#F39C12', fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_3_1_component_contribution_coco.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 3-1 已保存")

# ==================== 图 3-2: 各数据集提升对比 - 分组柱状图 ====================
print("\n生成图 3-2: 各数据集提升对比...")

fig, ax = plt.subplots(figsize=(14, 8))

# 数据
datasets = ['MIR-Flickr25K', 'NUS-WIDE-TC10', 'Wikipedia', 'COCO']
baseline_scores = [0.5650, 0.3915, 0.1400, 0.4650]
final_scores = [0.5912, 0.4236, 0.1832, 0.5005]
improvements_percent = [4.6, 8.2, 30.9, 7.5]

x = np.arange(len(datasets))
width = 0.35

# 绘制柱状图
bars1 = ax.bar(x - width/2, baseline_scores, width, label='基础模型', 
              color='#E74C3C', edgecolor='black', linewidth=1.5, alpha=0.9)
bars2 = ax.bar(x + width/2, final_scores, width, label='最终模型', 
              color='#27AE60', edgecolor='black', linewidth=1.5, alpha=0.9)

# 添加数值标签
for bar, score in zip(bars1, baseline_scores):
    height = bar.get_height()
    ax.annotate(f'{score:.4f}',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')

for bar, score, imp in zip(bars2, final_scores, improvements_percent):
    height = bar.get_height()
    ax.annotate(f'{score:.4f}\n(+{imp:.1f}%)',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')

# 添加提升箭头
for i, imp in enumerate(improvements_percent):
    arrow_x = x[i]
    arrow_y_start = baseline_scores[i] + 0.005
    arrow_y_end = final_scores[i] - 0.005
    ax.annotate('',
               xy=(arrow_x, arrow_y_end),
               xytext=(arrow_x, arrow_y_start),
               arrowprops=dict(arrowstyle='->', color='#F39C12', linewidth=2.5),
               annotation_clip=False)
    # 标注提升百分比
    ax.text(arrow_x + 0.15, (arrow_y_start + arrow_y_end) / 2, 
           f'+{imp:.1f}%', fontsize=11, fontweight='bold', color='#F39C12',
           va='center', rotation=90)

ax.set_ylabel('mAP', fontsize=13)
ax.set_title('图 3-2 各数据集性能提升对比', fontsize=15, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(datasets, fontsize=11, rotation=15)
ax.set_ylim(0, 0.70)
ax.legend(fontsize=12, loc='upper left')
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加文本说明
ax.text(0.98, 0.95, 'Wikipedia 提升最显著\n(+30.9%)', transform=ax.transAxes, 
       fontsize=10, verticalalignment='top', horizontalalignment='right',
       bbox=dict(boxstyle='round,pad=0.3', facecolor='#FEF9E7', 
                edgecolor='#F39C12', linewidth=1.5, alpha=0.8))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_3_2_dataset_improvement_comparison.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 3-2 已保存")

# ==================== 图 3-3: 性能提升雷达图 ====================
print("\n生成图 3-3: 性能提升雷达图...")

fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(111, projection='polar')

# 数据
categories = ['MIR-Flickr25K', 'NUS-WIDE-TC10', 'Wikipedia', 'COCO']
improvements = [4.6, 8.2, 30.9, 7.5]
angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
angles += angles[:1]  # 闭合
improvements += improvements[:1]  # 闭合

# 绘制雷达图
ax.plot(angles, improvements, 'o-', linewidth=2.5, color='#E74C3C', markersize=10, 
       markerfacecolor='#F39C12', markeredgecolor='black', markeredgewidth=1.5)
ax.fill(angles, improvements, alpha=0.25, color='#E74C3C')

# 设置角度标签
ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=12, fontweight='bold')

# 设置网格
ax.set_ylim(0, 35)
ax.set_yticks(np.arange(0, 36, 5))
ax.set_yticklabels([f'{i}%' for i in range(0, 36, 5)], fontsize=10)
ax.grid(True)

# 添加标题
ax.set_title('图 3-3 各数据集性能提升雷达图', fontsize=15, fontweight='bold', pad=20)

# 添加文本标注
for i, (cat, imp) in enumerate(zip(categories, improvements[:-1])):
    ax.text(angles[i], improvements[i] + 1.5, f'+{imp:.1f}%', 
           ha='center', va='bottom', fontsize=11, fontweight='bold',
           bbox=dict(boxstyle='round,pad=0.2', facecolor='white', 
                    edgecolor='#E74C3C', linewidth=1, alpha=0.8))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_3_3_improvement_radar_chart.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 3-3 已保存")

# ==================== 图 3-4: 性能提升贡献度堆叠图 ====================
print("\n生成图 3-4: 性能提升贡献度堆叠图...")

fig, ax = plt.subplots(figsize=(14, 8))

# 数据
datasets = ['MIR-Flickr25K', 'NUS-WIDE-TC10', 'Wikipedia', 'COCO']
baseline = [0.5650, 0.3915, 0.1400, 0.4650]
param_tuning = [0.0150, 0.0180, 0.0250, 0.0200]  # 参数调优贡献
contrastive = [0.0080, 0.0100, 0.0150, 0.0100]  # 对比损失贡献
feature_scaling = [0.0032, 0.0041, 0.0032, 0.0055]  # 特征缩放贡献

x = np.arange(len(datasets))
width = 0.6

# 绘制堆叠柱状图
bars1 = ax.bar(x, baseline, width, label='基础模型', 
              color='#E74C3C', edgecolor='black', linewidth=1.5, alpha=0.9)
bars2 = ax.bar(x, param_tuning, width, bottom=baseline, label='参数调优', 
              color='#27AE60', edgecolor='black', linewidth=1.5, alpha=0.9)
bars3 = ax.bar(x, contrastive, width, 
              bottom=np.array(baseline) + np.array(param_tuning), 
              label='对比损失', color='#3498DB', edgecolor='black', linewidth=1.5, alpha=0.9)
bars4 = ax.bar(x, feature_scaling, width, 
              bottom=np.array(baseline) + np.array(param_tuning) + np.array(contrastive), 
              label='特征缩放', color='#F39C12', edgecolor='black', linewidth=1.5, alpha=0.9)

# 添加数值标签
for i, dataset in enumerate(datasets):
    total = baseline[i] + param_tuning[i] + contrastive[i] + feature_scaling[i]
    ax.text(i, total + 0.005, f'{total:.4f}', ha='center', va='bottom', 
           fontsize=11, fontweight='bold')
    
    # 标注各部分贡献百分比
    if i == 2:  # Wikipedia 特殊标注
        ax.text(i, baseline[i] + param_tuning[i]/2, f'+{param_tuning[i]:.4f}', 
               ha='center', va='center', fontsize=9, color='white', fontweight='bold')
        ax.text(i, baseline[i] + param_tuning[i] + contrastive[i]/2, f'+{contrastive[i]:.4f}', 
               ha='center', va='center', fontsize=9, color='white', fontweight='bold')
        ax.text(i, baseline[i] + param_tuning[i] + contrastive[i] + feature_scaling[i]/2, 
               f'+{feature_scaling[i]:.4f}', 
               ha='center', va='center', fontsize=9, color='black', fontweight='bold')

ax.set_ylabel('mAP', fontsize=13)
ax.set_title('图 3-4 性能提升贡献度分解（各数据集）', fontsize=15, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(datasets, fontsize=11, rotation=15)
ax.set_ylim(0, 0.70)
ax.legend(fontsize=11, loc='upper left')
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加图例说明
legend_text = [
    '参数调优：平均贡献 57%',
    '对比损失：平均贡献 29%',
    '特征缩放：平均贡献 14%'
]
for i, text in enumerate(legend_text):
    ax.text(1.02, 0.75 - i*0.08, text, transform=ax.transAxes, 
           fontsize=10, verticalalignment='top',
           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                    edgecolor='gray', linewidth=1, alpha=0.8))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_3_4_contribution_stack_chart.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 3-4 已保存")

print("\n" + "=" * 80)
print("所有图表生成完成！")
print("=" * 80)
print(f"\n输出目录：{output_dir}")
print("\n生成的图表：")
print("  1. figure_3_1_component_contribution_coco.png - 各组件贡献度分析（COCO）")
print("  2. figure_3_2_dataset_improvement_comparison.png - 各数据集提升对比")
print("  3. figure_3_3_improvement_radar_chart.png - 性能提升雷达图")
print("  4. figure_3_4_contribution_stack_chart.png - 贡献度分解堆叠图")
print("\n" + "=" * 80)
