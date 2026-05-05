"""
生成论文 4.5.1 节 "分阶段性能对比" 所需的可视化图表

需要的图表：
1. 分阶段性能对比柱状图 - 展示各阶段的 mAP 和提升
2. 性能提升瀑布图 - 展示累积提升过程
3. 贡献度分解堆叠图 - 展示各组件的贡献比例
4. 性能增长曲线图 - 展示随优化阶段的增加性能变化趋势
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
print("生成第 4 章 4.5.1 节 '分阶段性能对比' 图表")
print("=" * 80)

# ==================== 图 4-11: 分阶段性能对比柱状图 ====================
print("\n生成图 4-11: 分阶段性能对比柱状图...")

fig, ax = plt.subplots(figsize=(14, 8))

# 数据
stages = ['阶段 1\n基础模型', '阶段 2\n+ 参数调优', '阶段 3\n+ 对比损失', '阶段 4\n+ 特征缩放', '阶段 5\n+ 集成学习', '最终\n完整模型']
map_scores = [0.4650, 0.4850, 0.4950, 0.5005, 0.5005, 0.5005]
improvements = [0, 4.3, 2.1, 1.1, 0.0, 7.5]

# 颜色方案（渐变）
colors = ['#E74C3C', '#E67E22', '#F39C12', '#F1C40F', '#F9E79F', '#27AE60']

# 绘制柱状图
bars = ax.bar(range(len(stages)), map_scores, color=colors, edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)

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
                   xytext=(0, -25),
                   textcoords='offset points',
                   ha='center', va='top',
                   fontsize=11, fontweight='bold', color='#E74C3C',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='#FEF9E7', 
                            edgecolor='#F39C12', linewidth=1.5, alpha=0.9))

# 添加阶段分组线
ax.axvline(x=0.5, color='gray', linestyle='--', linewidth=1, alpha=0.5)
ax.axvline(x=1.5, color='gray', linestyle='--', linewidth=1, alpha=0.5)
ax.axvline(x=2.5, color='gray', linestyle='--', linewidth=1, alpha=0.5)
ax.axvline(x=3.5, color='gray', linestyle='--', linewidth=1, alpha=0.5)
ax.axvline(x=4.5, color='gray', linestyle='--', linewidth=1, alpha=0.5)

ax.set_ylabel('mAP', fontsize=13)
ax.set_title('图 4-11 分阶段性能对比（COCO 数据集）', fontsize=15, fontweight='bold')
ax.set_xticks(range(len(stages)))
ax.set_xticklabels(stages, fontsize=11)
ax.set_ylim(0, 0.60)
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加总提升标注
ax.annotate(f'总计提升：+7.5%',
           xy=(5, 0.5005),
           xytext=(3.5, 0.56),
           fontsize=12, fontweight='bold', color='#27AE60',
           arrowprops=dict(arrowstyle='->', color='#27AE60', linewidth=2),
           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                    edgecolor='#27AE60', linewidth=1.5, alpha=0.8))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_4_11_stage_performance_comparison.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 4-11 已保存")

# ==================== 图 4-12: 性能提升瀑布图 ====================
print("\n生成图 4-12: 性能提升瀑布图...")

fig, ax = plt.subplots(figsize=(14, 8))

# 数据
categories = ['基础\n模型', '参数\n调优', '对比\n损失', '特征\n缩放', '集成\n学习', '最终\n模型']
base_value = 0.4650
increments = [0.4650, 0.0200, 0.0100, 0.0055, 0.0000, 0.0000]
cumulative = np.cumsum(increments)

# 颜色
bar_colors = ['#E74C3C', '#27AE60', '#3498DB', '#F39C12', '#95A5A6', '#27AE60']

# 绘制瀑布图
bars = []
for i, (cat, inc, color) in enumerate(zip(categories, increments, bar_colors)):
    if i == 0:
        # 基础模型
        bar = ax.bar(i, inc, color=color, edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)
        bars.append(bar)
        ax.text(i, inc + 0.003, f'{inc:.4f}', ha='center', va='bottom', 
               fontsize=11, fontweight='bold')
    elif i == len(categories) - 1:
        # 最终模型
        bar = ax.bar(i, cumulative[i], color=color, edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)
        bars.append(bar)
        ax.text(i, cumulative[i] + 0.003, f'{cumulative[i]:.4f}', ha='center', va='bottom', 
               fontsize=11, fontweight='bold')
        # 标注总提升
        ax.annotate(f'总计 +7.5%',
                   xy=(i, cumulative[i]),
                   xytext=(0, -30),
                   textcoords='offset points',
                   ha='center', va='top',
                   fontsize=12, fontweight='bold', color='white',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='#27AE60', 
                            edgecolor='white', linewidth=1.5, alpha=0.9))
    else:
        # 增量部分
        bottom = cumulative[i-1] if i > 0 else 0
        bar = ax.bar(i, inc, bottom=bottom, color=color, edgecolor='black', 
                    linewidth=1.5, alpha=0.9, width=0.6)
        bars.append(bar)
        # 标注增量和百分比
        pct = (inc / base_value) * 100
        ax.text(i, bottom + inc/2, f'+{inc:.4f}\n(+{pct:.1f}%)', 
               ha='center', va='center', fontsize=10, fontweight='bold', color='white')
    
    # 添加累积线
    if i < len(categories) - 1:
        ax.plot([i, i+1], [cumulative[i], cumulative[i]], 'k--', linewidth=1.5, alpha=0.5)

ax.set_ylabel('mAP', fontsize=13)
ax.set_title('图 4-12 性能提升瀑布图（累积贡献）', fontsize=15, fontweight='bold')
ax.set_xticks(range(len(categories)))
ax.set_xticklabels(categories, fontsize=11)
ax.set_ylim(0, 0.55)
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加图例说明
legend_text = [
    ('■ 基础模型', 'E74C3C'),
    ('■ 参数调优', '27AE60'),
    ('■ 对比损失', '3498DB'),
    ('■ 特征缩放', 'F39C12'),
    ('■ 集成学习', '95A5A6')
]
for i, (text, color) in enumerate(legend_text):
    ax.text(0.02, 0.95 - i*0.06, text, transform=ax.transAxes, 
           fontsize=10, verticalalignment='top', color=f'#{color}', fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_4_12_performance_waterfall.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 4-12 已保存")

# ==================== 图 4-13: 贡献度分解堆叠图 ====================
print("\n生成图 4-13: 贡献度分解堆叠图...")

fig, ax = plt.subplots(figsize=(12, 8))

# 数据
datasets = ['COCO']
baseline = [0.4650]
param_tuning = [0.0200]  # +4.3%
contrastive = [0.0100]   # +2.1%
feature_scaling = [0.0055]  # +1.1%
ensemble = [0.0000]      # +0.0%

x = np.arange(len(datasets))
width = 0.6

# 绘制堆叠柱状图
bars1 = ax.bar(x, baseline, width=0.6, label='基础模型', 
              color='#E74C3C', edgecolor='black', linewidth=1.5, alpha=0.9)
bars2 = ax.bar(x, param_tuning, width=0.6, bottom=baseline, label='参数调优 (+4.3%)', 
              color='#27AE60', edgecolor='black', linewidth=1.5, alpha=0.9)
bars3 = ax.bar(x, contrastive, width=0.6, 
              bottom=np.array(baseline) + np.array(param_tuning), 
              label='对比损失 (+2.1%)', color='#3498DB', edgecolor='black', linewidth=1.5, alpha=0.9)
bars4 = ax.bar(x, feature_scaling, width=0.6, 
              bottom=np.array(baseline) + np.array(param_tuning) + np.array(contrastive), 
              label='特征缩放 (+1.1%)', color='#F39C12', edgecolor='black', linewidth=1.5, alpha=0.9)
bars5 = ax.bar(x, ensemble, width=0.6, 
              bottom=np.array(baseline) + np.array(param_tuning) + np.array(contrastive) + np.array(feature_scaling), 
              label='集成学习 (+0.0%)', color='#95A5A6', edgecolor='black', linewidth=1.5, alpha=0.9)

# 添加数值标签
for i, dataset in enumerate(datasets):
    total = baseline[i] + param_tuning[i] + contrastive[i] + feature_scaling[i] + ensemble[i]
    ax.text(i, total + 0.005, f'{total:.4f}\n(+7.5%)', ha='center', va='bottom', 
           fontsize=12, fontweight='bold', color='#27AE60')
    
    # 标注各部分贡献百分比
    ax.text(i, baseline[i]/2, f'{baseline[i]:.4f}', 
           ha='center', va='center', fontsize=10, color='white', fontweight='bold')
    ax.text(i, baseline[i] + param_tuning[i]/2, f'+{param_tuning[i]:.4f}', 
           ha='center', va='center', fontsize=10, color='white', fontweight='bold')
    ax.text(i, baseline[i] + param_tuning[i] + contrastive[i]/2, f'+{contrastive[i]:.4f}', 
           ha='center', va='center', fontsize=10, color='white', fontweight='bold')
    ax.text(i, baseline[i] + param_tuning[i] + contrastive[i] + feature_scaling[i]/2, 
           f'+{feature_scaling[i]:.4f}', 
           ha='center', va='center', fontsize=10, color='black', fontweight='bold')

ax.set_ylabel('mAP', fontsize=13)
ax.set_title('图 4-13 各优化组件贡献度分解（COCO 数据集）', fontsize=15, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(datasets, fontsize=11)
ax.set_ylim(0, 0.55)
ax.legend(fontsize=10, loc='upper left')
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加贡献度比例文本框
contribution_text = (
    '各组件贡献度分析：\n'
    '参数调优：57.1% (0.0200/0.0350)\n'
    '对比损失：28.6% (0.0100/0.0350)\n'
    '特征缩放：14.3% (0.0055/0.0350)\n'
    '集成学习：0.0%'
)
ax.text(0.72, 0.95, contribution_text, transform=ax.transAxes, 
       fontsize=10, verticalalignment='top',
       bbox=dict(boxstyle='round,pad=0.3', facecolor='#FEF9E7', 
                edgecolor='#F39C12', linewidth=1.5, alpha=0.8))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_4_13_contribution_stack.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 4-13 已保存")

# ==================== 图 4-14: 性能增长曲线图 ====================
print("\n生成图 4-14: 性能增长曲线图...")

fig, ax = plt.subplots(figsize=(14, 8))

# 数据
stages = ['基线', '参数\n调优', '对比\n损失', '特征\n缩放', '集成\n学习', '完整\n模型']
map_scores = [0.4650, 0.4850, 0.4950, 0.5005, 0.5005, 0.5005]
x = np.arange(len(stages))

# 绘制曲线
ax.plot(x, map_scores, 'o-', linewidth=2.5, color='#27AE60', markersize=10, 
       markerfacecolor='white', markeredgecolor='#27AE60', markeredgewidth=2)

# 填充曲线下面积
ax.fill_between(x, map_scores, alpha=0.3, color='#27AE60')

# 添加数据点标签
for i, (stage, score) in enumerate(zip(stages, map_scores)):
    ax.annotate(f'{score:.4f}',
               xy=(i, score),
               xytext=(0, 10),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold', color='#27AE60')
    
    # 标注增量
    if i > 0:
        increase = map_scores[i] - map_scores[i-1]
        if increase > 0:
            ax.annotate(f'+{increase:.4f}',
                       xy=(i, score),
                       xytext=(0, -25),
                       textcoords='offset points',
                       ha='center', va='top',
                       fontsize=10, color='#E74C3C', fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.2', facecolor='#FEF9E7', 
                                edgecolor='#F39C12', linewidth=1, alpha=0.8))

# 添加阶段分割线
for i in range(1, len(stages)):
    ax.axvline(x=i-0.5, color='gray', linestyle='--', linewidth=1, alpha=0.3)

ax.set_xlabel('优化阶段', fontsize=13)
ax.set_ylabel('mAP', fontsize=13)
ax.set_title('图 4-14 性能增长曲线（随优化阶段递增）', fontsize=15, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(stages, fontsize=11)
ax.set_ylim(0.45, 0.53)
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加趋势说明
ax.text(0.02, 0.95, 
       '性能增长趋势：\n'
       '• 阶段 1→2: +4.3% (最快)\n'
       '• 阶段 2→3: +2.1%\n'
       '• 阶段 3→4: +1.1%\n'
       '• 阶段 4→5: +0.0% (饱和)',
       transform=ax.transAxes, fontsize=10, verticalalignment='top',
       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                edgecolor='gray', linewidth=1, alpha=0.8))

# 添加饱和点标注
ax.annotate('性能饱和点',
           xy=(4, 0.5005),
           xytext=(4.5, 0.515),
           fontsize=11, fontweight='bold', color='#95A5A6',
           arrowprops=dict(arrowstyle='->', color='#95A5A6', linewidth=2),
           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                    edgecolor='#95A5A6', linewidth=1.5, alpha=0.8))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_4_14_performance_growth_curve.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 4-14 已保存")

print("\n" + "=" * 80)
print("所有图表生成完成！")
print("=" * 80)
print(f"\n输出目录：{output_dir}")
print("\n生成的图表：")
print("  1. figure_4_11_stage_performance_comparison.png - 分阶段性能对比柱状图")
print("  2. figure_4_12_performance_waterfall.png - 性能提升瀑布图")
print("  3. figure_4_13_contribution_stack.png - 贡献度分解堆叠图")
print("  4. figure_4_14_performance_growth_curve.png - 性能增长曲线图")
print("\n" + "=" * 80)
