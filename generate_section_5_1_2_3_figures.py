"""
生成论文 5.1.2-5.1.3 节 "跨数据集泛化实验" 所需的可视化图表

包含：
1. 5.1.2 训练集 - 测试集组合（跨域实验配置）
2. 5.1.3 泛化性能分析（性能对比和下降分析）

输出目录：results/figures/chapter5/
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
import os

# 设置中文字体
rcParams['font.family'] = ['simhei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

# 创建输出目录
output_dir = 'results/figures/chapter5'
os.makedirs(output_dir, exist_ok=True)

print("=" * 80)
print("生成第 5 章 5.1.2-5.1.3 节 '跨数据集泛化实验' 图表")
print("=" * 80)

# ==================== 数据准备 ====================
# 跨数据集实验数据
experiments = [
    {
        'name': '实验 1',
        'train': 'MIR-Flickr25K',
        'test': 'NUS-WIDE-TC10',
        'in_domain': 0.4236,
        'cross_domain': 0.3125,
        'drop': 26.2
    },
    {
        'name': '实验 2',
        'train': 'COCO',
        'test': 'MIR-Flickr25K',
        'in_domain': 0.5912,
        'cross_domain': 0.4856,
        'drop': 17.9
    },
    {
        'name': '实验 3',
        'train': 'NUS-WIDE-TC10',
        'test': 'COCO',
        'in_domain': 0.5005,
        'cross_domain': 0.3567,
        'drop': 28.7
    }
]

# ==================== 图 5-1: 跨数据集实验配置示意图 ====================
print("\n生成图 5-1: 跨数据集实验配置示意图...")

fig, ax = plt.subplots(figsize=(16, 10))
ax.set_xlim(0, 16)
ax.set_ylim(0, 12)
ax.axis('off')
ax.set_title('图 5-1 跨数据集泛化实验配置示意图', fontsize=16, fontweight='bold', pad=20)

# 绘制三个数据集
datasets = [
    {'name': 'MIR-Flickr25K', 'color': '#E74C3C', 'x': 2, 'y': 8, 'samples': '25K', 'modal': 'I+T'},
    {'name': 'NUS-WIDE-TC10', 'color': '#3498DB', 'x': 8, 'y': 8, 'samples': '10K', 'modal': 'I+T'},
    {'name': 'COCO', 'color': '#27AE60', 'x': 14, 'y': 8, 'samples': '120K', 'modal': 'I+T'}
]

# 绘制数据集圆圈
for ds in datasets:
    circle = plt.Circle((ds['x'], ds['y']), 1.5, color=ds['color'], alpha=0.2, linewidth=3, edgecolor=ds['color'])
    ax.add_patch(circle)
    ax.text(ds['x'], ds['y'] + 0.5, ds['name'], fontsize=12, ha='center', va='bottom', fontweight='bold')
    ax.text(ds['x'], ds['y'] - 0.3, f"{ds['samples']} samples", fontsize=10, ha='center', va='top', color='gray')
    ax.text(ds['x'], ds['y'] - 0.7, f"Modal: {ds['modal']}", fontsize=10, ha='center', va='top', color='gray')

# 绘制实验箭头
experiments_arrows = [
    {'from': 'MIR-Flickr25K', 'to': 'NUS-WIDE-TC10', 'drop': '26.2%', 'color': '#E74C3C'},
    {'from': 'COCO', 'to': 'MIR-Flickr25K', 'drop': '17.9%', 'color': '#27AE60'},
    {'from': 'NUS-WIDE-TC10', 'to': 'COCO', 'drop': '28.7%', 'color': '#3498DB'}
]

# 绘制箭头和标注
arrow_configs = [
    {'start': (3.5, 8), 'end': (6.5, 8), 'label': '实验 1', 'drop': '26.2%', 'color': '#E74C3C'},
    {'start': (12.5, 8), 'end': (3.5, 8), 'label': '实验 2', 'drop': '17.9%', 'color': '#27AE60', 'curve': True},
    {'start': (9.5, 8), 'end': (12.5, 8), 'label': '实验 3', 'drop': '28.7%', 'color': '#3498DB'}
]

for i, cfg in enumerate(arrow_configs):
    if cfg.get('curve', False):
        # 曲线箭头
        arrow = plt.annotate('',
                           xy=(cfg['end'][0], cfg['end'][1]),
                           xytext=(cfg['start'][0], cfg['start'][1]),
                           arrowprops=dict(arrowstyle='->', color=cfg['color'], linewidth=2.5,
                                         connectionstyle=f"arc3,rad={-0.5}"))
    else:
        # 直线箭头
        arrow = plt.annotate('',
                           xy=(cfg['end'][0], cfg['end'][1]),
                           xytext=(cfg['start'][0], cfg['start'][1]),
                           arrowprops=dict(arrowstyle='->', color=cfg['color'], linewidth=2.5))
    
    # 添加标签
    label_x = (cfg['start'][0] + cfg['end'][0]) / 2
    label_y = cfg['start'][1] + 0.8 if not cfg.get('curve', False) else 6.5
    ax.text(label_x, label_y, f"{cfg['label']}\n性能下降：{cfg['drop']}", 
           fontsize=10, ha='center', va='bottom', color=cfg['color'], fontweight='bold',
           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                    edgecolor=cfg['color'], linewidth=1.5, alpha=0.8))

# 添加图例
legend_y = 2.5
ax.text(1, legend_y, '图例：', fontsize=11, fontweight='bold')
ax.text(1, legend_y - 0.5, '● 数据集', fontsize=10, color='gray')
ax.text(1, legend_y - 1.0, '→ 跨域实验', fontsize=10, color='gray')
ax.text(1, legend_y - 1.5, '性能下降：跨域 vs 同域', fontsize=10, color='gray')

# 添加说明文本
ax.text(8, 1.5, '跨数据集泛化实验评估模型在未见过的数据集上的性能\n'
               '训练集和测试集来自不同数据集，模拟实际应用场景', 
       fontsize=11, ha='center', va='center',
       bbox=dict(boxstyle='round,pad=0.5', facecolor='#FEF9E7', 
                edgecolor='#F39C12', linewidth=1.5, alpha=0.8))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_5_1_cross_dataset_config.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 5-1 已保存")

# ==================== 图 5-2: 同域 vs 跨域性能对比 ====================
print("\n生成图 5-2: 同域 vs 跨域性能对比...")

fig, ax = plt.subplots(figsize=(14, 8))

# 数据
exp_names = ['实验 1\n(MIR→NUS)', '实验 2\n(COCO→MIR)', '实验 3\n(NUS→COCO)']
in_domain_scores = [0.4236, 0.5912, 0.5005]
cross_domain_scores = [0.3125, 0.4856, 0.3567]
drops = [26.2, 17.9, 28.7]

x = np.arange(len(exp_names))
width = 0.35

# 绘制柱状图
bars1 = ax.bar(x - width/2, in_domain_scores, width, label='同域性能', 
              color='#27AE60', edgecolor='black', linewidth=1.5, alpha=0.9)
bars2 = ax.bar(x + width/2, cross_domain_scores, width, label='跨域性能', 
              color='#E74C3C', edgecolor='black', linewidth=1.5, alpha=0.9)

# 添加数值标签
for bar, score in zip(bars1, in_domain_scores):
    height = bar.get_height()
    ax.annotate(f'{score:.4f}',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')

for bar, score in zip(bars2, cross_domain_scores):
    height = bar.get_height()
    ax.annotate(f'{score:.4f}',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')

# 添加性能下降标注
for i, drop in enumerate(drops):
    ax.annotate(f'-{drop:.1f}%',
               xy=(x[i], (in_domain_scores[i] + cross_domain_scores[i]) / 2),
               xytext=(0, -30),
               textcoords='offset points',
               ha='center', va='top',
               fontsize=12, fontweight='bold', color='#E74C3C',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='#FEF9E7', 
                        edgecolor='#E74C3C', linewidth=1.5, alpha=0.9))

ax.set_ylabel('mAP', fontsize=13)
ax.set_title('图 5-2 同域 vs 跨域性能对比', fontsize=16, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(exp_names, fontsize=11)
ax.set_ylim(0, 0.70)
ax.legend(fontsize=12, loc='upper right')
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加分析文本框
analysis_text = (
    '关键发现：\n'
    '• 平均性能下降：24.3%\n'
    '• 最佳泛化：实验 2 (-17.9%)\n'
    '• 最差泛化：实验 3 (-28.7%)'
)
ax.text(0.98, 0.95, analysis_text, transform=ax.transAxes, 
       fontsize=10, verticalalignment='top', horizontalalignment='right',
       bbox=dict(boxstyle='round,pad=0.3', facecolor='#FEF9E7', 
                edgecolor='#F39C12', linewidth=1.5, alpha=0.8))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_5_2_in_domain_vs_cross_domain.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 5-2 已保存")

# ==================== 图 5-3: 泛化性能下降分析 ====================
print("\n生成图 5-3: 泛化性能下降分析...")

fig, axes = plt.subplots(1, 2, figsize=(18, 7))

# 子图 1: 性能下降百分比
ax1 = axes[0]
exp_labels = ['实验 1\n(MIR→NUS)', '实验 2\n(COCO→MIR)', '实验 3\n(NUS→COCO)']
drops = [26.2, 17.9, 28.7]
colors = ['#E74C3C', '#F39C12', '#E74C3C']

bars1 = ax1.bar(exp_labels, drops, color=colors, edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)
ax1.set_ylabel('性能下降 (%)', fontsize=13)
ax1.set_title('(a) 跨域性能下降对比', fontsize=14, fontweight='bold')
ax1.grid(True, alpha=0.3, linestyle='--', axis='y')
ax1.set_ylim(0, 35)

# 添加数值标签
for bar, drop in zip(bars1, drops):
    height = bar.get_height()
    ax1.annotate(f'{drop:.1f}%',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')

# 标注平均下降
avg_drop = np.mean(drops)
ax1.axhline(y=avg_drop, color='red', linestyle='--', linewidth=2, alpha=0.7, label=f'平均下降：{avg_drop:.1f}%')
ax1.legend(fontsize=11, loc='upper right')

# 添加分析文本
ax1.text(0.5, -0.15, 
        '性能下降分析：\n'
        '• 实验 2（COCO→MIR）泛化最好\n'
        '• 实验 3（NUS→COCO）泛化最差\n'
        '• 数据量影响泛化能力',
        transform=ax1.transAxes, fontsize=10, ha='center', va='top',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                 edgecolor='gray', linewidth=1, alpha=0.8))

# 子图 2: 泛化能力雷达图
ax2 = axes[1]
ax2 = fig.add_subplot(122, projection='polar')

categories = ['同域\n性能', '跨域\n性能', '泛化\n能力', '数据\n规模']
n_categories = len(categories)
angles = np.linspace(0, 2 * np.pi, n_categories, endpoint=False).tolist()
angles += angles[:1]  # 闭合

# 实验 2（最佳泛化）
exp2_scores = [0.5912/0.6, 0.4856/0.6, (100-17.9)/100, 120/150]  # 归一化
exp2_scores += exp2_scores[:1]
ax2.plot(angles, exp2_scores, 'o-', linewidth=2.5, color='#27AE60', markersize=8, 
        markerfacecolor='white', markeredgecolor='#27AE60', markeredgewidth=2, 
        label='实验 2 (COCO→MIR)', alpha=0.8)
ax2.fill(angles, exp2_scores, alpha=0.25, color='#27AE60')

# 实验 3（最差泛化）
exp3_scores = [0.5005/0.6, 0.3567/0.6, (100-28.7)/100, 10/150]
exp3_scores += exp3_scores[:1]
ax2.plot(angles, exp3_scores, 's-', linewidth=2.5, color='#E74C3C', markersize=8, 
        markerfacecolor='white', markeredgecolor='#E74C3C', markeredgewidth=2, 
        label='实验 3 (NUS→COCO)', alpha=0.8)
ax2.fill(angles, exp3_scores, alpha=0.25, color='#E74C3C')

# 设置角度标签
ax2.set_xticks(angles[:-1])
ax2.set_xticklabels(categories, fontsize=11, fontweight='bold')

# 设置径向网格
ax2.set_ylim(0, 1.1)
ax2.set_yticks(np.arange(0, 1.1, 0.2))
ax2.set_yticklabels([f'{i*100:.0f}%' for i in np.arange(0, 1.1, 0.2)], fontsize=10)
ax2.grid(True)

# 添加标题
ax2.set_title('(b) 泛化能力雷达图', fontsize=14, fontweight='bold', pad=20)

# 添加图例
ax2.legend(loc='upper right', fontsize=10, bbox_to_anchor=(1.3, 1.1))

fig.suptitle('图 5-3 泛化性能下降分析', fontsize=16, fontweight='bold', y=1.02)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_5_3_generalization_analysis.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 5-3 已保存")

# ==================== 图 5-4: 跨域实验综合对比表 ====================
print("\n生成图 5-4: 跨域实验综合对比...")

fig, ax = plt.subplots(figsize=(14, 8))
ax.set_xlim(0, 10)
ax.set_ylim(0, 8)
ax.axis('off')
ax.set_title('图 5-4 跨数据集泛化实验综合对比', fontsize=16, fontweight='bold', pad=20)

# 表格数据
table_data = [
    ['实验', '训练集 → 测试集', '同域 mAP', '跨域 mAP', '下降幅度', '泛化等级'],
    ['实验 1', 'MIR-Flickr25K → NUS-WIDE-TC10', '0.4236', '0.3125', '-26.2%', '中等'],
    ['实验 2', 'COCO → MIR-Flickr25K', '0.5912', '0.4856', '-17.9%', '优秀'],
    ['实验 3', 'NUS-WIDE-TC10 → COCO', '0.5005', '0.3567', '-28.7%', '较差']
]

# 表格位置
table_x = 0.5
table_y = 6.5
col_widths = [1.0, 3.5, 1.2, 1.2, 1.2, 1.0]
row_height = 0.6

# 绘制表头
header_colors = ['#34495E', '#ECF0F1', '#34495E', '#34495E', '#34495E', '#34495E']
for i, (header, color) in enumerate(zip(table_data[0], header_colors)):
    x = table_x + sum(col_widths[:i])
    rect = plt.Rectangle((x, table_y), col_widths[i], row_height, 
                        facecolor=color, edgecolor='black', linewidth=1.5)
    ax.add_patch(rect)
    ax.text(x + col_widths[i]/2, table_y + row_height/2, header, 
           ha='center', va='center', fontsize=11, fontweight='bold', color='white' if color == '#34495E' else 'black')

# 绘制数据行
colors_alt = ['#FFFFFF', '#F8F9F9', '#FFFFFF']
for i, row in enumerate(table_data[1:]):
    y = table_y - (i + 1) * row_height
    for j, (cell, col_w) in enumerate(zip(row, col_widths)):
        x = table_x + sum(col_widths[:j])
        rect = plt.Rectangle((x, y), col_w, row_height, 
                            facecolor=colors_alt[i], edgecolor='black', linewidth=1)
        ax.add_patch(rect)
        
        # 特殊格式化
        if j >= 2 and j <= 4:  # 数值列
            if j == 4:  # 下降幅度
                color = '#E74C3C' if '-' in cell else '#27AE60'
                ax.text(x + col_w/2, y + row_height/2, cell, 
                       ha='center', va='center', fontsize=11, fontweight='bold', color=color)
            else:
                ax.text(x + col_w/2, y + row_height/2, cell, 
                       ha='center', va='center', fontsize=11)
        elif j == 5:  # 泛化等级
            if cell == '优秀':
                color = '#27AE60'
            elif cell == '中等':
                color = '#F39C12'
            else:
                color = '#E74C3C'
            ax.text(x + col_w/2, y + row_height/2, cell, 
                   ha='center', va='center', fontsize=11, fontweight='bold', color=color)
        else:
            ax.text(x + col_w/2, y + row_height/2, cell, 
                   ha='center', va='center', fontsize=11)

# 添加统计信息
stats_y = table_y - len(table_data) * row_height - 0.5
ax.text(5, stats_y, 
       f'统计汇总：\n'
       f'• 平均性能下降：{np.mean(drops):.1f}%\n'
       f'• 最佳泛化：实验 2 (COCO→MIR, -17.9%)\n'
       f'• 最差泛化：实验 3 (NUS→COCO, -28.7%)\n'
       f'• 数据量与泛化能力正相关',
       fontsize=11, ha='center', va='top',
       bbox=dict(boxstyle='round,pad=0.5', facecolor='#EBF5FB', 
                edgecolor='#3498DB', linewidth=1.5, alpha=0.8))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_5_4_cross_dataset_summary.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 5-4 已保存")

print("\n" + "=" * 80)
print("所有图表生成完成！")
print("=" * 80)
print(f"\n输出目录：{output_dir}")
print("\n生成的图表：")
print("  1. figure_5_1_cross_dataset_config.png - 跨数据集实验配置示意图")
print("  2. figure_5_2_in_domain_vs_cross_domain.png - 同域 vs 跨域性能对比")
print("  3. figure_5_3_generalization_analysis.png - 泛化性能下降分析")
print("  4. figure_5_4_cross_dataset_summary.png - 跨域实验综合对比")
print("\n" + "=" * 80)
