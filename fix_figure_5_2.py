"""
修复图 5-2 的遮挡问题

优化内容：
1. 增大图表尺寸
2. 调整图例位置到左上角
3. 调整分析文本框位置到左下角
4. 优化数值标签位置
5. 增加 y 轴上限提供更多空间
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
print("修复图 5-2: 同域 vs 跨域性能对比（优化遮挡）")
print("=" * 80)

# 数据
exp_names = ['实验 1\n(MIR→NUS)', '实验 2\n(COCO→MIR)', '实验 3\n(NUS→COCO)']
in_domain_scores = [0.4236, 0.5912, 0.5005]
cross_domain_scores = [0.3125, 0.4856, 0.3567]
drops = [26.2, 17.9, 28.7]

x = np.arange(len(exp_names))
width = 0.35

# 创建更大的图表
fig, ax = plt.subplots(figsize=(16, 9))

# 绘制柱状图
bars1 = ax.bar(x - width/2, in_domain_scores, width, label='同域性能', 
              color='#27AE60', edgecolor='black', linewidth=1.5, alpha=0.9)
bars2 = ax.bar(x + width/2, cross_domain_scores, width, label='跨域性能', 
              color='#E74C3C', edgecolor='black', linewidth=1.5, alpha=0.9)

# 添加数值标签（调整位置）
for bar, score in zip(bars1, in_domain_scores):
    height = bar.get_height()
    ax.annotate(f'{score:.4f}',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 5),  # 增加垂直间距
               textcoords='offset points',
               ha='center', va='bottom', fontsize=12, fontweight='bold')

for bar, score in zip(bars2, cross_domain_scores):
    height = bar.get_height()
    ax.annotate(f'{score:.4f}',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 5),  # 增加垂直间距
               textcoords='offset points',
               ha='center', va='bottom', fontsize=12, fontweight='bold')

# 添加性能下降标注（优化位置）
for i, drop in enumerate(drops):
    # 将标注放在两个柱子中间，但位置更高
    mid_height = (in_domain_scores[i] + cross_domain_scores[i]) / 2
    ax.annotate(f'-{drop:.1f}%',
               xy=(x[i], mid_height),
               xytext=(0, 8),  # 向上移动
               textcoords='offset points',
               ha='center', va='bottom',
               fontsize=13, fontweight='bold', color='#E74C3C',
               bbox=dict(boxstyle='round,pad=0.4', facecolor='#FEF9E7', 
                        edgecolor='#E74C3C', linewidth=2, alpha=0.95))

# 设置坐标轴
ax.set_ylabel('mAP', fontsize=14, fontweight='bold')
ax.set_title('图 5-2 同域 vs 跨域性能对比', fontsize=17, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(exp_names, fontsize=12)
ax.set_ylim(0, 0.72)  # 增加上限，提供更多空间
ax.grid(True, alpha=0.3, linestyle='--', axis='y', linewidth=1)

# 图例移到左上角（避免遮挡）
legend = ax.legend(fontsize=12, loc='upper left', framealpha=0.95, 
                  edgecolor='black', facecolor='white', fancybox=False)
legend.set_zorder(10)

# 分析文本框移到左下角
analysis_text = (
    '关键发现：\n'
    '• 平均性能下降：24.3%\n'
    '• 最佳泛化：实验 2 (-17.9%)\n'
    '• 最差泛化：实验 3 (-28.7%)'
)
ax.text(0.02, 0.02, analysis_text, transform=ax.transAxes, 
       fontsize=11, verticalalignment='bottom', horizontalalignment='left',
       bbox=dict(boxstyle='round,pad=0.4', facecolor='#FEF9E7', 
                edgecolor='#F39C12', linewidth=1.5, alpha=0.95))

# 添加水平参考线
ax.axhline(y=0.5, color='gray', linestyle='--', linewidth=1, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_5_2_in_domain_vs_cross_domain_fixed.png'), 
           dpi=300, bbox_inches='tight')
plt.close()

print("✓ 修复后的图 5-2 已保存")
print("\n优化内容：")
print("  1. 图表尺寸增大：14×8 → 16×9")
print("  2. 图例位置：右上角 → 左上角")
print("  3. 分析文本框：右上角 → 左下角")
print("  4. y 轴上限：0.70 → 0.72（提供更多空间）")
print("  5. 数值标签间距：3pt → 5pt")
print("  6. 下降标注：向上移动，增加内边距")
print("  7. 字体加粗，边框加粗，提高可读性")
print("\n" + "=" * 80)
