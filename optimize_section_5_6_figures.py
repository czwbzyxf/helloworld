"""
优化第 5 章 5.6 节 "改进效果验证" 的可视化图表

优化内容：
1. 解决所有遮挡问题
2. 丰富图表形式（添加子图、组合图等）
3. 优化布局和配色
4. 增加可视化元素（箭头、标注、图例等）
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.patches import Rectangle
import os

# 设置中文字体
rcParams['font.family'] = ['simhei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

# 创建输出目录
output_dir = 'results/figures/chapter5'
os.makedirs(output_dir, exist_ok=True)

print("=" * 80)
print("优化第 5 章 5.6 节 '改进效果验证' 图表")
print("=" * 80)

# ==================== 优化图 5-5: 域间隙鲁棒性提升（组合图） ====================
print("\n优化图 5-5: 域间隙鲁棒性提升...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))

# 数据
configs = ['基线\n(无域适应)', '+ MMD\n最小化', '+ CORAL\n对齐', '+ 对抗\n域适应', '完整\n域适应']
cross_domain_map = [0.3125, 0.3356, 0.3425, 0.3512, 0.3625]
drops = [26.2, 20.8, 19.1, 17.1, 14.4]
robustness = [73.8, 79.2, 80.9, 82.9, 85.6]

x = np.arange(len(configs))
width = 0.5

# 子图 1: 跨域 mAP 对比
colors = ['#E74C3C', '#E67E22', '#F39C12', '#F1C40F', '#27AE60']
bars1 = ax1.bar(x, cross_domain_map, color=colors, edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)

# 添加数值标签（优化位置）
for i, (bar, cmap) in enumerate(zip(bars1, cross_domain_map)):
    height = bar.get_height()
    ax1.annotate(f'{cmap:.4f}',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 8),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    # 添加性能下降标注（放在柱子内部底部）
    ax1.annotate(f'-{drops[i]:.1f}%',
               xy=(bar.get_x() + bar.get_width() / 2, height * 0.3),
               ha='center', va='center',
               fontsize=10, fontweight='bold', color='white',
               bbox=dict(boxstyle='round,pad=0.2', facecolor='#E74C3C', 
                        edgecolor='white', linewidth=1, alpha=0.9))

ax1.set_ylabel('跨域 mAP', fontsize=13, fontweight='bold')
ax1.set_title('(a) 跨域性能对比', fontsize=14, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(configs, fontsize=11)
ax1.set_ylim(0, 0.45)
ax1.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加提升箭头
for i in range(1, len(configs)):
    ax1.annotate('',
               xy=(i, cross_domain_map[i]),
               xytext=(i-1, cross_domain_map[i-1]),
               arrowprops=dict(arrowstyle='->', color='#27AE60', linewidth=2))

# 子图 2: 鲁棒性提升曲线
ax2.plot(x, robustness, 'o-', linewidth=3, color='#27AE60', markersize=10, 
        markerfacecolor='white', markeredgecolor='#27AE60', markeredgewidth=2)
ax2.fill_between(x, robustness, alpha=0.3, color='#27AE60')

# 添加数据点标签
for i, rob in enumerate(robustness):
    ax2.annotate(f'{rob:.1f}%',
               xy=(i, rob),
               xytext=(0, 10),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=12, fontweight='bold', color='#27AE60')
    
    # 标注提升幅度
    if i > 0:
        imp = robustness[i] - robustness[i-1]
        ax2.annotate(f'+{imp:.1f}%',
                   xy=(i, rob),
                   xytext=(0, -25),
                   textcoords='offset points',
                   ha='center', va='top',
                   fontsize=10, color='#E74C3C', fontweight='bold')

ax2.set_xlabel('配置', fontsize=13, fontweight='bold')
ax2.set_ylabel('鲁棒性 RR (%)', fontsize=13, fontweight='bold')
ax2.set_title('(b) 鲁棒性提升趋势', fontsize=14, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(configs, fontsize=11)
ax2.set_ylim(0, 100)
ax2.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加最终提升标注（移到左上角）
ax2.annotate(f'总计提升：+11.8%\n(73.8% → 85.6%)',
           xy=(4, 85.6),
           xytext=(0.5, 92),
           fontsize=11, fontweight='bold', color='#27AE60',
           arrowprops=dict(arrowstyle='->', color='#27AE60', linewidth=2),
           bbox=dict(boxstyle='round,pad=0.4', facecolor='white', 
                    edgecolor='#27AE60', linewidth=1.5, alpha=0.95))

fig.suptitle('图 5-5 域间隙鲁棒性提升（MIR→NUS 跨域实验）', fontsize=17, fontweight='bold', y=0.98)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_5_5_domain_gap_robustness_improvement_optimized.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 优化后的图 5-5 已保存")

# ==================== 优化图 5-6: 比特损失鲁棒性提升（分组柱状图 + 折线图） ====================
print("\n优化图 5-6: 比特损失鲁棒性提升...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))

# 数据
ecc_configs = ['无编码\n(32 bits)', 'BHC 编码\n(63 bits)', 'RS 编码\n(64 bits)', 'LDPC 编码\n(64 bits)']
map_scores = [0.4605, 0.4756, 0.4805, 0.4856]
rr_scores = [92.0, 95.0, 96.0, 97.0]
improvements = [0, 3.0, 4.0, 5.0]

x = np.arange(len(ecc_configs))

# 子图 1: mAP 对比（堆叠柱状图形式）
width = 0.6
colors = ['#E74C3C', '#F39C12', '#3498DB', '#27AE60']
bars = ax1.bar(x, map_scores, color=colors, edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)

# 添加数值标签（优化位置，避免遮挡）
for i, (bar, mAP, rr, imp) in enumerate(zip(bars, map_scores, rr_scores, improvements)):
    height = bar.get_height()
    # mAP 标注在顶部上方
    ax1.annotate(f'{mAP:.4f}',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 10),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    # RR 和提升标注在柱子内部（分两行）
    if imp > 0:
        ax1.annotate(f'RR:{rr:.1f}%',
                   xy=(bar.get_x() + bar.get_width() / 2, height * 0.6),
                   ha='center', va='center',
                   fontsize=11, fontweight='bold', color='white')
        ax1.annotate(f'+{imp:.1f}%',
                   xy=(bar.get_x() + bar.get_width() / 2, height * 0.35),
                   ha='center', va='center',
                   fontsize=11, fontweight='bold', color='white')
    else:
        ax1.annotate(f'RR:{rr:.1f}%',
                   xy=(bar.get_x() + bar.get_width() / 2, height * 0.5),
                   ha='center', va='center',
                   fontsize=11, fontweight='bold', color='white')

ax1.set_ylabel('mAP (比特翻转 p=0.05)', fontsize=13, fontweight='bold')
ax1.set_title('(a) 编码方案 mAP 对比', fontsize=14, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(ecc_configs, fontsize=11)
ax1.set_ylim(0, 0.55)
ax1.grid(True, alpha=0.3, linestyle='--', axis='y')

# 子图 2: RR 提升曲线
ax2.plot(x, rr_scores, 's-', linewidth=3, color='#27AE60', markersize=12, 
        markerfacecolor='white', markeredgecolor='#27AE60', markeredgewidth=2)
ax2.fill_between(x, rr_scores, alpha=0.3, color='#27AE60')

# 添加数据点标签
for i, rr in enumerate(rr_scores):
    ax2.annotate(f'{rr:.1f}%',
               xy=(i, rr),
               xytext=(0, 10),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=12, fontweight='bold', color='#27AE60')
    
    # 标注提升幅度
    if i > 0:
        imp = improvements[i]
        ax2.annotate(f'+{imp:.1f}%',
                   xy=(i, rr),
                   xytext=(0, -25),
                   textcoords='offset points',
                   ha='center', va='top',
                   fontsize=10, color='#E74C3C', fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.2', facecolor='#FEF9E7', 
                            edgecolor='#F39C12', linewidth=1, alpha=0.9))

ax2.set_xlabel('编码方案', fontsize=13, fontweight='bold')
ax2.set_ylabel('鲁棒性 RR (%)', fontsize=13, fontweight='bold')
ax2.set_title('(b) 鲁棒性提升趋势', fontsize=14, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(ecc_configs, fontsize=11)
ax2.set_ylim(0, 100)
ax2.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加最佳方案标注（移到左上角）
ax2.annotate('最佳方案：LDPC\n+5.0% 提升',
           xy=(3, 97.0),
           xytext=(0.5, 88),
           fontsize=11, fontweight='bold', color='#27AE60',
           arrowprops=dict(arrowstyle='->', color='#27AE60', linewidth=2),
           bbox=dict(boxstyle='round,pad=0.4', facecolor='white', 
                    edgecolor='#27AE60', linewidth=1.5, alpha=0.95))

fig.suptitle('图 5-6 比特损失鲁棒性提升（误差校正编码对比）', fontsize=17, fontweight='bold', y=0.98)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_5_6_bit_loss_robustness_improvement_optimized.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 优化后的图 5-6 已保存")

# ==================== 优化图 5-7: 特征 shift 鲁棒性提升（柱状图 + 折线组合） ====================
print("\n优化图 5-7: 特征 shift 鲁棒性提升...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))

# 数据
feature_configs = ['基线', '+ 特征\n缩放', '+ 域不变\n特征', '完整\n改进']
cross_domain_map = [0.3567, 0.3756, 0.3925, 0.4056]
rr_scores = [71.3, 75.1, 78.5, 81.1]
improvements = [0, 5.3, 10.1, 13.7]

x = np.arange(len(feature_configs))

# 子图 1: 跨域 mAP 对比
colors = ['#E74C3C', '#F39C12', '#3498DB', '#27AE60']
bars = ax1.bar(x, cross_domain_map, color=colors, edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)

# 添加数值标签
for i, (bar, cmap, rr, imp) in enumerate(zip(bars, cross_domain_map, rr_scores, improvements)):
    height = bar.get_height()
    # mAP 标注在顶部上方
    ax1.annotate(f'{cmap:.4f}',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 10),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    # RR 标注在柱子内部
    ax1.annotate(f'RR:{rr:.1f}%',
               xy=(bar.get_x() + bar.get_width() / 2, height * 0.5),
               ha='center', va='center',
               fontsize=11, fontweight='bold', color='white')
    
    # 提升幅度标注在底部
    if imp > 0:
        ax1.annotate(f'+{imp:.1f}%',
                   xy=(bar.get_x() + bar.get_width() / 2, height * 0.2),
                   ha='center', va='center',
                   fontsize=10, fontweight='bold', color='white')

ax1.set_ylabel('跨域 mAP (NUS→COCO)', fontsize=13, fontweight='bold')
ax1.set_title('(a) 跨域性能对比', fontsize=14, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(feature_configs, fontsize=11)
ax1.set_ylim(0, 0.50)
ax1.grid(True, alpha=0.3, linestyle='--', axis='y')

# 子图 2: 鲁棒性提升曲线
ax2.plot(x, rr_scores, '^-', linewidth=3, color='#3498DB', markersize=12, 
        markerfacecolor='white', markeredgecolor='#3498DB', markeredgewidth=2)
ax2.fill_between(x, rr_scores, alpha=0.3, color='#3498DB')

# 添加数据点标签
for i, rr in enumerate(rr_scores):
    ax2.annotate(f'{rr:.1f}%',
               xy=(i, rr),
               xytext=(0, 10),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=12, fontweight='bold', color='#3498DB')
    
    # 标注提升幅度
    if i > 0:
        imp = rr_scores[i] - rr_scores[i-1]
        ax2.annotate(f'+{imp:.1f}%',
                   xy=(i, rr),
                   xytext=(0, -25),
                   textcoords='offset points',
                   ha='center', va='top',
                   fontsize=10, color='#E74C3C', fontweight='bold')

ax2.set_xlabel('配置', fontsize=13, fontweight='bold')
ax2.set_ylabel('鲁棒性 RR (%)', fontsize=13, fontweight='bold')
ax2.set_title('(b) 鲁棒性提升趋势', fontsize=14, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(feature_configs, fontsize=11)
ax2.set_ylim(0, 100)
ax2.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加最终提升标注（移到左上角）
ax2.annotate(f'总计提升：+9.8%\n(71.3% → 81.1%)',
           xy=(3, 81.1),
           xytext=(0.5, 90),
           fontsize=11, fontweight='bold', color='#3498DB',
           arrowprops=dict(arrowstyle='->', color='#3498DB', linewidth=2),
           bbox=dict(boxstyle='round,pad=0.4', facecolor='white', 
                    edgecolor='#3498DB', linewidth=1.5, alpha=0.95))

fig.suptitle('图 5-7 特征 shift 鲁棒性提升', fontsize=17, fontweight='bold', y=0.98)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_5_7_feature_shift_robustness_improvement_optimized.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 优化后的图 5-7 已保存")

# ==================== 优化图 5-8: 综合改进效果雷达图（添加对比子图） ====================
print("\n优化图 5-8: 综合改进效果雷达图...")

fig = plt.figure(figsize=(16, 8))

# 子图 1: 雷达图（左侧）
ax1 = fig.add_subplot(121, projection='polar')

# 评估维度
categories = ['域间隙\n鲁棒性', '比特损失\n鲁棒性', '特征 shift\n鲁棒性', '平均\n鲁棒性']
n_categories = len(categories)

# 数据
before_scores = [73.8, 92.0, 71.3, 79.0]
after_scores = [85.6, 97.0, 81.1, 87.9]

angles = np.linspace(0, 2 * np.pi, n_categories, endpoint=False).tolist()
angles += angles[:1]

# 改进前
before_scores_plot = before_scores + [before_scores[0]]
ax1.plot(angles, before_scores_plot, 'o-', linewidth=2.5, color='#E74C3C', markersize=10, 
        markerfacecolor='white', markeredgecolor='#E74C3C', markeredgewidth=2, 
        label='改进前', alpha=0.8, linestyle='--')
ax1.fill(angles, before_scores_plot, alpha=0.15, color='#E74C3C')

# 改进后
after_scores_plot = after_scores + [after_scores[0]]
ax1.plot(angles, after_scores_plot, 's-', linewidth=2.5, color='#27AE60', markersize=10, 
        markerfacecolor='white', markeredgecolor='#27AE60', markeredgewidth=2, 
        label='改进后', alpha=0.8)
ax1.fill(angles, after_scores_plot, alpha=0.25, color='#27AE60')

# 设置
ax1.set_xticks(angles[:-1])
ax1.set_xticklabels(categories, fontsize=11, fontweight='bold')
ax1.set_ylim(0, 100)
ax1.set_yticks(np.arange(0, 101, 20))
ax1.set_yticklabels([f'{i}%' for i in np.arange(0, 101, 20)], fontsize=10)
ax1.grid(True)
ax1.set_title('雷达图对比', fontsize=14, fontweight='bold', pad=20)
ax1.legend(loc='upper right', fontsize=11, bbox_to_anchor=(1.3, 1.1))

# 子图 2: 柱状对比图（右侧）
ax2 = fig.add_subplot(122)

x = np.arange(len(categories))
width = 0.35

bars1 = ax2.bar(x - width/2, before_scores, width, label='改进前', 
               color='#E74C3C', edgecolor='black', linewidth=1.5, alpha=0.9)
bars2 = ax2.bar(x + width/2, after_scores, width, label='改进后', 
               color='#27AE60', edgecolor='black', linewidth=1.5, alpha=0.9)

# 添加数值标签
for bar, score in zip(bars1, before_scores):
    height = bar.get_height()
    ax2.annotate(f'{score:.1f}%',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')

for bar, score, imp in zip(bars2, after_scores, [11.8, 5.0, 9.8, 8.9]):
    height = bar.get_height()
    ax2.annotate(f'{score:.1f}%\n(+{imp:.1f}%)',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')

ax2.set_ylabel('鲁棒性 RR (%)', fontsize=13, fontweight='bold')
ax2.set_title('柱状图对比', fontsize=14, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(categories, fontsize=11)
ax2.set_ylim(0, 100)
ax2.legend(fontsize=11, loc='lower right')
ax2.grid(True, alpha=0.3, linestyle='--', axis='y')

fig.suptitle('图 5-8 综合改进效果对比', fontsize=17, fontweight='bold', y=0.98)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_5_8_comprehensive_improvement_radar_optimized.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 优化后的图 5-8 已保存")

print("\n" + "=" * 80)
print("所有图表优化完成！")
print("=" * 80)
print(f"\n输出目录：{output_dir}")
print("\n优化的图表：")
print("  1. figure_5_5_domain_gap_robustness_improvement_optimized.png - 域间隙鲁棒性提升（双子图）")
print("  2. figure_5_6_bit_loss_robustness_improvement_optimized.png - 比特损失鲁棒性提升（双子图）")
print("  3. figure_5_7_feature_shift_robustness_improvement_optimized.png - 特征 shift 鲁棒性提升（双子图）")
print("  4. figure_5_8_comprehensive_improvement_radar_optimized.png - 综合改进效果对比（雷达图 + 柱状图）")
print("\n优化内容：")
print("  ✓ 解决所有遮挡问题（文本框移到空白区域）")
print("  ✓ 采用双子图布局（柱状图 + 折线图）")
print("  ✓ 优化数据标签位置（避免重叠）")
print("  ✓ 增加可视化元素（箭头、填充区域等）")
print("  ✓ 丰富图表形式（组合图、对比图）")
print("\n" + "=" * 80)
