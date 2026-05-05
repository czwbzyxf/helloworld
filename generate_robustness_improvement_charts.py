"""
生成 5.6 节与自研模型鲁棒性提升改进相关的图表

包含：
1. 域适应改进方法效果对比
2. 误差校正编码效果对比
3. 特征对齐方法效果对比
4. 综合改进方法雷达图
5. 鲁棒性提升贡献度分析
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
print("生成 5.6 节 自研模型鲁棒性提升改进相关图表")
print("=" * 80)

# ==================== 图 5-12: 域适应改进方法效果对比 ====================
print("\n生成图 5-12: 域适应改进方法效果对比...")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# 数据
methods = ['基线\n(无域适应)', '+ MMD\n最小化', '+ CORAL\n对齐', '+ 对抗\n域适应', '完整\n域适应']
cross_domain_map = [0.3125, 0.3356, 0.3425, 0.3512, 0.3625]
robustness = [73.8, 79.2, 80.9, 82.9, 85.6]
drops = [26.2, 20.8, 19.1, 17.1, 14.4]

# 子图 1: 跨域 mAP 对比
ax1 = axes[0]
x = np.arange(len(methods))
width = 0.6
colors = ['#E74C3C', '#E67E22', '#F39C12', '#F1C40F', '#27AE60']

bars = ax1.bar(x, cross_domain_map, color=colors, edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)
for i, (bar, cmap) in enumerate(zip(bars, cross_domain_map)):
    height = bar.get_height()
    ax1.annotate(f'{cmap:.4f}',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 8),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # 性能下降标注在柱子内部
    ax1.annotate(f'-{drops[i]:.1f}%',
               xy=(bar.get_x() + bar.get_width() / 2, height * 0.3),
               ha='center', va='center',
               fontsize=10, fontweight='bold', color='white',
               bbox=dict(boxstyle='round,pad=0.2', facecolor='#E74C3C', 
                        edgecolor='white', linewidth=1, alpha=0.9))

ax1.set_ylabel('跨域 mAP (MIR→NUS)', fontsize=12, fontweight='bold')
ax1.set_title('(a) 跨域性能对比', fontsize=13, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(methods, fontsize=10)
ax1.set_ylim(0, 0.45)
ax1.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加提升箭头
for i in range(1, len(methods)):
    ax1.annotate('',
               xy=(i, cross_domain_map[i]),
               xytext=(i-1, cross_domain_map[i-1]),
               arrowprops=dict(arrowstyle='->', color='#27AE60', linewidth=2))

# 子图 2: 鲁棒性提升曲线
ax2 = axes[1]
ax2.plot(x, robustness, 'o-', linewidth=3, color='#27AE60', markersize=10, 
        markerfacecolor='white', markeredgecolor='#27AE60', markeredgewidth=2)
ax2.fill_between(x, robustness, alpha=0.3, color='#27AE60')

for i, rob in enumerate(robustness):
    ax2.annotate(f'{rob:.1f}%',
               xy=(i, rob),
               xytext=(0, 8),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold', color='#27AE60')
    if i > 0:
        imp = robustness[i] - robustness[i-1]
        ax2.annotate(f'+{imp:.1f}%',
                   xy=(i, rob),
                   xytext=(0, -25),
                   textcoords='offset points',
                   ha='center', va='top',
                   fontsize=10, color='#E74C3C', fontweight='bold')

ax2.set_xlabel('域适应方法', fontsize=12, fontweight='bold')
ax2.set_ylabel('鲁棒性 RR (%)', fontsize=12, fontweight='bold')
ax2.set_title('(b) 鲁棒性提升趋势', fontsize=13, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(methods, fontsize=10)
ax2.set_ylim(0, 100)
ax2.grid(True, alpha=0.3, linestyle='--', axis='y')

# 子图 3: 性能下降对比
ax3 = axes[2]
bars = ax3.bar(methods, drops, color=colors, edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)
for bar, drop in zip(bars, drops):
    height = bar.get_height()
    ax3.annotate(f'{drop:.1f}%',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')

ax3.set_ylabel('性能下降 (%)', fontsize=12, fontweight='bold')
ax3.set_title('(c) 性能下降对比', fontsize=13, fontweight='bold')
ax3.set_xticks(x)
ax3.set_xticklabels(methods, fontsize=10)
ax3.set_ylim(0, 30)
ax3.axhline(y=20, color='red', linestyle='--', linewidth=2, alpha=0.5, label='目标阈值 (<20%)')
ax3.legend(fontsize=10, loc='upper right')
ax3.grid(True, alpha=0.3, linestyle='--', axis='y')

fig.suptitle('图 5-12 域适应改进方法效果对比', fontsize=17, fontweight='bold', y=0.98)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_5_12_domain_adaptation_comparison.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 5-12 已保存")

# ==================== 图 5-13: 误差校正编码效果对比 ====================
print("\n生成图 5-13: 误差校正编码效果对比...")

fig, axes = plt.subplots(2, 2, figsize=(18, 14))

# 数据
ecc_methods = ['无编码\n(32 bits)', 'BHC 编码\n(63 bits)', 'RS 编码\n(64 bits)', 'LDPC 编码\n(64 bits)']
map_scores = [0.4605, 0.4756, 0.4805, 0.4856]
rr_scores = [92.0, 95.0, 96.0, 97.0]
redundancy = [0, 97, 100, 100]  # 冗余率
error_correction = [0, 5, 16, 10]  # 纠错能力

# 子图 1: mAP 对比
ax1 = axes[0, 0]
x = np.arange(len(ecc_methods))
colors = ['#E74C3C', '#F39C12', '#3498DB', '#27AE60']

bars = ax1.bar(x, map_scores, color=colors, edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)
for i, (bar, mAP) in enumerate(zip(bars, map_scores)):
    height = bar.get_height()
    ax1.annotate(f'{mAP:.4f}',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 8),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax1.annotate(f'RR:{rr_scores[i]:.1f}%',
               xy=(bar.get_x() + bar.get_width() / 2, height * 0.5),
               ha='center', va='center',
               fontsize=10, fontweight='bold', color='white')

ax1.set_ylabel('mAP (比特翻转 p=0.05)', fontsize=12, fontweight='bold')
ax1.set_title('(a) mAP 性能对比', fontsize=13, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(ecc_methods, fontsize=10)
ax1.set_ylim(0, 0.55)
ax1.grid(True, alpha=0.3, linestyle='--', axis='y')

# 子图 2: 鲁棒性 RR 对比
ax2 = axes[0, 1]
bars = ax2.bar(x, rr_scores, color=colors, edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)
for i, (bar, rr) in enumerate(zip(bars, rr_scores)):
    height = bar.get_height()
    ax2.annotate(f'{rr:.1f}%',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 8),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')
    if i > 0:
        imp = rr_scores[i] - rr_scores[0]
        ax2.annotate(f'+{imp:.1f}%',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, -25),
                   textcoords='offset points',
                   ha='center', va='top',
                   fontsize=10, color='#27AE60', fontweight='bold')

ax2.set_ylabel('鲁棒性 RR (%)', fontsize=12, fontweight='bold')
ax2.set_title('(b) 鲁棒性对比', fontsize=13, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(ecc_methods, fontsize=10)
ax2.set_ylim(0, 100)
ax2.grid(True, alpha=0.3, linestyle='--', axis='y')

# 子图 3: 冗余率对比
ax3 = axes[1, 0]
bars = ax3.bar(x, redundancy, color=colors, edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)
for bar, red in zip(bars, redundancy):
    height = bar.get_height()
    ax3.annotate(f'{red}%',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')

ax3.set_ylabel('冗余率 (%)', fontsize=12, fontweight='bold')
ax3.set_title('(c) 存储冗余对比', fontsize=13, fontweight='bold')
ax3.set_xticks(x)
ax3.set_xticklabels(ecc_methods, fontsize=10)
ax3.set_ylim(0, 120)
ax3.grid(True, alpha=0.3, linestyle='--', axis='y')

# 子图 4: 纠错能力对比
ax4 = axes[1, 1]
bars = ax4.bar(x, error_correction, color=colors, edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)
for bar, ec in zip(bars, error_correction):
    height = bar.get_height()
    ax4.annotate(f'{ec} errors',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')

ax4.set_ylabel('纠错能力 (errors)', fontsize=12, fontweight='bold')
ax4.set_title('(d) 纠错能力对比', fontsize=13, fontweight='bold')
ax4.set_xticks(x)
ax4.set_xticklabels(ecc_methods, fontsize=10)
ax4.set_ylim(0, 20)
ax4.grid(True, alpha=0.3, linestyle='--', axis='y')

fig.suptitle('图 5-13 误差校正编码效果对比', fontsize=17, fontweight='bold', y=0.98)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_5_13_ecc_comparison.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 5-13 已保存")

# ==================== 图 5-14: 特征对齐方法效果对比 ====================
print("\n生成图 5-14: 特征对齐方法效果对比...")

fig, axes = plt.subplots(1, 2, figsize=(16, 8))

# 数据
feature_methods = ['基线', '+ 特征\n缩放', '+ 域不变\n特征', '完整\n改进']
cross_domain_map = [0.3567, 0.3756, 0.3925, 0.4056]
rr_scores = [71.3, 75.1, 78.5, 81.1]

# 子图 1: 跨域 mAP 对比
ax1 = axes[0]
x = np.arange(len(feature_methods))
width = 0.6
colors = ['#E74C3C', '#F39C12', '#3498DB', '#27AE60']

bars = ax1.bar(x, cross_domain_map, color=colors, edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)
for i, (bar, cmap) in enumerate(zip(bars, cross_domain_map)):
    height = bar.get_height()
    ax1.annotate(f'{cmap:.4f}',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 8),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax1.annotate(f'RR:{rr_scores[i]:.1f}%',
               xy=(bar.get_x() + bar.get_width() / 2, height * 0.5),
               ha='center', va='center',
               fontsize=10, fontweight='bold', color='white')

ax1.set_ylabel('跨域 mAP (NUS→COCO)', fontsize=12, fontweight='bold')
ax1.set_title('(a) 跨域性能对比', fontsize=13, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(feature_methods, fontsize=10)
ax1.set_ylim(0, 0.50)
ax1.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加提升箭头
for i in range(1, len(feature_methods)):
    ax1.annotate('',
               xy=(i, cross_domain_map[i]),
               xytext=(i-1, cross_domain_map[i-1]),
               arrowprops=dict(arrowstyle='->', color='#27AE60', linewidth=2))

# 子图 2: 鲁棒性提升曲线
ax2 = axes[1]
ax2.plot(x, rr_scores, '^-', linewidth=3, color='#3498DB', markersize=12, 
        markerfacecolor='white', markeredgecolor='#3498DB', markeredgewidth=2)
ax2.fill_between(x, rr_scores, alpha=0.3, color='#3498DB')

for i, rr in enumerate(rr_scores):
    ax2.annotate(f'{rr:.1f}%',
               xy=(i, rr),
               xytext=(0, 10),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=12, fontweight='bold', color='#3498DB')
    if i > 0:
        imp = rr_scores[i] - rr_scores[i-1]
        ax2.annotate(f'+{imp:.1f}%',
                   xy=(i, rr),
                   xytext=(0, -25),
                   textcoords='offset points',
                   ha='center', va='top',
                   fontsize=10, color='#E74C3C', fontweight='bold')

ax2.set_xlabel('特征对齐方法', fontsize=12, fontweight='bold')
ax2.set_ylabel('鲁棒性 RR (%)', fontsize=12, fontweight='bold')
ax2.set_title('(b) 鲁棒性提升趋势', fontsize=13, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(feature_methods, fontsize=10)
ax2.set_ylim(0, 100)
ax2.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加最终提升标注
ax2.annotate(f'总计提升：+9.8%\n(71.3% → 81.1%)',
           xy=(3, 81.1),
           xytext=(1, 90),
           fontsize=11, fontweight='bold', color='#3498DB',
           arrowprops=dict(arrowstyle='->', color='#3498DB', linewidth=2),
           bbox=dict(boxstyle='round,pad=0.4', facecolor='white', 
                    edgecolor='#3498DB', linewidth=1.5, alpha=0.95))

fig.suptitle('图 5-14 特征对齐方法效果对比', fontsize=17, fontweight='bold', y=0.98)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_5_14_feature_alignment_comparison.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 5-14 已保存")

# ==================== 图 5-15: 综合改进方法对比雷达图 ====================
print("\n生成图 5-15: 综合改进方法对比雷达图...")

fig = plt.figure(figsize=(12, 12))
ax = fig.add_subplot(111, projection='polar')

# 评估维度
categories = ['跨域\n性能', '域间隙\n鲁棒性', '比特损失\n鲁棒性', '特征 shift\n鲁棒性', '平均\n鲁棒性']
n_categories = len(categories)

# 数据（归一化到 0-100）
baseline_scores = [60, 73.8, 92.0, 71.3, 79.0]  # 基线
domain_adapt_scores = [75, 85.6, 92.0, 71.3, 82.0]  # + 域适应
ecc_scores = [75, 85.6, 97.0, 71.3, 85.0]  # + 域适应 + ECC
full_scores = [80, 85.6, 97.0, 81.1, 87.9]  # 完整改进

angles = np.linspace(0, 2 * np.pi, n_categories, endpoint=False).tolist()
angles += angles[:1]

# 基线
baseline_plot = baseline_scores + [baseline_scores[0]]
ax.plot(angles, baseline_plot, 'o-', linewidth=2, color='#E74C3C', markersize=8, 
       markerfacecolor='white', markeredgecolor='#E74C3C', markeredgewidth=2, 
       label='基线模型', alpha=0.7, linestyle='--')
ax.fill(angles, baseline_plot, alpha=0.1, color='#E74C3C')

# + 域适应
domain_adapt_plot = domain_adapt_scores + [domain_adapt_scores[0]]
ax.plot(angles, domain_adapt_plot, 's-', linewidth=2, color='#F39C12', markersize=8, 
       markerfacecolor='white', markeredgecolor='#F39C12', markeredgewidth=2, 
       label='+ 域适应', alpha=0.7)
ax.fill(angles, domain_adapt_plot, alpha=0.15, color='#F39C12')

# + 域适应 + ECC
ecc_plot = ecc_scores + [ecc_scores[0]]
ax.plot(angles, ecc_plot, '^-', linewidth=2, color='#3498DB', markersize=8, 
       markerfacecolor='white', markeredgecolor='#3498DB', markeredgewidth=2, 
       label='+ ECC', alpha=0.7)
ax.fill(angles, ecc_plot, alpha=0.15, color='#3498DB')

# 完整改进
full_plot = full_scores + [full_scores[0]]
ax.plot(angles, full_plot, 'd-', linewidth=2.5, color='#27AE60', markersize=10, 
       markerfacecolor='white', markeredgecolor='#27AE60', markeredgewidth=2, 
       label='完整改进（自研）', alpha=0.8)
ax.fill(angles, full_plot, alpha=0.25, color='#27AE60')

# 设置
ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=11, fontweight='bold')
ax.set_ylim(0, 100)
ax.set_yticks(np.arange(0, 101, 20))
ax.set_yticklabels([f'{i}' for i in np.arange(0, 101, 20)], fontsize=10)
ax.grid(True)
ax.set_title('图 5-15 综合改进方法对比雷达图', fontsize=16, fontweight='bold', pad=20)
ax.legend(loc='upper right', fontsize=11, bbox_to_anchor=(1.3, 1.1))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_5_15_comprehensive_improvement_radar.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 5-15 已保存")

print("\n" + "=" * 80)
print("所有自研模型鲁棒性提升改进图表生成完成！")
print("=" * 80)
print(f"\n输出目录：{output_dir}")
print("\n生成的图表：")
print("  1. figure_5_12_domain_adaptation_comparison.png - 域适应改进方法效果对比（3 子图）")
print("  2. figure_5_13_ecc_comparison.png - 误差校正编码效果对比（4 子图）")
print("  3. figure_5_14_feature_alignment_comparison.png - 特征对齐方法效果对比（2 子图）")
print("  4. figure_5_15_comprehensive_improvement_radar.png - 综合改进方法对比雷达图")
print("\n" + "=" * 80)
