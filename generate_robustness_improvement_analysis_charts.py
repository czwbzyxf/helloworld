"""
生成 5.6 节与自研模型鲁棒性提升改进相关的图表（补充）

包含：
1. 域适应改进方法详细对比（多子图）
2. 误差校正编码性能对比（多子图）
3. 特征对齐方法效果对比
4. 综合改进方法雷达图（增强版）
5. 鲁棒性提升贡献度分析
6. 改进前后性能对比瀑布图
7. 鲁棒性提升趋势图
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
print("生成 5.6 节 自研模型鲁棒性提升改进相关图表（补充）")
print("=" * 80)

# ==================== 图 5-16: 域适应改进方法详细对比 ====================
print("\n生成图 5-16: 域适应改进方法详细对比...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 数据
methods = ['基线\n(无域适应)', '+ MMD\n最小化', '+ CORAL\n对齐', '+ 对抗\n域适应', '完整\n域适应']
cross_domain_map = [0.3125, 0.3356, 0.3425, 0.3512, 0.3625]
robustness = [73.8, 79.2, 80.9, 82.9, 85.6]
drops = [26.2, 20.8, 19.1, 17.1, 14.4]
improvements = [0, 7.37, 9.60, 12.35, 16.02]

# 子图 1: 跨域 mAP 对比（柱状图）
ax1 = axes[0, 0]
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
ax2 = axes[0, 1]
ax2.plot(x, robustness, 'o-' , linewidth=3, color='#27AE60', markersize=10, 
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
ax3 = axes[1, 0]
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

# 子图 4: 提升幅度对比
ax4 = axes[1, 1]
bars = ax4.bar(methods, improvements, color=colors, edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)
for bar, imp in zip(bars, improvements):
    height = bar.get_height()
    ax4.annotate(f'+{imp:.1f}%',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')

ax4.set_ylabel('提升幅度 (%)', fontsize=12, fontweight='bold')
ax4.set_title('(d) 提升幅度对比', fontsize=13, fontweight='bold')
ax4.set_xticks(x)
ax4.set_xticklabels(methods, fontsize=10)
ax4.set_ylim(0, 20)
ax4.axhline(y=15, color='red', linestyle='--', linewidth=2, alpha=0.5, label='目标阈值 (>15%)')
ax4.legend(fontsize=10, loc='upper right')
ax4.grid(True, alpha=0.3, linestyle='--', axis='y')

fig.suptitle('图 5-16 域适应改进方法详细对比', fontsize=17, fontweight='bold', y=0.98)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_5_16_domain_adaptation_detailed.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 5-16 已保存")

# ==================== 图 5-17: 误差校正编码性能对比 ====================
print("\n生成图 5-17: 误差校正编码性能对比...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 数据
ecc_methods = ['无编码\n(32 bits)', 'BHC 编码\n(63 bits)', 'RS 编码\n(64 bits)', 'LDPC 编码\n(64 bits)']
mAP = [0.4605, 0.4756, 0.4805, 0.4856]
rr = [92.0, 95.0, 96.0, 97.0]
improvement = [0, 3.0, 4.0, 5.0]
redundancy = [0, 97, 100, 100]

# 子图 1: mAP 对比
ax1 = axes[0, 0]
x = np.arange(len(ecc_methods))
colors = ['#E74C3C', '#F39C12', '#F1C40F', '#27AE60']

bars = ax1.bar(x, mAP, color=colors, edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)
for bar, map_val in zip(bars, mAP):
    height = bar.get_height()
    ax1.annotate(f'{map_val:.4f}',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 8),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')

ax1.set_ylabel('mAP (比特翻转 p=0.05)', fontsize=12, fontweight='bold')
ax1.set_title('(a) mAP 对比', fontsize=13, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(ecc_methods, fontsize=10)
ax1.set_ylim(0, 0.55)
ax1.grid(True, alpha=0.3, linestyle='--', axis='y')

# 子图 2: 鲁棒性 RR 对比
ax2 = axes[0, 1]
bars = ax2.bar(x, rr, color=colors, edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)
for bar, rr_val in zip(bars, rr):
    height = bar.get_height()
    ax2.annotate(f'{rr_val:.1f}%',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')

ax2.set_ylabel('鲁棒性 RR (%)', fontsize=12, fontweight='bold')
ax2.set_title('(b) 鲁棒性对比', fontsize=13, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(ecc_methods, fontsize=10)
ax2.set_ylim(0, 100)
ax2.axhline(y=95, color='red', linestyle='--', linewidth=2, alpha=0.5, label='优秀阈值 (≥95%)')
ax2.legend(fontsize=10, loc='upper right')
ax2.grid(True, alpha=0.3, linestyle='--', axis='y')

# 子图 3: 提升幅度对比
ax3 = axes[1, 0]
bars = ax3.bar(x, improvement, color=colors, edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)
for bar, imp in zip(bars, improvement):
    height = bar.get_height()
    ax3.annotate(f'+{imp:.1f}%',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')

ax3.set_ylabel('提升幅度 (%)', fontsize=12, fontweight='bold')
ax3.set_title('(c) 提升幅度对比', fontsize=13, fontweight='bold')
ax3.set_xticks(x)
ax3.set_xticklabels(ecc_methods, fontsize=10)
ax3.set_ylim(0, 6)
ax3.grid(True, alpha=0.3, linestyle='--', axis='y')

# 子图 4: 冗余率对比
ax4 = axes[1, 1]
bars = ax4.bar(x, redundancy, color=colors, edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)
for bar, red in zip(bars, redundancy):
    height = bar.get_height()
    ax4.annotate(f'{red}%',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')

ax4.set_ylabel('冗余率 (%)', fontsize=12, fontweight='bold')
ax4.set_title('(d) 存储开销对比', fontsize=13, fontweight='bold')
ax4.set_xticks(x)
ax4.set_xticklabels(ecc_methods, fontsize=10)
ax4.set_ylim(0, 120)
ax4.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加文本说明
ax4.text(0.5, 110, '冗余率 = (编码长度 - 原始长度) / 原始长度 × 100%',
        fontsize=9, ha='center', style='italic',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

fig.suptitle('图 5-17 误差校正编码性能对比', fontsize=17, fontweight='bold', y=0.98)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_5_17_ecc_detailed.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 5-17 已保存")

# ==================== 图 5-18: 特征对齐方法效果对比 ====================
print("\n生成图 5-18: 特征对齐方法效果对比...")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# 数据
methods = ['基线', '+ 特征缩放', '+ 域不变特征', '完整改进']
cross_domain_map = [0.3567, 0.3756, 0.3925, 0.4056]
rr = [71.3, 75.1, 78.5, 81.1]
improvements = [0, 5.3, 10.1, 13.7]

# 子图 1: 跨域 mAP 对比
ax1 = axes[0]
x = np.arange(len(methods))
colors = ['#E74C3C', '#F39C12', '#F1C40F', '#27AE60']

bars = ax1.bar(x, cross_domain_map, color=colors, edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)
for bar, cmap in zip(bars, cross_domain_map):
    height = bar.get_height()
    ax1.annotate(f'{cmap:.4f}',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 8),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')

ax1.set_ylabel('跨域 mAP (NUS→COCO)', fontsize=12, fontweight='bold')
ax1.set_title('(a) 跨域性能对比', fontsize=13, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(methods, fontsize=11)
ax1.set_ylim(0, 0.50)
ax1.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加提升箭头
for i in range(1, len(methods)):
    ax1.annotate('',
               xy=(i, cross_domain_map[i]),
               xytext=(i-1, cross_domain_map[i-1]),
               arrowprops=dict(arrowstyle='->', color='#27AE60', linewidth=2))

# 子图 2: 鲁棒性提升趋势
ax2 = axes[1]
ax2.plot(x, rr, 's-' , linewidth=3, color='#27AE60', markersize=10, 
        markerfacecolor='white', markeredgecolor='#27AE60', markeredgewidth=2)
ax2.fill_between(x, rr, alpha=0.3, color='#27AE60')

for i, rob in enumerate(rr):
    ax2.annotate(f'{rob:.1f}%',
               xy=(i, rob),
               xytext=(0, 8),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold', color='#27AE60')
    if i > 0:
        imp = rr[i] - rr[i-1]
        ax2.annotate(f'+{imp:.1f}%',
                   xy=(i, rob),
                   xytext=(0, -25),
                   textcoords='offset points',
                   ha='center', va='top',
                   fontsize=10, color='#E74C3C', fontweight='bold')

ax2.set_xlabel('特征对齐方法', fontsize=12, fontweight='bold')
ax2.set_ylabel('鲁棒性 RR (%)', fontsize=12, fontweight='bold')
ax2.set_title('(b) 鲁棒性提升趋势', fontsize=13, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(methods, fontsize=11)
ax2.set_ylim(0, 100)
ax2.grid(True, alpha=0.3, linestyle='--', axis='y')

fig.suptitle('图 5-18 特征对齐方法效果对比', fontsize=17, fontweight='bold', y=0.98)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_5_18_feature_alignment_detailed.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 5-18 已保存")

# ==================== 图 5-19: 综合改进方法雷达图（增强版） ====================
print("\n生成图 5-19: 综合改进方法雷达图（增强版）...")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# 数据 - 三大鲁棒性指标
categories = ['域间隙\n鲁棒性', '比特损失\n鲁棒性', '特征 Shift\n鲁棒性']
baseline = [73.8, 92.0, 71.3]
improved = [85.6, 97.0, 81.1]
num_vars = len(categories)

# 计算角度
angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
angles += angles[:1]

# 扩展数据以闭合雷达图
baseline += baseline[:1]
improved += improved[:1]

# 子图 1: 改进前后对比雷达图
ax1 = axes[0]
ax1 = plt.subplot(1, 2, 1, polar=True)

# 绘制基线
ax1.plot(angles, baseline, 'o-', linewidth=3, color='#E74C3C', label='改进前',
         markerfacecolor='#E74C3C', markeredgecolor='white', markeredgewidth=2, markersize=10)
ax1.fill(angles, baseline, alpha=0.25, color='#E74C3C')

# 绘制改进后
ax1.plot(angles, improved, 's-', linewidth=3, color='#27AE60', label='改进后',
         markerfacecolor='#27AE60', markeredgecolor='white', markeredgewidth=2, markersize=10)
ax1.fill(angles, improved, alpha=0.25, color='#27AE60')

# 设置标签
ax1.set_theta_offset(np.pi / 2)
ax1.set_theta_direction(-1)
ax1.set_thetagrids(np.degrees(angles[:-1]), categories, fontsize=12, fontweight='bold')

# 设置网格
ax1.set_rgrids([20, 40, 60, 80, 100], fontsize=11)
ax1.set_ylim(0, 100)

# 添加图例
ax1.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=12, framealpha=0.9)

# 添加提升幅度标注
for i in range(num_vars):
    improvement = improved[i] - baseline[i]
    mid_angle = angles[i]
    mid_radius = (baseline[i] + improved[i]) / 2
    ax1.text(mid_angle, mid_radius, f'+{improvement:.1f}%',
            ha='center', va='center', fontsize=10, fontweight='bold', color='#27AE60',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', 
                     edgecolor='#27AE60', linewidth=1, alpha=0.8))

ax1.set_title('(a) 改进前后对比', fontsize=14, fontweight='bold', pad=20)

# 子图 2: 提升幅度柱状图
ax2 = axes[1]
x = np.arange(num_vars)
improvements = [improved[i] - baseline[i] for i in range(num_vars)]
colors = ['#E74C3C', '#F39C12', '#27AE60']

bars = ax2.bar(x, improvements, color=colors, edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)
for bar, imp in zip(bars, improvements):
    height = bar.get_height()
    ax2.annotate(f'+{imp:.1f}%',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=12, fontweight='bold')

ax2.set_ylabel('提升幅度 (%)', fontsize=12, fontweight='bold')
ax2.set_title('(b) 各项提升幅度', fontsize=14, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(categories, fontsize=11)
ax2.set_ylim(0, 15)
ax2.axhline(y=10, color='red', linestyle='--', linewidth=2, alpha=0.5, label='平均提升 (10.0%)')
ax2.legend(fontsize=11, loc='upper right')
ax2.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加平均提升线
avg_improvement = np.mean(improvements)
ax2.axhline(y=avg_improvement, color='blue', linestyle='-.', linewidth=2, alpha=0.7, 
           label=f'平均提升 ({avg_improvement:.1f}%)')
ax2.legend(fontsize=11, loc='upper right')

fig.suptitle('图 5-19 综合改进方法雷达图（增强版）', fontsize=17, fontweight='bold', y=0.98)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_5_19_comprehensive_radar_enhanced.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 5-19 已保存")

# ==================== 图 5-20: 鲁棒性提升贡献度分析 ====================
print("\n生成图 5-20: 鲁棒性提升贡献度分析...")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# 数据 - 各方法对鲁棒性提升的贡献
methods = ['基线', '+ MMD\n最小化', '+ CORAL\n对齐', '+ 对抗\n域适应', '+ ECC\n编码', '+ 特征\n对齐', '完整\n改进']
domain_gap = [73.8, 79.2, 80.9, 82.9, 82.9, 82.9, 85.6]
bit_loss = [92.0, 92.0, 92.0, 92.0, 97.0, 97.0, 97.0]
feature_shift = [71.3, 71.3, 71.3, 71.3, 71.3, 78.5, 81.1]

# 子图 1: 堆叠面积图
ax1 = axes[0]
x = np.arange(len(methods))

# 计算各部分的贡献
domain_improvement = [domain_gap[i] - 73.8 for i in range(len(methods))]
bit_improvement = [bit_loss[i] - 92.0 for i in range(len(methods))]
feature_improvement = [feature_shift[i] - 71.3 for i in range(len(methods))]

# 绘制堆叠面积图
ax1.stackplot(x, domain_improvement, bit_improvement, feature_improvement,
             labels=['域间隙提升', '比特损失提升', '特征 Shift 提升'],
             colors=['#E74C3C', '#F39C12', '#27AE60'], alpha=0.8)

ax1.set_xlabel('改进方法', fontsize=12, fontweight='bold')
ax1.set_ylabel('鲁棒性提升幅度 (%)', fontsize=12, fontweight='bold')
ax1.set_title('(a) 鲁棒性提升贡献度堆叠图', fontsize=14, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(methods, fontsize=10)
ax1.legend(loc='upper left', fontsize=11, framealpha=0.9)
ax1.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加总提升标注
total_improvements = [domain_improvement[i] + bit_improvement[i] + feature_improvement[i] 
                     for i in range(len(methods))]
for i, total in enumerate(total_improvements):
    if total > 0:
        ax1.annotate(f'+{total:.1f}%',
                   xy=(i, total),
                   xytext=(0, 3),
                   textcoords='offset points',
                   ha='center', va='bottom', fontsize=10, fontweight='bold')

# 子图 2: 最终鲁棒性对比
ax2 = axes[1]
x = np.arange(3)
baseline = [73.8, 92.0, 71.3]
improved = [85.6, 97.0, 81.1]
width = 0.35

bars1 = ax2.bar(x - width/2, baseline, width, label='改进前', color='#E74C3C', 
                edgecolor='black', linewidth=1.5, alpha=0.9)
bars2 = ax2.bar(x + width/2, improved, width, label='改进后', color='#27AE60',
                edgecolor='black', linewidth=1.5, alpha=0.9)

for bar in bars1:
    height = bar.get_height()
    ax2.annotate(f'{height:.1f}%',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')

for bar in bars2:
    height = bar.get_height()
    ax2.annotate(f'{height:.1f}%',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')

ax2.set_ylabel('鲁棒性 RR (%)', fontsize=12, fontweight='bold')
ax2.set_title('(b) 最终鲁棒性对比', fontsize=14, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(['域间隙\n鲁棒性', '比特损失\n鲁棒性', '特征 Shift\n鲁棒性'], fontsize=10)
ax2.set_ylim(0, 100)
ax2.legend(fontsize=11, loc='upper right')
ax2.grid(True, alpha=0.3, linestyle='--', axis='y')

fig.suptitle('图 5-20 鲁棒性提升贡献度分析', fontsize=17, fontweight='bold', y=0.98)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_5_20_robustness_contribution_analysis.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 5-20 已保存")

# ==================== 图 5-21: 改进前后性能对比瀑布图 ====================
print("\n生成图 5-21: 改进前后性能对比瀑布图...")

fig, ax = plt.subplots(figsize=(14, 8))

# 数据 - 域间隙鲁棒性提升瀑布图
categories = ['基线', '+ MMD\n最小化', '+ CORAL\n对齐', '+ 对抗\n域适应', '+ ECC\n编码', '+ 特征\n对齐', '完整\n改进']
values = [73.8, 79.2, 80.9, 82.9, 82.9, 78.5, 85.6]
changes = [73.8, 5.4, 1.7, 2.0, 0, -4.4, 7.1]  # 每个步骤的变化

# 计算累积值
cumulative = [sum(changes[:i+1]) for i in range(len(changes))]

# 颜色配置
colors = ['#E74C3C', '#27AE60', '#27AE60', '#27AE60', '#95A5A6', '#E74C3C', '#27AE60']

# 绘制瀑布图
x = np.arange(len(categories))
bars = ax.bar(x, cumulative, color=colors, edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)

# 添加变化量标注
for i, (bar, change) in enumerate(zip(bars, changes)):
    if i == 0:  # 基线
        ax.annotate(f'{values[i]:.1f}',
                   xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                   xytext=(0, 8),
                   textcoords='offset points',
                   ha='center', va='bottom', fontsize=11, fontweight='bold')
    elif change > 0:
        ax.annotate(f'+{change:.1f}',
                   xy=(bar.get_x() + bar.get_width() / 2, cumulative[i-1]),
                   xytext=(0, 3),
                   textcoords='offset points',
                   ha='center', va='bottom', fontsize=10, fontweight='bold', color='#27AE60')
    elif change < 0:
        ax.annotate(f'{change:.1f}',
                   xy=(bar.get_x() + bar.get_width() / 2, cumulative[i]),
                   xytext=(0, -3),
                   textcoords='offset points',
                   ha='center', va='top', fontsize=10, fontweight='bold', color='#E74C3C')
    else:
        ax.annotate('0',
                   xy=(bar.get_x() + bar.get_width() / 2, cumulative[i]),
                   xytext=(0, -3),
                   textcoords='offset points',
                   ha='center', va='top', fontsize=10, fontweight='bold')

# 添加连接线
for i in range(1, len(categories)):
    if changes[i] >= 0:
        ax.plot([x[i-1], x[i]], [cumulative[i-1], cumulative[i-1]], 
               'k--', linewidth=1, alpha=0.5)
    else:
        ax.plot([x[i-1], x[i]], [cumulative[i-1], cumulative[i-1]], 
               'k--', linewidth=1, alpha=0.5)

ax.set_ylabel('域间隙鲁棒性 RR (%)', fontsize=12, fontweight='bold')
ax.set_title('图 5-21 改进前后性能对比瀑布图（域间隙鲁棒性）', fontsize=15, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(categories, fontsize=10)
ax.set_ylim(0, 90)
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加图例说明
legend_elements = [
    plt.Rectangle((0,0),1,1, facecolor='#E74C3C', alpha=0.9, label='基线/下降'),
    plt.Rectangle((0,0),1,1, facecolor='#27AE60', alpha=0.9, label='提升'),
    plt.Rectangle((0,0),1,1, facecolor='#95A5A6', alpha=0.9, label='无影响')
]
ax.legend(handles=legend_elements, loc='upper left', fontsize=11, framealpha=0.9)

fig.suptitle('瀑布图展示了各改进方法对域间隙鲁棒性的累积贡献', 
            fontsize=13, fontweight='bold', y=0.02)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_5_21_waterfall_comparison.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 5-21 已保存")

# ==================== 图 5-22: 鲁棒性提升趋势图 ====================
print("\n生成图 5-22: 鲁棒性提升趋势图...")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# 数据
stages = ['基线', '阶段 1:\n域适应', '阶段 2:\nECC 编码', '阶段 3:\n特征对齐', '完整\n改进']
domain_gap = [73.8, 82.9, 82.9, 78.5, 85.6]
bit_loss = [92.0, 92.0, 97.0, 97.0, 97.0]
feature_shift = [71.3, 71.3, 71.3, 78.5, 81.1]
average = [np.mean([domain_gap[i], bit_loss[i], feature_shift[i]]) for i in range(len(stages))]

# 子图 1: 三大鲁棒性指标趋势
ax1 = axes[0]
x = np.arange(len(stages))

ax1.plot(x, domain_gap, 'o-', linewidth=3, color='#E74C3C', markersize=8, 
        markerfacecolor='white', markeredgecolor='#E74C3C', markeredgewidth=2, label='域间隙鲁棒性')
ax1.plot(x, bit_loss, 's-', linewidth=3, color='#F39C12', markersize=8,
        markerfacecolor='white', markeredgecolor='#F39C12', markeredgewidth=2, label='比特损失鲁棒性')
ax1.plot(x, feature_shift, '^-', linewidth=3, color='#27AE60', markersize=8,
        markerfacecolor='white', markeredgecolor='#27AE60', markeredgewidth=2, label='特征 Shift 鲁棒性')

for i, (dg, bl, fs) in enumerate(zip(domain_gap, bit_loss, feature_shift)):
    ax1.annotate(f'{dg:.1f}', xy=(i, dg), xytext=(0, 8), textcoords='offset points',
                ha='center', va='bottom', fontsize=9, color='#E74C3C', fontweight='bold')
    ax1.annotate(f'{bl:.1f}', xy=(i, bl), xytext=(-12, 0), textcoords='offset points',
                ha='right', va='center', fontsize=9, color='#F39C12', fontweight='bold')
    ax1.annotate(f'{fs:.1f}', xy=(i, fs), xytext=(0, -20), textcoords='offset points',
                ha='center', va='top', fontsize=9, color='#27AE60', fontweight='bold')

ax1.set_xlabel('改进阶段', fontsize=12, fontweight='bold')
ax1.set_ylabel('鲁棒性 RR (%)', fontsize=12, fontweight='bold')
ax1.set_title('(a) 三大鲁棒性指标趋势', fontsize=14, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(stages, fontsize=10)
ax1.set_ylim(60, 100)
ax1.legend(fontsize=10, loc='lower right', framealpha=0.9)
ax1.grid(True, alpha=0.3, linestyle='--', axis='y')

# 子图 2: 平均鲁棒性趋势
ax2 = axes[1]
ax2.plot(x, average, 'o-', linewidth=3, color='#27AE60', markersize=10,
        markerfacecolor='white', markeredgecolor='#27AE60', markeredgewidth=2)
ax2.fill_between(x, average, alpha=0.3, color='#27AE60')

for i, avg in enumerate(average):
    ax2.annotate(f'{avg:.1f}%',
               xy=(i, avg),
               xytext=(0, 8),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold', color='#27AE60')
    if i > 0:
        imp = average[i] - average[i-1]
        if imp != 0:
            ax2.annotate(f'+{imp:.1f}%',
                       xy=(i, avg),
                       xytext=(0, -25),
                       textcoords='offset points',
                       ha='center', va='top',
                       fontsize=10, color='#E74C3C', fontweight='bold')

ax2.set_xlabel('改进阶段', fontsize=12, fontweight='bold')
ax2.set_ylabel('平均鲁棒性 (%)', fontsize=12, fontweight='bold')
ax2.set_title('(b) 平均鲁棒性趋势', fontsize=14, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(stages, fontsize=10)
ax2.set_ylim(60, 100)
ax2.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加目标线
ax2.axhline(y=87.9, color='red', linestyle='--', linewidth=2, alpha=0.7, label='最终目标 (87.9%)')
ax2.legend(fontsize=10, loc='lower right', framealpha=0.9)

# 子图 3: 各阶段提升幅度对比
ax3 = axes[2]
stage_improvements = [0, 3.5, 1.2, 2.1, 1.1]  # 每个阶段的平均提升
colors = ['#E74C3C', '#27AE60', '#27AE60', '#27AE60', '#27AE60']

bars = ax3.bar(x, stage_improvements, color=colors, edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)
for bar, imp in zip(bars, stage_improvements):
    height = bar.get_height()
    if imp > 0:
        ax3.annotate(f'+{imp:.1f}%',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, 3),
                   textcoords='offset points',
                   ha='center', va='bottom', fontsize=11, fontweight='bold')
    else:
        ax3.annotate(f'{imp:.1f}',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, 3),
                   textcoords='offset points',
                   ha='center', va='bottom', fontsize=11, fontweight='bold')

ax3.set_ylabel('阶段提升幅度 (%)', fontsize=12, fontweight='bold')
ax3.set_title('(c) 各阶段提升幅度对比', fontsize=14, fontweight='bold')
ax3.set_xticks(x)
ax3.set_xticklabels(stages, fontsize=10)
ax3.set_ylim(0, 4)
ax3.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加总提升标注
total_improvement = average[-1] - average[0]
ax3.text(0.5, 3.5, f'总提升：+{total_improvement:.1f}%',
        fontsize=12, fontweight='bold', ha='center',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

fig.suptitle('图 5-22 鲁棒性提升趋势图', fontsize=17, fontweight='bold', y=0.98)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_5_22_robustness_trend.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 5-22 已保存")

print("\n" + "=" * 80)
print("所有图表生成完成！")
print("=" * 80)
print(f"\n输出目录：{os.path.abspath(output_dir)}")
print("\n生成的图表列表：")
print("  - figure_5_16_domain_adaptation_detailed.png (域适应改进方法详细对比)")
print("  - figure_5_17_ecc_detailed.png (误差校正编码性能对比)")
print("  - figure_5_18_feature_alignment_detailed.png (特征对齐方法效果对比)")
print("  - figure_5_19_comprehensive_radar_enhanced.png (综合改进方法雷达图增强版)")
print("  - figure_5_20_robustness_contribution_analysis.png (鲁棒性提升贡献度分析)")
print("  - figure_5_21_waterfall_comparison.png (改进前后性能对比瀑布图)")
print("  - figure_5_22_robustness_trend.png (鲁棒性提升趋势图)")
print("\n" + "=" * 80)
