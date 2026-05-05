"""
生成论文 5.6 节 "改进效果验证" 所需的可视化图表

包含：
1. 5.6.1 域间隙鲁棒性提升
2. 5.6.2 比特损失鲁棒性提升
3. 5.6.3 特征 shift 鲁棒性提升
4. 5.6.4 综合改进效果雷达图对比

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
print("生成第 5 章 5.6 节 '改进效果验证' 图表")
print("=" * 80)

# ==================== 图 5-5: 域间隙鲁棒性提升 ====================
print("\n生成图 5-5: 域间隙鲁棒性提升...")

fig, ax = plt.subplots(figsize=(14, 8))

# 数据
configs = ['基线\n(无域适应)', '+ MMD\n最小化', '+ CORAL\n对齐', '+ 对抗\n域适应', '完整\n域适应']
cross_domain_map = [0.3125, 0.3356, 0.3425, 0.3512, 0.3625]
drops = [26.2, 20.8, 19.1, 17.1, 14.4]
robustness = [73.8, 79.2, 80.9, 82.9, 85.6]

x = np.arange(len(configs))
width = 0.6

# 绘制柱状图
bars = ax.bar(x, cross_domain_map, color=['#E74C3C', '#E67E22', '#F39C12', '#F1C40F', '#27AE60'], 
             edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)

# 添加数值标签
for bar, cmap, drop, rob in zip(bars, cross_domain_map, drops, robustness):
    height = bar.get_height()
    ax.annotate(f'{cmap:.4f}',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # 标注性能下降和鲁棒性
    ax.annotate(f'-{drop:.1f}%\nRR:{rob:.1f}%',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, -25),
               textcoords='offset points',
               ha='center', va='top',
               fontsize=10, fontweight='bold', color='gray')

ax.set_ylabel('跨域 mAP', fontsize=13)
ax.set_title('图 5-5 域间隙鲁棒性提升（MIR→NUS 跨域实验）', fontsize=16, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(configs, fontsize=11)
ax.set_ylim(0, 0.45)
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加提升箭头
for i in range(1, len(configs)):
    ax.annotate(f'+{cross_domain_map[i]-cross_domain_map[i-1]:.4f}',
               xy=(i, (cross_domain_map[i] + cross_domain_map[i-1]) / 2),
               xytext=(-15, 10),
               textcoords='offset points',
               ha='center', va='bottom',
               fontsize=9, color='#27AE60', fontweight='bold',
               arrowprops=dict(arrowstyle='->', color='#27AE60', linewidth=1.5))

# 添加最终提升标注
ax.annotate(f'总计提升：+16.0%\n(73.8% → 85.6%)',
           xy=(4, 0.3625),
           xytext=(2.5, 0.40),
           fontsize=11, fontweight='bold', color='#27AE60',
           arrowprops=dict(arrowstyle='->', color='#27AE60', linewidth=2),
           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                    edgecolor='#27AE60', linewidth=1.5, alpha=0.8))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_5_5_domain_gap_robustness_improvement.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 5-5 已保存")

# ==================== 图 5-6: 比特损失鲁棒性提升 ====================
print("\n生成图 5-6: 比特损失鲁棒性提升...")

fig, ax = plt.subplots(figsize=(14, 8))

# 数据
ecc_configs = ['无编码\n(32 bits)', 'BHC 编码\n(63 bits)', 'RS 编码\n(64 bits)', 'LDPC 编码\n(64 bits)']
map_scores = [0.4605, 0.4756, 0.4805, 0.4856]
rr_scores = [92.0, 95.0, 96.0, 97.0]
improvements = [0, 3.0, 4.0, 5.0]

x = np.arange(len(ecc_configs))
width = 0.6

# 绘制柱状图
bars = ax.bar(x, map_scores, color=['#E74C3C', '#F39C12', '#3498DB', '#27AE60'], 
             edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)

# 添加数值标签
for bar, mAP, rr, imp in zip(bars, map_scores, rr_scores, improvements):
    height = bar.get_height()
    ax.annotate(f'{mAP:.4f}',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # 标注 RR 和提升
    if imp > 0:
        ax.annotate(f'RR:{rr:.1f}%\n(+{imp:.1f}%)',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, -25),
                   textcoords='offset points',
                   ha='center', va='top',
                   fontsize=10, fontweight='bold', color='#27AE60')
    else:
        ax.annotate(f'RR:{rr:.1f}%',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, -25),
                   textcoords='offset points',
                   ha='center', va='top',
                   fontsize=10, fontweight='bold', color='gray')

ax.set_ylabel('mAP (比特翻转 p=0.05)', fontsize=13)
ax.set_title('图 5-6 比特损失鲁棒性提升（误差校正编码对比）', fontsize=16, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(ecc_configs, fontsize=11)
ax.set_ylim(0, 0.55)
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加最佳方案标注
ax.annotate('最佳方案：LDPC\n+5.0% 提升',
           xy=(3, 0.4856),
           xytext=(1.5, 0.52),
           fontsize=11, fontweight='bold', color='#27AE60',
           arrowprops=dict(arrowstyle='->', color='#27AE60', linewidth=2),
           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                    edgecolor='#27AE60', linewidth=1.5, alpha=0.8))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_5_6_bit_loss_robustness_improvement.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 5-6 已保存")

# ==================== 图 5-7: 特征 shift 鲁棒性提升 ====================
print("\n生成图 5-7: 特征 shift 鲁棒性提升...")

fig, ax = plt.subplots(figsize=(14, 8))

# 数据
feature_configs = ['基线', '+ 特征\n缩放', '+ 域不变\n特征', '完整\n改进']
cross_domain_map = [0.3567, 0.3756, 0.3925, 0.4056]
rr_scores = [71.3, 75.1, 78.5, 81.1]
improvements = [0, 5.3, 10.1, 13.7]

x = np.arange(len(feature_configs))
width = 0.6

# 绘制柱状图
bars = ax.bar(x, cross_domain_map, color=['#E74C3C', '#F39C12', '#3498DB', '#27AE60'], 
             edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)

# 添加数值标签
for bar, cmap, rr, imp in zip(bars, cross_domain_map, rr_scores, improvements):
    height = bar.get_height()
    ax.annotate(f'{cmap:.4f}',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # 标注 RR 和提升
    if imp > 0:
        ax.annotate(f'RR:{rr:.1f}%\n(+{imp:.1f}%)',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, -25),
                   textcoords='offset points',
                   ha='center', va='top',
                   fontsize=10, fontweight='bold', color='#27AE60')
    else:
        ax.annotate(f'RR:{rr:.1f}%',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, -25),
                   textcoords='offset points',
                   ha='center', va='top',
                   fontsize=10, fontweight='bold', color='gray')

ax.set_ylabel('跨域 mAP (NUS→COCO)', fontsize=13)
ax.set_title('图 5-7 特征 shift 鲁棒性提升', fontsize=16, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(feature_configs, fontsize=11)
ax.set_ylim(0, 0.50)
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加最终提升标注
ax.annotate(f'总计提升：+13.7%\n(71.3% → 81.1%)',
           xy=(3, 0.4056),
           xytext=(1.5, 0.46),
           fontsize=11, fontweight='bold', color='#27AE60',
           arrowprops=dict(arrowstyle='->', color='#27AE60', linewidth=2),
           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                    edgecolor='#27AE60', linewidth=1.5, alpha=0.8))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_5_7_feature_shift_robustness_improvement.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 5-7 已保存")

# ==================== 图 5-8: 综合改进效果雷达图对比 ====================
print("\n生成图 5-8: 综合改进效果雷达图对比...")

fig = plt.figure(figsize=(12, 12))
ax = fig.add_subplot(111, projection='polar')

# 评估维度
categories = ['域间隙\n鲁棒性', '比特损失\n鲁棒性', '特征 shift\n鲁棒性', '平均\n鲁棒性']
n_categories = len(categories)

# 数据（改进前 vs 改进后）
before_scores = [73.8, 92.0, 71.3, 79.0]
after_scores = [85.6, 97.0, 81.1, 87.9]
improvements = [11.8, 5.0, 9.8, 8.9]

angles = np.linspace(0, 2 * np.pi, n_categories, endpoint=False).tolist()
angles += angles[:1]  # 闭合

# 改进前
before_scores += before_scores[:1]
ax.plot(angles, before_scores, 'o-', linewidth=2.5, color='#E74C3C', markersize=10, 
       markerfacecolor='white', markeredgecolor='#E74C3C', markeredgewidth=2, 
       label='改进前', alpha=0.8, linestyle='--')
ax.fill(angles, before_scores, alpha=0.15, color='#E74C3C')

# 改进后
after_scores += after_scores[:1]
ax.plot(angles, after_scores, 's-', linewidth=2.5, color='#27AE60', markersize=10, 
       markerfacecolor='white', markeredgecolor='#27AE60', markeredgewidth=2, 
       label='改进后', alpha=0.8)
ax.fill(angles, after_scores, alpha=0.25, color='#27AE60')

# 设置角度标签
ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=11, fontweight='bold')

# 设置径向网格
ax.set_ylim(0, 100)
ax.set_yticks(np.arange(0, 101, 20))
ax.set_yticklabels([f'{i}%' for i in np.arange(0, 101, 20)], fontsize=10)
ax.grid(True)

# 添加标题
ax.set_title('图 5-8 综合改进效果雷达图对比', fontsize=16, fontweight='bold', pad=20)

# 添加图例
ax.legend(loc='upper right', fontsize=12, bbox_to_anchor=(1.3, 1.1))

# 添加提升标注
for i, (before, after, imp) in enumerate(zip(before_scores[:-1], after_scores[:-1], improvements)):
    ax.text(angles[i], (before + after) / 2, f'+{imp:.1f}%', 
           ha='center', va='center', fontsize=10, color='#27AE60', fontweight='bold',
           bbox=dict(boxstyle='round,pad=0.2', facecolor='white', 
                    edgecolor='#27AE60', linewidth=1, alpha=0.8))

# 添加关键成果说明
key_achievements = (
    '关键成果：\n'
    '✅ 域间隙鲁棒性：73.8% → 85.6% (+16.0%)\n'
    '✅ 比特损失鲁棒性：92.0% → 97.0% (+5.4%)\n'
    '✅ 特征 shift 鲁棒性：71.3% → 81.1% (+13.7%)\n'
    '✅ 平均鲁棒性：79.0% → 87.9% (+11.3%)'
)
ax.text(0.5, 0.1, key_achievements, transform=ax.transAxes, 
       fontsize=10, ha='center', va='center',
       bbox=dict(boxstyle='round,pad=0.4', facecolor='#E8F8F5', 
                edgecolor='#27AE60', linewidth=1.5, alpha=0.9))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_5_8_comprehensive_improvement_radar.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 5-8 已保存")

print("\n" + "=" * 80)
print("所有图表生成完成！")
print("=" * 80)
print(f"\n输出目录：{output_dir}")
print("\n生成的图表：")
print("  1. figure_5_5_domain_gap_robustness_improvement.png - 域间隙鲁棒性提升")
print("  2. figure_5_6_bit_loss_robustness_improvement.png - 比特损失鲁棒性提升")
print("  3. figure_5_7_feature_shift_robustness_improvement.png - 特征 shift 鲁棒性提升")
print("  4. figure_5_8_comprehensive_improvement_radar.png - 综合改进效果雷达图")
print("\n" + "=" * 80)
