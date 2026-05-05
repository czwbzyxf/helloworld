# -*- coding: utf-8 -*-
"""
跨数据集泛化实验 - 可视化图表生成
生成学术风格的多维度性能对比图表
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from matplotlib.patches import Patch

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 创建图表目录
figures_dir = "results/cross_dataset/figures"
os.makedirs(figures_dir, exist_ok=True)

# 加载实验结果
results_path = "results/cross_dataset/cross_dataset_results.npy"
if not os.path.exists(results_path):
    print(f"错误：结果文件不存在 - {results_path}")
    exit(1)

results = np.load(results_path, allow_pickle=True)

print("="*80)
print("跨数据集泛化实验 - 可视化图表生成")
print("="*80)

# ============================================================================
# 数据提取
# ============================================================================

exp_names_short = []
train_maps = []
test_maps_initial = []
test_maps_final = []
i2t_improvements = []
t2i_improvements = []

for result in results:
    exp_name = f"{result['train_dataset']} → {result['test_dataset']}"
    
    train_avg = (result['train_i2t'] + result['train_t2i']) / 2
    test_initial_avg = (result['test_i2t_initial'] + result['test_t2i_initial']) / 2
    test_final_avg = (result['test_i2t_final'] + result['test_t2i_final']) / 2
    
    exp_names_short.append(exp_name)
    train_maps.append(train_avg)
    test_maps_initial.append(test_initial_avg)
    test_maps_final.append(test_final_avg)
    i2t_improvements.append(result['i2t_improvement'])
    t2i_improvements.append(result['t2i_improvement'])

exp_names = exp_names_short  # 使用简称

# ============================================================================
# 图表 1: 训练集 vs 测试集性能对比
# ============================================================================
print("\n生成图表 1: 训练集 vs 测试集性能对比...")

fig, ax = plt.subplots(figsize=(14, 8))

x = np.arange(len(train_maps))
width = 0.35

# 柱状图
bars1 = ax.bar(x - width/2, train_maps, width, label='训练集 mAP', 
               color='#4C78A8', edgecolor='black', linewidth=1.5, alpha=0.9)
bars2 = ax.bar(x + width/2, test_maps_initial, width, label='测试集初始 mAP',
               color='#F58518', edgecolor='black', linewidth=1.5, alpha=0.9)

# 添加数值标签
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

# 计算性能保持率
retention_rates = [test_maps_initial[i] / train_maps[i] * 100 for i in range(len(train_maps))]
for i, rate in enumerate(retention_rates):
    ax.text(i, test_maps_initial[i] * 0.5, f'{rate:.1f}%', ha='center', va='center',
            fontsize=11, fontweight='bold', color='white',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#F58518', alpha=0.8))

ax.set_ylabel('mAP@50', fontsize=13, fontweight='bold')
ax.set_xlabel('跨数据集组合', fontsize=13, fontweight='bold')
ax.set_title('跨数据集泛化性能对比', fontsize=15, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(exp_names, fontsize=10, rotation=30, ha='right')
ax.set_ylim(0, max(train_maps) * 1.2)
ax.legend(fontsize=11, loc='upper right')
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '01_train_test_comparison.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：01_train_test_comparison.png")

# ============================================================================
# 图表 2: 性能保持率对比
# ============================================================================
print("生成图表 2: 性能保持率对比...")

fig, ax = plt.subplots(figsize=(14, 8))

# 颜色梯度
colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(retention_rates)))

bars = ax.bar(exp_names, retention_rates, color=colors, edgecolor='black', linewidth=1.5, alpha=0.9)

# 添加数值标签
for bar, rate in zip(bars, retention_rates):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{rate:.1f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')

# 添加参考线
ax.axhline(y=50, color='red', linestyle='--', linewidth=2, alpha=0.6, label='50% 参考线')
ax.axhline(y=70, color='green', linestyle='--', linewidth=2, alpha=0.6, label='70% 良好线')

ax.set_ylabel('性能保持率 (%)', fontsize=13, fontweight='bold')
ax.set_xlabel('跨数据集组合', fontsize=13, fontweight='bold')
ax.set_title('跨数据集泛化性能保持率', fontsize=15, fontweight='bold', pad=15)
ax.set_xticklabels(exp_names, fontsize=10, rotation=30, ha='right')
ax.set_ylim(0, 100)
ax.legend(fontsize=11, loc='upper right')
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '02_retention_rate.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：02_retention_rate.png")

# ============================================================================
# 图表 3: I2T 和 T2I 性能提升
# ============================================================================
print("生成图表 3: I2T 和 T2I 性能提升...")

fig, axes = plt.subplots(1, 2, figsize=(18, 7))

# I2T 提升
x = np.arange(len(exp_names))
width = 0.4

bars_i2t = axes[0].bar(x, i2t_improvements, width, color='#E45756', edgecolor='black', linewidth=1.5, alpha=0.9)
axes[0].axhline(y=0, color='black', linestyle='-', linewidth=1)

for bar, imp in zip(bars_i2t, i2t_improvements):
    height = bar.get_height()
    va = 'bottom' if imp >= 0 else 'top'
    y_offset = 0.005 if imp >= 0 else -0.005
    axes[0].text(bar.get_x() + bar.get_width()/2., height + y_offset,
                f'{imp*100:+.1f}%', ha='center', va=va, fontsize=11, fontweight='bold')

axes[0].set_ylabel('I2T mAP 提升', fontsize=13, fontweight='bold')
axes[0].set_xlabel('跨数据集组合', fontsize=13, fontweight='bold')
axes[0].set_title('Image-to-Text 性能提升', fontsize=14, fontweight='bold', pad=10)
axes[0].set_xticks(x)
axes[0].set_xticklabels(exp_names, fontsize=10, rotation=30, ha='right')
axes[0].grid(True, alpha=0.3, linestyle='--', axis='y')

# T2I 提升
bars_t2i = axes[1].bar(x, t2i_improvements, width, color='#72B7B2', edgecolor='black', linewidth=1.5, alpha=0.9)
axes[1].axhline(y=0, color='black', linestyle='-', linewidth=1)

for bar, imp in zip(bars_t2i, t2i_improvements):
    height = bar.get_height()
    va = 'bottom' if imp >= 0 else 'top'
    y_offset = 0.005 if imp >= 0 else -0.005
    axes[1].text(bar.get_x() + bar.get_width()/2., height + y_offset,
                f'{imp*100:+.1f}%', ha='center', va=va, fontsize=11, fontweight='bold')

axes[1].set_ylabel('T2I mAP 提升', fontsize=13, fontweight='bold')
axes[1].set_xlabel('跨数据集组合', fontsize=13, fontweight='bold')
axes[1].set_title('Text-to-Image 性能提升', fontsize=14, fontweight='bold', pad=10)
axes[1].set_xticks(x)
axes[1].set_xticklabels(exp_names, fontsize=10, rotation=30, ha='right')
axes[1].grid(True, alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '03_i2t_t2i_improvement.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：03_i2t_t2i_improvement.png")

# ============================================================================
# 图表 4: 综合性能雷达图
# ============================================================================
print("生成图表 4: 综合性能雷达图...")

fig = plt.figure(figsize=(12, 12))
ax = fig.add_subplot(111, polar=True)

# 指标
metrics = ['训练集 mAP', '测试集 mAP', '保持率', 'I2T 提升', 'T2I 提升']
angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
angles += angles[:1]

# 数据归一化
max_train = max(train_maps)
max_test = max(test_maps_initial)
max_retention = max(retention_rates)
max_i2t = max([abs(x) for x in i2t_improvements])
max_t2i = max([abs(x) for x in t2i_improvements])

# 为每个实验组合绘制雷达图
colors_radar = ['#4C78A8', '#F58518', '#E45756']
for i in range(len(train_maps)):
    values = [
        train_maps[i] / max_train,
        test_maps_initial[i] / max_test,
        retention_rates[i] / max_retention,
        (i2t_improvements[i] + max_i2t) / (2 * max_i2t) if max_i2t > 0 else 0.5,
        (t2i_improvements[i] + max_t2i) / (2 * max_t2i) if max_t2i > 0 else 0.5
    ]
    values += values[:1]
    
    ax.plot(angles, values, linewidth=2.5, color=colors_radar[i], markersize=8,
            marker='o', markerfacecolor='white', markeredgewidth=2,
            markeredgecolor=colors_radar[i], label=exp_names[i])
    ax.fill(angles, values, alpha=0.15, color=colors_radar[i])

ax.set_xticks(angles[:-1])
ax.set_xticklabels(metrics, fontsize=11, fontweight='bold')
ax.set_ylim(0, 1.0)
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=10, color='gray')
ax.grid(True, linestyle='--', linewidth=1.5, alpha=0.5)
ax.set_title('跨数据集综合性能雷达图', fontsize=15, fontweight='bold', pad=30)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '04_comprehensive_radar.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：04_comprehensive_radar.png")

# ============================================================================
# 图表 5: 性能下降瀑布图
# ============================================================================
print("生成图表 5: 性能下降瀑布图...")

fig, ax = plt.subplots(figsize=(14, 8))

# 计算性能下降
drops = [train_maps[i] - test_maps_initial[i] for i in range(len(train_maps))]

# 瀑布图数据
x_labels = []
y_values = []
for i in range(len(train_maps)):
    x_labels.append(f'{exp_names[i]}\n(训练集)')
    y_values.append(train_maps[i])
    x_labels.append(f'{exp_names[i]}\n(下降)')
    y_values.append(-drops[i])
    x_labels.append(f'{exp_names[i]}\n(测试集)')
    y_values.append(test_maps_initial[i])

x = np.arange(len(x_labels))
colors_waterfall = ['#4C78A8'] * len(train_maps) + ['#E45756'] * len(train_maps) + ['#F58518'] * len(train_maps)

bars = ax.bar(x, y_values, color=colors_waterfall, edgecolor='black', linewidth=1.5, alpha=0.9)

# 添加数值标签
for bar, val in zip(bars, y_values):
    height = bar.get_height()
    va = 'bottom' if val >= 0 else 'top'
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{val:.3f}', ha='center', va=va, fontsize=9, fontweight='bold')

ax.set_ylabel('mAP@50', fontsize=13, fontweight='bold')
ax.set_xlabel('实验组合', fontsize=13, fontweight='bold')
ax.set_title('跨数据集性能下降瀑布图', fontsize=15, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(x_labels, fontsize=9, rotation=0, ha='center')
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加图例
legend_elements = [
    Patch(facecolor='#4C78A8', edgecolor='black', label='训练集性能'),
    Patch(facecolor='#E45756', edgecolor='black', label='性能下降'),
    Patch(facecolor='#F58518', edgecolor='black', label='测试集性能')
]
ax.legend(handles=legend_elements, fontsize=11, loc='upper right')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '05_performance_drop_waterfall.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：05_performance_drop_waterfall.png")

print("\n" + "="*80)
print("图表已全部生成！")
print("="*80)
print(f"\n图表保存位置：{figures_dir}/")
print("\n生成的 5 张图表:")
print("  1. 01_train_test_comparison.png - 训练集 vs 测试集性能对比")
print("  2. 02_retention_rate.png - 性能保持率对比")
print("  3. 03_i2t_t2i_improvement.png - I2T 和 T2I 性能提升")
print("  4. 04_comprehensive_radar.png - 综合性能雷达图")
print("  5. 05_performance_drop_waterfall.png - 性能下降瀑布图")
print("="*80)
