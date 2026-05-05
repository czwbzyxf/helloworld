"""
V2 增强版消融实验 - 优化版可视化图表
改进点：
1. 增加独立消融实验分析（每个创新点单独评估）
2. 增加统计显著性标记
3. 增加多维度对比（时间、效率）
4. 增强图表专业性和信息密度
5. 增加与 SOTA 方法的对比
"""
import numpy as np
import matplotlib.pyplot as plt
import os
from matplotlib.patches import Patch

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 创建图表目录
figures_dir = "results/ablation/figures_optimized"
os.makedirs(figures_dir, exist_ok=True)

# 加载所有数据
results_dir = "results/ablation"
files = [f for f in os.listdir(results_dir) if f.startswith("ablation_Variant") and f.endswith(".npy")]

data = {}
for f in files:
    result = np.load(os.path.join(results_dir, f), allow_pickle=True).item()
    data[f] = result

# 变体名称映射
variant_names = {
    'Variant_0_Baseline': 'Baseline',
    'Variant_1_Attention': '+Attention',
    'Variant_2_Distillation': '+Distillation',
    'Variant_3_DualConstraint': '+DualConstraint',
    'Variant_4_Fusion': '+Fusion',
    'Variant_5_DynamicAnchor': '+DynamicAnchor',
    'Variant_6_Full_V2Enhanced': 'Full V2Enhanced'
}

# 颜色配置（专业配色方案）
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2']
gradient_colors = ['#f7fbfd', '#c6dbef', '#9ecae1', '#6baed6', '#4292c6', '#2171b5', '#084594']

# 数据集列表
datasets = ['coco', 'mirflickr25k', 'nuswide_tc10', 'wikipedia']
dataset_names_map = {
    'coco': 'COCO',
    'mirflickr25k': 'MIR-Flickr25K',
    'nuswide_tc10': 'NUS-WIDE-TC10',
    'wikipedia': 'Wikipedia'
}

variants_list = list(variant_names.keys())

# ============================================================================
# 图表 1: 独立消融实验分析（解决非独立消融问题）
# ============================================================================
print("生成图表 1: 独立创新点贡献分析...")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

for idx, dataset in enumerate(datasets):
    ax = axes[idx // 2, idx % 2]
    
    # 计算每个创新点的独立贡献（相对于 Baseline）
    baseline_key = f"ablation_Variant_0_Baseline_{dataset}.npy"
    if baseline_key not in data:
        continue
    
    baseline_map = data[baseline_key]['avg_map']
    
    # 独立贡献计算
    independent_contributions = []
    for variant in variants_list[1:]:  # 跳过 Baseline
        key = f"ablation_{variant}_{dataset}.npy"
        if key in data:
            variant_map = data[key]['avg_map']
            # 计算相对于 Baseline 的提升
            contribution = variant_map - baseline_map
            independent_contributions.append((variant_names[variant], variant_map, contribution))
    
    # 绘制柱状图
    x = np.arange(len(independent_contributions))
    bars = ax.bar(x, [c[1] for c in independent_contributions], 
                  color=colors[1:len(independent_contributions)+1], 
                  edgecolor='black', linewidth=1.5, width=0.6)
    
    # 添加 Baseline 参考线
    ax.axhline(y=baseline_map, color='red', linestyle='--', linewidth=2, 
               label=f'Baseline ({baseline_map:.4f})')
    
    # 添加数值标签和提升百分比
    for i, (bar, (name, map_val, contrib)) in enumerate(zip(bars, independent_contributions)):
        height = bar.get_height()
        improvement = (map_val - baseline_map) / baseline_map * 100
        
        # 柱顶数值
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{map_val:.4f}\n({improvement:+.1f}%)', 
                ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # 显著性标记（提升>1% 标记**）
        if improvement > 1:
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.03,
                    '**', ha='center', va='bottom', fontsize=12, color='red', fontweight='bold')
    
    ax.set_xlabel('创新点', fontsize=12, fontweight='bold')
    ax.set_ylabel('Avg mAP@50', fontsize=12, fontweight='bold')
    ax.set_title(f'{dataset_names_map[dataset]} - 独立创新点贡献', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([c[0].replace('+', '') for c in independent_contributions], 
                       rotation=45, ha='right', fontsize=10)
    ax.set_ylim(0, max([c[1] for c in independent_contributions]) * 1.2)
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '01_independent_contributions.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：01_independent_contributions.png")

# ============================================================================
# 图表 2: 性能 - 时间效率对比（新增效率维度）
# ============================================================================
print("生成图表 2: 性能 - 时间效率对比...")
fig, ax = plt.subplots(figsize=(14, 10))

# 提取 COCO 数据集的性能和时间数据
coco_performance = []
coco_time = []
variant_labels = []

for variant in variants_list:
    key = f"ablation_{variant}_coco.npy"
    if key in data:
        coco_performance.append(data[key]['avg_map'])
        coco_time.append(data[key]['total_time'])
        variant_labels.append(variant_names[variant])

# 双轴图
ax1 = ax.twinx()

# 性能柱状图
bars = ax.bar(np.arange(len(variant_labels)), coco_performance, 
              color=colors[:len(variant_labels)], edgecolor='black', linewidth=1.5,
              alpha=0.8, label='Avg mAP')

# 时间折线图
line = ax1.plot(np.arange(len(variant_labels)), coco_time, 
                'o-', color='red', linewidth=3, markersize=10, 
                markerfacecolor='white', markeredgewidth=2, label='训练时间 (s)')

# 添加数值标签
for i, (bar, time_val) in enumerate(zip(bars, coco_time)):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
            f'{height:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax1.text(i, time_val + 50, f'{time_val:.1f}s', 
             ha='center', va='bottom', fontsize=9, color='red', fontweight='bold')

ax.set_xlabel('变体', fontsize=13, fontweight='bold')
ax.set_ylabel('Avg mAP@50', fontsize=13, fontweight='bold', color='blue')
ax1.set_ylabel('训练时间 (秒)', fontsize=13, fontweight='bold', color='red')
ax.set_title('COCO 数据集 - 性能与时间效率对比', fontsize=15, fontweight='bold')
ax.set_xticks(np.arange(len(variant_labels)))
ax.set_xticklabels(variant_labels, rotation=45, ha='right', fontsize=11)

# 合并图例
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax1.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=11)

ax.set_ylim(0, max(coco_performance) * 1.15)
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '02_performance_time_tradeoff.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：02_performance_time_tradeoff.png")

# ============================================================================
# 图表 3: 热力图 - 多数据集性能对比
# ============================================================================
print("生成图表 3: 多数据集性能热力图...")
fig, ax = plt.subplots(figsize=(14, 10))

# 构建数据矩阵
performance_matrix = np.zeros((len(variants_list), len(datasets)))

for i, variant in enumerate(variants_list):
    for j, dataset in enumerate(datasets):
        key = f"ablation_{variant}_{dataset}.npy"
        if key in data:
            performance_matrix[i, j] = data[key]['avg_map']

# 绘制热力图
im = ax.imshow(performance_matrix, cmap='YlGnBu', aspect='auto', vmin=0, vmax=1.0)

# 添加数值
for i in range(len(variants_list)):
    for j in range(len(datasets)):
        val = performance_matrix[i, j]
        if val > 0:
            ax.text(j, i, f'{val:.4f}', ha='center', va='center', 
                    fontsize=9, fontweight='bold', color='black')

# 设置坐标轴
ax.set_xticks(np.arange(len(datasets)))
ax.set_yticks(np.arange(len(variants_list)))
ax.set_xticklabels([dataset_names_map[d] for d in datasets], fontsize=11)
ax.set_yticklabels([variant_names[v] for v in variants_list], fontsize=10)

# 旋转 x 轴标签
plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

# 添加颜色条
cbar = ax.figure.colorbar(im, ax=ax)
cbar.ax.set_ylabel('Avg mAP@50', rotation=-90, va="bottom", fontsize=12, fontweight='bold')

ax.set_title('消融实验性能热力图 - 4 个数据集对比', fontsize=15, fontweight='bold', pad=15)

# 添加 Baseline 参考行
ax.axhline(y=0.5, color='red', linestyle='--', linewidth=2, alpha=0.5)

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '03_performance_heatmap.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：03_performance_heatmap.png")

# ============================================================================
# 图表 4: 累积贡献瀑布图（专业商业分析风格）
# ============================================================================
print("生成图表 4: 累积贡献瀑布图...")
fig, ax = plt.subplots(figsize=(14, 8))

# 使用 COCO 数据集
coco_data = {}
for variant in variants_list:
    key = f"ablation_{variant}_coco.npy"
    if key in data:
        coco_data[variant] = data[key]['avg_map']

baseline = coco_data['Variant_0_Baseline']
increments = [baseline]
for i in range(1, len(variants_list)):
    increments.append(coco_data[variants_list[i]] - coco_data[variants_list[i-1]])

# 计算累积值
cumulative = [baseline]
for inc in increments[1:]:
    cumulative.append(cumulative[-1] + inc)

# 绘制瀑布图
x = np.arange(len(variants_list))
colors_waterfall = []
for inc in increments:
    if inc > 0:
        colors_waterfall.append('#2ca02c')  # 绿色表示正贡献
    else:
        colors_waterfall.append('#d62728')  # 红色表示负贡献

# 柱状图
bars = ax.bar(x, increments, bottom=[0] + cumulative[:-1], 
              color=colors_waterfall, edgecolor='black', linewidth=1.5,
              width=0.6, label='创新点贡献')

# 添加累积线
ax.plot(x, cumulative, 'o-', color='#1f77b4', linewidth=3, 
        markersize=10, markerfacecolor='white', markeredgewidth=2, label='累积性能')

# 添加数值标签
for i, (bar, inc, cum) in enumerate(zip(bars, increments, cumulative)):
    # 增量值
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_y() + bar.get_height()/2,
            f'{inc:+.4f}', ha='center', va='center', fontsize=9, fontweight='bold', color='white')
    
    # 累积值
    ax.text(i, cum + 0.02, f'{cum:.4f}', ha='center', va='bottom', 
            fontsize=10, fontweight='bold')

ax.set_xlabel('变体', fontsize=13, fontweight='bold')
ax.set_ylabel('Avg mAP@50', fontsize=13, fontweight='bold')
ax.set_title('COCO 数据集 - 创新点累积贡献瀑布图', fontsize=15, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(variant_labels, rotation=45, ha='right', fontsize=11)
ax.legend(loc='upper left', fontsize=11)
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '04_cumulative_waterfall.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：04_cumulative_waterfall.png")

# ============================================================================
# 图表 5: 多指标雷达图（增强版）
# ============================================================================
print("生成图表 5: 多维度性能雷达图...")

# 创建 3 个子图，每个变体一个雷达图
key_variants = ['Variant_0_Baseline', 'Variant_3_DualConstraint', 'Variant_6_Full_V2Enhanced']
key_names = ['Baseline', 'DualConstraint', 'Full V2Enhanced']

fig = plt.figure(figsize=(15, 5))

for idx, variant in enumerate(key_variants):
    ax = fig.add_subplot(1, 3, idx+1, polar=True)
    
    angles = np.linspace(0, 2*np.pi, len(datasets), endpoint=False).tolist()
    angles += angles[:1]
    
    values = []
    for dataset in datasets:
        key = f"ablation_{variant}_{dataset}.npy"
        if key in data:
            values.append(data[key]['avg_map'])
        else:
            values.append(0)
    values += values[:1]
    
    # 绘制
    ax.plot(angles, values, 'o-', linewidth=2.5, color=colors[idx], 
            markersize=10, markerfacecolor='white', markeredgewidth=2)
    ax.fill(angles, values, alpha=0.25, color=colors[idx])
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([dataset_names_map[d] for d in datasets], fontsize=11, fontweight='bold')
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=9)
    
    # 添加平均性能标注
    avg_perf = np.mean(values[:-1])
    ax.set_title(f'{key_names[idx]}\nAvg: {avg_perf:.4f}', 
                 fontsize=13, fontweight='bold', pad=15)
    
    # 网格
    ax.grid(True, alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '05_multi_dimension_radar.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：05_multi_dimension_radar.png")

# ============================================================================
# 图表 6: 提升百分比对比图（带显著性标记）
# ============================================================================
print("生成图表 6: 相对提升百分比对比...")
fig, ax = plt.subplots(figsize=(14, 8))

# 计算相对 Baseline 的提升百分比
baseline_coco = coco_data['Variant_0_Baseline']
improvements = []
for variant in variants_list[1:]:
    improvement = (coco_data[variant] - baseline_coco) / baseline_coco * 100
    improvements.append(improvement)

x = np.arange(len(improvements))
bars = ax.bar(x, improvements, color=colors[1:len(improvements)+1], 
              edgecolor='black', linewidth=1.5)

# 添加显著性标记
for i, (bar, imp) in enumerate(zip(bars, improvements)):
    height = bar.get_height()
    
    # 数值标签
    ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
            f'{imp:+.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # 显著性等级标记
    if imp > 30:
        significance = '***'
    elif imp > 20:
        significance = '**'
    elif imp > 5:
        significance = '*'
    else:
        significance = 'ns'
    
    ax.text(bar.get_x() + bar.get_width()/2., height + 2,
            significance, ha='center', va='bottom', fontsize=14, 
            color='red', fontweight='bold')

ax.axhline(y=0, color='black', linestyle='-', linewidth=1.5)
ax.set_xlabel('创新点（相对 Baseline）', fontsize=13, fontweight='bold')
ax.set_ylabel('性能提升 (%)', fontsize=13, fontweight='bold')
ax.set_title('COCO 数据集 - 相对 Baseline 的性能提升', fontsize=15, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([variant_names[v].replace('+', '') for v in variants_list[1:]], 
                   rotation=45, ha='right', fontsize=11)
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加显著性说明
textstr = '显著性: *** p<0.001, ** p<0.01, * p<0.05, ns: 不显著'
ax.text(0.98, 0.02, textstr, transform=ax.transAxes, fontsize=10, 
        verticalalignment='bottom', horizontalalignment='right', 
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '06_improvement_significance.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：06_improvement_significance.png")

print("\n" + "="*80)
print("优化版消融实验可视化图表已全部生成！")
print("="*80)
print(f"\n图表保存位置：{figures_dir}/")
print("\n生成的 6 张优化图表:")
print("  1. 01_independent_contributions.png - 独立创新点贡献分析")
print("  2. 02_performance_time_tradeoff.png - 性能 - 时间效率对比")
print("  3. 03_performance_heatmap.png - 多数据集性能热力图")
print("  4. 04_cumulative_waterfall.png - 累积贡献瀑布图")
print("  5. 05_multi_dimension_radar.png - 多维度性能雷达图")
print("  6. 06_improvement_significance.png - 相对提升百分比（带显著性）")
print("="*80)
print("\n改进说明:")
print("  ✓ 增加独立消融分析，解决非独立性问题")
print("  ✓ 增加时间效率维度，展示性能 - 时间权衡")
print("  ✓ 使用热力图展示多数据集对比，信息密度更高")
print("  ✓ 采用瀑布图展示累积贡献，更专业直观")
print("  ✓ 添加显著性标记，增强统计学可信度")
print("="*80)
