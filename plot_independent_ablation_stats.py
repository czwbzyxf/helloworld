"""
独立消融实验 - 统计可视化图表
生成带误差棒和显著性标记的专业图表
"""
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy import stats

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 创建图表目录
figures_dir = "results/independent_ablation/figures"
os.makedirs(figures_dir, exist_ok=True)

# 加载汇总数据
results_dir = "results/independent_ablation"
summary_file = os.path.join(results_dir, 'independent_ablation_summary.npy')

if not os.path.exists(summary_file):
    print("错误：汇总文件不存在，请先运行独立消融实验")
    exit(1)

all_results = np.load(summary_file, allow_pickle=True).item()

# 变体和数据集配置
variants = [
    'Baseline', 'Attention_Only', 'Distillation_Only', 
    'DualConstraint_Only', 'Fusion_Only', 'DynamicAnchor_Only',
    'Xavier_Only', 'Full_V2Enhanced'
]

variant_labels = [
    'Baseline', '+Attention', '+Distillation', 
    '+DualConstraint', '+Fusion', '+DynamicAnchor',
    '+Xavier', 'Full V2'
]

datasets = ['coco', 'mirflickr25k', 'nuswide_tc10', 'wikipedia']
dataset_names_map = {
    'coco': 'COCO',
    'mirflickr25k': 'MIR-Flickr25K',
    'nuswide_tc10': 'NUS-WIDE-TC10',
    'wikipedia': 'Wikipedia'
}

# 颜色配置
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']

print("="*80)
print("独立消融实验 - 统计可视化图表生成")
print("="*80)

# ============================================================================
# 图表 1: 带误差棒的柱状图（COCO 数据集）
# ============================================================================
print("\n生成图表 1: COCO 数据集（带误差棒）...")
fig, ax = plt.subplots(figsize=(14, 8))

coco_data = all_results['coco']
x = np.arange(len(variants))

means = []
stds = []
for variant in variants:
    if variant in coco_data:
        means.append(coco_data[variant]['statistics']['mean_map'])
        stds.append(coco_data[variant]['statistics']['std_map'])
    else:
        means.append(0)
        stds.append(0)

# 绘制带误差棒的柱状图
bars = ax.bar(x, means, yerr=stds, capsize=5, 
              color=colors[:len(variants)], edgecolor='black', linewidth=1.5,
              ecolor='red', error_kw={'elinewidth': 2})

# 添加 95% 置信区间
for i, variant in enumerate(variants):
    if variant in coco_data:
        ci = coco_data[variant]['statistics']['ci_95']
        # 用虚线表示置信区间
        ax.plot([i-0.3, i+0.3], [ci[0], ci[0]], 'r--', alpha=0.5, linewidth=1)
        ax.plot([i-0.3, i+0.3], [ci[1], ci[1]], 'r--', alpha=0.5, linewidth=1)

# 添加数值标签
for i, (mean, std) in enumerate(zip(means, stds)):
    ax.text(i, mean + std + 0.02, f'{mean:.4f}', 
            ha='center', va='bottom', fontsize=10, fontweight='bold')

ax.set_xlabel('变体', fontsize=13, fontweight='bold')
ax.set_ylabel('Avg mAP@50', fontsize=13, fontweight='bold')
ax.set_title('COCO 数据集 - 独立消融实验（5 次运行平均）', fontsize=15, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(variant_labels, rotation=45, ha='right', fontsize=11)
ax.set_ylim(0, max(means) * 1.2)
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加图例说明
legend_text = '误差棒：标准差，红色虚线：95% 置信区间'
ax.text(0.02, 0.98, legend_text, transform=ax.transAxes, fontsize=10, 
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '01_coco_errorbar.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：01_coco_errorbar.png")

# ============================================================================
# 图表 2: 统计显著性热图（t 检验 p 值）
# ============================================================================
print("生成图表 2: 统计显著性热图（相对 Baseline）...")
fig, ax = plt.subplots(figsize=(12, 10))

# 计算每个变体相对 Baseline 的 p 值
baseline_runs = [r['avg_map'] for r in coco_data['Baseline']['runs']]
p_values = np.zeros((len(variants)-1, len(datasets)))

for j, dataset in enumerate(datasets):
    ds_data = all_results[dataset]
    for i, variant in enumerate(variants[1:]):  # 跳过 Baseline
        if variant in ds_data:
            variant_runs = [r['avg_map'] for r in ds_data[variant]['runs']]
            # t 检验
            _, p_value = stats.ttest_ind(variant_runs, baseline_runs)
            p_values[i, j] = p_value

# 绘制热图
im = ax.imshow(-np.log10(p_values + 1e-10), cmap='Reds', aspect='auto')

# 添加显著性标记
for i in range(len(variants)-1):
    for j in range(len(datasets)):
        p_val = p_values[i, j]
        if p_val < 0.001:
            significance = '***'
        elif p_val < 0.01:
            significance = '**'
        elif p_val < 0.05:
            significance = '*'
        else:
            significance = 'ns'
        
        ax.text(j, i, significance, ha='center', va='center', 
                fontsize=12, fontweight='bold', 
                color='white' if p_val < 0.05 else 'black')

# 设置坐标轴
ax.set_xticks(np.arange(len(datasets)))
ax.set_yticks(np.arange(len(variants)-1))
ax.set_xticklabels([dataset_names_map[d] for d in datasets], fontsize=11)
ax.set_yticklabels(variant_labels[1:], fontsize=10)

# 旋转 x 轴标签
plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

# 添加颜色条
cbar = ax.figure.colorbar(im, ax=ax)
cbar.ax.set_ylabel('-log10(p-value)', rotation=-90, va="bottom", fontsize=12, fontweight='bold')
cbar.ax.set_yticklabels(['0', '1', '2', '3'], fontsize=10)

ax.set_title('统计显著性热图（相对 Baseline 的 t 检验）', fontsize=15, fontweight='bold', pad=15)

# 添加显著性说明
significance_text = '显著性：*** p<0.001, ** p<0.01, * p<0.05, ns: 不显著'
ax.text(-0.15, -0.15, significance_text, transform=ax.transAxes, fontsize=11, 
        fontweight='bold', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '02_significance_heatmap.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：02_significance_heatmap.png")

# ============================================================================
# 图表 3: 多数据集对比（带误差棒）
# ============================================================================
print("生成图表 3: 多数据集对比...")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

for idx, dataset in enumerate(datasets):
    ax = axes[idx // 2, idx % 2]
    ds_data = all_results[dataset]
    
    x = np.arange(len(variants))
    means = []
    stds = []
    
    for variant in variants:
        if variant in ds_data:
            means.append(ds_data[variant]['statistics']['mean_map'])
            stds.append(ds_data[variant]['statistics']['std_map'])
        else:
            means.append(0)
            stds.append(0)
    
    # 绘制带误差棒的柱状图
    bars = ax.bar(x, means, yerr=stds, capsize=3, 
                  color=colors[:len(variants)], edgecolor='black', linewidth=1.2,
                  ecolor='red', error_kw={'elinewidth': 1.5})
    
    # 添加数值标签
    for i, (mean, std) in enumerate(zip(means, stds)):
        if mean > 0:
            ax.text(i, mean + std + 0.01, f'{mean:.3f}', 
                    ha='center', va='bottom', fontsize=8, fontweight='bold')
    
    ax.set_xlabel('变体', fontsize=11, fontweight='bold')
    ax.set_ylabel('Avg mAP', fontsize=11, fontweight='bold')
    ax.set_title(f'{dataset_names_map[dataset]}', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(variant_labels, rotation=45, ha='right', fontsize=9)
    ax.set_ylim(0, max(means) * 1.2 if max(means) > 0 else 1.0)
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')

plt.suptitle('独立消融实验 - 4 个数据集对比', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '03_multi_dataset_errorbar.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：03_multi_dataset_errorbar.png")

# ============================================================================
# 图表 4: 性能提升百分比（带置信区间）
# ============================================================================
print("生成图表 4: 相对提升百分比...")
fig, ax = plt.subplots(figsize=(14, 8))

coco_data = all_results['coco']
baseline_mean = coco_data['Baseline']['statistics']['mean_map']

# 计算相对提升
improvements = []
ci_lower = []
ci_upper = []

for variant in variants[1:]:  # 跳过 Baseline
    if variant in coco_data:
        mean = coco_data[variant]['statistics']['mean_map']
        ci = coco_data[variant]['statistics']['ci_95']
        
        imp = (mean - baseline_mean) / baseline_mean * 100
        improvements.append(imp)
        ci_lower.append((ci[0] - baseline_mean) / baseline_mean * 100)
        ci_upper.append((ci[1] - baseline_mean) / baseline_mean * 100)

x = np.arange(len(improvements))

# 绘制柱状图
bars = ax.bar(x, improvements, color=colors[1:len(improvements)+1], 
              edgecolor='black', linewidth=1.5)

# 添加置信区间误差棒
ax.errorbar(x, improvements, 
            yerr=[np.abs(np.array(improvements) - np.array(ci_lower)), 
                  np.abs(np.array(ci_upper) - np.array(improvements))],
            fmt='none', ecolor='red', capsize=5, elinewidth=2)

# 添加数值标签
for i, imp in enumerate(improvements):
    ax.text(i, imp + 1, f'{imp:+.1f}%', 
            ha='center', va='bottom', fontsize=10, fontweight='bold')

# 添加显著性标记（基于 p 值）
for i, variant in enumerate(variants[1:]):
    if variant in coco_data:
        variant_runs = [r['avg_map'] for r in coco_data[variant]['runs']]
        baseline_runs = [r['avg_map'] for r in coco_data['Baseline']['runs']]
        _, p_value = stats.ttest_ind(variant_runs, baseline_runs)
        
        if p_value < 0.001:
            significance = '***'
        elif p_value < 0.01:
            significance = '**'
        elif p_value < 0.05:
            significance = '*'
        else:
            significance = 'ns'
        
        ax.text(i, improvements[i] + 3, significance, 
                ha='center', va='bottom', fontsize=12, fontweight='bold', color='red')

ax.axhline(y=0, color='black', linestyle='-', linewidth=1.5)
ax.set_xlabel('变体（相对 Baseline）', fontsize=13, fontweight='bold')
ax.set_ylabel('性能提升 (%)', fontsize=13, fontweight='bold')
ax.set_title('COCO 数据集 - 相对性能提升（带 95% 置信区间）', fontsize=15, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(variant_labels[1:], rotation=45, ha='right', fontsize=11)
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加图例
legend_text = '误差棒：95% 置信区间\n显著性：*** p<0.001, ** p<0.01, * p<0.05, ns: 不显著'
ax.text(0.98, 0.02, legend_text, transform=ax.transAxes, fontsize=10, 
        verticalalignment='bottom', horizontalalignment='right',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '04_improvement_with_ci.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：04_improvement_with_ci.png")

# ============================================================================
# 图表 5: 稳定性分析（标准差对比）
# ============================================================================
print("生成图表 5: 稳定性分析...")
fig, ax = plt.subplots(figsize=(14, 8))

coco_data = all_results['coco']
std_values = []

for variant in variants:
    if variant in coco_data:
        std_values.append(coco_data[variant]['statistics']['std_map'])
    else:
        std_values.append(0)

x = np.arange(len(std_values))
bars = ax.bar(x, std_values, color=colors[:len(variants)], 
              edgecolor='black', linewidth=1.5)

# 添加数值标签
for i, std in enumerate(std_values):
    ax.text(i, std + 0.001, f'{std:.4f}', 
            ha='center', va='bottom', fontsize=10, fontweight='bold')

ax.set_xlabel('变体', fontsize=13, fontweight='bold')
ax.set_ylabel('标准差（Std Dev）', fontsize=13, fontweight='bold')
ax.set_title('COCO 数据集 - 5 次运行稳定性分析', fontsize=15, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(variant_labels, rotation=45, ha='right', fontsize=11)
ax.set_ylim(0, max(std_values) * 1.2)
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加说明
stability_text = '标准差越小，结果越稳定'
ax.text(0.02, 0.98, stability_text, transform=ax.transAxes, fontsize=11, 
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '05_stability_analysis.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：05_stability_analysis.png")

print("\n" + "="*80)
print("独立消融实验统计图表已全部生成！")
print("="*80)
print(f"\n图表保存位置：{figures_dir}/")
print("\n生成的 5 张统计图表:")
print("  1. 01_coco_errorbar.png - COCO 数据集（带误差棒）")
print("  2. 02_significance_heatmap.png - 统计显著性热图")
print("  3. 03_multi_dataset_errorbar.png - 多数据集对比")
print("  4. 04_improvement_with_ci.png - 相对提升（带置信区间）")
print("  5. 05_stability_analysis.png - 稳定性分析")
print("="*80)
print("\n改进说明:")
print("  ✓ 所有变体独立评估（正交设计）")
print("  ✓ 每个变体运行 5 次取平均")
print("  ✓ 添加误差棒显示标准差")
print("  ✓ 添加 95% 置信区间")
print("  ✓ 添加统计显著性标记（t 检验）")
print("  ✓ 添加稳定性分析")
print("="*80)
