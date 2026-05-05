"""
V2 增强版消融实验 - 可视化图表生成脚本
"""
import numpy as np
import matplotlib.pyplot as plt
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 创建图表目录
figures_dir = "results/ablation/figures"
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

# 颜色配置
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']

# 提取 COCO 数据集结果
coco_results = {}
for variant in variant_names.keys():
    key = f"ablation_{variant}_coco.npy"
    if key in data:
        coco_results[variant] = data[key]

# 1. 消融实验柱状图 - COCO 数据集
print("生成图表 1: COCO 数据集消融实验柱状图...")
fig, ax = plt.subplots(figsize=(14, 8))

variants_list = list(variant_names.keys())
x = np.arange(len(variants_list))
avg_maps = [coco_results[v]['avg_map'] for v in variants_list]

bars = ax.bar(x, avg_maps, color=colors[:len(variants_list)], edgecolor='black', linewidth=1.5)

# 添加数值标签
for i, (bar, variant) in enumerate(zip(bars, variants_list)):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
            f'{height:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

ax.set_xlabel('变体', fontsize=14, fontweight='bold')
ax.set_ylabel('Avg mAP', fontsize=14, fontweight='bold')
ax.set_title('COCO 数据集消融实验性能对比', fontsize=16, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([variant_names[v] for v in variants_list], rotation=45, ha='right', fontsize=11)
ax.set_ylim(0, max(avg_maps) * 1.15)
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'ablation_coco_bar.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：ablation_coco_bar.png")

# 2. 性能提升曲线图
print("生成图表 2: 性能提升曲线图...")
fig, ax = plt.subplots(figsize=(14, 8))

baseline = coco_results['Variant_0_Baseline']['avg_map']
improvements = [(coco_results[v]['avg_map'] - baseline) / baseline * 100 for v in variants_list]

ax.plot(variants_list, improvements, marker='o', linewidth=2.5, markersize=10, color='#2ca02c', markerfacecolor='white', markeredgewidth=2)

for i, (variant, imp) in enumerate(zip(variants_list, improvements)):
    ax.annotate(f'{imp:+.1f}%', (i, imp), fontsize=10, ha='center', va='bottom', fontweight='bold')

ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
ax.set_xlabel('变体', fontsize=14, fontweight='bold')
ax.set_ylabel('性能提升 (%)', fontsize=14, fontweight='bold')
ax.set_title('COCO 数据集性能提升曲线', fontsize=16, fontweight='bold')
ax.set_xticks(range(len(variants_list)))
ax.set_xticklabels([variant_names[v] for v in variants_list], rotation=45, ha='right', fontsize=11)
ax.grid(True, alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'ablation_improvement_line.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：ablation_improvement_line.png")

# 3. 多数据集对比柱状图
print("生成图表 3: 多数据集对比柱状图...")
fig, ax = plt.subplots(figsize=(16, 9))

datasets = ['coco', 'mirflickr25k', 'nuswide_tc10', 'wikipedia']
dataset_names_map = {
    'coco': 'COCO',
    'mirflickr25k': 'MIR-Flickr25K',
    'nuswide_tc10': 'NUS-WIDE-TC10',
    'wikipedia': 'Wikipedia'
}

x = np.arange(len(variants_list))
width = 0.12

for i, dataset in enumerate(datasets):
    avg_maps_ds = []
    for variant in variants_list:
        key = f"ablation_{variant}_{dataset}.npy"
        if key in data:
            avg_maps_ds.append(data[key]['avg_map'])
        else:
            avg_maps_ds.append(0)
    
    ax.bar(x + i*width, avg_maps_ds, width, label=dataset_names_map[dataset], 
           color=colors[i], edgecolor='black', linewidth=1.5)

ax.set_xlabel('变体', fontsize=14, fontweight='bold')
ax.set_ylabel('Avg mAP', fontsize=14, fontweight='bold')
ax.set_title('4 个数据集消融实验对比', fontsize=16, fontweight='bold')
ax.set_xticks(x + width * 1.5)
ax.set_xticklabels([variant_names[v] for v in variants_list], rotation=45, ha='right', fontsize=11)
ax.legend(fontsize=11, loc='lower right')
ax.set_ylim(0, 1.05)
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'ablation_multi_dataset_bar.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：ablation_multi_dataset_bar.png")

# 4. 关键创新点贡献分析图
print("生成图表 4: 关键创新点贡献分析...")
fig, ax = plt.subplots(figsize=(14, 8))

# 计算每个创新点的贡献
contributions = {
    'Baseline': baseline,
    'Attention': coco_results['Variant_1_Attention']['avg_map'] - baseline,
    'Distillation': coco_results['Variant_2_Distillation']['avg_map'] - baseline,
    'DualConstraint': coco_results['Variant_3_DualConstraint']['avg_map'] - baseline,
    'Fusion': coco_results['Variant_4_Fusion']['avg_map'] - baseline,
    'DynamicAnchor': coco_results['Variant_5_DynamicAnchor']['avg_map'] - baseline,
}

# 累计值
cumulative = [baseline]
for key in ['Attention', 'Distillation', 'DualConstraint', 'Fusion', 'DynamicAnchor']:
    cumulative.append(cumulative[-1] + contributions[key])

x = np.arange(len(cumulative))
bars = ax.bar(x, cumulative, color=colors[:len(cumulative)], edgecolor='black', linewidth=1.5)

# 添加数值
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
            f'{height:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

ax.set_xlabel('创新点累积', fontsize=14, fontweight='bold')
ax.set_ylabel('Avg mAP', fontsize=14, fontweight='bold')
ax.set_title('创新点累积贡献分析', fontsize=16, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(['Baseline', '+Attention', '+Distillation', '+Dual', '+Fusion', '+Dynamic'], 
                   fontsize=11)
ax.set_ylim(0, max(cumulative) * 1.15)
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'ablation_contribution_stack.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：ablation_contribution_stack.png")

# 5. 雷达图 - 多数据集性能
print("生成图表 5: 多数据集性能雷达图...")
fig = plt.figure(figsize=(12, 12))
ax = fig.add_subplot(111, polar=True)

angles = np.linspace(0, 2*np.pi, len(datasets), endpoint=False).tolist()
angles += angles[:1]

for variant in variants_list:
    values = []
    for dataset in datasets:
        key = f"ablation_{variant}_{dataset}.npy"
        if key in data:
            values.append(data[key]['avg_map'])
        else:
            values.append(0)
    values += values[:1]
    
    ax.plot(angles, values, 'o-', linewidth=2, label=variant_names[variant], markersize=8)
    ax.fill(angles, values, alpha=0.15)

ax.set_xticks(angles[:-1])
ax.set_xticklabels([dataset_names_map[d] for d in datasets], fontsize=12, fontweight='bold')
ax.set_ylim(0, 1.0)
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=10)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)
ax.set_title('多数据集性能雷达图', fontsize=16, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'ablation_radar_multi_dataset.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ 已保存：ablation_radar_multi_dataset.png")

print("\n" + "="*80)
print("所有消融实验可视化图表已生成！")
print("="*80)
print(f"\n图表保存位置：{figures_dir}/")
print("\n生成的图表:")
print("  1. ablation_coco_bar.png - COCO 数据集柱状图")
print("  2. ablation_improvement_line.png - 性能提升曲线")
print("  3. ablation_multi_dataset_bar.png - 多数据集对比")
print("  4. ablation_contribution_stack.png - 创新点贡献分析")
print("  5. ablation_radar_multi_dataset.png - 多数据集雷达图")
print("="*80)
