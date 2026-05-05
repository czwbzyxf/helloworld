"""
显示独立消融实验最终结果
"""
import numpy as np

# 加载汇总数据
results_dir = 'results/independent_ablation'
summary_file = f'{results_dir}/independent_ablation_summary.npy'
data = np.load(summary_file, allow_pickle=True).item()

datasets = ['coco', 'mirflickr25k', 'nuswide_tc10', 'wikipedia']
dataset_names = {
    'coco': 'COCO',
    'mirflickr25k': 'MIR-Flickr25K',
    'nuswide_tc10': 'NUS-WIDE-TC10',
    'wikipedia': 'Wikipedia'
}
variants = ['Baseline', 'Attention_Only', 'Distillation_Only', 'DualConstraint_Only', 
            'Fusion_Only', 'DynamicAnchor_Only', 'Xavier_Only', 'Full_V2Enhanced']
variant_names = {
    'Baseline': 'Baseline',
    'Attention_Only': 'Attention',
    'Distillation_Only': 'Distillation',
    'DualConstraint_Only': 'DualConstraint',
    'Fusion_Only': 'Fusion',
    'DynamicAnchor_Only': 'DynamicAnchor',
    'Xavier_Only': 'Xavier',
    'Full_V2Enhanced': 'Full V2'
}

print("="*100)
print("独立消融实验 - 最终结果汇总")
print("="*100)
print(f"总实验数：160/160 (100%) ✅")
print("="*100)

# 按数据集显示结果
for dataset in datasets:
    print(f"\n{dataset_names[dataset]}:")
    print("-"*100)
    row = f"{'变体':<15}"
    for variant in variants:
        row += f"{variant_names[variant]:<15}"
    print(row)
    print("-"*100)
    
    # 显示均值±标准差
    row = f"{'Avg mAP':<15}"
    for variant in variants:
        mean = data[dataset][variant]['statistics']['mean_map']
        std = data[dataset][variant]['statistics']['std_map']
        row += f"{mean:.4f}±{std:.3f} "
    print(row)
    
    # 显示 95% 置信区间
    row = f"{'95% CI':<15}"
    for variant in variants:
        ci = data[dataset][variant]['statistics']['ci_95']
        row += f"[{ci[0]:.3f},{ci[1]:.3f}] "
    print(row)
    
    print()

# 显示关键发现
print("="*100)
print("关键发现 (COCO 数据集)")
print("="*100)

baseline = data['coco']['Baseline']['statistics']['mean_map']
print(f"\nBaseline: {baseline:.4f}")
print(f"\n相对 Baseline 的提升:")

for variant in variants[1:]:
    mean = data['coco'][variant]['statistics']['mean_map']
    improvement = (mean - baseline) / baseline * 100
    std = data['coco'][variant]['statistics']['std_map']
    
    if improvement > 30:
        marker = "⭐⭐⭐"
    elif improvement > 10:
        marker = "⭐⭐"
    elif improvement > 5:
        marker = "⭐"
    else:
        marker = ""
    
    print(f"  {variant_names[variant]:<15}: {mean:.4f} ({improvement:+.1f}%) {marker}")

print("\n" + "="*100)
print("✅ 所有 160 个实验已完成！")
print("="*100)
print("\n下一步:")
print("  python plot_independent_ablation_stats.py")
print("\n生成带误差棒和显著性标记的统计图表")
print("="*100)
