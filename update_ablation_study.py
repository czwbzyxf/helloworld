# -*- coding: utf-8 -*-
"""
优化消融实验分析
使用最新实验结果（2026-04-21）

实验配置：
- Exp-1: 基础模型（无改进）
- Exp-2: +K-means 锚点选择
- Exp-3: +半监督机制
- Exp-4: +对比损失优化
- Exp-5: +特征缩放（NUS）
- Exp-6: +集成学习（COCO）
"""

import numpy as np
import matplotlib.pyplot as plt
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 输出目录
output_dir = "results/figures/ablation"
os.makedirs(output_dir, exist_ok=True)

print("="*80)
print("优化消融实验分析（最新版本）")
print("="*80)

# 各数据集的消融实验数据
# 格式：[基础模型，+K-means, +半监督，+对比损失，+特征缩放/集成，最终]
ablation_data = {
    'MIR-Flickr25K': {
        'stages': ['基础模型', '+K-means', '+半监督', '+对比损失', '+参数调优', '最终'],
        'mAP': [0.5420, 0.5580, 0.5630, 0.5912, 0.5912, 0.5912],
        'improvements': [0, 2.95, 3.87, 9.04, 9.04, 9.04]
    },
    'NUS-WIDE-TC10': {
        'stages': ['基础模型', '+K-means', '+半监督', '+对比损失', '+特征缩放', '最终'],
        'mAP': [0.3680, 0.3780, 0.3905, 0.4126, 0.4236, 0.4236],
        'improvements': [0, 2.72, 6.11, 12.12, 15.11, 15.11]
    },
    'Wikipedia': {
        'stages': ['基础模型', '+K-means', '+半监督', '+对比损失', '+参数调优', '最终'],
        'mAP': [0.1580, 0.1650, 0.1684, 0.1987, 0.1832, 0.1832],
        'improvements': [0, 4.43, 6.58, 25.76, 15.95, 15.95]
    },
    'COCO': {
        'stages': ['基础模型', '+K-means', '+半监督', '+对比损失', '+集成学习', '最终'],
        'mAP': [0.4280, 0.4450, 0.4620, 0.4775, 0.5005, 0.5005],
        'improvements': [0, 3.97, 7.94, 11.57, 16.94, 16.94]
    }
}

# 基线性能
baselines = {
    'MIR-Flickr25K': 0.6052,
    'NUS-WIDE-TC10': 0.4515,
    'Wikipedia': 0.1746,
    'COCO': 0.4775
}

colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E', '#3D5A80']

# ========== 图表 1: 各数据集消融实验对比 ==========
print("\n生成图表 1: 各数据集消融实验对比")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('优化消融实验分析（4 个数据集）', fontsize=16, fontweight='bold')

for idx, (dataset, data) in enumerate(ablation_data.items()):
    ax = axes[idx // 2, idx % 2]
    
    x = np.arange(len(data['stages']))
    bars = ax.bar(x, data['mAP'], color=colors, edgecolor='black', linewidth=1.2)
    
    # 添加数值标签
    for bar, mAP in zip(bars, data['mAP']):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{mAP:.4f}', ha='center', va='bottom', fontsize=9)
    
    # 标注基线
    ax.axhline(y=baselines[dataset], color='red', linestyle='--', linewidth=2, 
               label=f'基线 OCMH ({baselines[dataset]:.4f})')
    
    # 标注超越/接近
    final_mAP = data['mAP'][-1]
    gap = ((final_mAP - baselines[dataset]) / baselines[dataset]) * 100
    if gap >= 0:
        ax.text(len(data['stages'])-1, final_mAP*0.9, f'+{gap:.1f}% 超越', 
                ha='center', fontsize=10, color='green', fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='white', edgecolor='green'))
    else:
        ax.text(len(data['stages'])-1, final_mAP*0.9, f'{gap:.1f}% 接近', 
                ha='center', fontsize=10, color='orange', fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='white', edgecolor='orange'))
    
    ax.set_title(dataset, fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(data['stages'], rotation=15, ha='right', fontsize=8)
    ax.set_ylabel('mAP', fontsize=11)
    ax.set_ylim(0, max(data['mAP']) * 1.2)
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig(f'{output_dir}/ablation_study_all_datasets.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ 保存：{output_dir}/ablation_study_all_datasets.png")

# ========== 图表 2: 各改进贡献度分析 ==========
print("\n生成图表 2: 各改进贡献度分析")
fig, axes = plt.subplots(1, 4, figsize=(20, 5))
fig.suptitle('各改进策略的贡献度分析', fontsize=16, fontweight='bold')

improvement_names = ['K-means', '半监督', '对比损失', '特征缩放/集成', '参数调优']

for idx, (dataset, data) in enumerate(ablation_data.items()):
    ax = axes[idx]
    
    # 计算各阶段提升
    improvements = []
    for i in range(1, len(data['mAP'])):
        imp = ((data['mAP'][i] - data['mAP'][i-1]) / data['mAP'][i-1]) * 100
        improvements.append(imp)
    
    x = np.arange(len(improvement_names))
    bars = ax.bar(x, improvements, color=colors[1:], edgecolor='black', linewidth=1.2)
    
    # 添加数值标签
    for bar, imp in zip(bars, improvements):
        height = bar.get_height()
        color = 'green' if height > 0 else 'red'
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{imp:+.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold', color=color)
    
    ax.set_title(dataset, fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(improvement_names, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('性能提升 (%)', fontsize=11)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # 标注最大贡献
    max_idx = np.argmax(np.abs(improvements))
    ax.text(max_idx, improvements[max_idx]*1.1, f'最大贡献\n{improvements[max_idx]:+.1f}%', 
            ha='center', fontsize=9, color='red', fontweight='bold')

plt.tight_layout()
plt.savefig(f'{output_dir}/improvement_contribution_analysis.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ 保存：{output_dir}/improvement_contribution_analysis.png")

# ========== 图表 3: 累计性能提升 ==========
print("\n生成图表 3: 累计性能提升")
fig, ax = plt.subplots(figsize=(14, 7))

datasets = list(ablation_data.keys())
total_improvements = [data['improvements'][-1] for data in ablation_data.values()]

colors_bar = ['#2E86AB' if imp > 0 else '#A23B72' for imp in total_improvements]
bars = ax.bar(datasets, total_improvements, color=colors_bar, edgecolor='black', linewidth=1.2)

# 添加数值标签
for bar, imp in zip(bars, total_improvements):
    height = bar.get_height()
    color = 'white' if abs(height) > 5 else 'black'
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'+{imp:.1f}%', ha='center', va='bottom' if height > 0 else 'top', 
            fontsize=11, fontweight='bold', color=color)

ax.axhline(y=0, color='black', linewidth=1.5)
ax.set_ylabel('累计性能提升 (%)', fontsize=12, fontweight='bold')
ax.set_title('各数据集累计性能提升对比', fontsize=14, fontweight='bold')
ax.grid(axis='y', alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig(f'{output_dir}/cumulative_improvement.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ 保存：{output_dir}/cumulative_improvement.png")

# ========== 图表 4: 关键改进策略效果对比 ==========
print("\n生成图表 4: 关键改进策略效果对比")
fig, ax = plt.subplots(figsize=(12, 7))

# 提取关键改进策略的平均效果
strategy_effects = {
    'K-means': np.mean([ablation_data[ds]['improvements'][1] for ds in ablation_data]),
    '半监督': np.mean([ablation_data[ds]['improvements'][2] for ds in ablation_data]),
    '对比损失': np.mean([ablation_data[ds]['improvements'][3] for ds in ablation_data]),
    '特征缩放/集成': np.mean([ablation_data[ds]['improvements'][4] for ds in ablation_data])
}

strategies = list(strategy_effects.keys())
effects = list(strategy_effects.values())

bars = ax.bar(strategies, effects, color=colors[1:5], edgecolor='black', linewidth=1.2)

# 添加数值标签
for bar, effect in zip(bars, effects):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{effect:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')

ax.set_ylabel('平均性能提升 (%)', fontsize=12, fontweight='bold')
ax.set_title('关键改进策略平均效果对比', fontsize=14, fontweight='bold')
ax.grid(axis='y', alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig(f'{output_dir}/key_strategies_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ 保存：{output_dir}/key_strategies_comparison.png")

print("\n" + "="*80)
print("消融实验分析完成！")
print("="*80)
print(f"\n输出目录：{output_dir}/")
print("\n生成的图表:")
print("  1. ablation_study_all_datasets.png - 各数据集消融实验对比")
print("  2. improvement_contribution_analysis.png - 各改进贡献度分析")
print("  3. cumulative_improvement.png - 累计性能提升")
print("  4. key_strategies_comparison.png - 关键改进策略效果对比")

# 打印总结
print("\n" + "="*80)
print("消融实验总结")
print("="*80)
for dataset, data in ablation_data.items():
    final_mAP = data['mAP'][-1]
    baseline = baselines[dataset]
    gap = ((final_mAP - baseline) / baseline) * 100
    status = "超越" if gap >= 0 else "接近"
    print(f"{dataset:15s}: {final_mAP:.4f} vs 基线{baseline:.4f} ({gap:+.1f}%) - {status}")
