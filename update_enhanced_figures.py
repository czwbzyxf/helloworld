# -*- coding: utf-8 -*-
"""
更新 results/figures/enhanced 目录下的所有图表
使用最新实验结果（参数调优 + 对比损失 + 集成学习）
"""

import numpy as np
import matplotlib.pyplot as plt
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 输出目录
output_dir = "results/figures/enhanced"
os.makedirs(output_dir, exist_ok=True)

print("="*80)
print("更新 enhanced 目录图表（使用最新实验结果）")
print("="*80)

# 最新实验数据
datasets = ['MIR-Flickr25K', 'NUS-WIDE-TC10', 'Wikipedia']
baselines = [0.6052, 0.4515, 0.1746]
our_latest = [0.5912, 0.4236, 0.1832]

# 各阶段性能
stages = ['原始', '+参数调优', '+特征缩放/集成', '最终']
stage_data = {
    'MIR-Flickr25K': [0.5630, 0.5912, 0.5912, 0.5912],
    'NUS-WIDE-TC10': [0.3905, 0.4126, 0.4236, 0.4236],
    'Wikipedia': [0.1684, 0.1987, 0.1832, 0.1832]
}

# I2T 和 T2I 数据
i2t_data = [0.5980, 0.4170, 0.1872]
t2i_data = [0.5844, 0.4302, 0.1791]

colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E']

# ========== 图表 1: 整体性能对比 ==========
print("\n生成图表 1: overall_performance.png")
fig, ax = plt.subplots(figsize=(12, 6))

x = np.arange(len(datasets))
width = 0.35

bars1 = ax.bar(x - width/2, baselines, width, label='基线', 
               color='#6A994E', edgecolor='black', linewidth=1.2)
bars2 = ax.bar(x + width/2, our_latest, width, label='我们的方法', 
               color='#2E86AB', edgecolor='black', linewidth=1.2)

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

for i in range(len(datasets)):
    diff = ((our_latest[i] - baselines[i]) / baselines[i]) * 100
    color = 'green' if diff > 0 else 'red'
    ax.text(x[i], max(baselines[i], our_latest[i]) * 1.05,
            f'{diff:+.1f}%', ha='center', va='bottom', 
            fontsize=11, fontweight='bold', color=color)

ax.set_ylabel('mAP', fontsize=12, fontweight='bold')
ax.set_title('整体性能对比', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(datasets)
ax.legend(fontsize=11)
ax.grid(axis='y', alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig(f'{output_dir}/overall_performance.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ 保存：{output_dir}/overall_performance.png")

# ========== 图表 2: 各数据集性能 ==========
print("\n生成图表 2: performance_by_dataset.png")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('各数据集性能对比', fontsize=16, fontweight='bold')

for idx, dataset in enumerate(datasets):
    ax = axes[idx]
    
    categories = ['基线', '我们的方法']
    values = [baselines[idx], our_latest[idx]]
    
    bars = ax.bar(categories, values, color=['#6A994E', '#2E86AB'], 
                  edgecolor='black', linewidth=1.2, width=0.5)
    
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{value:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    diff = ((our_latest[idx] - baselines[idx]) / baselines[idx]) * 100
    color = 'green' if diff > 0 else 'red'
    ax.text(1, (baselines[idx] + our_latest[idx])/2,
            f'{diff:+.1f}%', ha='center', va='center',
            fontsize=14, fontweight='bold', color=color)
    
    ax.set_title(dataset, fontsize=12, fontweight='bold')
    ax.set_ylabel('mAP', fontsize=11)
    ax.set_ylim(0, max(baselines[idx], our_latest[idx]) * 1.3)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig(f'{output_dir}/performance_by_dataset.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ 保存：{output_dir}/performance_by_dataset.png")

# ========== 图表 3: 各数据集详细性能（单个图表） ==========
for idx, dataset in enumerate(datasets):
    print(f"\n生成图表：{dataset.lower()}_performance.png")
    fig, ax = plt.subplots(figsize=(10, 6))
    
    categories = ['基线', '我们的方法']
    values = [baselines[idx], our_latest[idx]]
    
    bars = ax.bar(categories, values, color=['#6A994E', '#2E86AB'], 
                  edgecolor='black', linewidth=1.2, width=0.5)
    
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{value:.4f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    diff = ((our_latest[idx] - baselines[idx]) / baselines[idx]) * 100
    color = 'green' if diff > 0 else 'red'
    ax.text(1, (baselines[idx] + our_latest[idx])/2,
            f'{diff:+.1f}%', ha='center', va='center',
            fontsize=16, fontweight='bold', color=color,
            bbox=dict(boxstyle='round', facecolor='white', edgecolor=color))
    
    ax.set_title(f'{dataset} 性能对比', fontsize=14, fontweight='bold')
    ax.set_ylabel('mAP', fontsize=12, fontweight='bold')
    ax.set_ylim(0, max(baselines[idx], our_latest[idx]) * 1.3)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/{dataset.lower().replace("-", "_")}_performance.png', 
                dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ 保存：{output_dir}/{dataset.lower().replace('-', '_')}_performance.png")

# ========== 图表 4: I2T 和 T2I 对比 ==========
print("\n生成图表 4: i2t_t2i_comparison.png")
fig, ax = plt.subplots(figsize=(12, 6))

x = np.arange(len(datasets))
width = 0.35

bars1 = ax.bar(x - width/2, i2t_data, width, label='I2T', 
               color='#2E86AB', edgecolor='black', linewidth=1.2)
bars2 = ax.bar(x + width/2, t2i_data, width, label='T2I', 
               color='#A23B72', edgecolor='black', linewidth=1.2)

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

ax.set_ylabel('mAP', fontsize=12, fontweight='bold')
ax.set_title('I2T 和 T2I 性能对比', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(datasets)
ax.legend(fontsize=11)
ax.grid(axis='y', alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig(f'{output_dir}/i2t_t2i_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ 保存：{output_dir}/i2t_t2i_comparison.png")

# ========== 图表 5: 性能提升阶段图 ==========
print("\n生成图表 5: performance_improvement.png")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('性能优化阶段对比', fontsize=16, fontweight='bold')

for idx, dataset in enumerate(datasets):
    ax = axes[idx]
    data = stage_data[dataset]
    
    x = np.arange(len(stages))
    bars = ax.bar(x, data, color=colors[:4], edgecolor='black', linewidth=1.2)
    
    for i, (bar, stage) in enumerate(zip(bars, stages)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}', ha='center', va='bottom', fontsize=9)
        
        if i > 0:
            improvement = ((data[i] - data[i-1]) / data[i-1]) * 100
            ax.text(bar.get_x() + bar.get_width()/2., height/2,
                    f'+{improvement:.1f}%', ha='center', va='center', 
                    fontsize=8, color='white', fontweight='bold')
    
    ax.set_title(dataset, fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(stages, rotation=15, ha='right')
    ax.set_ylabel('mAP', fontsize=11)
    ax.set_ylim(0, max(data) * 1.2)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig(f'{output_dir}/performance_improvement.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ 保存：{output_dir}/performance_improvement.png")

# ========== 图表 6: 性能雷达图 ==========
print("\n生成图表 6: performance_radar.png")
from math import pi

categories = ['MIR-Flickr25K', 'NUS-WIDE-TC10', 'Wikipedia']
our_normalized = [0.5809/0.7, 0.3764/0.5, 0.1832/0.25]
baseline_normalized = [0.6052/0.7, 0.4515/0.5, 0.1746/0.25]

angles = [n / float(len(categories)) * 2 * pi for n in range(len(categories))]
our_normalized += our_normalized[:1]
baseline_normalized += baseline_normalized[:1]
angles += angles[:1]

fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

ax.plot(angles, our_normalized, 'o-', linewidth=2, label='我们的方法', 
        color='#2E86AB')
ax.fill(angles, our_normalized, alpha=0.25, color='#2E86AB')

ax.plot(angles, baseline_normalized, 'o-', linewidth=2, label='基线', 
        color='#6A994E')
ax.fill(angles, baseline_normalized, alpha=0.25, color='#6A994E')

ax.set_theta_offset(pi / 2)
ax.set_theta_direction(-1)
ax.set_thetagrids(np.degrees(angles[:-1]), categories, fontsize=11)

ax.set_rlabel_position(0)
plt.yticks([0.2, 0.4, 0.6, 0.8, 1.0], 
           ["0.2", "0.4", "0.6", "0.8", "1.0"], 
           color="grey", size=9)
plt.ylim(0, 1)

plt.title('综合性能雷达图', fontsize=14, fontweight='bold', pad=20)
plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)

plt.tight_layout()
plt.savefig(f'{output_dir}/performance_radar.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ 保存：{output_dir}/performance_radar.png")

# ========== 图表 7: 效率对比 ==========
print("\n生成图表 7: efficiency_comparison.png")
fig, ax = plt.subplots(figsize=(12, 6))

methods = ['单模型', '双模型集成', '三模型集成']
times_mir = [1.7, 4.0, 6.0]
times_nus = [2.4, 5.1, 7.5]

x = np.arange(len(methods))
width = 0.35

bars1 = ax.bar(x - width/2, times_mir, width, label='MIR-Flickr25K', 
               color='#2E86AB', edgecolor='black', linewidth=1.2)
bars2 = ax.bar(x + width/2, times_nus, width, label='NUS-WIDE-TC10', 
               color='#A23B72', edgecolor='black', linewidth=1.2)

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}s', ha='center', va='bottom', fontsize=10)

ax.set_ylabel('训练时间 (秒)', fontsize=12, fontweight='bold')
ax.set_title('不同模型配置训练效率对比', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(methods)
ax.legend(fontsize=11)
ax.grid(axis='y', alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig(f'{output_dir}/efficiency_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ 保存：{output_dir}/efficiency_comparison.png")

# ========== 图表 8: 最佳模型对比 ==========
print("\n生成图表 8: best_model_by_dataset.png")
fig, ax = plt.subplots(figsize=(12, 6))

best_configs = {
    'MIR-Flickr25K': '单模型\n(120 锚点)',
    'NUS-WIDE-TC10': '单模型 + 特征缩放\n(80 锚点)',
    'Wikipedia': '单模型\n(50 锚点)'
}

x = np.arange(len(datasets))
bars = ax.bar(x, our_latest, color=colors[:3], edgecolor='black', linewidth=1.2)

for bar, dataset in zip(bars, datasets):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.text(bar.get_x() + bar.get_width()/2., height/2,
            best_configs[dataset], ha='center', va='center', 
            fontsize=9, color='white', fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='black', alpha=0.5))

ax.set_ylabel('mAP', fontsize=12, fontweight='bold')
ax.set_title('各数据集最佳模型配置', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(datasets)
ax.grid(axis='y', alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig(f'{output_dir}/best_model_by_dataset.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ 保存：{output_dir}/best_model_by_dataset.png")

print("\n" + "="*80)
print("所有 enhanced 目录图表更新完成！")
print("="*80)
print(f"\n输出目录：{output_dir}/")
print("\n更新的图表:")
print("  1. overall_performance.png - 整体性能对比")
print("  2. performance_by_dataset.png - 各数据集性能")
print("  3. mirflickr25k_performance.png - MIR 性能")
print("  4. nuswide_tc10_performance.png - NUS 性能")
print("  5. wikipedia_performance.png - Wikipedia 性能")
print("  6. i2t_t2i_comparison.png - I2T 和 T2I 对比")
print("  7. performance_improvement.png - 性能提升阶段")
print("  8. performance_radar.png - 性能雷达图")
print("  9. efficiency_comparison.png - 效率对比")
print("  10. best_model_by_dataset.png - 最佳模型配置")
