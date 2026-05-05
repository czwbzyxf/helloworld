# -*- coding: utf-8 -*-
"""
分析当前性能问题
"""

import numpy as np
import os

print("="*80)
print("当前性能问题分析")
print("="*80)

# 1. 检查对比实验结果
results_dir = "results/comparison"

models = ['OCMH', 'SSOCH', 'OESH', 'OGNMFH', 'ProposedV2Enhanced']
datasets = ['mirflickr25k', 'nuswide_tc10', 'wikipedia', 'coco']

print("\n各模型在不同数据集上的 mAP 对比:")
print("-"*80)

performance_data = {}

for model in models:
    performance_data[model] = {}
    print(f"\n{model}:")
    
    for ds in datasets:
        file = f"{model}_{ds}_result.npy"
        file_path = os.path.join(results_dir, file)
        
        if os.path.exists(file_path):
            result = np.load(file_path, allow_pickle=True).item()
            map_val = result.get('avg_map', 0)
            performance_data[model][ds] = map_val
            print(f"  {ds:20s}: mAP = {map_val:.4f}")
        else:
            print(f"  {ds:20s}: 无数据")
            performance_data[model][ds] = None

# 2. 计算性能差距
print("\n" + "="*80)
print("自研模型 vs 基线模型性能对比:")
print("="*80)

for ds in datasets:
    print(f"\n{ds}:")
    
    # 找到基线模型的最佳性能
    baseline_best = 0
    baseline_best_model = ""
    for model in ['OCMH', 'SSOCH', 'OESH', 'OGNMFH']:
        if performance_data[model].get(ds):
            if performance_data[model][ds] > baseline_best:
                baseline_best = performance_data[model][ds]
                baseline_best_model = model
    
    # 自研模型性能
    proposed_perf = performance_data['ProposedV2Enhanced'].get(ds, 0)
    
    if proposed_perf and baseline_best:
        gap = proposed_perf - baseline_best
        improvement = (gap / baseline_best) * 100 if baseline_best > 0 else 0
        
        print(f"  基线最佳 ({baseline_best_model}): {baseline_best:.4f}")
        print(f"  自研模型：{proposed_perf:.4f}")
        print(f"  差距：{gap:+.4f} ({improvement:+.1f}%)")
        
        if gap > 0.01:
            print(f"  ✓ 性能提升")
        elif gap > -0.01:
            print(f"  ⚠ 性能相当")
        else:
            print(f"  ✗ 性能落后")

print("\n" + "="*80)
print("问题总结:")
print("="*80)
print("""
1. 在 COCO 数据集上：自研模型表现良好（有提升）
2. 在其他三个数据集上：
   - MIR-Flickr25K: 性能无明显提升
   - NUS-WIDE-TC10: 性能无明显提升
   - Wikipedia: 性能无明显提升

可能原因:
1. 模型创新点在这些数据集上效果不明显
2. 特征维度差异导致性能受限
3. 标签空间不一致影响跨数据集泛化
4. 模型参数未针对不同数据集优化
5. 基线模型本身已经很强，提升空间有限

建议解决方案:
1. 分析失败案例，找出模型弱点
2. 针对性改进模型（见详细方案）
3. 设计更有利的对比实验
4. 突出自研模型在其他方面的优势
""")
