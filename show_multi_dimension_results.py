"""
显示多维度性能对比实验详细结果
"""
import numpy as np

# 加载数据
data = np.load('results/multi_dimension/multi_dimension_summary.npy', allow_pickle=True).item()

print("="*100)
print("多维度性能对比实验 - 详细结果")
print("="*100)

for dataset in ['coco', 'mirflickr25k']:
    print(f"\n{dataset.upper()}:")
    print("="*100)
    
    # 表头
    header = f"{'方法':<15} {'mAP@50':<12} {'Prec@50':<12} {'Rec@50':<12} {'F1@50':<12} {'NDCG@50':<12} {'时间 (s)':<12}"
    print(header)
    print("-"*100)
    
    for method in ['Baseline', 'V2_Full', 'V2_Fusion']:
        stats = data[dataset][method]['statistics']
        
        map_mean = stats['map_50']['mean']
        map_std = stats['map_50']['std']
        
        prec_mean = stats['precision_50']['mean']
        prec_std = stats['precision_50']['std']
        
        rec_mean = stats['recall_50']['mean']
        rec_std = stats['recall_50']['std']
        
        f1_mean = stats['f1_50']['mean']
        f1_std = stats['f1_50']['std']
        
        time_mean = stats['train_time']['mean']
        time_std = stats['train_time']['std']
        
        row = f"{method:<15} {map_mean:.4f}±{map_std:.3f} {prec_mean:.4f}±{prec_std:.3f} {rec_mean:.4f}±{rec_std:.3f} {f1_mean:.4f}±{f1_std:.3f} {time_mean:.1f}±{time_std:.1f}"
        print(row)
    
    print()

# 计算相对提升
print("="*100)
print("相对提升（相对 Baseline）")
print("="*100)

for dataset in ['coco', 'mirflickr25k']:
    print(f"\n{dataset.upper()}:")
    baseline_map = data[dataset]['Baseline']['statistics']['map_50']['mean']
    
    for method in ['V2_Full', 'V2_Fusion']:
        method_map = data[dataset][method]['statistics']['map_50']['mean']
        improvement = (method_map - baseline_map) / baseline_map * 100
        
        baseline_f1 = data[dataset]['Baseline']['statistics']['f1_50']['mean']
        method_f1 = data[dataset][method]['statistics']['f1_50']['mean']
        f1_improvement = (method_f1 - baseline_f1) / baseline_f1 * 100 if baseline_f1 > 0 else 0
        
        print(f"  {method}: mAP {improvement:+.1f}%, F1 {f1_improvement:+.1f}%")

print("\n" + "="*100)
print("✅ 所有实验已完成！")
print("="*100)
