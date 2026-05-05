"""
多维度性能对比实验 - 进度监控
"""
import os
import numpy as np

def check_progress():
    results_dir = 'results/multi_dimension'
    
    if not os.path.exists(results_dir):
        print("结果目录不存在")
        return
    
    files = [f for f in os.listdir(results_dir) if f.startswith('multi_') and f.endswith('.npy')]
    
    print("="*80)
    print("多维度性能对比实验 - 进度")
    print("="*80)
    print(f"已完成：{len(files)}/30 个实验")
    
    if files:
        print(f"\n已完成的实验:")
        for f in sorted(files)[:10]:
            print(f"  - {f}")
        if len(files) > 10:
            print(f"  ... 还有 {len(files)-10} 个")
    
    # 如果有汇总文件，显示统计
    summary_file = os.path.join(results_dir, 'multi_dimension_summary.npy')
    if os.path.exists(summary_file):
        print("\n" + "="*80)
        print("最新统计结果")
        print("="*80)
        
        try:
            data = np.load(summary_file, allow_pickle=True).item()
            
            for dataset in data.keys():
                print(f"\n{dataset.upper()}:")
                print("-"*80)
                row = f"{'方法':<15} {'mAP@50':<12} {'Prec@50':<12} {'F1@50':<12} {'时间 (s)':<12}"
                print(row)
                print("-"*80)
                
                for method in data[dataset].keys():
                    stats = data[dataset][method]['statistics']
                    map_val = stats['map_50']['mean']
                    map_std = stats['map_50']['std']
                    prec_val = stats['precision_50']['mean']
                    prec_std = stats['precision_50']['std']
                    f1_val = stats['f1_50']['mean']
                    f1_std = stats['f1_50']['std']
                    time_val = stats['train_time']['mean']
                    time_std = stats['train_time']['std']
                    
                    row = f"{method:<15} {map_val:.4f}±{map_std:.3f} {prec_val:.4f}±{prec_std:.3f} {f1_val:.4f}±{f1_std:.3f} {time_val:.1f}±{time_std:.1f}"
                    print(row)
        except Exception as e:
            print(f"读取失败：{e}")
    
    print("\n" + "="*80)

if __name__ == '__main__':
    check_progress()
