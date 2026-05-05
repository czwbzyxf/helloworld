"""
独立消融实验实时监控脚本
每 10 秒刷新一次，显示当前进度
"""
import os
import time
import numpy as np
from datetime import datetime

def monitor_progress():
    """监控独立消融实验进度"""
    results_dir = "results/independent_ablation"
    
    # 配置
    variants = [
        'Baseline', 'Attention_Only', 'Distillation_Only', 
        'DualConstraint_Only', 'Fusion_Only', 'DynamicAnchor_Only',
        'Xavier_Only', 'Full_V2Enhanced'
    ]
    datasets = ['coco', 'mirflickr25k', 'nuswide_tc10', 'wikipedia']
    num_runs = 5
    
    total_experiments = len(variants) * len(datasets) * num_runs
    
    print("="*100)
    print("独立消融实验实时监控")
    print("="*100)
    print(f"总实验数：{total_experiments}")
    print(f"更新间隔：10 秒")
    print("="*100)
    
    last_count = 0
    
    while True:
        # 统计已完成的实验
        completed = []
        if os.path.exists(results_dir):
            files = [f for f in os.listdir(results_dir) if f.startswith('independent_') and f.endswith('.npy')]
            completed = files
        
        current_count = len(completed)
        progress = (current_count / total_experiments) * 100
        
        # 清屏
        os.system('cls' if os.name == 'nt' else 'clear')
        
        print("="*100)
        print(f"独立消融实验实时监控 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*100)
        print(f"进度：{current_count}/{total_experiments} ({progress:.1f}%)")
        print(f"剩余：{total_experiments - current_count} 个实验")
        print()
        
        # 按数据集统计
        print("按数据集统计:")
        print("-"*100)
        for dataset in datasets:
            ds_count = len([f for f in completed if dataset in f])
            ds_total = len(variants) * num_runs
            ds_progress = (ds_count / ds_total) * 100
            print(f"  {dataset:<20}: {ds_count}/{ds_total} ({ds_progress:.1f}%)")
        
        print()
        
        # 按变体统计
        print("按变体统计:")
        print("-"*100)
        for variant in variants:
            var_count = len([f for f in completed if variant in f])
            var_total = len(datasets) * num_runs
            var_progress = (var_count / var_total) * 100
            bar_length = int(var_progress / 5)
            bar = '█' * bar_length + '░' * (20 - bar_length)
            print(f"  {variant:<20}: [{bar}] {var_count}/{var_total}")
        
        # 如果有汇总结果，显示统计信息
        summary_file = os.path.join(results_dir, 'independent_ablation_summary.npy')
        if os.path.exists(summary_file):
            print()
            print("="*100)
            print("最新统计结果（Avg mAP ± Std）")
            print("="*100)
            
            try:
                all_results = np.load(summary_file, allow_pickle=True).item()
                
                for dataset in datasets:
                    if dataset in all_results:
                        print(f"\n{dataset.upper()}:")
                        print("-"*100)
                        for variant in variants:
                            if variant in all_results[dataset]:
                                stats = all_results[dataset][variant]['statistics']
                                mean_map = stats['mean_map']
                                std_map = stats['std_map']
                                ci = stats['ci_95']
                                print(f"  {variant:<20}: {mean_map:.4f} ± {std_map:.4f} (95% CI: {ci[0]:.4f}-{ci[1]:.4f})")
            except Exception as e:
                print(f"读取统计结果失败：{e}")
        
        print()
        print("="*100)
        print("按 Ctrl+C 停止监控")
        print("="*100)
        
        if current_count >= total_experiments:
            print("\n🎉 所有实验已完成！")
            break
        
        time.sleep(10)

if __name__ == '__main__':
    try:
        monitor_progress()
    except KeyboardInterrupt:
        print("\n\n监控已停止")
