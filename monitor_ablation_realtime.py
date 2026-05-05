"""
V2 增强版消融实验 - 实时监控脚本
每 5 秒自动刷新显示最新进度
"""
import numpy as np
import os
import time
from datetime import datetime

def clear_screen():
    """清屏"""
    os.system('cls' if os.name == 'nt' else 'clear')

def get_ablation_results():
    """获取所有已完成的消融实验结果"""
    results_dir = "results/ablation"
    files = [f for f in os.listdir(results_dir) if f.startswith("ablation_Variant") and f.endswith(".npy")]
    
    data = {}
    for f in files:
        try:
            result = np.load(os.path.join(results_dir, f), allow_pickle=True).item()
            data[f] = result
        except:
            pass
    
    return data

def display_progress():
    """显示进度"""
    clear_screen()
    
    print("="*100)
    print("V2 增强版消融实验 - 实时监控".center(100))
    print(f"更新时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}".center(100))
    print("="*100)
    
    data = get_ablation_results()
    n_experiments = len(data)
    total_experiments = 28
    progress_pct = n_experiments / total_experiments * 100
    
    print(f"\n📊 总进度：{n_experiments}/{total_experiments} 变体 ({progress_pct:.1f}%)")
    print("-"*100)
    
    # 按数据集分组显示
    datasets = ['coco', 'mirflickr25k', 'nuswide_tc10', 'wikipedia']
    variants_order = [
        'Variant_0_Baseline',
        'Variant_1_Attention',
        'Variant_2_Distillation',
        'Variant_3_DualConstraint',
        'Variant_4_Fusion',
        'Variant_5_DynamicAnchor',
        'Variant_6_Full_V2Enhanced'
    ]
    
    for dataset in datasets:
        print(f"\n📁 {dataset.upper()} 数据集:")
        print(f"{'变体':<35} {'Avg mAP':<12} {'I2T':<12} {'T2I':<12} {'时间':<12} {'状态':<10}")
        print("-"*100)
        
        for variant in variants_order:
            key = f"{variant}_{dataset}.npy"
            if key in data:
                result = data[key]
                avg_map = result['avg_map']
                i2t = result['i2t_map']
                t2i = result['t2i_map']
                time_s = result['total_time']
                status = "✅ 完成"
                
                # 高亮显示最佳结果
                if dataset == 'coco':
                    if avg_map >= 0.50:
                        status = "🌟 优秀"
                    elif avg_map >= 0.45:
                        status = "✓ 良好"
                
                print(f"{variant:<35} {avg_map:<12.4f} {i2t:<12.4f} {t2i:<12.4f} {time_s:<12.2f}s {status:<10}")
            else:
                print(f"{variant:<35} {'-':<12} {'-':<12} {'-':<12} {'-':<12} ⏳ 等待中")
        
        print()
    
    # 汇总统计
    print("\n" + "="*100)
    print("📈 COCO 数据集性能对比（关键）")
    print("="*100)
    
    coco_results = {}
    for variant in variants_order:
        key = f"{variant}_coco.npy"
        if key in data:
            coco_results[variant] = data[key]['avg_map']
    
    if coco_results:
        baseline = coco_results.get('Variant_0_Baseline', 0)
        max_width = 50
        
        print(f"\n{'变体':<30} {'Avg mAP':<10} {'提升':<10} {'可视化':<50}")
        print("-"*100)
        
        for variant, avg_map in coco_results.items():
            improvement = avg_map - baseline
            improvement_pct = (improvement / baseline * 100) if baseline > 0 else 0
            bar_length = int(avg_map / 0.6 * max_width)
            bar = "█" * bar_length
            
            print(f"{variant:<30} {avg_map:<10.4f} {improvement:+.4f} ({improvement_pct:+5.1f}%) {bar}")
    
    print("\n" + "="*100)
    print("🎯 关键发现")
    print("="*100)
    
    if 'Variant_6_Full_V2Enhanced_coco.npy' in data:
        full_perf = data['Variant_6_Full_V2Enhanced_coco.npy']['avg_map']
        baseline_perf = data.get('Variant_0_Baseline_coco.npy', {}).get('avg_map', 0)
        total_improvement = full_perf - baseline_perf
        
        print(f"\n✅ Baseline 性能：{baseline_perf:.4f}")
        print(f"✅ 完整版性能：{full_perf:.4f}")
        print(f"✅ 总提升：{total_improvement:+.4f} ({total_improvement/baseline_perf*100:+.1f}%)")
        
        if full_perf >= 0.50:
            print(f"\n🎉 完整版 V2Enhanced 达到预期性能目标！")
    
    print("\n" + "="*100)
    print("按 Ctrl+C 停止监控")
    print("="*100)

if __name__ == "__main__":
    try:
        while True:
            display_progress()
            time.sleep(5)  # 每 5 秒刷新一次
    except KeyboardInterrupt:
        print("\n\n监控已停止")
