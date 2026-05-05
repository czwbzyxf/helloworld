"""
强制停止实验并保存最终进度
"""
import os
from datetime import datetime

results_dir = 'results/independent_ablation'

print("="*80)
print("🛑 强制停止实验")
print("="*80)

# 统计已完成的实验
if os.path.exists(results_dir):
    files = [f for f in os.listdir(results_dir) if f.startswith('independent_') and f.endswith('.npy')]
    total_completed = len(files)
    
    print(f"\n📊 最终完成：{total_completed}/160 个实验 ({total_completed/160*100:.1f}%)")
    
    # 创建进度文件
    progress_file = os.path.join(results_dir, 'pause_progress.txt')
    with open(progress_file, 'w', encoding='utf-8') as f:
        f.write(f"强制停止时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"已完成：{total_completed}/160\n")
        f.write(f"完成进度：{total_completed/160*100:.1f}%\n")
        f.write(f"明天继续运行：python run_independent_ablation.py\n")
    
    print(f"\n📝 进度文件已保存：{progress_file}")
    
    # 按变体统计
    variants = ['Baseline', 'Attention_Only', 'Distillation_Only', 
                'DualConstraint_Only', 'Fusion_Only', 'DynamicAnchor_Only',
                'Xavier_Only', 'Full_V2Enhanced']
    
    print("\n📈 各变体完成情况:")
    for variant in variants:
        count = len([f for f in files if variant in f])
        total = 20  # 4 个数据集 × 5 次
        percentage = count/total*100
        bar = '█' * int(percentage/10) + '░' * (10 - int(percentage/10))
        print(f"  {variant:<25}: [{bar}] {count}/{total} ({percentage:.0f}%)")
    
    print("\n" + "="*80)
    print("✅ 实验已停止，进度已保存！")
    print("="*80)
    print("\n明天继续运行:")
    print("  python run_independent_ablation.py")
    print("\n脚本会自动:")
    print("  ✓ 检测已完成的 {total_completed} 个实验")
    print("  ✓ 跳过已有结果")
    print("  ✓ 从断点处继续")
    print("="*80)
else:
    print("❌ 结果目录不存在")
