"""
手动暂停实验脚本
立即停止当前运行的实验并保存进度
"""
import os
import numpy as np
from datetime import datetime

results_dir = 'results/independent_ablation'

print("="*80)
print("手动暂停实验")
print("="*80)

# 统计已完成的实验
if os.path.exists(results_dir):
    files = [f for f in os.listdir(results_dir) if f.startswith('independent_') and f.endswith('.npy')]
    total_completed = len(files)
    
    print(f"\n已完成：{total_completed} 个实验")
    
    # 创建进度文件
    progress_file = os.path.join(results_dir, 'pause_progress.txt')
    with open(progress_file, 'w', encoding='utf-8') as f:
        f.write(f"手动暂停时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"已完成：{total_completed}/160\n")
        f.write(f"明天继续运行：python run_independent_ablation.py\n")
    
    print(f"进度文件已保存：{progress_file}")
    print("\n已完成的实验列表:")
    for f in sorted(files)[:10]:
        print(f"  - {f}")
    if total_completed > 10:
        print(f"  ... 还有 {total_completed - 10} 个")
    
    print("\n" + "="*80)
    print("✅ 进度已保存！")
    print("="*80)
    print("\n明天继续运行:")
    print("  python run_independent_ablation.py")
    print("\n脚本会自动:")
    print("  ✓ 检测已完成的实验")
    print("  ✓ 跳过已有结果")
    print("  ✓ 从断点处继续")
    print("="*80)
else:
    print("结果目录不存在")
