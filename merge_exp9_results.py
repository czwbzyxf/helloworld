import numpy as np
import os

results_dir = 'results/exp9_mix_dataset'

# 加载 Baseline 结果
baseline = np.load(os.path.join(results_dir, 'Baseline_results.npy'), allow_pickle=True).item()

# 加载 V2_Full 结果（如果存在）
v2full_file = os.path.join(results_dir, 'V2_Full_results.npy')
if os.path.exists(v2full_file):
    v2full = np.load(v2full_file, allow_pickle=True).item()
else:
    print("V2_Full 结果不存在！")
    v2full = None

# 创建汇总
all_results = {
    'config': {
        'train_datasets': ['mirflickr25k'],
        'test_datasets': ['mirflickr25k', 'nuswide_tc10', 'wikipedia'],
        'methods': ['Baseline', 'V2_Full'],
        'hash_length': 64,
        'num_runs': 5
    },
    'results': {
        'Baseline': baseline
    }
}

if v2full:
    all_results['results']['V2_Full'] = v2full

# 保存
np.save(os.path.join(results_dir, 'exp9_summary.npy'), all_results, allow_pickle=True)
print("Exp-9 汇总结果已保存")

# 打印结果
print("\n" + "="*80)
print("Exp-9 混合数据集训练实验结果")
print("="*80)

for method in all_results['results']:
    print(f"\n方法：{method}")
    for test_ds in all_results['results'][method]:
        stats = all_results['results'][method][test_ds]
        print(f"  {test_ds}: mAP={stats['avg_mean']:.4f}±{stats['avg_std']:.4f}")
