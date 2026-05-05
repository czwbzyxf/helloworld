import numpy as np

# 检查 Exp-3 结果
print("="*80)
print("Exp-3 哈希长度敏感性实验结果")
print("="*80)

d = np.load('results/exp3_hash_length/exp3_summary.npy', allow_pickle=True).item()

for ds in d['results']:
    print(f"\n数据集：{ds}")
    for method in d['results'][ds]:
        print(f"  {method}:")
        for hash_len in d['results'][ds][method]:
            stats = d['results'][ds][method][hash_len]
            print(f"    {hash_len}位：mAP={stats['avg_mean']:.4f}±{stats['avg_std']:.4f}")

# 检查 Exp-9 结果
print("\n" + "="*80)
print("Exp-9 混合数据集训练实验结果")
print("="*80)

d9 = np.load('results/exp9_mix_dataset/exp9_summary.npy', allow_pickle=True).item()

for method in d9['results']:
    print(f"\n方法：{method}")
    for test_ds in d9['results'][method]:
        stats = d9['results'][method][test_ds]
        print(f"  {test_ds}: mAP={stats['avg_mean']:.4f}±{stats['avg_std']:.4f}")
