"""显示消融实验实时进度"""
import numpy as np
import os

print("="*80)
print("V2 增强版消融实验 - 实时进度")
print("="*80)

results_dir = "results/ablation"
files = [f for f in os.listdir(results_dir) if f.startswith("ablation_Variant") and f.endswith(".npy")]

print(f"\n已完成实验：{len(files)} 个")
print("-"*80)

data = {}
for f in files:
    result = np.load(os.path.join(results_dir, f), allow_pickle=True).item()
    data[f] = result

# 打印表格
print(f"\n{'变体名称':<35} {'数据集':<15} {'Avg mAP':<10} {'I2T':<10} {'T2I':<10} {'时间':<10}")
print("-"*80)

for f in sorted(files):
    result = data[f]
    variant = result['variant']
    dataset = result['dataset']
    avg_map = result['avg_map']
    i2t = result['i2t_map']
    t2i = result['t2i_map']
    time = result['total_time']
    print(f"{variant:<35} {dataset:<15} {avg_map:<10.4f} {i2t:<10.4f} {t2i:<10.4f} {time:<10.2f}s")

print("-"*80)
print(f"\n当前运行：Variant_4_Fusion on COCO (批次约 2550/3688)")
print(f"总进度：{len(files)}/28 变体 ({len(files)/28*100:.1f}%)")
print("="*80)
