import numpy as np
import os

# 结果目录
RESULTS_DIR = "results/comparison"

# 查看所有结果文件
result_files = [f for f in os.listdir(RESULTS_DIR) if f.endswith('_result.npy')]
print("生成的结果文件:")
for file in result_files:
    print(f"  - {file}")

# 加载并显示每个结果
print("\n结果详情:")
for file in result_files:
    file_path = os.path.join(RESULTS_DIR, file)
    try:
        result = np.load(file_path, allow_pickle=True)
        print(f"\n{file}:")
        print(result)
    except Exception as e:
        print(f"\n{file} 加载失败: {e}")

# 尝试加载all_results.npy
all_results_path = os.path.join(RESULTS_DIR, "all_results.npy")
if os.path.exists(all_results_path):
    try:
        all_results = np.load(all_results_path, allow_pickle=True)
        print("\nall_results.npy:")
        print(f"  形状: {all_results.shape}")
        for i, result in enumerate(all_results):
            print(f"  结果 {i+1}:")
            print(result)
    except Exception as e:
        print(f"\nall_results.npy 加载失败: {e}")
