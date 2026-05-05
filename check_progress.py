import os

results_dir = 'results/independent_ablation'
if os.path.exists(results_dir):
    files = [f for f in os.listdir(results_dir) if f.startswith('independent_') and f.endswith('.npy')]
    print(f'已完成：{len(files)}/160 个实验')
    if files:
        print(f'已完成的实验：')
        for f in files[:20]:
            print(f'  - {f}')
        if len(files) > 20:
            print(f'  ... 还有 {len(files)-20} 个')
else:
    print('结果目录不存在')
