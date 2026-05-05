# -*- coding: utf-8 -*-
"""
Exp-3: 哈希长度敏感性实验
测试不同哈希长度对模型性能的影响

实验设计:
- 哈希长度：16, 32, 64, 128
- 数据集：MIR-Flickr25K, NUS-WIDE-TC10
- 对比方法：Baseline vs V2 Full
- 运行次数：5 次
- 总实验数：4 哈希长度 × 2 数据集 × 2 方法 × 5 次 = 80 个实验
"""

import sys
import os

if sys.version_info[0] >= 3:
    sys.stdout = open(sys.stdout.fileno(), 'w', encoding='utf-8', buffering=1)

import numpy as np
import time
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")
sys.path.insert(0, '1_model')

from proposed_method import ProposedMethod, calc_mAP

ROOT_PATH = "D:/OCMH_Semi_Supervise"

# 实验配置
HASH_LENGTHS = [16, 32, 64, 128]
DATASETS = ['mirflickr25k', 'nuswide_tc10']
METHODS = {
    'Baseline': {'enable_innovation1': False, 'enable_innovation2': False, 'enable_innovation3': False},
    'V2_Full': {'enable_innovation1': True, 'enable_innovation2': True, 'enable_innovation3': True}
}
NUM_RUNS = 5
ANCHOR_NUM = 50

results_dir = os.path.join(ROOT_PATH, 'results', 'exp3_hash_length')
os.makedirs(results_dir, exist_ok=True)

def load_dataset(ds_name):
    """加载数据集"""
    if ds_name == "nuswide":
        ds_path = os.path.join(ROOT_PATH, "dataset", "nuswide_tc10")
    else:
        ds_path = os.path.join(ROOT_PATH, "dataset", ds_name)
    
    split = np.load(os.path.join(ds_path, "dataset_split.npz"), allow_pickle=True)
    query = split["query"].item()
    init = split["init_train"].item()
    
    label_split = np.load(os.path.join(ds_path, "label_split.npz"), allow_pickle=True)
    init_mask = label_split["rate_10%"].item()["init_train_mask"]
    
    return query, init, init_mask

print("="*80)
print("Exp-3: 哈希长度敏感性实验")
print("="*80)
print(f"开始：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"目录：{results_dir}")
print(f"哈希长度：{HASH_LENGTHS}")
print(f"数据集：{DATASETS}")
print("="*80)

all_results = {
    'config': {
        'hash_lengths': HASH_LENGTHS,
        'datasets': DATASETS,
        'methods': list(METHODS.keys()),
        'num_runs': NUM_RUNS
    },
    'results': {}
}

for dataset in DATASETS:
    print(f"\n{'='*80}")
    print(f"数据集：{dataset}")
    print(f"{'='*80}")
    
    # 加载数据集
    query, init, init_mask = load_dataset(dataset)
    
    # 限制数据量
    max_samples = 1000
    if len(init["img_feat"]) > max_samples:
        train_img = init["img_feat"][:max_samples]
        train_txt = init["txt_feat"][:max_samples]
        train_labels = init["labels"][:max_samples]
    else:
        train_img = init["img_feat"]
        train_txt = init["txt_feat"]
        train_labels = init["labels"]
    
    # 查询数据
    max_query = 200
    if len(query["img_feat"]) > max_query:
        query_img = query["img_feat"][:max_query]
        query_txt = query["txt_feat"][:max_query]
        query_labels = query["labels"][:max_query]
    else:
        query_img = query["img_feat"]
        query_txt = query["txt_feat"]
        query_labels = query["labels"]
    
    # 数据库数据
    max_db = 1000
    if len(init["img_feat"]) > max_db:
        db_img = init["img_feat"][:max_db]
        db_txt = init["txt_feat"][:max_db]
        db_labels = init["labels"][:max_db]
    else:
        db_img = init["img_feat"]
        db_txt = init["txt_feat"]
        db_labels = init["labels"]
    
    all_results['results'][dataset] = {}
    
    for method_name, method_cfg in METHODS.items():
        print(f"\n方法：{method_name}")
        print("-"*60)
        
        all_results['results'][dataset][method_name] = {}
        
        for hash_len in HASH_LENGTHS:
            print(f"\n  哈希长度：{hash_len} 位")
            
            run_results = []
            
            for run_idx in range(1, NUM_RUNS+1):
                print(f"    Run {run_idx}/{NUM_RUNS}...", end=" ", flush=True)
                
                try:
                    start = time.time()
                    
                    # 初始化模型
                    model = ProposedMethod(
                        img_dim=train_img.shape[1],
                        txt_dim=train_txt.shape[1],
                        hash_len=hash_len,
                        **method_cfg
                    )
                    
                    # 训练
                    model.init_train(
                        init_img=train_img,
                        init_txt=train_txt,
                        init_label=train_labels,
                        anchor_num=ANCHOR_NUM
                    )
                    
                    # 生成哈希
                    q_ih, q_th = model.generate_hash(query_img, query_txt)
                    db_ih, db_th = model.generate_hash(db_img, db_txt)
                    
                    # 计算 mAP
                    i2t = calc_mAP(q_ih, query_labels, db_th, db_labels)
                    t2i = calc_mAP(q_th, query_labels, db_ih, db_labels)
                    
                    elapsed = time.time() - start
                    
                    result = {
                        'run': run_idx,
                        'hash_length': hash_len,
                        'i2t': i2t,
                        't2i': t2i,
                        'avg': (i2t + t2i) / 2,
                        'time': elapsed,
                        'success': True
                    }
                    
                    run_results.append(result)
                    print(f"I2T={i2t:.4f}, T2I={t2i:.4f}, Time={elapsed:.1f}s")
                    
                except Exception as e:
                    print(f"FAILED: {e}")
                    run_results.append({
                        'run': run_idx,
                        'hash_length': hash_len,
                        'i2t': 0, 't2i': 0, 'avg': 0, 'time': 0, 'success': False, 'error': str(e)
                    })
            
            # 统计
            valid = [r for r in run_results if r['success']]
            if valid:
                avg_mean = np.mean([r['avg'] for r in valid])
                avg_std = np.std([r['avg'] for r in valid])
                i2t_mean = np.mean([r['i2t'] for r in valid])
                t2i_mean = np.mean([r['t2i'] for r in valid])
                time_mean = np.mean([r['time'] for r in valid])
            else:
                avg_mean = avg_std = i2t_mean = t2i_mean = time_mean = 0
            
            all_results['results'][dataset][method_name][hash_len] = {
                'avg_mean': avg_mean, 'avg_std': avg_std,
                'i2t_mean': i2t_mean, 't2i_mean': t2i_mean,
                'time_mean': time_mean,
                'runs': run_results
            }
            
            print(f"    统计：mAP={avg_mean:.4f}±{avg_std:.4f}")
        
        print(f"\n{method_name} 完成")
    
    print(f"\n{dataset} 数据集实验完成")

# 保存总结果
np.save(os.path.join(results_dir, "exp3_summary.npy"), all_results, allow_pickle=True)

print(f"\n{'='*80}")
print("Exp-3 哈希长度敏感性实验完成!")
print(f"{'='*80}")
print(f"完成：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"结果：{results_dir}/exp3_summary.npy")
print(f"{'='*80}")
