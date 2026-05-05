# -*- coding: utf-8 -*-
"""
Exp-9: 混合数据集训练实验 - V2_Full 部分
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

TEST_DATASETS = ['mirflickr25k', 'nuswide_tc10', 'wikipedia']
METHOD_NAME = 'V2_Full'
METHOD_CFG = {'enable_innovation1': True, 'enable_innovation2': True, 'enable_innovation3': True}
HASH_LENGTH = 64
NUM_RUNS = 5
ANCHOR_NUM = 50

results_dir = os.path.join(ROOT_PATH, 'results', 'exp9_mix_dataset')
os.makedirs(results_dir, exist_ok=True)

def load_dataset(ds_name):
    if ds_name == "nuswide":
        ds_path = os.path.join(ROOT_PATH, "dataset", "nuswide_tc10")
    else:
        ds_path = os.path.join(ROOT_PATH, "dataset", ds_name)
    
    split = np.load(os.path.join(ds_path, "dataset_split.npz"), allow_pickle=True)
    query = split["query"].item()
    init = split["init_train"].item()
    return query, init

print("="*80)
print("Exp-9: 混合数据集训练实验 - V2_Full")
print("="*80)

# 加载训练数据
train_datasets = ['mirflickr25k']
_, train_init = load_dataset(train_datasets[0])
train_img = train_init["img_feat"][:2000]
train_txt = train_init["txt_feat"][:2000]
train_labels = train_init["labels"][:2000]

train_img_dim = train_img.shape[1]
train_txt_dim = train_txt.shape[1]

print(f"训练数据：{len(train_img)} 样本")
print(f"特征维度：图像={train_img_dim}, 文本={train_txt_dim}")

all_results = {}

for test_ds in TEST_DATASETS:
    print(f"\n测试数据集：{test_ds}")
    
    test_q, test_i = load_dataset(test_ds)
    
    test_img_dim = test_i["img_feat"].shape[1]
    test_txt_dim = test_i["txt_feat"].shape[1]
    
    target_img_dim = min(train_img_dim, test_img_dim)
    target_txt_dim = min(train_txt_dim, test_txt_dim)
    
    from sklearn.decomposition import PCA
    
    if train_img_dim != target_img_dim:
        pca_img = PCA(n_components=target_img_dim)
        train_img_pca = pca_img.fit_transform(train_img)
    else:
        pca_img = None
        train_img_pca = train_img
    
    if train_txt_dim != target_txt_dim:
        pca_txt = PCA(n_components=target_txt_dim)
        train_txt_pca = pca_txt.fit_transform(train_txt)
    else:
        pca_txt = None
        train_txt_pca = train_txt
    
    run_results = []
    
    for run_idx in range(1, NUM_RUNS+1):
        print(f"  Run {run_idx}/{NUM_RUNS}...", end=" ", flush=True)
        
        try:
            start = time.time()
            
            model = ProposedMethod(
                img_dim=target_img_dim,
                txt_dim=target_txt_dim,
                hash_len=HASH_LENGTH,
                **METHOD_CFG
            )
            
            model.init_train(
                init_img=train_img_pca,
                init_txt=train_txt_pca,
                init_label=train_labels,
                anchor_num=ANCHOR_NUM
            )
            
            if test_img_dim != target_img_dim:
                test_q_img = pca_img.transform(test_q["img_feat"][:200])
                test_init_img = pca_img.transform(test_i["img_feat"][:1000])
            else:
                test_q_img = test_q["img_feat"][:200]
                test_init_img = test_i["img_feat"][:1000]
            
            if test_txt_dim != target_txt_dim:
                test_q_txt = pca_txt.transform(test_q["txt_feat"][:200])
                test_init_txt = pca_txt.transform(test_i["txt_feat"][:1000])
            else:
                test_q_txt = test_q["txt_feat"][:200]
                test_init_txt = test_i["txt_feat"][:1000]
            
            test_q_lbl = test_q["labels"][:200]
            test_init_lbl = test_i["labels"][:1000]
            
            q_ih, q_th = model.generate_hash(test_q_img, test_q_txt)
            db_ih, db_th = model.generate_hash(test_init_img, test_init_txt)
            
            i2t = calc_mAP(q_ih, test_q_lbl, db_th, test_init_lbl)
            t2i = calc_mAP(q_th, test_q_lbl, db_ih, test_init_lbl)
            
            elapsed = time.time() - start
            
            run_results.append({
                'run': run_idx, 'i2t': i2t, 't2i': t2i,
                'avg': (i2t + t2i) / 2, 'time': elapsed, 'success': True
            })
            print(f"I2T={i2t:.4f}, T2I={t2i:.4f}")
            
        except Exception as e:
            print(f"FAILED: {e}")
            run_results.append({
                'run': run_idx, 'i2t': 0, 't2i': 0, 'avg': 0, 'time': 0,
                'success': False, 'error': str(e)
            })
    
    valid = [r for r in run_results if r['success']]
    if valid:
        stats = {
            'avg_mean': np.mean([r['avg'] for r in valid]),
            'avg_std': np.std([r['avg'] for r in valid]),
            'i2t_mean': np.mean([r['i2t'] for r in valid]),
            't2i_mean': np.mean([r['t2i'] for r in valid]),
            'runs': run_results
        }
    else:
        stats = {'avg_mean': 0, 'avg_std': 0, 'i2t_mean': 0, 't2i_mean': 0, 'runs': run_results}
    
    all_results[test_ds] = stats
    print(f"  统计：mAP={stats['avg_mean']:.4f}±{stats['avg_std']:.4f}")

# 保存结果
np.save(os.path.join(results_dir, f"{METHOD_NAME}_results.npy"), all_results, allow_pickle=True)
print(f"\n{METHOD_NAME} 结果已保存")
print("="*80)
