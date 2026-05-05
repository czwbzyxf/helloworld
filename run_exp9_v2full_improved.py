# -*- coding: utf-8 -*-
"""
Exp-9: 混合数据集训练实验 - V2_Full 部分（改进版）
优化训练过程，解决之前的问题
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
MAX_TRAIN_SAMPLES = 1500  # 减少训练样本以加快训练

results_dir = os.path.join(ROOT_PATH, 'results', 'exp9_mix_dataset')
os.makedirs(results_dir, exist_ok=True)

def load_dataset(ds_name):
    if ds_name == "nuswide":
        ds_path = os.path.join(ROOT_PATH, "dataset", "nuswide_tc10")
    else:
        ds_path = os.path.join(ROOT_PATH, "dataset", ds_name)
    
    try:
        split = np.load(os.path.join(ds_path, "dataset_split.npz"), allow_pickle=True)
        query = split["query"].item()
        init = split["init_train"].item()
        return query, init
    except Exception as e:
        print(f"加载数据集 {ds_name} 失败：{e}")
        return None, None

print("="*80)
print("Exp-9: 混合数据集训练实验 - V2_Full（改进版）")
print("="*80)
print(f"开始：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"训练样本上限：{MAX_TRAIN_SAMPLES}")
print("="*80)

# 加载训练数据
print("\n加载训练数据：MIR-Flickr25K")
_, train_init = load_dataset('mirflickr25k')
if train_init is None:
    print("错误：无法加载训练数据！")
    exit(1)

train_img = train_init["img_feat"][:MAX_TRAIN_SAMPLES]
train_txt = train_init["txt_feat"][:MAX_TRAIN_SAMPLES]
train_labels = train_init["labels"][:MAX_TRAIN_SAMPLES]

train_img_dim = train_img.shape[1]
train_txt_dim = train_txt.shape[1]

print(f"训练数据：{len(train_img)} 样本")
print(f"特征维度：图像={train_img_dim}, 文本={train_txt_dim}")

all_results = {}

for test_ds in TEST_DATASETS:
    print(f"\n{'='*80}")
    print(f"测试数据集：{test_ds}")
    print(f"{'='*80}")
    
    test_q, test_i = load_dataset(test_ds)
    if test_q is None or test_i is None:
        print(f"跳过 {test_ds}（无法加载）")
        continue
    
    test_img_dim = test_i["img_feat"].shape[1]
    test_txt_dim = test_i["txt_feat"].shape[1]
    
    target_img_dim = min(train_img_dim, test_img_dim)
    target_txt_dim = min(train_txt_dim, test_txt_dim)
    
    print(f"目标维度：图像={target_img_dim}, 文本={target_txt_dim}")
    
    # PCA 转换（一次性完成）
    from sklearn.decomposition import PCA
    
    print("进行 PCA 转换...")
    if train_img_dim != target_img_dim:
        pca_img = PCA(n_components=target_img_dim)
        train_img_pca = pca_img.fit_transform(train_img)
        print(f"  图像特征：{train_img_dim} → {target_img_dim}")
    else:
        pca_img = None
        train_img_pca = train_img
    
    if train_txt_dim != target_txt_dim:
        pca_txt = PCA(n_components=target_txt_dim)
        train_txt_pca = pca_txt.fit_transform(train_txt)
        print(f"  文本特征：{train_txt_dim} → {target_txt_dim}")
    else:
        pca_txt = None
        train_txt_pca = train_txt
    
    # 转换测试数据
    max_query = min(200, len(test_q["img_feat"]))
    max_db = min(1000, len(test_i["img_feat"]))
    
    if test_img_dim != target_img_dim:
        test_q_img = pca_img.transform(test_q["img_feat"][:max_query])
        test_init_img = pca_img.transform(test_i["img_feat"][:max_db])
    else:
        test_q_img = test_q["img_feat"][:max_query]
        test_init_img = test_i["img_feat"][:max_db]
    
    if test_txt_dim != target_txt_dim:
        test_q_txt = pca_txt.transform(test_q["txt_feat"][:max_query])
        test_init_txt = pca_txt.transform(test_i["txt_feat"][:max_db])
    else:
        test_q_txt = test_q["txt_feat"][:max_query]
        test_init_txt = test_i["txt_feat"][:max_db]
    
    test_q_lbl = test_q["labels"][:max_query]
    test_init_lbl = test_i["labels"][:max_db]
    
    print(f"测试查询：{max_query} 样本，数据库：{max_db} 样本")
    
    run_results = []
    
    for run_idx in range(1, NUM_RUNS+1):
        print(f"\nRun {run_idx}/{NUM_RUNS}...", end=" ", flush=True)
        
        try:
            start = time.time()
            
            # 初始化模型
            model = ProposedMethod(
                img_dim=target_img_dim,
                txt_dim=target_txt_dim,
                hash_len=HASH_LENGTH,
                **METHOD_CFG
            )
            
            # 训练
            model.init_train(
                init_img=train_img_pca,
                init_txt=train_txt_pca,
                init_label=train_labels,
                anchor_num=ANCHOR_NUM
            )
            
            # 生成哈希
            q_ih, q_th = model.generate_hash(test_q_img, test_q_txt)
            db_ih, db_th = model.generate_hash(test_init_img, test_init_txt)
            
            # 计算 mAP
            i2t = calc_mAP(q_ih, test_q_lbl, db_th, test_init_lbl)
            t2i = calc_mAP(q_th, test_q_lbl, db_ih, test_init_lbl)
            
            elapsed = time.time() - start
            
            result = {
                'run': run_idx,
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
            import traceback
            traceback.print_exc()
            run_results.append({
                'run': run_idx,
                'i2t': 0, 't2i': 0, 'avg': 0, 'time': 0,
                'success': False, 'error': str(e)
            })
    
    # 统计
    valid = [r for r in run_results if r['success']]
    if valid:
        stats = {
            'avg_mean': np.mean([r['avg'] for r in valid]),
            'avg_std': np.std([r['avg'] for r in valid]),
            'i2t_mean': np.mean([r['i2t'] for r in valid]),
            't2i_mean': np.mean([r['t2i'] for r in valid]),
            'time_mean': np.mean([r['time'] for r in valid]),
            'runs': run_results
        }
        print(f"\n统计：mAP={stats['avg_mean']:.4f}±{stats['avg_std']:.4f}")
    else:
        stats = {'avg_mean': 0, 'avg_std': 0, 'i2t_mean': 0, 't2i_mean': 0, 'runs': run_results}
        print(f"\n统计：全部失败")
    
    all_results[test_ds] = stats

# 保存结果
if all_results:
    np.save(os.path.join(results_dir, f"{METHOD_NAME}_results.npy"), all_results, allow_pickle=True)
    print(f"\n{METHOD_NAME} 结果已保存")
    
    # 更新汇总文件
    try:
        baseline = np.load(os.path.join(results_dir, 'Baseline_results.npy'), allow_pickle=True).item()
        all_results_combined = {
            'Baseline': baseline,
            'V2_Full': all_results
        }
        np.save(os.path.join(results_dir, 'exp9_summary.npy'), all_results_combined, allow_pickle=True)
        print("汇总结果已更新")
    except Exception as e:
        print(f"更新汇总失败：{e}")
else:
    print("\n无有效结果，未保存")

print(f"\n{'='*80}")
print("Exp-9 V2_Full 实验完成!")
print(f"完成：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"{'='*80}")
