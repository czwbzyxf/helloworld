# -*- coding: utf-8 -*-
"""
跨数据集泛化实验 - 简化版本
Exp-6: MIR-Flickr25K → NUS-WIDE-TC10
Exp-7: NUS-WIDE-TC10 → MIR-Flickr25K
"""

import sys
import os

# 确保使用 UTF-8 编码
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
# 注意：PCA 只能降维，所以只能从高维特征数据集到低维特征数据集
# MIR-Flickr25K: img=9216, txt=242
# NUS-WIDE-TC10: img=500, txt=500
# Wikipedia: img=1496, txt=2048
EXPERIMENTS = [
    {
        'id': 'Exp-6',
        'name': 'MIR-Flickr25K -> NUS-WIDE-TC10',
        'train': 'mirflickr25k',  # 高维
        'test': 'nuswide_tc10'     # 低维
    },
    {
        'id': 'Exp-7',
        'name': 'MIR-Flickr25K -> Wikipedia',
        'train': 'mirflickr25k',   # 高维
        'test': 'wikipedia'         # 低维
    }
]

METHODS = {
    'Baseline': {'enable_innovation1': False, 'enable_innovation2': False, 'enable_innovation3': False},
    'V2_Full': {'enable_innovation1': True, 'enable_innovation2': True, 'enable_innovation3': True}
}

HASH_LENGTH = 64
NUM_RUNS = 5
ANCHOR_NUM = 50

results_dir = os.path.join(ROOT_PATH, 'results', 'cross_dataset')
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
    stream = split["stream_batches"].tolist()
    
    label_split = np.load(os.path.join(ds_path, "label_split.npz"), allow_pickle=True)
    init_mask = label_split["rate_10%"].item()["init_train_mask"]
    stream_masks = label_split["rate_10%"].item()["stream_masks"]
    
    return query, init, stream, init_mask, stream_masks

print("="*80)
print("跨数据集泛化实验")
print("="*80)
print(f"开始：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"目录：{results_dir}")
print("="*80)

all_results = {}

for exp in EXPERIMENTS:
    print(f"\n{'='*80}")
    print(f"实验：{exp['name']} ({exp['id']})")
    print(f"{'='*80}")
    
    train_ds = exp['train']
    test_ds = exp['test']
    
    all_results[exp['id']] = {'config': exp, 'results': {}}
    
    for method_name, method_cfg in METHODS.items():
        print(f"\n方法：{method_name}")
        print("-"*60)
        
        run_results = []
        
        for run_idx in range(1, NUM_RUNS+1):
            print(f"  Run {run_idx}/{NUM_RUNS}...", end=" ", flush=True)
            
            try:
                start = time.time()
                
                # 加载数据
                train_q, train_i, train_s, train_m, train_sm = load_dataset(train_ds)
                test_q, test_i, test_s, test_m, test_sm = load_dataset(test_ds)
                
                # 特征维度
                train_img_dim = train_i["img_feat"].shape[1]
                train_txt_dim = train_i["txt_feat"].shape[1]
                test_img_dim = test_i["img_feat"].shape[1]
                test_txt_dim = test_i["txt_feat"].shape[1]
                
                target_img_dim = min(train_img_dim, test_img_dim)
                target_txt_dim = min(train_txt_dim, test_txt_dim)
                
                # PCA 转换 - 分别对训练集和测试集进行降维
                from sklearn.decomposition import PCA
                
                # 图像特征
                if train_img_dim != target_img_dim:
                    pca_img_train = PCA(n_components=target_img_dim)
                    train_init_img = pca_img_train.fit_transform(train_i["img_feat"])
                else:
                    train_init_img = train_i["img_feat"]
                
                if test_img_dim != target_img_dim:
                    pca_img_test = PCA(n_components=target_img_dim)
                    test_init_img = pca_img_test.fit_transform(test_i["img_feat"])
                else:
                    test_init_img = test_i["img_feat"]
                
                # 文本特征
                if train_txt_dim != target_txt_dim:
                    pca_txt_train = PCA(n_components=target_txt_dim)
                    train_init_txt = pca_txt_train.fit_transform(train_i["txt_feat"])
                else:
                    train_init_txt = train_i["txt_feat"]
                
                if test_txt_dim != target_txt_dim:
                    pca_txt_test = PCA(n_components=target_txt_dim)
                    test_init_txt = pca_txt_test.fit_transform(test_i["txt_feat"])
                else:
                    test_init_txt = test_i["txt_feat"]
                
                # 限制数据量
                max_train = 1000
                if len(train_init_img) > max_train:
                    train_init_img = train_init_img[:max_train]
                    train_init_txt = train_init_txt[:max_train]
                    train_init_lbl = train_i["labels"][:max_train]
                else:
                    train_init_lbl = train_i["labels"]
                
                # 初始化模型
                model = ProposedMethod(
                    img_dim=target_img_dim,
                    txt_dim=target_txt_dim,
                    hash_len=HASH_LENGTH,
                    **method_cfg
                )
                
                # 训练
                model.init_train(
                    init_img=train_init_img,
                    init_txt=train_init_txt,
                    init_label=train_init_lbl,
                    anchor_num=ANCHOR_NUM
                )
                
                # 测试集查询数据转换
                if test_img_dim != target_img_dim:
                    test_q_img = pca_img_test.transform(test_q["img_feat"][:200])
                else:
                    test_q_img = test_q["img_feat"][:200]
                
                if test_txt_dim != target_txt_dim:
                    test_q_txt = pca_txt_test.transform(test_q["txt_feat"][:200])
                else:
                    test_q_txt = test_q["txt_feat"][:200]
                
                test_q_lbl = test_q["labels"][:200]
                test_init_lbl = test_i["labels"][:1000]
                
                # 生成哈希
                tq_ih, tq_th = model.generate_hash(test_q_img, test_q_txt)
                ti_ih, ti_th = model.generate_hash(test_init_img, test_init_txt)
                
                # 计算 mAP
                i2t = calc_mAP(tq_ih, test_q_lbl, ti_th, test_init_lbl)
                t2i = calc_mAP(tq_th, test_q_lbl, ti_ih, test_init_lbl)
                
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
                run_results.append({
                    'run': run_idx,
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
        
        all_results[exp['id']]['results'][method_name] = {
            'avg_mean': avg_mean, 'avg_std': avg_std,
            'i2t_mean': i2t_mean, 't2i_mean': t2i_mean,
            'time_mean': time_mean,
            'runs': run_results
        }
        
        print(f"\n  统计：mAP={avg_mean:.4f}±{avg_std:.4f}, I2T={i2t_mean:.4f}, T2I={t2i_mean:.4f}")
    
    # 保存
    np.save(os.path.join(results_dir, f"{exp['id']}_summary.npy"), all_results[exp['id']], allow_pickle=True)
    print(f"\n{exp['id']} 完成，结果已保存")

# 保存总结果
np.save(os.path.join(results_dir, "cross_dataset_summary.npy"), all_results, allow_pickle=True)

print(f"\n{'='*80}")
print("所有实验完成!")
print(f"完成：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"结果：{results_dir}/cross_dataset_summary.npy")
print("="*80)
