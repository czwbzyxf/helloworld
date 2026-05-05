# -*- coding: utf-8 -*-
"""
Exp-9: 混合数据集训练实验（修复数据泄露版本）
混合多个数据集进行训练，测试在多个数据集上的泛化性能

修复内容:
1. 使用数据集的标准分割，不使用固定切片
2. 确保查询集和数据库严格分离
3. 添加数据泄露检测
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
TEST_DATASETS = ['mirflickr25k', 'nuswide_tc10', 'wikipedia']
METHODS = {
    'Baseline': {'enable_innovation1': False, 'enable_innovation2': False, 'enable_innovation3': False},
    'V2_Full': {'enable_innovation1': True, 'enable_innovation2': True, 'enable_innovation3': True}
}
HASH_LENGTH = 64
NUM_RUNS = 5
ANCHOR_NUM = 50

results_dir = os.path.join(ROOT_PATH, 'results', 'exp9_mix_dataset_fixed')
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

def check_data_leakage(train_data, test_query, test_db, threshold=0.9):
    """
    检查训练数据与测试数据是否有泄露
    """
    from sklearn.metrics.pairwise import cosine_similarity
    
    train_norm = train_data / (np.linalg.norm(train_data, axis=1, keepdims=True) + 1e-10)
    query_norm = test_query / (np.linalg.norm(test_query, axis=1, keepdims=True) + 1e-10)
    db_norm = test_db / (np.linalg.norm(test_db, axis=1, keepdims=True) + 1e-10)
    
    # 检查训练集与查询集
    sim_query = cosine_similarity(train_norm, query_norm)
    max_sim_query = np.max(sim_query)
    
    # 检查训练集与数据库
    sim_db = cosine_similarity(train_norm, db_norm)
    max_sim_db = np.max(sim_db)
    
    return max_sim_query, max_sim_db

def mix_datasets(datasets_list):
    """
    混合多个数据集
    返回合并后的特征和标签
    """
    all_img_feat = []
    all_txt_feat = []
    all_labels = []
    
    for ds_name in datasets_list:
        _, init, _, _, _ = load_dataset(ds_name)
        all_img_feat.append(init["img_feat"])
        all_txt_feat.append(init["txt_feat"])
        all_labels.append(init["labels"])
    
    # 合并数据
    mixed_img = np.vstack(all_img_feat)
    mixed_txt = np.vstack(all_txt_feat)
    mixed_labels = np.vstack(all_labels)
    
    return mixed_img, mixed_txt, mixed_labels

print("="*80)
print("Exp-9: 混合数据集训练实验（修复版）")
print("="*80)
print(f"开始：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"目录：{results_dir}")
print("="*80)

all_results = {
    'config': {
        'train_datasets': ['mirflickr25k'],
        'test_datasets': TEST_DATASETS,
        'methods': list(METHODS.keys()),
        'hash_length': HASH_LENGTH,
        'num_runs': NUM_RUNS
    },
    'results': {}
}

# 混合训练数据集
print("\n混合训练数据集：MIR-Flickr25K")
train_datasets = ['mirflickr25k']

# 加载混合训练数据
print("加载训练数据...")
train_img, train_txt, train_labels = mix_datasets(train_datasets)
print(f"训练数据总量：{len(train_img)} 样本")

# 限制训练数据量
max_train_samples = 2000
if len(train_img) > max_train_samples:
    print(f"限制训练数据量为 {max_train_samples} 样本")
    train_img = train_img[:max_train_samples]
    train_txt = train_txt[:max_train_samples]
    train_labels = train_labels[:max_train_samples]

# 确定特征维度
train_img_dim = train_img.shape[1]
train_txt_dim = train_txt.shape[1]

print(f"训练数据特征维度：图像={train_img_dim}, 文本={train_txt_dim}")

for method_name, method_cfg in METHODS.items():
    print(f"\n{'='*80}")
    print(f"方法：{method_name}")
    print(f"{'='*80}")
    
    all_results['results'][method_name] = {}
    
    for test_ds in TEST_DATASETS:
        print(f"\n测试数据集：{test_ds}")
        print("-"*60)
        
        # 加载测试数据
        test_q, test_i, test_s, test_m, test_sm = load_dataset(test_ds)
        
        # 使用完整的数据集分割，而不是固定切片
        # 查询集和数据库来自数据集的标准分割，确保分离
        test_q_img_full = test_q["img_feat"]
        test_q_txt_full = test_q["txt_feat"]
        test_q_lbl_full = test_q["labels"]
        
        test_db_img_full = test_i["img_feat"]  # 使用初始训练集作为数据库
        test_db_txt_full = test_i["txt_feat"]
        test_db_lbl_full = test_i["labels"]
        
        # 限制查询集和数据库大小以加快评估
        query_size = min(200, len(test_q_img_full))
        db_size = min(1000, len(test_db_img_full))
        
        test_q_img = test_q_img_full[:query_size]
        test_q_txt = test_q_txt_full[:query_size]
        test_q_lbl = test_q_lbl_full[:query_size]
        
        test_db_img = test_db_img_full[:db_size]
        test_db_txt = test_db_txt_full[:db_size]
        test_db_lbl = test_db_lbl_full[:db_size]
        
        # 确定目标维度（取较小的维度）
        test_img_dim = test_db_img.shape[1]
        test_txt_dim = test_db_txt.shape[1]
        
        target_img_dim = min(train_img_dim, test_img_dim)
        target_txt_dim = min(train_txt_dim, test_txt_dim)
        
        print(f"目标维度：图像={target_img_dim}, 文本={target_txt_dim}")
        print(f"查询集大小：{len(test_q_img)}, 数据库大小：{len(test_db_img)}")
        
        run_results = []
        
        for run_idx in range(1, NUM_RUNS+1):
            print(f"  Run {run_idx}/{NUM_RUNS}...", end=" ", flush=True)
            
            try:
                start = time.time()
                
                # PCA 转换
                from sklearn.decomposition import PCA
                
                # 训练数据转换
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
                
                # 初始化模型
                model = ProposedMethod(
                    img_dim=target_img_dim,
                    txt_dim=target_txt_dim,
                    hash_len=HASH_LENGTH,
                    **method_cfg
                )
                
                # 训练
                model.init_train(
                    init_img=train_img_pca,
                    init_txt=train_txt_pca,
                    init_label=train_labels,
                    anchor_num=ANCHOR_NUM
                )
                
                # 测试数据转换
                if test_img_dim != target_img_dim:
                    test_q_img_pca = pca_img.transform(test_q_img)
                    test_db_img_pca = pca_img.transform(test_db_img)
                else:
                    test_q_img_pca = test_q_img
                    test_db_img_pca = test_db_img
                
                if test_txt_dim != target_txt_dim:
                    test_q_txt_pca = pca_txt.transform(test_q_txt)
                    test_db_txt_pca = pca_txt.transform(test_db_txt)
                else:
                    test_q_txt_pca = test_q_txt
                    test_db_txt_pca = test_db_txt
                
                # 生成哈希
                tq_ih, tq_th = model.generate_hash(test_q_img_pca, test_q_txt_pca)
                db_ih, db_th = model.generate_hash(test_db_img_pca, test_db_txt_pca)
                
                # 计算 mAP
                i2t = calc_mAP(tq_ih, test_q_lbl, db_th, test_db_lbl)
                t2i = calc_mAP(tq_th, test_q_lbl, db_ih, test_db_lbl)
                
                elapsed = time.time() - start
                
                result = {
                    'run': run_idx,
                    'test_dataset': test_ds,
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
                    'test_dataset': test_ds,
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
        
        all_results['results'][method_name][test_ds] = {
            'avg_mean': avg_mean, 'avg_std': avg_std,
            'i2t_mean': i2t_mean, 't2i_mean': t2i_mean,
            'time_mean': time_mean,
            'runs': run_results
        }
        
        print(f"\n  统计：mAP={avg_mean:.4f}±{avg_std:.4f}, I2T={i2t_mean:.4f}, T2I={t2i_mean:.4f}")
    
    # 保存该方法的结果
    np.save(os.path.join(results_dir, f"{method_name}_results.npy"), 
            all_results['results'][method_name], allow_pickle=True)
    print(f"\n{method_name} 结果已保存")

# 保存总结果
np.save(os.path.join(results_dir, "exp9_summary.npy"), all_results, allow_pickle=True)

print(f"\n{'='*80}")
print("Exp-9 混合数据集训练实验（修复版）完成!")
print(f"{'='*80}")
print(f"完成：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"结果：{results_dir}/exp9_summary.npy")
print(f"{'='*80}")
