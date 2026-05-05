# -*- coding: utf-8 -*-
"""
快速参数调优实验
针对不同数据集优化自研模型参数
"""

import numpy as np
import time
import os
import sys

sys.path.insert(0, '1_model')
from proposed_method import ProposedMethod
from utils import calc_mAP

ROOT_PATH = "D:/OCMH_Semi_Supervise"

# 不同数据集的推荐配置
dataset_configs = {
    'mirflickr25k': {
        'anchor_nums': [50, 80, 100, 120],
        'hash_lengths': [32, 64, 128],
        'learning_rates': [0.001, 0.01, 0.1]
    },
    'nuswide_tc10': {
        'anchor_nums': [50, 80, 100],
        'hash_lengths': [32, 64, 128],
        'learning_rates': [0.001, 0.005, 0.01]
    },
    'wikipedia': {
        'anchor_nums': [30, 50, 80],
        'hash_lengths': [16, 32, 64],
        'learning_rates': [0.0001, 0.001, 0.01]
    }
}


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


def evaluate_config(dataset, config, max_samples=1000):
    """评估一组配置"""
    print(f"\n测试配置：{config}")
    
    # 加载数据
    query, init, init_mask = load_dataset(dataset)
    
    # 准备数据
    # 确保 mask 是布尔类型
    init_mask_bool = np.array(init_mask, dtype=bool)
    train_img = init["img_feat"][init_mask_bool][:max_samples]
    train_txt = init["txt_feat"][init_mask_bool][:max_samples]
    train_labels = init["labels"][init_mask_bool][:max_samples]
    
    test_q_img = query["img_feat"][:100]
    test_q_txt = query["txt_feat"][:100]
    test_q_lbl = query["labels"][:100]
    test_db_img = init["img_feat"][:500]
    test_db_txt = init["txt_feat"][:500]
    test_db_lbl = init["labels"][:500]
    
    # PCA 降维（如果需要）
    train_img_dim = train_img.shape[1]
    train_txt_dim = train_txt.shape[1]
    target_img_dim = min(train_img_dim, test_db_img.shape[1])
    target_txt_dim = min(train_txt_dim, test_db_txt.shape[1])
    
    from sklearn.decomposition import PCA
    
    if train_img_dim != target_img_dim:
        pca_img = PCA(n_components=target_img_dim)
        train_img = pca_img.fit_transform(train_img)
        test_q_img = pca_img.transform(test_q_img)
        test_db_img = pca_img.transform(test_db_img)
    
    if train_txt_dim != target_txt_dim:
        pca_txt = PCA(n_components=target_txt_dim)
        train_txt = pca_txt.fit_transform(train_txt)
        test_q_txt = pca_txt.transform(test_q_txt)
        test_db_txt = pca_txt.transform(test_db_txt)
    
    # 创建模型
    model = ProposedMethod(
        img_dim=target_img_dim,
        txt_dim=target_txt_dim,
        hash_len=config['hash_length'],
        enable_innovation1=True,
        enable_innovation2=True,
        enable_innovation3=True
    )
    
    try:
        # 训练
        start = time.time()
        model.init_train(
            init_img=train_img,
            init_txt=train_txt,
            init_label=train_labels,
            anchor_num=config['anchor_num']
        )
        train_time = time.time() - start
        
        # 评估
        q_ih, q_th = model.generate_hash(test_q_img, test_q_txt)
        db_ih, db_th = model.generate_hash(test_db_img, test_db_txt)
        
        i2t = calc_mAP(q_ih, test_q_lbl, db_th, test_db_lbl)
        t2i = calc_mAP(q_th, test_q_lbl, db_ih, test_db_lbl)
        avg = (i2t + t2i) / 2
        
        print(f"  mAP: {avg:.4f} (I2T: {i2t:.4f}, T2I: {t2i:.4f}), 时间：{train_time:.1f}s")
        
        return avg, i2t, t2i, train_time
        
    except Exception as e:
        print(f"  失败：{e}")
        return 0, 0, 0, 0


def tune_dataset(dataset):
    """针对单个数据集进行参数调优"""
    print("="*80)
    print(f"数据集：{dataset}")
    print("="*80)
    
    config_space = dataset_configs[dataset]
    
    best_result = {
        'config': None,
        'mAP': 0,
        'i2t': 0,
        't2i': 0
    }
    
    # 网格搜索
    total_configs = len(config_space['anchor_nums']) * len(config_space['hash_lengths'])
    tested = 0
    
    for anchor_num in config_space['anchor_nums']:
        for hash_length in config_space['hash_lengths']:
            config = {
                'anchor_num': anchor_num,
                'hash_length': hash_length
            }
            
            tested += 1
            print(f"\n[{tested}/{total_configs}]", end="")
            
            result = evaluate_config(dataset, config)
            avg_map = result[0]
            
            if avg_map > best_result['mAP']:
                best_result['config'] = config
                best_result['mAP'] = avg_map
                best_result['i2t'] = result[1]
                best_result['t2i'] = result[2]
                print(f"  ✓ 新的最佳配置！")
    
    print("\n" + "="*80)
    print(f"最佳配置：{best_result['config']}")
    print(f"最佳 mAP: {best_result['mAP']:.4f}")
    print(f"I2T: {best_result['i2t']:.4f}, T2I: {best_result['t2i']:.4f}")
    print("="*80)
    
    return best_result


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='参数调优')
    parser.add_argument('--dataset', type=str, default='all',
                       choices=['mirflickr25k', 'nuswide_tc10', 'wikipedia', 'all'],
                       help='选择要调优的数据集')
    
    args = parser.parse_args()
    
    if args.dataset == 'all':
        # 测试所有数据集
        results = {}
        for ds in ['mirflickr25k', 'nuswide_tc10', 'wikipedia']:
            results[ds] = tune_dataset(ds)
        
        print("\n" + "="*80)
        print("所有数据集最佳配置汇总")
        print("="*80)
        
        for ds, result in results.items():
            print(f"\n{ds}:")
            print(f"  配置：{result['config']}")
            print(f"  mAP: {result['mAP']:.4f}")
    else:
        tune_dataset(args.dataset)
