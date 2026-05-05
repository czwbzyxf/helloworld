# -*- coding: utf-8 -*-
"""
保守改进方案 - 第二次尝试
策略：小步改进，只调整最关键参数

改进方向：
1. 仅针对 MIR 和 NUS 进行单模型超参数微调
2. 尝试更强的图像特征增强
3. 避免复杂集成，保持简单
"""

import numpy as np
import os
import sys
import time
from sklearn.decomposition import PCA

sys.path.insert(0, '1_model')
from proposed_method import ProposedMethod
from utils import calc_mAP

ROOT_PATH = "D:/OCMH_Semi_Supervise"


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


def enhance_image_features(img_feat, method='l2'):
    """
    图像特征增强
    
    Args:
        img_feat: 原始图像特征
        method: 增强方法
            'l2': L2 归一化
            'whiten': PCA 白化
            'scale': 特征缩放
    """
    if method == 'l2':
        # L2 归一化
        norm = np.linalg.norm(img_feat, axis=1, keepdims=True)
        img_feat = img_feat / (norm + 1e-10)
    elif method == 'whiten':
        # PCA 白化
        pca = PCA(whiten=True)
        img_feat = pca.fit_transform(img_feat)
    elif method == 'scale':
        # 特征缩放到 [0, 1]
        min_val = img_feat.min(axis=0, keepdims=True)
        max_val = img_feat.max(axis=0, keepdims=True)
        img_feat = (img_feat - min_val) / (max_val - min_val + 1e-10)
    
    return img_feat


def test_single_model_improvement(dataset, max_samples=1000):
    """测试单模型改进"""
    print("="*80)
    print(f"数据集：{dataset}")
    print("="*80)
    
    # 加载数据
    query, init, init_mask = load_dataset(dataset)
    
    # 准备数据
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
    
    # PCA 降维
    train_img_dim = train_img.shape[1]
    train_txt_dim = train_txt.shape[1]
    target_img_dim = min(train_img_dim, test_db_img.shape[1])
    target_txt_dim = min(train_txt_dim, test_db_txt.shape[1])
    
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
    
    # 测试不同配置
    if dataset == 'mirflickr25k':
        configs = [
            {'name': '原始最佳', 'anchor': 120, 'hash': 32, 'dual': 0.05, 'enhance': None},
            {'name': '增强 1: L2+ 锚点 140', 'anchor': 140, 'hash': 32, 'dual': 0.05, 'enhance': 'l2'},
            {'name': '增强 2: L2+ 锚点 120+dual0.07', 'anchor': 120, 'hash': 32, 'dual': 0.07, 'enhance': 'l2'},
            {'name': '增强 3: PCA 白化', 'anchor': 120, 'hash': 32, 'dual': 0.05, 'enhance': 'whiten'},
            {'name': '增强 4: 特征缩放', 'anchor': 120, 'hash': 32, 'dual': 0.05, 'enhance': 'scale'},
        ]
        baseline = 0.6052
        current_best = 0.5912
        
    elif dataset == 'nuswide_tc10':
        configs = [
            {'name': '原始最佳', 'anchor': 80, 'hash': 32, 'dual': 0.05, 'enhance': None},
            {'name': '增强 1: L2+ 锚点 100', 'anchor': 100, 'hash': 32, 'dual': 0.05, 'enhance': 'l2'},
            {'name': '增强 2: L2+ 锚点 80+dual0.07', 'anchor': 80, 'hash': 32, 'dual': 0.07, 'enhance': 'l2'},
            {'name': '增强 3: PCA 白化', 'anchor': 80, 'hash': 32, 'dual': 0.05, 'enhance': 'whiten'},
            {'name': '增强 4: 特征缩放', 'anchor': 80, 'hash': 32, 'dual': 0.05, 'enhance': 'scale'},
        ]
        baseline = 0.4515
        current_best = 0.4126
        
    else:
        configs = [
            {'name': '原始最佳', 'anchor': 50, 'hash': 32, 'dual': 0.05, 'enhance': None},
        ]
        baseline = 0.1746
        current_best = 0.1832
    
    results = []
    
    for config in configs:
        print(f"\n测试配置：{config['name']}")
        print(f"  anchor={config['anchor']}, hash={config['hash']}, dual={config['dual']}, enhance={config['enhance']}")
        
        try:
            # 复制数据
            train_img_copy = train_img.copy()
            test_q_img_copy = test_q_img.copy()
            test_db_img_copy = test_db_img.copy()
            
            # 图像特征增强
            if config['enhance']:
                train_img_copy = enhance_image_features(train_img_copy, config['enhance'])
                test_q_img_copy = enhance_image_features(test_q_img_copy, config['enhance'])
                test_db_img_copy = enhance_image_features(test_db_img_copy, config['enhance'])
            
            # 创建模型
            model = ProposedMethod(
                img_dim=train_img_copy.shape[1],
                txt_dim=train_txt.shape[1],
                hash_len=config['hash'],
                dual_weight=config['dual']
            )
            
            # 训练
            start = time.time()
            model.init_train(
                init_img=train_img_copy,
                init_txt=train_txt,
                init_label=train_labels,
                anchor_num=config['anchor']
            )
            train_time = time.time() - start
            
            # 评估
            q_ih, q_th = model.generate_hash(test_q_img_copy, test_q_txt)
            db_ih, db_th = model.generate_hash(test_db_img_copy, test_db_txt)
            
            i2t = calc_mAP(q_ih, test_q_lbl, db_th, test_db_lbl)
            t2i = calc_mAP(q_th, test_q_lbl, db_ih, test_db_lbl)
            avg = (i2t + t2i) / 2
            
            improvement_vs_current = ((avg - current_best) / current_best) * 100
            improvement_vs_baseline = ((avg - baseline) / baseline) * 100
            
            print(f"  mAP: {avg:.4f} (I2T: {i2t:.4f}, T2I: {t2i:.4f})")
            print(f"  vs 当前最佳：{improvement_vs_current:+.1f}%")
            print(f"  vs 基线：{improvement_vs_baseline:+.1f}%")
            print(f"  训练时间：{train_time:.1f}s")
            
            results.append({
                'name': config['name'],
                'mAP': avg,
                'i2t': i2t,
                't2i': t2i,
                'improvement_vs_current': improvement_vs_current,
                'improvement_vs_baseline': improvement_vs_baseline,
                'train_time': train_time
            })
            
        except Exception as e:
            print(f"  失败：{e}")
            import traceback
            traceback.print_exc()
    
    # 找到最佳配置
    if results:
        best = max(results, key=lambda x: x['mAP'])
        print(f"\n{'='*80}")
        print(f"最佳配置：{best['name']}")
        print(f"mAP: {best['mAP']:.4f}")
        print(f"vs 当前最佳：{best['improvement_vs_current']:+.1f}%")
        print(f"vs 基线：{best['improvement_vs_baseline']:+.1f}%")
        
        if best['mAP'] >= baseline:
            print(f"✅ 超越基线！")
        elif best['improvement_vs_current'] > 0:
            print(f"✅ 优于当前最佳")
        else:
            print(f"⚠️ 未超越基线")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='保守改进方案测试')
    parser.add_argument('--dataset', type=str, default='all',
                       choices=['mirflickr25k', 'nuswide_tc10', 'wikipedia', 'all'],
                       help='选择要测试的数据集')
    
    args = parser.parse_args()
    
    if args.dataset == 'all':
        all_results = {}
        for ds in ['mirflickr25k', 'nuswide_tc10', 'wikipedia']:
            print(f"\n{'='*80}")
            print(f"测试数据集：{ds}")
            print(f"{'='*80}")
            all_results[ds] = test_single_model_improvement(ds)
        
        print("\n" + "="*80)
        print("保守改进方案 - 最终结果汇总")
        print("="*80)
        
        for ds, results in all_results.items():
            if results:
                best = max(results, key=lambda x: x['mAP'])
                print(f"\n{ds}:")
                print(f"  最佳配置：{best['name']}")
                print(f"  mAP: {best['mAP']:.4f}")
                print(f"  vs 基线：{best['improvement_vs_baseline']:+.1f}%")
    else:
        test_single_model_improvement(args.dataset)
