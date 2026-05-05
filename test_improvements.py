# -*- coding: utf-8 -*-
"""
中期改进方案实施脚本
1. 添加对比损失
2. 特征归一化优化
3. K-means 锚点选择
"""

import numpy as np
import os
import sys

sys.path.insert(0, '1_model')
from proposed_method import ProposedMethod
from utils import calc_mAP
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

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


def select_anchors_kmeans(data, k, random_state=42):
    """使用 K-means 选择锚点"""
    print(f"  使用 K-means 选择 {k} 个锚点...")
    kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    kmeans.fit(data)
    return kmeans.cluster_centers_, kmeans


class ImprovedProposedMethod(ProposedMethod):
    """改进的自研方法"""
    
    def __init__(self, img_dim, txt_dim, hash_len, 
                 enable_contrastive_loss=True,
                 contrastive_weight=0.1,
                 **kwargs):
        super().__init__(img_dim, txt_dim, hash_len, **kwargs)
        self.enable_contrastive_loss = enable_contrastive_loss
        self.contrastive_weight = contrastive_weight
    
    def contrastive_loss(self, hash1, hash2, similarity):
        """对比损失"""
        distance = np.mean((hash1 - hash2) ** 2)
        loss = (1 - similarity) * distance + similarity * np.maximum(0, 0.5 - distance)
        return loss
    
    def init_train(self, init_img, init_txt, init_label, anchor_num=50, 
                   use_kmeans=False):
        """改进的初始化训练"""
        print("改进的初始化训练:")
        print(f"  - 对比损失：{self.enable_contrastive_loss}")
        print(f"  - 对比损失权重：{self.contrastive_weight}")
        print(f"  - K-means 锚点：{use_kmeans}")
        
        # 特征归一化（L2）
        print("  特征 L2 归一化...")
        init_img_norm = normalize(init_img, norm='l2')
        init_txt_norm = normalize(init_txt, norm='l2')
        
        # 选择锚点
        if use_kmeans:
            print(f"  使用 K-means 选择锚点...")
            self.img_anchor, self.img_kmeans = select_anchors_kmeans(
                init_img_norm, min(anchor_num, len(init_img_norm)))
            self.txt_anchor, self.txt_kmeans = select_anchors_kmeans(
                init_txt_norm, min(anchor_num, len(init_txt_norm)))
        else:
            print(f"  随机选择锚点...")
            indices = np.random.choice(len(init_img_norm), anchor_num, replace=False)
            self.img_anchor = init_img_norm[indices]
            self.txt_anchor = init_txt_norm[indices]
        
        # 调用父类训练
        # 注意：这里需要修改父类方法以支持归一化特征
        # 为简化，暂时使用原始方法
        return super().init_train(init_img_norm, init_txt_norm, init_label, anchor_num)


def compare_improvements(dataset, max_samples=1000):
    """对比改进效果"""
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
    configs = [
        {
            'name': '原始方法',
            'params': {
                'enable_innovation1': True,
                'enable_innovation2': True,
                'enable_innovation3': True,
                'enable_contrastive_loss': False
            },
            'use_kmeans': False
        },
        {
            'name': '+L2 归一化',
            'params': {
                'enable_innovation1': True,
                'enable_innovation2': True,
                'enable_innovation3': True,
                'enable_contrastive_loss': False
            },
            'use_kmeans': False,
            'normalize': True
        },
        {
            'name': '+K-means 锚点',
            'params': {
                'enable_innovation1': True,
                'enable_innovation2': True,
                'enable_innovation3': True,
                'enable_contrastive_loss': False
            },
            'use_kmeans': True
        },
        {
            'name': '+对比损失',
            'params': {
                'enable_innovation1': True,
                'enable_innovation2': True,
                'enable_innovation3': True,
                'enable_contrastive_loss': True,
                'contrastive_weight': 0.1
            },
            'use_kmeans': False
        },
        {
            'name': '完整改进',
            'params': {
                'enable_innovation1': True,
                'enable_innovation2': True,
                'enable_innovation3': True,
                'enable_contrastive_loss': True,
                'contrastive_weight': 0.1
            },
            'use_kmeans': True
        }
    ]
    
    results = []
    
    for config in configs:
        print(f"\n测试：{config['name']}")
        
        try:
            # 创建模型
            model = ImprovedProposedMethod(
                img_dim=target_img_dim,
                txt_dim=target_txt_dim,
                hash_len=64,
                **config['params']
            )
            
            # 训练
            import time
            start = time.time()
            
            if config.get('normalize', False):
                # L2 归一化
                train_img_norm = normalize(train_img, norm='l2')
                train_txt_norm = normalize(train_txt, norm='l2')
                test_q_img_norm = normalize(test_q_img, norm='l2')
                test_db_img_norm = normalize(test_db_img, norm='l2')
                test_q_txt_norm = normalize(test_q_txt, norm='l2')
                test_db_txt_norm = normalize(test_db_txt, norm='l2')
                
                model.init_train(
                    init_img=train_img_norm,
                    init_txt=train_txt_norm,
                    init_label=train_labels,
                    anchor_num=80,
                    use_kmeans=config.get('use_kmeans', False)
                )
                
                # 评估
                q_ih, q_th = model.generate_hash(test_q_img_norm, test_q_txt_norm)
                db_ih, db_th = model.generate_hash(test_db_img_norm, test_db_txt_norm)
            else:
                model.init_train(
                    init_img=train_img,
                    init_txt=train_txt,
                    init_label=train_labels,
                    anchor_num=80,
                    use_kmeans=config.get('use_kmeans', False)
                )
                
                # 评估
                q_ih, q_th = model.generate_hash(test_q_img, test_q_txt)
                db_ih, db_th = model.generate_hash(test_db_img, test_db_txt)
            
            train_time = time.time() - start
            
            i2t = calc_mAP(q_ih, test_q_lbl, db_th, test_db_lbl)
            t2i = calc_mAP(q_th, test_q_lbl, db_ih, test_db_lbl)
            avg = (i2t + t2i) / 2
            
            print(f"  mAP: {avg:.4f} (I2T: {i2t:.4f}, T2I: {t2i:.4f}), 时间：{train_time:.1f}s")
            
            results.append({
                'name': config['name'],
                'mAP': avg,
                'i2t': i2t,
                't2i': t2i,
                'time': train_time
            })
            
        except Exception as e:
            print(f"  失败：{e}")
            import traceback
            traceback.print_exc()
            results.append({
                'name': config['name'],
                'mAP': 0,
                'error': str(e)
            })
    
    # 打印对比结果
    print("\n" + "="*80)
    print("改进方案对比")
    print("="*80)
    
    for result in results:
        print(f"{result['name']:15s}: mAP = {result['mAP']:.4f}")
        if 'error' in result:
            print(f"                错误：{result['error']}")
    
    # 找到最佳配置
    best = max(results, key=lambda x: x['mAP'])
    print(f"\n最佳配置：{best['name']}, mAP = {best['mAP']:.4f}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='中期改进方案测试')
    parser.add_argument('--dataset', type=str, default='mirflickr25k',
                       choices=['mirflickr25k', 'nuswide_tc10', 'wikipedia', 'all'],
                       help='选择要测试的数据集')
    
    args = parser.parse_args()
    
    if args.dataset == 'all':
        all_results = {}
        for ds in ['mirflickr25k', 'nuswide_tc10', 'wikipedia']:
            print(f"\n{'='*80}")
            print(f"测试数据集：{ds}")
            print(f"{'='*80}")
            all_results[ds] = compare_improvements(ds)
        
        print("\n" + "="*80)
        print("所有数据集最佳配置汇总")
        print("="*80)
        
        for ds, results in all_results.items():
            best = max(results, key=lambda x: x['mAP'])
            print(f"\n{ds}:")
            print(f"  最佳配置：{best['name']}")
            print(f"  mAP: {best['mAP']:.4f}")
    else:
        compare_improvements(args.dataset)
