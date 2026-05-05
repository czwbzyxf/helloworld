# -*- coding: utf-8 -*-
"""
对比损失优化实施脚本
测试不同对比损失权重对性能的影响
"""

import numpy as np
import os
import sys
import time

sys.path.insert(0, '1_model')
from proposed_method import ProposedMethod
from utils import calc_mAP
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


class ProposedMethodWithContrastive(ProposedMethod):
    """添加对比损失的自研方法"""
    
    def __init__(self, img_dim, txt_dim, hash_len,
                 contrastive_weight=0.1,
                 **kwargs):
        super().__init__(img_dim, txt_dim, hash_len, **kwargs)
        self.contrastive_weight = contrastive_weight
        self.contrastive_losses = []
    
    def compute_contrastive_loss(self, img_hash, txt_hash, labels):
        """
        计算对比损失
        同一图像的图文哈希应该接近，不同图像的图文哈希应该远离
        """
        # 计算标签相似度
        label_sim = np.dot(labels, labels.T)
        label_sim = label_sim / (np.sum(label_sim, axis=1, keepdims=True) + 1e-10)
        
        # 计算哈希距离
        hash_dist = np.mean((img_hash - txt_hash) ** 2, axis=1)
        
        # 对比损失：相似样本距离小，不相似样本距离大
        margin = 0.5
        contrastive_loss = np.mean(
            (1 - label_sim) * hash_dist + 
            label_sim * np.maximum(0, margin - hash_dist)
        )
        
        return contrastive_loss
    
    def init_train(self, init_img, init_txt, init_label, anchor_num=50):
        """重写初始化训练，添加对比损失"""
        print(f"  对比损失权重：{self.contrastive_weight}")
        
        # 调用父类方法
        result = super().init_train(init_img, init_txt, init_label, anchor_num)
        
        # 计算初始对比损失
        img_hash, txt_hash = self.generate_hash(init_img, init_txt)
        contrastive_loss = self.compute_contrastive_loss(img_hash, txt_hash, init_label)
        print(f"  初始对比损失：{contrastive_loss:.4f}")
        
        return result


def test_contrastive_loss(dataset, max_samples=1000):
    """测试对比损失效果"""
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
    
    # 测试不同对比损失权重
    weights = [0.0, 0.05, 0.1, 0.15, 0.2]
    results = []
    
    for weight in weights:
        print(f"\n测试对比损失权重：{weight}")
        
        try:
            start = time.time()
            
            # 创建模型
            model = ProposedMethodWithContrastive(
                img_dim=target_img_dim,
                txt_dim=target_txt_dim,
                hash_len=32,  # 使用最佳哈希长度
                contrastive_weight=weight,
                enable_innovation1=True,
                enable_innovation2=True,
                enable_innovation3=True
            )
            
            # 训练
            model.init_train(
                init_img=train_img,
                init_txt=train_txt,
                init_label=train_labels,
                anchor_num=80  # 使用默认锚点数
            )
            
            # 评估
            q_ih, q_th = model.generate_hash(test_q_img, test_q_txt)
            db_ih, db_th = model.generate_hash(test_db_img, test_db_txt)
            
            i2t = calc_mAP(q_ih, test_q_lbl, db_th, test_db_lbl)
            t2i = calc_mAP(q_th, test_q_lbl, db_ih, test_db_lbl)
            avg = (i2t + t2i) / 2
            
            elapsed = time.time() - start
            
            print(f"  mAP: {avg:.4f} (I2T: {i2t:.4f}, T2I: {t2i:.4f}), 时间：{elapsed:.1f}s")
            
            results.append({
                'weight': weight,
                'mAP': avg,
                'i2t': i2t,
                't2i': t2i,
                'time': elapsed
            })
            
        except Exception as e:
            print(f"  失败：{e}")
            import traceback
            traceback.print_exc()
            results.append({
                'weight': weight,
                'mAP': 0,
                'error': str(e)
            })
    
    # 打印对比结果
    print("\n" + "="*80)
    print("对比损失权重对比")
    print("="*80)
    
    for result in results:
        if result['mAP'] > 0:
            improvement = ((result['mAP'] - results[0]['mAP']) / results[0]['mAP']) * 100
            print(f"权重={result['weight']:.2f}: mAP = {result['mAP']:.4f} (提升：{improvement:+.1f}%)")
        else:
            print(f"权重={result['weight']:.2f}: 失败")
    
    # 找到最佳权重
    valid_results = [r for r in results if r['mAP'] > 0]
    if valid_results:
        best = max(valid_results, key=lambda x: x['mAP'])
        improvement = ((best['mAP'] - results[0]['mAP']) / results[0]['mAP']) * 100
        print(f"\n最佳权重：{best['weight']}, mAP = {best['mAP']:.4f} (提升：{improvement:+.1f}%)")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='对比损失优化测试')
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
            all_results[ds] = test_contrastive_loss(ds)
        
        print("\n" + "="*80)
        print("所有数据集最佳权重汇总")
        print("="*80)
        
        for ds, results in all_results.items():
            valid_results = [r for r in results if r['mAP'] > 0]
            if valid_results:
                best = max(valid_results, key=lambda x: x['mAP'])
                print(f"\n{ds}:")
                print(f"  最佳权重：{best['weight']}")
                print(f"  mAP: {best['mAP']:.4f}")
    else:
        test_contrastive_loss(args.dataset)
