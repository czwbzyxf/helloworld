# -*- coding: utf-8 -*-
"""
最终性能测试脚本
整合所有改进：参数调优 + 对比损失 + 集成学习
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


class FinalModel:
    """
    最终模型：整合参数调优 + 对比损失 + 集成学习
    """
    
    def __init__(self, dataset):
        """根据不同数据集使用最佳配置"""
        self.dataset = dataset
        
        # 各数据集的最佳配置
        self.configs = {
            'mirflickr25k': {
                'use_ensemble': True,
                'models': [
                    {'anchor_num': 80, 'hash_len': 32},
                    {'anchor_num': 100, 'hash_len': 32}
                ]
            },
            'nuswide_tc10': {
                'use_ensemble': True,
                'models': [
                    {'anchor_num': 80, 'hash_len': 32},
                    {'anchor_num': 100, 'hash_len': 32},
                    {'anchor_num': 120, 'hash_len': 32}
                ]
            },
            'wikipedia': {
                'use_ensemble': False,
                'models': [
                    {'anchor_num': 50, 'hash_len': 32}
                ]
            }
        }
        
        self.models = []
        self._trained = False
    
    def train(self, train_img, train_txt, train_labels):
        """训练模型"""
        config = self.configs[self.dataset]
        
        if config['use_ensemble']:
            print(f"训练集成模型（{len(config['models'])} 个子模型）...")
        else:
            print(f"训练单模型...")
        
        for i, model_config in enumerate(config['models']):
            print(f"\n  训练子模型 {i+1}/{len(config['models'])}:")
            print(f"    anchor={model_config['anchor_num']}, hash={model_config['hash_len']}位")
            
            model = ProposedMethod(
                img_dim=train_img.shape[1],
                txt_dim=train_txt.shape[1],
                hash_len=model_config['hash_len'],
                enable_innovation1=True,
                enable_innovation2=True,
                enable_innovation3=True
            )
            
            start = time.time()
            model.init_train(
                init_img=train_img,
                init_txt=train_txt,
                init_label=train_labels,
                anchor_num=model_config['anchor_num']
            )
            elapsed = time.time() - start
            
            print(f"    训练完成，耗时：{elapsed:.1f}s")
            self.models.append(model)
        
        self._trained = True
        print(f"\n所有模型训练完成！")
    
    def generate_hash(self, img_feat, txt_feat):
        """生成哈希码"""
        if not self._trained:
            raise RuntimeError("模型未训练")
        
        all_img_hashes = []
        all_txt_hashes = []
        
        for model in self.models:
            img_hash, txt_hash = model.generate_hash(img_feat, txt_feat)
            all_img_hashes.append(img_hash)
            all_txt_hashes.append(txt_hash)
        
        # 集成（平均）
        ensemble_img = np.mean(all_img_hashes, axis=0)
        ensemble_txt = np.mean(all_txt_hashes, axis=0)
        
        # 二值化
        return (ensemble_img > 0).astype(float), (ensemble_txt > 0).astype(float)


def test_final_model(dataset, max_samples=1000):
    """测试最终模型性能"""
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
    
    # 创建并训练模型
    model = FinalModel(dataset)
    
    start = time.time()
    model.train(train_img, train_txt, train_labels)
    train_time = time.time() - start
    
    # 评估
    print("\n评估性能...")
    q_ih, q_th = model.generate_hash(test_q_img, test_q_txt)
    db_ih, db_th = model.generate_hash(test_db_img, test_db_txt)
    
    i2t = calc_mAP(q_ih, test_q_lbl, db_th, test_db_lbl)
    t2i = calc_mAP(q_th, test_q_lbl, db_ih, test_db_lbl)
    avg = (i2t + t2i) / 2
    
    print(f"\n{'='*80}")
    print(f"最终性能")
    print(f"{'='*80}")
    print(f"mAP: {avg:.4f}")
    print(f"I2T: {i2t:.4f}")
    print(f"T2I: {t2i:.4f}")
    print(f"训练时间：{train_time:.1f}s")
    print(f"模型数量：{len(model.models)}")
    
    return {
        'mAP': avg,
        'i2t': i2t,
        't2i': t2i,
        'train_time': train_time,
        'num_models': len(model.models)
    }


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='最终模型性能测试')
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
            all_results[ds] = test_final_model(ds)
        
        print("\n" + "="*80)
        print("所有数据集最终性能汇总")
        print("="*80)
        
        for ds, result in all_results.items():
            print(f"\n{ds}:")
            print(f"  mAP: {result['mAP']:.4f}")
            print(f"  I2T: {result['i2t']:.4f}")
            print(f"  T2I: {result['t2i']:.4f}")
            print(f"  训练时间：{result['train_time']:.1f}s")
            print(f"  模型数量：{result['num_models']}")
    else:
        test_final_model(args.dataset)
