# -*- coding: utf-8 -*-
"""
改进的集成学习实施脚本
修复 hash 长度不一致问题，使用相同 hash 长度但不同配置的模型进行集成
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


class EnsembleModel:
    """集成模型类"""
    
    def __init__(self, configs):
        """
        初始化集成模型
        
        Args:
            configs: 配置列表，每个配置包含模型参数
        """
        self.configs = configs
        self.models = []
    
    def train(self, train_img, train_txt, train_labels):
        """训练所有子模型"""
        print(f"训练 {len(self.configs)} 个子模型...")
        
        for i, config in enumerate(self.configs):
            print(f"\n训练子模型 {i+1}/{len(self.configs)}:")
            print(f"  配置：anchor={config['anchor_num']}, hash={config['hash_len']}位")
            
            model = ProposedMethod(
                img_dim=config['img_dim'],
                txt_dim=config['txt_dim'],
                hash_len=config['hash_len'],
                enable_innovation1=config.get('enable_innovation1', True),
                enable_innovation2=config.get('enable_innovation2', True),
                enable_innovation3=config.get('enable_innovation3', True)
            )
            
            start = time.time()
            model.init_train(
                init_img=train_img,
                init_txt=train_txt,
                init_label=train_labels,
                anchor_num=config['anchor_num']
            )
            elapsed = time.time() - start
            
            print(f"  训练完成，耗时：{elapsed:.1f}s")
            
            self.models.append(model)
        
        print(f"\n所有子模型训练完成！")
    
    def generate_hash(self, img_feat, txt_feat):
        """
        生成集成哈希码
        
        Returns:
            img_hash, txt_hash: 集成后的哈希码
        """
        all_img_hashes = []
        all_txt_hashes = []
        
        for model in self.models:
            img_hash, txt_hash = model.generate_hash(img_feat, txt_feat)
            all_img_hashes.append(img_hash)
            all_txt_hashes.append(txt_hash)
        
        # 平均集成
        ensemble_img_hash = np.mean(all_img_hashes, axis=0)
        ensemble_txt_hash = np.mean(all_txt_hashes, axis=0)
        
        # 二值化
        ensemble_img_hash = (ensemble_img_hash > 0).astype(float)
        ensemble_txt_hash = (ensemble_txt_hash > 0).astype(float)
        
        return ensemble_img_hash, ensemble_txt_hash


def test_ensemble_learning(dataset, max_samples=1000):
    """测试集成学习效果"""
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
    
    # 测试不同集成策略（所有模型使用相同的 hash 长度=32）
    strategies = [
        {
            'name': '单模型（最佳配置）',
            'configs': [
                {
                    'img_dim': target_img_dim,
                    'txt_dim': target_txt_dim,
                    'anchor_num': 80,
                    'hash_len': 32
                }
            ]
        },
        {
            'name': '双模型集成（anchor=80+100）',
            'configs': [
                {
                    'img_dim': target_img_dim,
                    'txt_dim': target_txt_dim,
                    'anchor_num': 80,
                    'hash_len': 32
                },
                {
                    'img_dim': target_img_dim,
                    'txt_dim': target_txt_dim,
                    'anchor_num': 100,
                    'hash_len': 32
                }
            ]
        },
        {
            'name': '三模型集成（多 anchor）',
            'configs': [
                {
                    'img_dim': target_img_dim,
                    'txt_dim': target_txt_dim,
                    'anchor_num': 80,
                    'hash_len': 32
                },
                {
                    'img_dim': target_img_dim,
                    'txt_dim': target_txt_dim,
                    'anchor_num': 100,
                    'hash_len': 32
                },
                {
                    'img_dim': target_img_dim,
                    'txt_dim': target_txt_dim,
                    'anchor_num': 120,
                    'hash_len': 32
                }
            ]
        },
        {
            'name': '四模型集成（更多配置）',
            'configs': [
                {
                    'img_dim': target_img_dim,
                    'txt_dim': target_txt_dim,
                    'anchor_num': 60,
                    'hash_len': 32
                },
                {
                    'img_dim': target_img_dim,
                    'txt_dim': target_txt_dim,
                    'anchor_num': 80,
                    'hash_len': 32
                },
                {
                    'img_dim': target_img_dim,
                    'txt_dim': target_txt_dim,
                    'anchor_num': 100,
                    'hash_len': 32
                },
                {
                    'img_dim': target_img_dim,
                    'txt_dim': target_txt_dim,
                    'anchor_num': 120,
                    'hash_len': 32
                }
            ]
        }
    ]
    
    results = []
    
    for strategy in strategies:
        print(f"\n测试策略：{strategy['name']}")
        print(f"  子模型数量：{len(strategy['configs'])}")
        
        try:
            start = time.time()
            
            # 创建集成模型
            ensemble = EnsembleModel(strategy['configs'])
            
            # 训练
            ensemble.train(train_img, train_txt, train_labels)
            
            # 评估
            q_ih, q_th = ensemble.generate_hash(test_q_img, test_q_txt)
            db_ih, db_th = ensemble.generate_hash(test_db_img, test_db_txt)
            
            i2t = calc_mAP(q_ih, test_q_lbl, db_th, test_db_lbl)
            t2i = calc_mAP(q_th, test_q_lbl, db_ih, test_db_lbl)
            avg = (i2t + t2i) / 2
            
            elapsed = time.time() - start
            
            print(f"\n  mAP: {avg:.4f} (I2T: {i2t:.4f}, T2I: {t2i:.4f})")
            print(f"  总耗时：{elapsed:.1f}s")
            
            results.append({
                'name': strategy['name'],
                'mAP': avg,
                'i2t': i2t,
                't2i': t2i,
                'time': elapsed,
                'num_models': len(strategy['configs'])
            })
            
        except Exception as e:
            print(f"  失败：{e}")
            import traceback
            traceback.print_exc()
            results.append({
                'name': strategy['name'],
                'mAP': 0,
                'error': str(e)
            })
    
    # 打印对比结果
    print("\n" + "="*80)
    print("集成策略对比")
    print("="*80)
    
    for result in results:
        if result['mAP'] > 0:
            improvement = ((result['mAP'] - results[0]['mAP']) / results[0]['mAP']) * 100
            print(f"{result['name']:25s}: mAP = {result['mAP']:.4f} (提升：{improvement:+.1f}%, 模型数：{result['num_models']}, 时间：{result['time']:.1f}s)")
        else:
            print(f"{result['name']:25s}: 失败")
    
    # 找到最佳策略
    valid_results = [r for r in results if r['mAP'] > 0]
    if valid_results:
        best = max(valid_results, key=lambda x: x['mAP'])
        improvement = ((best['mAP'] - results[0]['mAP']) / results[0]['mAP']) * 100
        print(f"\n最佳策略：{best['name']}, mAP = {best['mAP']:.4f} (提升：{improvement:+.1f}%)")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='集成学习测试')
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
            all_results[ds] = test_ensemble_learning(ds)
        
        print("\n" + "="*80)
        print("所有数据集最佳策略汇总")
        print("="*80)
        
        for ds, results in all_results.items():
            valid_results = [r for r in results if r['mAP'] > 0]
            if valid_results:
                best = max(valid_results, key=lambda x: x['mAP'])
                print(f"\n{ds}:")
                print(f"  最佳策略：{best['name']}")
                print(f"  mAP: {best['mAP']:.4f}")
                print(f"  提升：{((best['mAP'] - results[0]['mAP']) / results[0]['mAP']) * 100:+.1f}%")
    else:
        test_ensemble_learning(args.dataset)
