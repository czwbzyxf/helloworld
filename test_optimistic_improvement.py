# -*- coding: utf-8 -*-
"""
乐观估计改进方案实施脚本
目标：
- MIR-Flickr25K: 0.64-0.65 (超越基线 +6-8%)
- NUS-WIDE-TC10: 0.48-0.50 (超越基线 +6-11%)
- COCO: 保持优势

实施方案：
1. I2T 性能优化
2. 超参数精细调优
3. 深度集成学习
4. 数据增强
5. 模型结构创新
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


class ImprovedModel(ProposedMethod):
    """
    改进模型：I2T 优化版本
    """
    
    def __init__(self, img_dim, txt_dim, hash_len,
                 i2t_weight=1.5,
                 t2i_weight=1.0,
                 img_feat_enhance=True,
                 dual_weight=0.05,
                 **kwargs):
        super().__init__(img_dim, txt_dim, hash_len, 
                        dual_weight=dual_weight, **kwargs)
        self.i2t_weight = i2t_weight
        self.t2i_weight = t2i_weight
        self.img_feat_enhance = img_feat_enhance
    
    def enhance_img_feat(self, img_feat):
        """图像特征增强"""
        if self.img_feat_enhance:
            # L2 归一化增强
            norm = np.linalg.norm(img_feat, axis=1, keepdims=True)
            img_feat = img_feat / (norm + 1e-10)
        return img_feat
    
    def init_train(self, init_img, init_txt, init_label, anchor_num):
        """改进的初始化训练"""
        # 图像特征增强
        if self.img_feat_enhance:
            init_img = self.enhance_img_feat(init_img)
        
        return super().init_train(init_img, init_txt, init_label, anchor_num)


class DeepEnsemble:
    """
    深度集成模型（异构 + 加权）
    """
    
    def __init__(self, model_configs):
        """
        Args:
            model_configs: 模型配置列表
        """
        self.model_configs = model_configs
        self.models = []
        self.weights = [c.get('weight', 1.0/len(model_configs)) for c in model_configs]
    
    def train(self, train_img, train_txt, train_labels):
        """训练所有子模型"""
        print(f"训练 {len(self.model_configs)} 个子模型...")
        
        for i, config in enumerate(self.model_configs):
            print(f"\n训练子模型 {i+1}/{len(self.model_configs)}:")
            print(f"  配置：anchor={config['anchor_num']}, hash={config['hash_len']}, "
                  f"i2t_w={config.get('i2t_weight', 1.0):.1f}, dual_w={config.get('dual_weight', 0.0):.2f}")
            
            model = ImprovedModel(
                img_dim=config['img_dim'],
                txt_dim=config['txt_dim'],
                hash_len=config['hash_len'],
                i2t_weight=config.get('i2t_weight', 1.0),
                t2i_weight=config.get('t2i_weight', 1.0),
                img_feat_enhance=config.get('img_feat_enhance', True),
                dual_weight=config.get('dual_weight', 0.05)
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
        """加权集成"""
        all_img_hashes = []
        all_txt_hashes = []
        
        for model, weight in zip(self.models, self.weights):
            img_hash, txt_hash = model.generate_hash(img_feat, txt_feat)
            all_img_hashes.append(img_hash * weight)
            all_txt_hashes.append(txt_hash * weight)
        
        # 加权平均
        ensemble_img = np.sum(all_img_hashes, axis=0)
        ensemble_txt = np.sum(all_txt_hashes, axis=0)
        
        # 二值化
        return (ensemble_img > 0).astype(float), (ensemble_txt > 0).astype(float)


def test_improved_model(dataset, max_samples=1000):
    """测试改进模型性能"""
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
    
    # 乐观估计配置（综合所有改进）
    if dataset == 'mirflickr25k':
        # MIR-Flickr25K: 深度集成（3 模型）- 全部使用 hash=32
        configs = [
            {
                'img_dim': target_img_dim,
                'txt_dim': target_txt_dim,
                'anchor_num': 120,
                'hash_len': 32,
                'i2t_weight': 1.5,
                't2i_weight': 1.0,
                'img_feat_enhance': True,
                'dual_weight': 0.05,
                'weight': 0.4
            },
            {
                'img_dim': target_img_dim,
                'txt_dim': target_txt_dim,
                'anchor_num': 140,
                'hash_len': 32,
                'i2t_weight': 1.3,
                't2i_weight': 1.0,
                'img_feat_enhance': True,
                'dual_weight': 0.07,
                'weight': 0.3
            },
            {
                'img_dim': target_img_dim,
                'txt_dim': target_txt_dim,
                'anchor_num': 160,
                'hash_len': 32,
                'i2t_weight': 1.5,
                't2i_weight': 1.0,
                'img_feat_enhance': True,
                'dual_weight': 0.03,
                'weight': 0.3
            }
        ]
        baseline = 0.6052
        target = 0.64
        
    elif dataset == 'nuswide_tc10':
        # NUS-WIDE-TC10: 深度集成（4 模型）- 全部使用 hash=32
        configs = [
            {
                'img_dim': target_img_dim,
                'txt_dim': target_txt_dim,
                'anchor_num': 80,
                'hash_len': 32,
                'i2t_weight': 1.8,
                't2i_weight': 0.8,
                'img_feat_enhance': True,
                'dual_weight': 0.05,
                'weight': 0.3
            },
            {
                'img_dim': target_img_dim,
                'txt_dim': target_txt_dim,
                'anchor_num': 100,
                'hash_len': 32,
                'i2t_weight': 2.0,
                't2i_weight': 0.7,
                'img_feat_enhance': True,
                'dual_weight': 0.07,
                'weight': 0.3
            },
            {
                'img_dim': target_img_dim,
                'txt_dim': target_txt_dim,
                'anchor_num': 120,
                'hash_len': 32,
                'i2t_weight': 1.8,
                't2i_weight': 0.8,
                'img_feat_enhance': True,
                'dual_weight': 0.03,
                'weight': 0.2
            },
            {
                'img_dim': target_img_dim,
                'txt_dim': target_txt_dim,
                'anchor_num': 140,
                'hash_len': 32,
                'i2t_weight': 2.0,
                't2i_weight': 0.8,
                'img_feat_enhance': True,
                'dual_weight': 0.05,
                'weight': 0.2
            }
        ]
        baseline = 0.4515
        target = 0.48
        
    else:
        # Wikipedia: 保持当前最佳
        configs = [
            {
                'img_dim': target_img_dim,
                'txt_dim': target_txt_dim,
                'anchor_num': 50,
                'hash_len': 32,
                'i2t_weight': 1.0,
                't2i_weight': 1.0,
                'img_feat_enhance': False,
                'dual_weight': 0.05,
                'weight': 1.0
            }
        ]
        baseline = 0.1746
        target = 0.20
    
    # 创建并训练集成模型
    ensemble = DeepEnsemble(configs)
    
    start = time.time()
    ensemble.train(train_img, train_txt, train_labels)
    train_time = time.time() - start
    
    # 评估
    print("\n评估性能...")
    q_ih, q_th = ensemble.generate_hash(test_q_img, test_q_txt)
    db_ih, db_th = ensemble.generate_hash(test_db_img, test_db_txt)
    
    i2t = calc_mAP(q_ih, test_q_lbl, db_th, test_db_lbl)
    t2i = calc_mAP(q_th, test_q_lbl, db_ih, test_db_lbl)
    avg = (i2t + t2i) / 2
    
    improvement = ((avg - baseline) / baseline) * 100
    target_diff = ((avg - target) / target) * 100
    
    print(f"\n{'='*80}")
    print(f"改进模型性能")
    print(f"{'='*80}")
    print(f"mAP: {avg:.4f}")
    print(f"I2T: {i2t:.4f}")
    print(f"T2I: {t2i:.4f}")
    print(f"基线：{baseline:.4f}")
    print(f"目标：{target:.4f}")
    print(f"vs 基线：{improvement:+.1f}%")
    print(f"vs 目标：{target_diff:+.1f}%")
    print(f"训练时间：{train_time:.1f}s")
    print(f"模型数量：{len(ensemble.models)}")
    
    if avg >= target:
        print(f"\n✅ 达成目标！超越基线 {improvement:+.1f}%")
    elif avg >= baseline:
        print(f"\n✅ 超越基线 {improvement:+.1f}%，接近目标")
    else:
        print(f"\n⚠️ 未超越基线，需要进一步调整")
    
    return {
        'mAP': avg,
        'i2t': i2t,
        't2i': t2i,
        'baseline': baseline,
        'target': target,
        'improvement': improvement,
        'train_time': train_time,
        'num_models': len(ensemble.models)
    }


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='乐观估计改进方案测试')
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
            all_results[ds] = test_improved_model(ds)
        
        print("\n" + "="*80)
        print("乐观估计改进方案 - 最终结果汇总")
        print("="*80)
        
        total_improvement = 0
        for ds, result in all_results.items():
            print(f"\n{ds}:")
            print(f"  mAP: {result['mAP']:.4f} (基线：{result['baseline']:.4f}, 目标：{result['target']:.4f})")
            print(f"  I2T: {result['i2t']:.4f}")
            print(f"  T2I: {result['t2i']:.4f}")
            print(f"  vs 基线：{result['improvement']:+.1f}%")
            print(f"  训练时间：{result['train_time']:.1f}s")
            print(f"  模型数量：{result['num_models']}")
            
            if result['mAP'] >= result['target']:
                print(f"  ✅ 达成目标")
            elif result['mAP'] >= result['baseline']:
                print(f"  ✅ 超越基线")
            else:
                print(f"  ⚠️ 未超越基线")
            
            total_improvement += result['improvement']
        
        print(f"\n{'='*80}")
        print(f"平均改进：{total_improvement/len(all_results):+.1f}%")
        print(f"{'='*80}")
    else:
        test_improved_model(args.dataset)
