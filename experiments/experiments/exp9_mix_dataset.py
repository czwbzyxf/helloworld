# -*- coding: utf-8 -*-
"""
Exp-9: 混合数据集训练实验（修复版）
"""

import numpy as np
import time
import os
import sys

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core import ExperimentConfig, DataLoader, ModelWrapper, Trainer, Evaluator


class Exp9MixDataset:
    """Exp-9 混合数据集训练实验类"""
    
    def __init__(self, config):
        """
        初始化实验
        
        Args:
            config: ExperimentConfig 实例
        """
        self.config = config
        self.root_path = config.get('root_path', "D:/OCMH_Semi_Supervise")
        self.results_dir = config.get('results_dir', os.path.join(self.root_path, 'results', 'exp9_mix_dataset_fixed'))
        
        # 实验参数
        self.train_datasets = config.get('train_datasets', ['mirflickr25k'])
        self.test_datasets = config.get('test_datasets', ['mirflickr25k', 'nuswide_tc10', 'wikipedia'])
        self.models = config.get('models', ['Baseline', 'V2_Full'])
        self.hash_length = config.get('hash_length', 64)
        self.num_runs = config.get('num_runs', 5)
        self.max_train_samples = config.get('max_train_samples', 2000)
        
        # 初始化组件
        self.data_loader = DataLoader(self.root_path)
        self.trainer = Trainer()
        self.evaluator = Evaluator()
        
        # 结果存储
        self.results = {
            'config': config.to_dict(),
            'results': {}
        }
    
    def run(self):
        """运行实验"""
        print("="*80)
        print("Exp-9: 混合数据集训练实验（修复版）")
        print("="*80)
        
        os.makedirs(self.results_dir, exist_ok=True)
        
        # 混合训练数据
        print(f"\n混合训练数据集：{self.train_datasets}")
        train_img, train_txt, train_labels = self.data_loader.mix_datasets(
            self.train_datasets, 
            max_samples=self.max_train_samples
        )
        
        train_img_dim = train_img.shape[1]
        train_txt_dim = train_txt.shape[1]
        
        print(f"训练数据量：{len(train_img)} 样本")
        print(f"特征维度：图像={train_img_dim}, 文本={train_txt_dim}")
        
        for model_name in self.models:
            print(f"\n{'='*80}")
            print(f"方法：{model_name}")
            print(f"{'='*80}")
            
            self.results['results'][model_name] = {}
            
            for test_ds in self.test_datasets:
                print(f"\n测试数据集：{test_ds}")
                print("-"*60)
                
                # 加载测试数据
                test_q_img, test_q_txt, test_q_lbl, test_db_img, test_db_txt, test_db_lbl = \
                    self.data_loader.get_test_data(test_ds, query_size=200, db_size=1000)
                
                # 确定目标维度
                test_img_dim = test_db_img.shape[1]
                test_txt_dim = test_db_txt.shape[1]
                target_img_dim = min(train_img_dim, test_img_dim)
                target_txt_dim = min(train_txt_dim, test_txt_dim)
                
                print(f"目标维度：图像={target_img_dim}, 文本={target_txt_dim}")
                print(f"查询集大小：{len(test_q_img)}, 数据库大小：{len(test_db_img)}")
                
                run_results = []
                
                for run_idx in range(1, self.num_runs + 1):
                    print(f"  Run {run_idx}/{self.num_runs}...", end=" ")
                    
                    try:
                        start = time.time()
                        
                        # PCA 降维
                        from sklearn.decomposition import PCA
                        
                        if train_img_dim != target_img_dim:
                            pca_img = PCA(n_components=target_img_dim)
                            train_img_pca = pca_img.fit_transform(train_img)
                            test_q_img_pca = pca_img.transform(test_q_img)
                            test_db_img_pca = pca_img.transform(test_db_img)
                        else:
                            pca_img = None
                            train_img_pca = train_img
                            test_q_img_pca = test_q_img
                            test_db_img_pca = test_db_img
                        
                        if train_txt_dim != target_txt_dim:
                            pca_txt = PCA(n_components=target_txt_dim)
                            train_txt_pca = pca_txt.fit_transform(train_txt)
                            test_q_txt_pca = pca_txt.transform(test_q_txt)
                            test_db_txt_pca = pca_txt.transform(test_db_txt)
                        else:
                            pca_txt = None
                            train_txt_pca = train_txt
                            test_q_txt_pca = test_q_txt
                            test_db_txt_pca = test_db_txt
                        
                        # 创建模型
                        model = ModelWrapper(model_name,
                                           img_dim=target_img_dim,
                                           txt_dim=target_txt_dim,
                                           hash_len=self.hash_length).create()
                        
                        # 训练
                        self.trainer.train(model, train_img_pca, train_txt_pca, train_labels)
                        
                        # 评估
                        result = self.evaluator.evaluate(
                            model,
                            test_q_img_pca, test_q_txt_pca, test_q_lbl,
                            test_db_img_pca, test_db_txt_pca, test_db_lbl
                        )
                        
                        elapsed = time.time() - start
                        result['time'] = elapsed
                        result['run'] = run_idx
                        result['success'] = True
                        
                        run_results.append(result)
                        print(f"mAP={result['avg_map']:.4f}")
                        
                    except Exception as e:
                        run_results.append({
                            'run': run_idx,
                            'success': False,
                            'error': str(e)
                        })
                        print(f"失败：{e}")
                
                # 统计
                valid_results = [r for r in run_results if r.get('success', False)]
                if valid_results:
                    avg_mean = np.mean([r['avg_map'] for r in valid_results])
                    avg_std = np.std([r['avg_map'] for r in valid_results])
                    i2t_mean = np.mean([r['i2t_map'] for r in valid_results])
                    t2i_mean = np.mean([r['t2i_map'] for r in valid_results])
                    time_mean = np.mean([r['time'] for r in valid_results])
                    
                    self.results['results'][model_name][test_ds] = {
                        'avg_mean': avg_mean,
                        'avg_std': avg_std,
                        'i2t_mean': i2t_mean,
                        't2i_mean': t2i_mean,
                        'time_mean': time_mean,
                        'runs': run_results
                    }
                    
                    print(f"  统计：mAP={avg_mean:.4f}±{avg_std:.4f}")
        
        # 保存结果
        self.save_results()
        
        return self.results
    
    def save_results(self):
        """保存结果"""
        # 保存总结果
        np.save(os.path.join(self.results_dir, 'exp9_summary.npy'), self.results, allow_pickle=True)
        
        # 分别保存每个模型的结果
        for model_name in self.models:
            if model_name in self.results['results']:
                np.save(
                    os.path.join(self.results_dir, f'{model_name}_results.npy'),
                    self.results['results'][model_name],
                    allow_pickle=True
                )
        
        print(f"\n结果已保存：{self.results_dir}/")
