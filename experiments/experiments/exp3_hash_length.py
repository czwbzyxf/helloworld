# -*- coding: utf-8 -*-
"""
Exp-3: 哈希长度敏感性实验
"""

import numpy as np
import time
import os
import sys

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core import ExperimentConfig, DataLoader, ModelWrapper, Trainer, Evaluator


class Exp3HashLength:
    """Exp-3 哈希长度敏感性实验类"""
    
    def __init__(self, config):
        """
        初始化实验
        
        Args:
            config: ExperimentConfig 实例
        """
        self.config = config
        self.root_path = config.get('root_path', "D:/OCMH_Semi_Supervise")
        self.results_dir = config.get('results_dir', os.path.join(self.root_path, 'results', 'exp3_hash_length'))
        
        # 实验参数
        self.datasets = config.get('datasets', ['mirflickr25k', 'nuswide_tc10'])
        self.models = config.get('models', ['Baseline', 'V2_Full'])
        self.hash_lengths = config.get('hash_lengths', [16, 32, 64, 128])
        self.num_runs = config.get('num_runs', 5)
        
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
        print("Exp-3: 哈希长度敏感性实验")
        print("="*80)
        
        os.makedirs(self.results_dir, exist_ok=True)
        
        for dataset in self.datasets:
            print(f"\n数据集：{dataset}")
            print("-"*60)
            
            self.results['results'][dataset] = {}
            
            # 加载数据
            query, init, stream, init_mask, stream_masks = self.data_loader.load_dataset(dataset)
            
            # 准备测试数据
            test_q_img = query["img_feat"][:200]
            test_q_txt = query["txt_feat"][:200]
            test_q_lbl = query["labels"][:200]
            test_db_img = init["img_feat"][:1000]
            test_db_txt = init["txt_feat"][:1000]
            test_db_lbl = init["labels"][:1000]
            
            # 准备训练数据
            train_img = init["img_feat"][init_mask]
            train_txt = init["txt_feat"][init_mask]
            train_labels = init["labels"][init_mask]
            
            for model_name in self.models:
                print(f"\n  模型：{model_name}")
                self.results['results'][dataset][model_name] = {}
                
                for hash_length in self.hash_lengths:
                    print(f"    哈希长度：{hash_length}位...", end=" ")
                    
                    run_results = []
                    
                    for run_idx in range(self.num_runs):
                        try:
                            start = time.time()
                            
                            # 创建模型
                            model = ModelWrapper(model_name, 
                                               img_dim=train_img.shape[1],
                                               txt_dim=train_txt.shape[1],
                                               hash_len=hash_length).create()
                            
                            # 训练
                            self.trainer.train(model, train_img, train_txt, train_labels)
                            
                            # 评估
                            result = self.evaluator.evaluate(
                                model, 
                                test_q_img, test_q_txt, test_q_lbl,
                                test_db_img, test_db_txt, test_db_lbl
                            )
                            
                            elapsed = time.time() - start
                            result['time'] = elapsed
                            result['run'] = run_idx + 1
                            result['success'] = True
                            
                            run_results.append(result)
                            
                            if run_idx == 0:
                                print(f"mAP={result['avg_map']:.4f}", end=" ")
                        
                        except Exception as e:
                            run_results.append({
                                'run': run_idx + 1,
                                'success': False,
                                'error': str(e)
                            })
                    
                    # 统计
                    valid_results = [r for r in run_results if r.get('success', False)]
                    if valid_results:
                        avg_mean = np.mean([r['avg_map'] for r in valid_results])
                        avg_std = np.std([r['avg_map'] for r in valid_results])
                        i2t_mean = np.mean([r['i2t_map'] for r in valid_results])
                        t2i_mean = np.mean([r['t2i_map'] for r in valid_results])
                        time_mean = np.mean([r['time'] for r in valid_results])
                        
                        self.results['results'][dataset][model_name][hash_length] = {
                            'avg_mean': avg_mean,
                            'avg_std': avg_std,
                            'i2t_mean': i2t_mean,
                            't2i_mean': t2i_mean,
                            'time_mean': time_mean,
                            'runs': run_results
                        }
                        
                        print(f"(avg={avg_mean:.4f}±{avg_std:.4f})")
                    else:
                        print("失败")
        
        # 保存结果
        self.save_results()
        
        return self.results
    
    def save_results(self):
        """保存结果"""
        np.save(os.path.join(self.results_dir, 'exp3_summary.npy'), self.results, allow_pickle=True)
        print(f"\n结果已保存：{self.results_dir}/exp3_summary.npy")
