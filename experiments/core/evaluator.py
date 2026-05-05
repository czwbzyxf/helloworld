# -*- coding: utf-8 -*-
"""
评估模块
"""

import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '1_model'))

from utils import calc_mAP


class Evaluator:
    """评估器"""
    
    def __init__(self, config=None):
        """
        初始化评估器
        
        Args:
            config: 评估配置
        """
        self.config = config or {}
    
    def evaluate(self, model, query_img, query_txt, query_lbl, db_img, db_txt, db_lbl, top_k=50):
        """
        评估模型性能
        
        Args:
            model: 训练好的模型
            query_img: 查询图像特征
            query_txt: 查询文本特征
            query_lbl: 查询标签
            db_img: 数据库图像特征
            db_txt: 数据库文本特征
            db_lbl: 数据库标签
            top_k: 检索前 K 个结果
            
        Returns:
            results_dict: 评估结果字典
        """
        # 生成哈希码
        query_img_hash, query_txt_hash = model.generate_hash(query_img, query_txt)
        db_img_hash, db_txt_hash = model.generate_hash(db_img, db_txt)
        
        # 计算 mAP
        i2t_map = calc_mAP(query_img_hash, query_lbl, db_txt_hash, db_lbl, top_k=top_k)
        t2i_map = calc_mAP(query_txt_hash, query_lbl, db_img_hash, db_lbl, top_k=top_k)
        avg_map = (i2t_map + t2i_map) / 2
        
        return {
            'i2t_map': i2t_map,
            't2i_map': t2i_map,
            'avg_map': avg_map
        }
    
    def evaluate_multiple_runs(self, model_class, train_data, test_data, num_runs=5, **model_params):
        """
        多次运行评估
        
        Args:
            model_class: 模型类
            train_data: 训练数据
            test_data: 测试数据
            num_runs: 运行次数
            **model_params: 模型参数
            
        Returns:
            results: 多次运行的结果列表
        """
        results = []
        
        for run_idx in range(1, num_runs + 1):
            # 创建新模型
            model = model_class(**model_params)
            
            # 训练
            self.train_model(model, train_data)
            
            # 评估
            result = self.evaluate(model, test_data)
            result['run'] = run_idx
            
            results.append(result)
        
        return results
    
    def compare_models(self, results_dict):
        """
        对比多个模型的性能
        
        Args:
            results_dict: {model_name: results_list}
            
        Returns:
            comparison_results: 对比结果
        """
        comparison = {}
        
        for model_name, results in results_dict.items():
            if results:
                avg_maps = [r.get('avg_map', 0) for r in results]
                comparison[model_name] = {
                    'mean': np.mean(avg_maps),
                    'std': np.std(avg_maps),
                    'min': np.min(avg_maps),
                    'max': np.max(avg_maps)
                }
        
        return comparison


def calc_mAP(query_hash, query_label, database_hash, database_label, top_k=50):
    """便捷函数：计算 mAP"""
    return calc_mAP(query_hash, query_label, database_hash, database_label, top_k)
