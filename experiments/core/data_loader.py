# -*- coding: utf-8 -*-
"""
数据加载模块
"""

import numpy as np
import os
from sklearn.metrics.pairwise import cosine_similarity


class DataLoader:
    """数据加载器"""
    
    def __init__(self, root_path="D:/OCMH_Semi_Supervise"):
        """
        初始化数据加载器
        
        Args:
            root_path: 项目根路径
        """
        self.root_path = root_path
    
    def load_dataset(self, dataset_name):
        """
        加载单个数据集
        
        Args:
            dataset_name: 数据集名称
            
        Returns:
            query, init, stream, init_mask, stream_masks
        """
        if dataset_name == "nuswide":
            ds_path = os.path.join(self.root_path, "dataset", "nuswide_tc10")
        else:
            ds_path = os.path.join(self.root_path, "dataset", dataset_name)
        
        if not os.path.exists(ds_path):
            raise FileNotFoundError(f"数据集不存在：{ds_path}")
        
        # 加载数据分割
        split = np.load(os.path.join(ds_path, "dataset_split.npz"), allow_pickle=True)
        query = split["query"].item()
        init = split["init_train"].item()
        stream = split["stream_batches"].tolist()
        
        # 加载标签分割
        label_split = np.load(os.path.join(ds_path, "label_split.npz"), allow_pickle=True)
        init_mask = label_split["rate_10%"].item()["init_train_mask"]
        stream_masks = label_split["rate_10%"].item()["stream_masks"]
        
        return query, init, stream, init_mask, stream_masks
    
    def mix_datasets(self, dataset_list, max_samples=None):
        """
        混合多个数据集
        
        Args:
            dataset_list: 数据集名称列表
            max_samples: 最大样本数限制
            
        Returns:
            mixed_img, mixed_txt, mixed_labels
        """
        all_img_feat = []
        all_txt_feat = []
        all_labels = []
        
        for ds_name in dataset_list:
            _, init, _, _, _ = self.load_dataset(ds_name)
            all_img_feat.append(init["img_feat"])
            all_txt_feat.append(init["txt_feat"])
            all_labels.append(init["labels"])
        
        # 合并数据
        mixed_img = np.vstack(all_img_feat)
        mixed_txt = np.vstack(all_txt_feat)
        mixed_labels = np.vstack(all_labels)
        
        # 限制样本数
        if max_samples and len(mixed_img) > max_samples:
            mixed_img = mixed_img[:max_samples]
            mixed_txt = mixed_txt[:max_samples]
            mixed_labels = mixed_labels[:max_samples]
        
        return mixed_img, mixed_txt, mixed_labels
    
    def get_test_data(self, dataset_name, query_size=200, db_size=1000):
        """
        获取测试数据
        
        Args:
            dataset_name: 数据集名称
            query_size: 查询集大小
            db_size: 数据库大小
            
        Returns:
            test_q_img, test_q_txt, test_q_lbl, test_db_img, test_db_txt, test_db_lbl
        """
        query, init, _, _, _ = self.load_dataset(dataset_name)
        
        # 限制大小
        test_q_img = query["img_feat"][:query_size]
        test_q_txt = query["txt_feat"][:query_size]
        test_q_lbl = query["labels"][:query_size]
        
        test_db_img = init["img_feat"][:db_size]
        test_db_txt = init["txt_feat"][:db_size]
        test_db_lbl = init["labels"][:db_size]
        
        return test_q_img, test_q_txt, test_q_lbl, test_db_img, test_db_txt, test_db_lbl
    
    def check_data_leakage(self, train_data, test_query, test_db, threshold=0.9):
        """
        检查数据泄露
        
        Args:
            train_data: 训练数据特征
            test_query: 测试查询数据特征
            test_db: 测试数据库数据特征
            threshold: 相似度阈值
            
        Returns:
            max_sim_query, max_sim_db
        """
        train_norm = train_data / (np.linalg.norm(train_data, axis=1, keepdims=True) + 1e-10)
        query_norm = test_query / (np.linalg.norm(test_query, axis=1, keepdims=True) + 1e-10)
        db_norm = test_db / (np.linalg.norm(test_db, axis=1, keepdims=True) + 1e-10)
        
        # 检查训练集与查询集
        sim_query = cosine_similarity(train_norm, query_norm)
        max_sim_query = np.max(sim_query)
        
        # 检查训练集与数据库
        sim_db = cosine_similarity(train_norm, db_norm)
        max_sim_db = np.max(sim_db)
        
        return max_sim_query, max_sim_db


def load_dataset(dataset_name, root_path="D:/OCMH_Semi_Supervise"):
    """便捷函数：加载数据集"""
    loader = DataLoader(root_path)
    return loader.load_dataset(dataset_name)


def mix_datasets(dataset_list, max_samples=None, root_path="D:/OCMH_Semi_Supervise"):
    """便捷函数：混合数据集"""
    loader = DataLoader(root_path)
    return loader.mix_datasets(dataset_list, max_samples)
