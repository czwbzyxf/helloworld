# -*- coding: utf-8 -*-
"""
评估指标计算模块
"""

import numpy as np


def calc_mAP(query_hash, query_label, database_hash, database_label, top_k=50):
    """
    计算平均精度均值（mAP）
    
    Args:
        query_hash: 查询哈希码，形状为 (n_query, k)
        query_label: 查询标签，形状为 (n_query, c)
        database_hash: 数据库哈希码，形状为 (n_db, k)
        database_label: 数据库标签，形状为 (n_db, c)
        top_k: 前 k 个结果用于计算 AP
        
    Returns:
        mAP 值，范围为 [0, 1]
    """
    num_query = query_hash.shape[0]
    ap_list = []
    
    for i in range(num_query):
        # 计算汉明距离
        hamming_dist = np.sum(np.abs(query_hash[i] - database_hash) / 2, axis=1)
        # 排序
        sorted_idx = np.argsort(hamming_dist)[:top_k]
        sorted_label = database_label[sorted_idx]
        
        # 计算相关性
        rel = np.dot(sorted_label, query_label[i].T) > 0
        rel_num = np.sum(rel)
        
        if rel_num == 0:
            ap_list.append(0)
            continue
        
        # 计算 AP
        precision = np.cumsum(rel) / (np.arange(len(rel)) + 1)
        ap = np.sum(precision * rel) / rel_num
        ap_list.append(ap)
    
    return np.mean(ap_list)


def calc_precision(query_hash, query_label, database_hash, database_label, top_k=50):
    """
    计算精确率
    
    Args:
        query_hash: 查询哈希码
        query_label: 查询标签
        database_hash: 数据库哈希码
        database_label: 数据库标签
        top_k: 前 k 个结果
        
    Returns:
        精确率
    """
    num_query = query_hash.shape[0]
    precision_list = []
    
    for i in range(num_query):
        hamming_dist = np.sum(np.abs(query_hash[i] - database_hash) / 2, axis=1)
        sorted_idx = np.argsort(hamming_dist)[:top_k]
        sorted_label = database_label[sorted_idx]
        
        rel = np.dot(sorted_label, query_label[i].T) > 0
        precision = np.sum(rel) / len(rel)
        precision_list.append(precision)
    
    return np.mean(precision_list)


def calc_recall(query_hash, query_label, database_hash, database_label, top_k=50):
    """
    计算召回率
    
    Args:
        query_hash: 查询哈希码
        query_label: 查询标签
        database_hash: 数据库哈希码
        database_label: 数据库标签
        top_k: 前 k 个结果
        
    Returns:
        召回率
    """
    num_query = query_hash.shape[0]
    recall_list = []
    
    for i in range(num_query):
        hamming_dist = np.sum(np.abs(query_hash[i] - database_hash) / 2, axis=1)
        sorted_idx = np.argsort(hamming_dist)[:top_k]
        sorted_label = database_label[sorted_idx]
        
        rel = np.dot(sorted_label, query_label[i].T) > 0
        
        # 计算总的正样本数
        total_rel = np.sum(np.dot(database_label, query_label[i].T) > 0)
        
        if total_rel == 0:
            recall_list.append(0)
        else:
            recall = np.sum(rel) / total_rel
            recall_list.append(recall)
    
    return np.mean(recall_list)
