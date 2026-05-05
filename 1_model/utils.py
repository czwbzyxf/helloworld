import numpy as np


def calc_similarity(label1, label2):
    """
    计算语义相似性矩阵
    
    Args:
        label1: 第一个标签矩阵，形状为 (n1, c)
        label2: 第二个标签矩阵，形状为 (n2, c)
    Returns:
        相似性矩阵，形状为 (n1, n2)，值为 1（相似）或 -1（不相似）
    """
    sim = np.dot(label1, label2.T)
    sim = np.where(sim > 0, 1, -1)
    return sim


def calc_dual_similarity(labels):
    """
    计算对偶相似性矩阵 S = Y * Y^T
    
    Args:
        labels: one-hot标签矩阵，形状为 (n, c)
    Returns:
        S: 对偶相似性矩阵，形状为 (n, n)，值范围为 [-1, 1]
    """
    S = np.dot(labels, labels.T)
    # 优化1：使用soft相似性，避免二值化的绝对判断
    # 归一化到[-1, 1]范围
    max_sim = np.max(S)
    if max_sim > 0:
        S = (S / max_sim) * 2 - 1
    else:
        S = np.where(S > 0, 1, -1)
    return S


def discrete_hash(feat, W):
    """
    生成离散哈希码
    
    Args:
        feat: 特征矩阵，形状为 (n, d)
        W: 投影矩阵，形状为 (d, k)
    Returns:
        离散哈希码，形状为 (n, k)，值为 1 或 -1
    """
    hash_val = np.dot(feat, W)
    return np.sign(hash_val)


def calc_mAP(query_hash, query_label, database_hash, database_label, top_k=50):
    """
    计算平均精度均值（mAP）
    
    Args:
        query_hash: 查询哈希码，形状为 (n_query, k)
        query_label: 查询标签，形状为 (n_query, c)
        database_hash: 数据库哈希码，形状为 (n_db, k)
        database_label: 数据库标签，形状为 (n_db, c)
        top_k: 前k个结果用于计算AP
    Returns:
        mAP值，范围为 [0, 1]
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
        
        # 计算AP
        precision = np.cumsum(rel) / (np.arange(len(rel)) + 1)
        ap = np.sum(precision * rel) / rel_num
        ap_list.append(ap)
    
    return np.mean(ap_list)
