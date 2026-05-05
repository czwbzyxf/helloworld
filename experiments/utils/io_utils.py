# -*- coding: utf-8 -*-
"""
IO 工具模块
"""

import numpy as np
import os
import json


def save_results(results, path, format='npy'):
    """
    保存结果
    
    Args:
        results: 结果字典
        path: 保存路径
        format: 文件格式 ('npy' 或 'json')
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    if format == 'npy':
        np.save(path, results, allow_pickle=True)
    elif format == 'json':
        with open(path, 'w', encoding='utf-8') as f:
            # 转换为可序列化的格式
            def convert(obj):
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, np.float32) or isinstance(obj, np.float64):
                    return float(obj)
                elif isinstance(obj, np.int32) or isinstance(obj, np.int64):
                    return int(obj)
                elif isinstance(obj, dict):
                    return {k: convert(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert(v) for v in obj]
                else:
                    return obj
            
            json.dump(convert(results), f, indent=2, ensure_ascii=False)


def load_results(path, format='npy'):
    """
    加载结果
    
    Args:
        path: 文件路径
        format: 文件格式 ('npy' 或 'json')
        
    Returns:
        结果字典
    """
    if format == 'npy':
        return np.load(path, allow_pickle=True).item()
    elif format == 'json':
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)


def create_directory(path):
    """
    创建目录（如果不存在）
    
    Args:
        path: 目录路径
    """
    os.makedirs(path, exist_ok=True)
