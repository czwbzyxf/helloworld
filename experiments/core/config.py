# -*- coding: utf-8 -*-
"""
配置管理模块
"""

import os
import json
import numpy as np


class ExperimentConfig:
    """实验配置类"""
    
    def __init__(self, config_dict=None):
        """
        初始化配置
        
        Args:
            config_dict: 配置字典
        """
        self.config = {}
        if config_dict:
            self.config.update(config_dict)
    
    def get(self, key, default=None):
        """获取配置项"""
        return self.config.get(key, default)
    
    def set(self, key, value):
        """设置配置项"""
        self.config[key] = value
    
    def update(self, config_dict):
        """更新配置"""
        self.config.update(config_dict)
    
    def to_dict(self):
        """转换为字典"""
        return self.config.copy()
    
    def save(self, path):
        """保存配置到文件"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.config, f, indent=2, ensure_ascii=False)
    
    @classmethod
    def load(cls, path):
        """从文件加载配置"""
        with open(path, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)
        return cls(config_dict)
    
    def __repr__(self):
        return f"ExperimentConfig({self.config})"


def load_config(config_path):
    """从文件加载配置"""
    return ExperimentConfig.load(config_path)


def save_config(config, path):
    """保存配置到文件"""
    config.save(path)
