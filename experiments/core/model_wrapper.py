# -*- coding: utf-8 -*-
"""
模型封装模块
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '1_model'))

from proposed_method import ProposedMethod
from baseline_ocmh import OCMH
from baseline_oesh import OESH
from baseline_ognmfh import OGNMFH
from baseline_ssoch import SSOCH


class ModelWrapper:
    """模型封装类"""
    
    # 模型注册表
    MODEL_REGISTRY = {
        'ProposedMethod': ProposedMethod,
        'Baseline': ProposedMethod,  # Baseline 是 ProposedMethod 的特殊配置
        'OCMH': OCMH,
        'OESH': OESH,
        'OGNMFH': OGNMFH,
        'SSOCH': SSOCH
    }
    
    def __init__(self, model_name, **model_params):
        """
        初始化模型
        
        Args:
            model_name: 模型名称
            **model_params: 模型参数
        """
        self.model_name = model_name
        self.model_params = model_params
        self.model = None
    
    def create(self):
        """创建模型实例"""
        if self.model_name not in self.MODEL_REGISTRY:
            raise ValueError(f"未知模型：{self.model_name}")
        
        model_class = self.MODEL_REGISTRY[self.model_name]
        
        # Baseline 需要特殊处理
        if self.model_name == 'Baseline':
            self.model_params.update({
                'enable_innovation1': False,
                'enable_innovation2': False,
                'enable_innovation3': False
            })
        
        self.model = model_class(**self.model_params)
        return self.model
    
    def get_model(self):
        """获取模型实例"""
        if self.model is None:
            return self.create()
        return self.model
    
    def __repr__(self):
        return f"ModelWrapper({self.model_name}, {self.model_params})"


def create_model(model_name, **params):
    """
    便捷函数：创建模型
    
    Args:
        model_name: 模型名称
        **params: 模型参数
        
    Returns:
        模型实例
    """
    wrapper = ModelWrapper(model_name, **params)
    return wrapper.create()


def get_model_list():
    """获取所有可用模型列表"""
    return list(ModelWrapper.MODEL_REGISTRY.keys())
