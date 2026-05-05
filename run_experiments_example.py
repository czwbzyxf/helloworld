# -*- coding: utf-8 -*-
"""
实验模块化框架使用示例
"""

import sys
import os

# 添加 experiments 模块到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'experiments'))

from experiments.core import ExperimentConfig
from experiments.experiments import Exp3HashLength, Exp9MixDataset


def run_exp3_example():
    """
    Exp-3 实验示例
    """
    print("="*80)
    print("运行 Exp-3: 哈希长度敏感性实验")
    print("="*80)
    
    # 创建配置
    config = ExperimentConfig({
        'experiment': 'exp3_hash_length',
        'root_path': "D:/OCMH_Semi_Supervise",
        'results_dir': "D:/OCMH_Semi_Supervise/results/exp3_hash_length",
        'datasets': ['mirflickr25k', 'nuswide_tc10'],
        'models': ['Baseline', 'V2_Full'],
        'hash_lengths': [16, 32, 64, 128],
        'num_runs': 5
    })
    
    # 创建并运行实验
    exp = Exp3HashLength(config)
    results = exp.run()
    
    # 保存配置
    config.save(os.path.join(config.get('results_dir'), 'config.json'))
    
    print("\nExp-3 实验完成!")
    return results


def run_exp9_example():
    """
    Exp-9 实验示例（修复版）
    """
    print("="*80)
    print("运行 Exp-9: 混合数据集训练实验")
    print("="*80)
    
    # 创建配置
    config = ExperimentConfig({
        'experiment': 'exp9_mix_dataset',
        'root_path': "D:/OCMH_Semi_Supervise",
        'results_dir': "D:/OCMH_Semi_Supervise/results/exp9_mix_dataset_fixed",
        'train_datasets': ['mirflickr25k'],
        'test_datasets': ['mirflickr25k', 'nuswide_tc10', 'wikipedia'],
        'models': ['Baseline', 'V2_Full'],
        'hash_length': 64,
        'num_runs': 5,
        'max_train_samples': 2000
    })
    
    # 创建并运行实验
    exp = Exp9MixDataset(config)
    results = exp.run()
    
    # 保存配置
    config.save(os.path.join(config.get('results_dir'), 'config.json'))
    
    print("\nExp-9 实验完成!")
    return results


def run_custom_experiment():
    """
    自定义实验示例
    """
    print("="*80)
    print("运行自定义实验")
    print("="*80)
    
    from experiments.core import DataLoader, ModelWrapper, Trainer, Evaluator
    
    # 初始化组件
    data_loader = DataLoader()
    trainer = Trainer()
    evaluator = Evaluator()
    
    # 加载数据
    print("加载数据...")
    query, init, stream, init_mask, stream_masks = data_loader.load_dataset('mirflickr25k')
    
    # 准备训练数据
    train_img = init["img_feat"][init_mask]
    train_txt = init["txt_feat"][init_mask]
    train_labels = init["labels"][init_mask]
    
    # 准备测试数据
    test_q_img = query["img_feat"][:100]
    test_q_txt = query["txt_feat"][:100]
    test_q_lbl = query["labels"][:100]
    test_db_img = init["img_feat"][:500]
    test_db_txt = init["txt_feat"][:500]
    test_db_lbl = init["labels"][:500]
    
    # 创建模型
    print("创建模型...")
    model = ModelWrapper('V2_Full', 
                        img_dim=train_img.shape[1],
                        txt_dim=train_txt.shape[1],
                        hash_len=64,
                        enable_innovation1=True,
                        enable_innovation2=True,
                        enable_innovation3=True).create()
    
    # 训练模型
    print("训练模型...")
    trained_model, training_time = trainer.train(model, train_img, train_txt, train_labels)
    print(f"训练完成，耗时：{training_time:.2f}秒")
    
    # 评估模型
    print("评估模型...")
    result = evaluator.evaluate(
        trained_model,
        test_q_img, test_q_txt, test_q_lbl,
        test_db_img, test_db_txt, test_db_lbl
    )
    
    print(f"\n评估结果:")
    print(f"  I2T mAP: {result['i2t_map']:.4f}")
    print(f"  T2I mAP: {result['t2i_map']:.4f}")
    print(f"  AVG mAP: {result['avg_map']:.4f}")
    
    return result


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='实验模块化框架示例')
    parser.add_argument('--exp', type=str, default='exp3', 
                       choices=['exp3', 'exp9', 'custom'],
                       help='选择要运行的实验')
    
    args = parser.parse_args()
    
    if args.exp == 'exp3':
        run_exp3_example()
    elif args.exp == 'exp9':
        run_exp9_example()
    elif args.exp == 'custom':
        run_custom_experiment()
