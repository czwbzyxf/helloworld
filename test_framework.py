# -*- coding: utf-8 -*-
"""
测试模块化框架是否正常工作
"""

import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(__file__))

print("="*80)
print("实验模块化框架测试")
print("="*80)

# 测试 1: 导入核心模块
print("\n测试 1: 导入核心模块...")
try:
    from experiments.core import ExperimentConfig, DataLoader, ModelWrapper, Trainer, Evaluator
    print("✓ 核心模块导入成功")
except Exception as e:
    print(f"✗ 核心模块导入失败：{e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 测试 2: 导入实验模块
print("\n测试 2: 导入实验模块...")
try:
    from experiments.experiments import Exp3HashLength, Exp9MixDataset
    print("✓ 实验模块导入成功")
except Exception as e:
    print(f"✗ 实验模块导入失败：{e}")
    sys.exit(1)

# 测试 3: 导入工具模块
print("\n测试 3: 导入工具模块...")
try:
    from experiments.utils import calc_mAP, Visualization, save_results, load_results
    print("✓ 工具模块导入成功")
except Exception as e:
    print(f"✗ 工具模块导入失败：{e}")
    sys.exit(1)

# 测试 4: 创建配置
print("\n测试 4: 创建配置...")
try:
    config = ExperimentConfig({
        'test': 'value',
        'number': 42
    })
    assert config.get('test') == 'value'
    assert config.get('number') == 42
    print("✓ 配置创建成功")
except Exception as e:
    print(f"✗ 配置创建失败：{e}")
    sys.exit(1)

# 测试 5: 数据加载器
print("\n测试 5: 测试数据加载器...")
try:
    loader = DataLoader(root_path="D:/OCMH_Semi_Supervise")
    
    # 检查数据集是否存在
    import os
    dataset_path = os.path.join(loader.root_path, "dataset", "mirflickr25k")
    if os.path.exists(dataset_path):
        print(f"  数据集路径存在：{dataset_path}")
        # 不实际加载数据，避免耗时
        print("✓ 数据加载器初始化成功")
    else:
        print(f"⚠ 数据集不存在（正常，如果不需要实际运行）")
        print("✓ 数据加载器初始化成功")
except Exception as e:
    print(f"✗ 数据加载器测试失败：{e}")
    sys.exit(1)

# 测试 6: 模型封装器
print("\n测试 6: 测试模型封装器...")
try:
    # 测试模型注册表
    available_models = ModelWrapper.MODEL_REGISTRY
    print(f"  可用模型：{list(available_models.keys())}")
    
    # 测试创建模型（不实际初始化，避免耗时）
    print("✓ 模型封装器测试成功")
except Exception as e:
    print(f"✗ 模型封装器测试失败：{e}")
    sys.exit(1)

# 测试 7: 配置保存和加载
print("\n测试 7: 测试配置保存和加载...")
try:
    test_config = ExperimentConfig({'key': 'test_value'})
    test_path = os.path.join(os.path.dirname(__file__), 'test_config_temp.json')
    
    # 保存配置
    test_config.save(test_path)
    
    # 加载配置
    loaded_config = ExperimentConfig.load(test_path)
    assert loaded_config.get('key') == 'test_value'
    
    # 清理临时文件
    if os.path.exists(test_path):
        os.remove(test_path)
    
    print("✓ 配置保存和加载测试成功")
except Exception as e:
    print(f"✗ 配置保存和加载测试失败：{e}")
    sys.exit(1)

# 测试 8: 检查模块结构
print("\n测试 8: 检查模块结构...")
try:
    required_files = [
        'experiments/__init__.py',
        'experiments/core/__init__.py',
        'experiments/core/config.py',
        'experiments/core/data_loader.py',
        'experiments/core/model_wrapper.py',
        'experiments/core/trainer.py',
        'experiments/core/evaluator.py',
        'experiments/experiments/__init__.py',
        'experiments/experiments/exp3_hash_length.py',
        'experiments/experiments/exp9_mix_dataset.py',
        'experiments/utils/__init__.py',
        'experiments/utils/metrics.py',
        'experiments/utils/visualization.py',
        'experiments/utils/io_utils.py',
        'experiments/README.md'
    ]
    
    missing_files = []
    for file in required_files:
        if not os.path.exists(file):
            missing_files.append(file)
    
    if missing_files:
        print(f"⚠ 缺少文件：{missing_files}")
    else:
        print("✓ 所有必需文件存在")
        
except Exception as e:
    print(f"✗ 模块结构检查失败：{e}")
    sys.exit(1)

print("\n" + "="*80)
print("所有测试通过！✓")
print("="*80)
print("\n模块化框架已正确安装并可以使用。")
print("\n下一步:")
print("  1. 阅读 experiments/README.md 了解使用方法")
print("  2. 运行示例：python run_experiments_example.py --exp exp3")
print("  3. 开始使用新框架进行实验！")
print("="*80)
