# 实验模块化框架使用指南

## 目录结构

```
experiments/
├── core/                      # 核心模块
│   ├── config.py             # 配置管理
│   ├── data_loader.py        # 数据加载
│   ├── model_wrapper.py      # 模型封装
│   ├── trainer.py            # 训练器
│   └── evaluator.py          # 评估器
├── experiments/              # 实验定义
│   ├── exp3_hash_length.py   # Exp-3 实验
│   └── exp9_mix_dataset.py   # Exp-9 实验
└── utils/                    # 工具模块
    ├── metrics.py            # 评估指标
    ├── visualization.py      # 可视化
    └── io_utils.py           # IO 工具
```

## 快速开始

### 1. 运行 Exp-3 实验

```bash
python run_experiments_example.py --exp exp3
```

或者使用代码：

```python
from experiments.core import ExperimentConfig
from experiments.experiments import Exp3HashLength

# 创建配置
config = ExperimentConfig({
    'experiment': 'exp3_hash_length',
    'datasets': ['mirflickr25k', 'nuswide_tc10'],
    'models': ['Baseline', 'V2_Full'],
    'hash_lengths': [16, 32, 64, 128],
    'num_runs': 5
})

# 运行实验
exp = Exp3HashLength(config)
results = exp.run()
```

### 2. 运行 Exp-9 实验

```bash
python run_experiments_example.py --exp exp9
```

或者使用代码：

```python
from experiments.core import ExperimentConfig
from experiments.experiments import Exp9MixDataset

config = ExperimentConfig({
    'experiment': 'exp9_mix_dataset',
    'train_datasets': ['mirflickr25k'],
    'test_datasets': ['mirflickr25k', 'nuswide_tc10', 'wikipedia'],
    'models': ['Baseline', 'V2_Full'],
    'hash_length': 64,
    'num_runs': 5
})

exp = Exp9MixDataset(config)
results = exp.run()
```

### 3. 自定义实验

```bash
python run_experiments_example.py --exp custom
```

或者使用代码：

```python
from experiments.core import DataLoader, ModelWrapper, Trainer, Evaluator

# 初始化组件
data_loader = DataLoader()
trainer = Trainer()
evaluator = Evaluator()

# 加载数据
query, init, stream, init_mask, stream_masks = data_loader.load_dataset('mirflickr25k')

# 准备数据
train_img = init["img_feat"][init_mask]
train_txt = init["txt_feat"][init_mask]
train_labels = init["labels"][init_mask]

test_q_img = query["img_feat"][:100]
test_db_img = init["img_feat"][:500]

# 创建模型
model = ModelWrapper('V2_Full', 
                    img_dim=train_img.shape[1],
                    txt_dim=train_txt.shape[1],
                    hash_len=64).create()

# 训练
trained_model, time = trainer.train(model, train_img, train_txt, train_labels)

# 评估
result = evaluator.evaluate(trained_model, test_q_img, ..., test_db_img, ...)
```

## 核心组件说明

### ExperimentConfig

配置管理类，用于统一管理实验参数。

```python
config = ExperimentConfig({
    'key1': 'value1',
    'key2': 'value2'
})

# 访问配置
value = config.get('key1')

# 保存配置
config.save('config.json')

# 加载配置
config = ExperimentConfig.load('config.json')
```

### DataLoader

数据加载器，提供统一的数据加载接口。

```python
loader = DataLoader()

# 加载单个数据集
query, init, stream, init_mask, stream_masks = loader.load_dataset('mirflickr25k')

# 混合多个数据集
mixed_img, mixed_txt, mixed_labels = loader.mix_datasets(['mirflickr25k', 'coco'])

# 获取测试数据
test_q_img, test_q_txt, test_q_lbl, test_db_img, ... = loader.get_test_data('nuswide_tc10')

# 检查数据泄露
max_sim_query, max_sim_db = loader.check_data_leakage(train_img, test_q_img, test_db_img)
```

### ModelWrapper

模型封装器，提供统一的模型创建接口。

```python
# 创建 Baseline 模型
baseline = ModelWrapper('Baseline',
                       img_dim=9216,
                       txt_dim=1386,
                       hash_len=64).create()

# 创建 V2_Full 模型
v2full = ModelWrapper('V2_Full',
                     img_dim=9216,
                     txt_dim=1386,
                     hash_len=64,
                     enable_innovation1=True,
                     enable_innovation2=True,
                     enable_innovation3=True).create()

# 创建其他模型
ocmh = ModelWrapper('OCMH', img_dim=9216, txt_dim=1386, hash_len=64).create()
```

### Trainer

训练器，负责模型训练。

```python
trainer = Trainer()

# 训练模型
trained_model, training_time = trainer.train(
    model,
    train_img,
    train_txt,
    train_labels,
    anchor_num=50,
    stream_batches=stream,
    stream_masks=stream_masks
)
```

### Evaluator

评估器，负责模型性能评估。

```python
evaluator = Evaluator()

# 评估模型
result = evaluator.evaluate(
    model,
    query_img, query_txt, query_lbl,
    db_img, db_txt, db_lbl,
    top_k=50
)

print(f"mAP: {result['avg_map']:.4f}")
print(f"I2T: {result['i2t_map']:.4f}")
print(f"T2I: {result['t2i_map']:.4f}")
```

## 扩展现有实验

### 添加新的哈希长度

```python
config = ExperimentConfig({
    'hash_lengths': [16, 32, 64, 128, 256]  # 添加 256 位
})
```

### 添加新的数据集

```python
config = ExperimentConfig({
    'datasets': ['mirflickr25k', 'nuswide_tc10', 'wikipedia', 'coco']  # 添加 COCO
})
```

### 添加新的模型

1. 在 `1_model/` 目录下创建模型文件
2. 在 `core/model_wrapper.py` 中注册模型

```python
class ModelWrapper:
    MODEL_REGISTRY = {
        # ... 现有模型
        'MyNewModel': MyNewModel  # 添加新模型
    }
```

## 迁移现有实验

原有的 `run_*.py` 脚本仍然可以正常使用，它们现在调用新的模块化代码。

建议逐步将实验迁移到新框架：

1. 先运行新框架的实验，对比结果
2. 确认结果一致后，更新实验流程
3. 删除或归档旧的实验脚本

## 最佳实践

### 1. 使用配置文件

将实验参数保存在配置文件中：

```python
# 保存配置
config.save('exp3_config.json')

# 下次运行时加载
config = ExperimentConfig.load('exp3_config.json')
```

### 2. 检查结果

```python
results = exp.run()

# 检查实验是否成功
for dataset, dataset_results in results['results'].items():
    for model, model_results in dataset_results.items():
        for hash_len, exp_result in model_results.items():
            if 'avg_mean' in exp_result:
                print(f"{dataset} - {model} - {hash_len}位：mAP={exp_result['avg_mean']:.4f}")
```

### 3. 数据泄露检测

```python
loader = DataLoader()

# 在训练前检查数据泄露
max_sim_q, max_sim_db = loader.check_data_leakage(
    train_img, 
    test_q_img, 
    test_db_img,
    threshold=0.9
)

if max_sim_q > 0.9:
    print(f"警告：训练集与查询集存在高相似度样本 (max={max_sim_q:.4f})")
if max_sim_db > 0.9:
    print(f"警告：训练集与数据库存在高相似度样本 (max={max_sim_db:.4f})")
```

## 故障排除

### 问题 1: 导入错误

确保已将 `experiments` 目录添加到 Python 路径：

```python
import sys
sys.path.insert(0, 'experiments')
```

### 问题 2: 数据集找不到

检查数据集路径是否正确：

```python
loader = DataLoader(root_path="D:/OCMH_Semi_Supervise")
```

### 问题 3: 内存不足

减少训练样本数或测试集大小：

```python
config = ExperimentConfig({
    'max_train_samples': 1000,  # 减少训练样本
    'query_size': 100,          # 减少查询集
    'db_size': 500              # 减少数据库
})
```

## 总结

新的模块化框架提供了：

✅ **统一的接口**: 所有实验使用相同的 API
✅ **代码复用**: 公共逻辑只需写一次
✅ **易于扩展**: 添加新模型、新数据集非常简单
✅ **配置管理**: 集中管理所有实验参数
✅ **错误检测**: 内置数据泄露检测等功能

开始使用新框架，让实验开发更高效！
