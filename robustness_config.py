"""
鲁棒性漂移实验配置

使用说明：
1. 修改 NOISE_LEVELS 和 BIT_LEVELS 来调整测试强度
2. 设置 DATASET 选择测试数据集
3. 运行 run_robustness_test.py 执行实验
"""

# 噪声测试配置
NOISE_LEVELS = {
    'gaussian': [0.01, 0.05, 0.1, 0.2],  # 高斯噪声标准差
    'salt_pepper': [0.01, 0.05, 0.1],     # 椒盐噪声比例
    'dropout': [0.1, 0.2, 0.3]            # 特征丢失比例
}

# 比特扰动配置
BIT_LEVELS = [0.01, 0.05, 0.1, 0.15]  # 比特翻转/丢失比例

# 分布漂移配置
DISTRIBUTION_SHIFTS = {
    'class_imbalance': [0.5, 0.7, 0.9],  # 类别不平衡比例
    'feature_shift': [0.1, 0.2, 0.3],    # 特征分布偏移
    'domain_gap': ['medium', 'large']     # 域间差距
}

# 测试数据集
DATASET = 'MIR-Flickr25K'  # 可选：MIR-Flickr25K, NUS-WIDE-TC10, Wikipedia, COCO

# 模型配置
MODEL_CONFIG = {
    'anchor_num': 120,
    'hash_len': 32,
    'contrastive_weight': 0.05
}

# 评估指标
METRICS = ['mAP', 'Precision@500', 'Recall', 'F1-Score']

# 输出配置
OUTPUT_DIR = 'results/robustness'
PLOT_FORMAT = 'png'
DPI = 300
