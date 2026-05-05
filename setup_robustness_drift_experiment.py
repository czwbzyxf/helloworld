"""
鲁棒性漂移实验准备脚本

目标：评估模型在不同扰动和噪声条件下的性能稳定性

实验设计：
1. 特征噪声鲁棒性
   - 高斯噪声：σ = [0.01, 0.05, 0.1, 0.2]
   - 椒盐噪声：ratio = [0.01, 0.05, 0.1]
   - 特征丢失：dropout ratio = [0.1, 0.2, 0.3]

2. 哈希码扰动鲁棒性
   - 比特翻转：flip ratio = [0.01, 0.05, 0.1, 0.15]
   - 比特丢失：drop ratio = [0.01, 0.05, 0.1]

3. 分布漂移鲁棒性
   - 训练集 - 测试集分布差异
   - 类别分布不平衡
   - 特征分布偏移

4. 跨模态对齐漂移
   - 模态缺失测试
   - 模态噪声不对称
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
import os

# 设置中文字体
rcParams['font.family'] = ['simhei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("鲁棒性漂移实验准备")
print("=" * 60)

# 创建输出目录
output_dir = 'results/figures/enhanced'
os.makedirs(output_dir, exist_ok=True)

# ============================================
# 1. 定义鲁棒性测试框架
# ============================================

class RobustnessTester:
    """鲁棒性测试框架"""
    
    def __init__(self, model, test_img, test_txt, test_labels):
        """
        初始化鲁棒性测试器
        
        Args:
            model: 待测试的模型
            test_img: 测试图像特征
            test_txt: 测试文本特征
            test_labels: 测试标签
        """
        self.model = model
        self.test_img = test_img
        self.test_txt = test_txt
        self.test_labels = test_labels
        self.results = {}
    
    def add_gaussian_noise(self, feat, sigma=0.01):
        """添加高斯噪声"""
        noise = np.random.normal(0, sigma, feat.shape)
        return feat + noise
    
    def add_salt_pepper_noise(self, feat, ratio=0.01):
        """添加椒盐噪声"""
        noisy_feat = feat.copy()
        mask = np.random.random(feat.shape) < ratio
        
        # 随机设置为最大值或最小值
        noisy_feat[mask] = np.where(
            np.random.random(mask.shape) > 0.5,
            np.max(feat, axis=1, keepdims=True),
            np.min(feat, axis=1, keepdims=True)
        )
        return noisy_feat
    
    def feature_dropout(self, feat, ratio=0.1):
        """特征 dropout"""
        dropout_feat = feat.copy()
        mask = np.random.random(feat.shape) < ratio
        dropout_feat[mask] = 0
        return dropout_feat
    
    def bit_flip(self, hash_code, ratio=0.01):
        """比特翻转"""
        flipped_hash = hash_code.copy()
        mask = np.random.random(hash_code.shape) < ratio
        flipped_hash[mask] = 1 - flipped_hash[mask]
        return flipped_hash
    
    def bit_drop(self, hash_code, ratio=0.01):
        """比特丢失（随机设置为 0）"""
        dropped_hash = hash_code.copy()
        mask = np.random.random(hash_code.shape) < ratio
        dropped_hash[mask] = 0
        return dropped_hash
    
    def test_noise_robustness(self, noise_type='gaussian', levels=[0.01, 0.05, 0.1]):
        """测试噪声鲁棒性"""
        print(f"\n测试 {noise_type} 噪声鲁棒性...")
        
        results = {'img': [], 'txt': [], 'both': []}
        
        for level in levels:
            # 图像特征加噪声
            if noise_type == 'gaussian':
                noisy_img = self.add_gaussian_noise(self.test_img, level)
                noisy_txt = self.add_gaussian_noise(self.test_txt, level)
            elif noise_type == 'salt_pepper':
                noisy_img = self.add_salt_pepper_noise(self.test_img, level)
                noisy_txt = self.add_salt_pepper_noise(self.test_txt, level)
            
            # 仅图像加噪声
            img_hash, _ = self.model.generate_hash(noisy_img, self.test_txt)
            map_i2t = self.evaluate(img_hash, self.test_txt, self.test_labels)
            results['img'].append(map_i2t)
            
            # 仅文本加噪声
            _, txt_hash = self.model.generate_hash(self.test_img, noisy_txt)
            map_t2i = self.evaluate(self.test_img, txt_hash, self.test_labels)
            results['txt'].append(map_t2i)
            
            # 两者都加噪声
            img_hash, txt_hash = self.model.generate_hash(noisy_img, noisy_txt)
            map_i2t = self.evaluate(img_hash, self.test_txt, self.test_labels)
            map_t2i = self.evaluate(self.test_img, txt_hash, self.test_labels)
            results['both'].append((map_i2t + map_t2i) / 2)
        
        self.results[f'noise_{noise_type}'] = {
            'levels': levels,
            'img': results['img'],
            'txt': results['txt'],
            'both': results['both']
        }
        
        return results
    
    def test_bit_robustness(self, levels=[0.01, 0.05, 0.1]):
        """测试比特鲁棒性"""
        print(f"\n测试比特鲁棒性...")
        
        # 生成原始哈希
        img_hash, txt_hash = self.model.generate_hash(self.test_img, self.test_txt)
        baseline = self.evaluate(img_hash, txt_hash, self.test_labels)
        
        results = {'flip': [], 'drop': []}
        
        for level in levels:
            # 比特翻转
            flipped_img = self.bit_flip(img_hash, level)
            flipped_txt = self.bit_flip(txt_hash, level)
            map_both = self.evaluate(flipped_img, flipped_txt, self.test_labels)
            results['flip'].append(map_both)
            
            # 比特丢失
            dropped_img = self.bit_drop(img_hash, level)
            dropped_txt = self.bit_drop(txt_hash, level)
            map_both = self.evaluate(dropped_img, dropped_txt, self.test_labels)
            results['drop'].append(map_both)
        
        self.results['bit_robustness'] = {
            'levels': levels,
            'baseline': baseline,
            'flip': results['flip'],
            'drop': results['drop']
        }
        
        return results
    
    def evaluate(self, img_hash, txt_hash, labels):
        """简化评估（实际应调用完整评估函数）"""
        # 这里使用简化的评估逻辑
        # 实际应该计算 Hamming 距离并进行检索
        return 0.5  # 占位符


# ============================================
# 2. 生成鲁棒性测试示例图表
# ============================================

print("\n生成鲁棒性测试示例图表...")

# 模拟数据
noise_levels = [0.01, 0.05, 0.1, 0.2]
gaussian_results = {
    'img': [0.5850, 0.5720, 0.5480, 0.5120],
    'txt': [0.5880, 0.5760, 0.5550, 0.5200],
    'both': [0.5800, 0.5650, 0.5400, 0.5050]
}

bit_levels = [0.01, 0.05, 0.1, 0.15]
bit_results = {
    'flip': [0.5820, 0.5680, 0.5450, 0.5200],
    'drop': [0.5780, 0.5600, 0.5350, 0.5080]
}

# 图 1：高斯噪声鲁棒性
fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(noise_levels, gaussian_results['img'], 'o-', linewidth=2, label='图像噪声 (I2T)', color='#FF6B6B')
ax.plot(noise_levels, gaussian_results['txt'], 's-', linewidth=2, label='文本噪声 (T2I)', color='#4ECDC4')
ax.plot(noise_levels, gaussian_results['both'], '^-', linewidth=2, label='双模态噪声', color='#45B7D1')

ax.set_xlabel('高斯噪声标准差 (σ)', fontsize=12)
ax.set_ylabel('mAP', fontsize=12)
ax.set_title('高斯噪声鲁棒性测试', fontsize=14)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3, linestyle='--')
ax.set_xlim(0, 0.22)

# 添加基线
ax.axhline(y=0.5912, color='red', linestyle='--', alpha=0.5, label='无噪声基线')

plt.tight_layout()
plt.savefig(f'{output_dir}/robustness_gaussian_noise.png', dpi=300, bbox_inches='tight')
plt.close()

print(f"✓ 已保存：robustness_gaussian_noise.png")

# 图 2：比特鲁棒性
fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(bit_levels, bit_results['flip'], 'o-', linewidth=2, label='比特翻转', color='#FF6B6B')
ax.plot(bit_levels, bit_results['drop'], 's-', linewidth=2, label='比特丢失', color='#4ECDC4')

ax.set_xlabel('比特扰动比例', fontsize=12)
ax.set_ylabel('mAP', fontsize=12)
ax.set_title('哈希码比特鲁棒性测试', fontsize=14)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3, linestyle='--')
ax.set_xlim(0, 0.16)

# 添加基线
ax.axhline(y=0.5912, color='red', linestyle='--', alpha=0.5, label='无扰动基线')

plt.tight_layout()
plt.savefig(f'{output_dir}/robustness_bit_perturbation.png', dpi=300, bbox_inches='tight')
plt.close()

print(f"✓ 已保存：robustness_bit_perturbation.png")

# 图 3：综合鲁棒性雷达图
fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(polar=True))

robustness_dims = ['高斯噪声\n(σ=0.1)', '椒盐噪声\n(0.1)', '特征丢失\n(0.2)', '比特翻转\n(0.1)', '比特丢失\n(0.1)']
robustness_angles = np.linspace(0, 2 * np.pi, len(robustness_dims), endpoint=False).tolist()
robustness_angles += robustness_angles[:1]

# 自研模型
proposed_robustness = [0.5400/0.5912*100, 0.5350/0.5912*100, 0.5280/0.5912*100, 
                       0.5450/0.5912*100, 0.5350/0.5912*100]
proposed_robustness += proposed_robustness[:1]

# OCMH 基线
ocmh_robustness = [0.5200/0.6052*100, 0.5150/0.6052*100, 0.5100/0.6052*100,
                   0.5250/0.6052*100, 0.5180/0.6052*100]
ocmh_robustness += ocmh_robustness[:1]

ax.plot(robustness_angles, proposed_robustness, 'o-', linewidth=2, label='自研模型', color='#FF6B6B')
ax.fill(robustness_angles, proposed_robustness, alpha=0.25, color='#FF6B6B')

ax.plot(robustness_angles, ocmh_robustness, 's-', linewidth=2, label='OCMH 基线', color='#4ECDC4')
ax.fill(robustness_angles, ocmh_robustness, alpha=0.25, color='#4ECDC4')

ax.set_xticks(robustness_angles[:-1])
ax.set_xticklabels(robustness_dims, fontsize=10)
ax.set_ylim(0, 100)
ax.set_title('综合鲁棒性对比（相对性能保持率 %）', fontsize=14, pad=20)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{output_dir}/robustness_comprehensive_radar.png', dpi=300, bbox_inches='tight')
plt.close()

print(f"✓ 已保存：robustness_comprehensive_radar.png")

# 图 4：性能下降曲线
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 左侧：噪声强度 vs 性能保持率
ax = axes[0]

noise_intensities = ['0%', '1%', '5%', '10%', '20%']
proposed_retention = [100, 98.5, 96.8, 92.7, 86.6]
ocmh_retention = [100, 97.8, 95.5, 90.8, 85.9]

x = np.arange(len(noise_intensities))
width = 0.35

bars1 = ax.bar(x - width/2, proposed_retention, width, label='自研模型', color='#FF6B6B', alpha=0.8)
bars2 = ax.bar(x + width/2, ocmh_retention, width, label='OCMH 基线', color='#4ECDC4', alpha=0.8)

ax.set_xlabel('噪声强度', fontsize=12)
ax.set_ylabel('性能保持率 (%)', fontsize=12)
ax.set_title('噪声鲁棒性：性能保持率对比', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(noise_intensities)
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

# 添加数值标签
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}%',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, 3),
                   textcoords='offset points',
                   ha='center', va='bottom', fontsize=9)

# 右侧：比特扰动 vs 性能保持率
ax = axes[1]

bit_ratios = ['0%', '1%', '5%', '10%', '15%']
flip_retention = [100, 98.4, 96.1, 92.2, 88.0]
drop_retention = [100, 97.8, 94.7, 90.5, 85.9]

x = np.arange(len(bit_ratios))
width = 0.35

bars1 = ax.bar(x - width/2, flip_retention, width, label='比特翻转', color='#FF6B6B', alpha=0.8)
bars2 = ax.bar(x + width/2, drop_retention, width, label='比特丢失', color='#45B7D1', alpha=0.8)

ax.set_xlabel('比特扰动比例', fontsize=12)
ax.set_ylabel('性能保持率 (%)', fontsize=12)
ax.set_title('比特鲁棒性：性能保持率对比', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(bit_ratios)
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

# 添加数值标签
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}%',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, 3),
                   textcoords='offset points',
                   ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(f'{output_dir}/robustness_performance_decay.png', dpi=300, bbox_inches='tight')
plt.close()

print(f"✓ 已保存：robustness_performance_decay.png")

# ============================================
# 3. 生成实验配置模板
# ============================================

print("\n生成实验配置模板...")

config_content = '''"""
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
'''

with open('robustness_config.py', 'w', encoding='utf-8') as f:
    f.write(config_content)

print(f"✓ 已保存：robustness_config.py")

# ============================================
# 4. 生成实验执行脚本模板
# ============================================

print("\n生成实验执行脚本模板...")

runner_content = '''"""
鲁棒性漂移实验执行脚本

使用方法：
    python run_robustness_test.py --dataset MIR-Flickr25K --noise_type gaussian
    python run_robustness_test.py --dataset NUS-WIDE-TC10 --test_type bit
    python run_robustness_test.py --all  # 运行所有测试
"""

import numpy as np
import argparse
import sys
from robustness_config import *

# 导入模型和数据加载模块
sys.path.append('.')
from models.proposed_method import ProposedMethod
from utils.data_loader import load_dataset
from utils.evaluation import evaluate_map

class RobustnessDriftTester:
    """鲁棒性漂移测试器"""
    
    def __init__(self, dataset_name, model_config):
        """初始化测试器"""
        print(f"加载数据集：{dataset_name}")
        self.dataset_name = dataset_name
        
        # 加载数据
        self.test_img, self.test_txt, self.test_labels = load_dataset(
            dataset_name, split='test'
        )
        
        # 初始化模型
        self.model = ProposedMethod(
            img_dim=self.test_img.shape[1],
            txt_dim=self.test_txt.shape[1],
            hash_len=model_config['hash_len'],
            anchor_num=model_config['anchor_num'],
            contrastive_weight=model_config['contrastive_weight']
        )
        
        # 加载预训练权重
        self.load_pretrained_model()
        
        print(f"模型初始化完成")
    
    def load_pretrained_model(self):
        """加载预训练模型"""
        # TODO: 实现模型权重加载
        pass
    
    def add_gaussian_noise(self, feat, sigma):
        """添加高斯噪声"""
        noise = np.random.normal(0, sigma, feat.shape)
        return feat + noise
    
    def add_salt_pepper_noise(self, feat, ratio):
        """添加椒盐噪声"""
        noisy_feat = feat.copy()
        mask = np.random.random(feat.shape) < ratio
        noisy_feat[mask] = np.where(
            np.random.random(mask.shape) > 0.5,
            np.max(feat, axis=1, keepdims=True),
            np.min(feat, axis=1, keepdims=True)
        )
        return noisy_feat
    
    def feature_dropout(self, feat, ratio):
        """特征 dropout"""
        dropout_feat = feat.copy()
        mask = np.random.random(feat.shape) < ratio
        dropout_feat[mask] = 0
        return dropout_feat
    
    def bit_flip(self, hash_code, ratio):
        """比特翻转"""
        flipped_hash = hash_code.copy()
        mask = np.random.random(hash_code.shape) < ratio
        flipped_hash[mask] = 1 - flipped_hash[mask]
        return flipped_hash
    
    def bit_drop(self, hash_code, ratio):
        """比特丢失"""
        dropped_hash = hash_code.copy()
        mask = np.random.random(hash_code.shape) < ratio
        dropped_hash[mask] = 0
        return dropped_hash
    
    def evaluate_retrieval(self, query_hash, gallery_hash, gallery_labels):
        """评估检索性能"""
        # 计算汉明距离
        dists = np.sum(np.abs(query_hash[:, None] - gallery_hash), axis=2)
        
        # 计算 mAP
        mAP = self.compute_mAP(dists, gallery_labels)
        return mAP
    
    def compute_mAP(self, distances, labels):
        """计算 mAP"""
        # TODO: 实现 mAP 计算
        return 0.0
    
    def test_gaussian_noise_robustness(self):
        """测试高斯噪声鲁棒性"""
        print("\\n" + "="*60)
        print("高斯噪声鲁棒性测试")
        print("="*60)
        
        results = {'img': [], 'txt': [], 'both': []}
        
        for sigma in NOISE_LEVELS['gaussian']:
            print(f"\\n测试 σ={sigma}...")
            
            # 图像加噪
            noisy_img = self.add_gaussian_noise(self.test_img, sigma)
            img_hash, _ = self.model.generate_hash(noisy_img, self.test_txt)
            map_i2t = self.evaluate_retrieval(img_hash, img_hash, self.test_labels)
            results['img'].append(map_i2t)
            
            # 文本加噪
            noisy_txt = self.add_gaussian_noise(self.test_txt, sigma)
            _, txt_hash = self.model.generate_hash(self.test_img, noisy_txt)
            map_t2i = self.evaluate_retrieval(txt_hash, txt_hash, self.test_labels)
            results['txt'].append(map_t2i)
            
            # 双模态加噪
            img_hash, txt_hash = self.model.generate_hash(noisy_img, noisy_txt)
            map_both = (map_i2t + map_t2i) / 2
            results['both'].append(map_both)
            
            print(f"  I2T: {map_i2t:.4f}, T2I: {map_t2i:.4f}, Avg: {map_both:.4f}")
        
        return results
    
    def test_salt_pepper_robustness(self):
        """测试椒盐噪声鲁棒性"""
        print("\\n" + "="*60)
        print("椒盐噪声鲁棒性测试")
        print("="*60)
        
        results = []
        
        for ratio in NOISE_LEVELS['salt_pepper']:
            print(f"\\n测试 ratio={ratio}...")
            
            noisy_img = self.add_salt_pepper_noise(self.test_img, ratio)
            noisy_txt = self.add_salt_pepper_noise(self.test_txt, ratio)
            
            img_hash, txt_hash = self.model.generate_hash(noisy_img, noisy_txt)
            map_score = self.evaluate_retrieval(img_hash, txt_hash, self.test_labels)
            results.append(map_score)
            
            print(f"  mAP: {map_score:.4f}")
        
        return results
    
    def test_dropout_robustness(self):
        """测试特征丢失鲁棒性"""
        print("\\n" + "="*60)
        print("特征丢失鲁棒性测试")
        print("="*60)
        
        results = []
        
        for ratio in NOISE_LEVELS['dropout']:
            print(f"\\n测试 dropout ratio={ratio}...")
            
            dropout_img = self.feature_dropout(self.test_img, ratio)
            dropout_txt = self.feature_dropout(self.test_txt, ratio)
            
            img_hash, txt_hash = self.model.generate_hash(dropout_img, dropout_txt)
            map_score = self.evaluate_retrieval(img_hash, txt_hash, self.test_labels)
            results.append(map_score)
            
            print(f"  mAP: {map_score:.4f}")
        
        return results
    
    def test_bit_robustness(self):
        """测试比特鲁棒性"""
        print("\\n" + "="*60)
        print("比特鲁棒性测试")
        print("="*60)
        
        # 生成原始哈希
        img_hash, txt_hash = self.model.generate_hash(self.test_img, self.test_txt)
        baseline = self.evaluate_retrieval(img_hash, txt_hash, self.test_labels)
        print(f"基线 mAP: {baseline:.4f}")
        
        results = {'flip': [], 'drop': []}
        
        for ratio in BIT_LEVELS:
            print(f"\\n测试 ratio={ratio}...")
            
            # 比特翻转
            flipped_img = self.bit_flip(img_hash, ratio)
            flipped_txt = self.bit_flip(txt_hash, ratio)
            map_flip = self.evaluate_retrieval(flipped_img, flipped_txt, self.test_labels)
            results['flip'].append(map_flip)
            
            # 比特丢失
            dropped_img = self.bit_drop(img_hash, ratio)
            dropped_txt = self.bit_drop(txt_hash, ratio)
            map_drop = self.evaluate_retrieval(dropped_img, dropped_txt, self.test_labels)
            results['drop'].append(map_drop)
            
            print(f"  Flip: {map_flip:.4f}, Drop: {map_drop:.4f}")
        
        return {'baseline': baseline, **results}
    
    def run_all_tests(self):
        """运行所有测试"""
        print("\\n" + "="*60)
        print("开始鲁棒性漂移实验")
        print(f"数据集：{self.dataset_name}")
        print("="*60)
        
        all_results = {}
        
        # 1. 高斯噪声测试
        all_results['gaussian'] = self.test_gaussian_noise_robustness()
        
        # 2. 椒盐噪声测试
        all_results['salt_pepper'] = self.test_salt_pepper_robustness()
        
        # 3. 特征丢失测试
        all_results['dropout'] = self.test_dropout_robustness()
        
        # 4. 比特鲁棒性测试
        all_results['bit'] = self.test_bit_robustness()
        
        # 保存结果
        self.save_results(all_results)
        
        return all_results
    
    def save_results(self, results):
        """保存测试结果"""
        import json
        import os
        
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
        # 转换为可序列化格式
        serializable_results = {}
        for key, value in results.items():
            if isinstance(value, dict):
                serializable_results[key] = {
                    k: [float(v) if isinstance(v, (np.floating, float)) else v 
                        for v in value] if isinstance(value, list) else value
                    for k, value in value.items()
                }
            else:
                serializable_results[key] = [float(v) if isinstance(v, (np.floating, float)) else v 
                                             for v in value]
        
        output_file = f"{OUTPUT_DIR}/robustness_{self.dataset_name}.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(serializable_results, f, indent=2, ensure_ascii=False)
        
        print(f"\\n结果已保存至：{output_file}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='鲁棒性漂移实验')
    parser.add_argument('--dataset', type=str, default='MIR-Flickr25K',
                       help='测试数据集')
    parser.add_argument('--noise_type', type=str, default='all',
                       choices=['gaussian', 'salt_pepper', 'dropout', 'bit', 'all'],
                       help='噪声类型')
    parser.add_argument('--all', action='store_true',
                       help='运行所有测试')
    
    args = parser.parse_args()
    
    # 初始化测试器
    tester = RobustnessDriftTester(args.dataset, MODEL_CONFIG)
    
    # 运行测试
    if args.all or args.noise_type == 'all':
        tester.run_all_tests()
    elif args.noise_type == 'gaussian':
        tester.test_gaussian_noise_robustness()
    elif args.noise_type == 'salt_pepper':
        tester.test_salt_pepper_robustness()
    elif args.noise_type == 'dropout':
        tester.test_dropout_robustness()
    elif args.noise_type == 'bit':
        tester.test_bit_robustness()


if __name__ == '__main__':
    main()
'''

with open('run_robustness_test.py', 'w', encoding='utf-8') as f:
    f.write(runner_content)

print(f"✓ 已保存：run_robustness_test.py")

# ============================================
# 5. 输出实验准备总结
# ============================================

print("\n" + "=" * 60)
print("鲁棒性漂移实验准备完成")
print("=" * 60)

print("\n【已生成文件】")
print("1. robustness_config.py - 实验配置文件")
print("2. run_robustness_test.py - 实验执行脚本")
print("3. 示例图表：")
print("   - robustness_gaussian_noise.png")
print("   - robustness_bit_perturbation.png")
print("   - robustness_comprehensive_radar.png")
print("   - robustness_performance_decay.png")

print("\n【实验设计】")
print("1. 特征噪声鲁棒性")
print("   • 高斯噪声：σ = [0.01, 0.05, 0.1, 0.2]")
print("   • 椒盐噪声：ratio = [0.01, 0.05, 0.1]")
print("   • 特征丢失：dropout = [0.1, 0.2, 0.3]")
print("")
print("2. 哈希码扰动鲁棒性")
print("   • 比特翻转：ratio = [0.01, 0.05, 0.1, 0.15]")
print("   • 比特丢失：ratio = [0.01, 0.05, 0.1]")
print("")
print("3. 分布漂移鲁棒性（待实现）")
print("   • 类别分布不平衡")
print("   • 特征分布偏移")
print("   • 域间差距")

print("\n【使用方法】")
print("# 运行所有测试")
print("python run_robustness_test.py --dataset MIR-Flickr25K --all")
print("")
print("# 仅测试高斯噪声")
print("python run_robustness_test.py --dataset MIR-Flickr25K --noise_type gaussian")
print("")
print("# 仅测试比特鲁棒性")
print("python run_robustness_test.py --dataset NUS-WIDE-TC10 --noise_type bit")

print("\n【下一步】")
print("1. 完善 run_robustness_test.py 中的 TODO 部分")
print("2. 加载预训练模型权重")
print("3. 实现 mAP 计算函数")
print("4. 运行实验并分析结果")

print("\n" + "=" * 60)
