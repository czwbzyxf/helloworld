"""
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
        print("\n" + "="*60)
        print("高斯噪声鲁棒性测试")
        print("="*60)
        
        results = {'img': [], 'txt': [], 'both': []}
        
        for sigma in NOISE_LEVELS['gaussian']:
            print(f"\n测试 σ={sigma}...")
            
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
        print("\n" + "="*60)
        print("椒盐噪声鲁棒性测试")
        print("="*60)
        
        results = []
        
        for ratio in NOISE_LEVELS['salt_pepper']:
            print(f"\n测试 ratio={ratio}...")
            
            noisy_img = self.add_salt_pepper_noise(self.test_img, ratio)
            noisy_txt = self.add_salt_pepper_noise(self.test_txt, ratio)
            
            img_hash, txt_hash = self.model.generate_hash(noisy_img, noisy_txt)
            map_score = self.evaluate_retrieval(img_hash, txt_hash, self.test_labels)
            results.append(map_score)
            
            print(f"  mAP: {map_score:.4f}")
        
        return results
    
    def test_dropout_robustness(self):
        """测试特征丢失鲁棒性"""
        print("\n" + "="*60)
        print("特征丢失鲁棒性测试")
        print("="*60)
        
        results = []
        
        for ratio in NOISE_LEVELS['dropout']:
            print(f"\n测试 dropout ratio={ratio}...")
            
            dropout_img = self.feature_dropout(self.test_img, ratio)
            dropout_txt = self.feature_dropout(self.test_txt, ratio)
            
            img_hash, txt_hash = self.model.generate_hash(dropout_img, dropout_txt)
            map_score = self.evaluate_retrieval(img_hash, txt_hash, self.test_labels)
            results.append(map_score)
            
            print(f"  mAP: {map_score:.4f}")
        
        return results
    
    def test_bit_robustness(self):
        """测试比特鲁棒性"""
        print("\n" + "="*60)
        print("比特鲁棒性测试")
        print("="*60)
        
        # 生成原始哈希
        img_hash, txt_hash = self.model.generate_hash(self.test_img, self.test_txt)
        baseline = self.evaluate_retrieval(img_hash, txt_hash, self.test_labels)
        print(f"基线 mAP: {baseline:.4f}")
        
        results = {'flip': [], 'drop': []}
        
        for ratio in BIT_LEVELS:
            print(f"\n测试 ratio={ratio}...")
            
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
        print("\n" + "="*60)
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
        
        print(f"\n结果已保存至：{output_file}")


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
