"""
V2 增强版消融实验脚本 - 简化版本
直接调用模型的 init_train 和 online_update 方法
"""
import numpy as np
import os
import time
from datetime import datetime

# 添加模型路径
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '1_model'))
from proposed_method_v2_enhanced import ProposedMethodV2Enhanced
from utils import calc_mAP, discrete_hash

# 数据集配置
DATASETS = ['coco', 'mirflickr25k', 'nuswide_tc10', 'wikipedia']

# 变体配置
VARIANTS = {
    'Variant_0_Baseline': {
        'enable_innovation1': False,
        'enable_innovation2': False,
        'enable_innovation3': False,
        'enable_innovation4': False,
        'enable_innovation5': False,
        'enable_innovation6': False,
        'description': '基础 V2 模型'
    },
    'Variant_1_Attention': {
        'enable_innovation1': True,
        'enable_innovation2': False,
        'enable_innovation3': False,
        'enable_innovation4': False,
        'enable_innovation5': False,
        'enable_innovation6': False,
        'description': '+注意力机制'
    },
    'Variant_2_Distillation': {
        'enable_innovation1': True,
        'enable_innovation2': True,
        'enable_innovation3': False,
        'enable_innovation4': False,
        'enable_innovation5': False,
        'enable_innovation6': False,
        'description': '+知识蒸馏'
    },
    'Variant_3_DualConstraint': {
        'enable_innovation1': True,
        'enable_innovation2': True,
        'enable_innovation3': True,
        'enable_innovation4': False,
        'enable_innovation5': False,
        'enable_innovation6': False,
        'description': '+对偶约束'
    },
    'Variant_4_Fusion': {
        'enable_innovation1': True,
        'enable_innovation2': True,
        'enable_innovation3': True,
        'enable_innovation4': False,
        'enable_innovation5': True,
        'enable_innovation6': False,
        'description': '+特征融合'
    },
    'Variant_5_DynamicAnchor': {
        'enable_innovation1': True,
        'enable_innovation2': True,
        'enable_innovation3': True,
        'enable_innovation4': False,
        'enable_innovation5': True,
        'enable_innovation6': True,
        'description': '+动态锚点'
    },
    'Variant_6_Full_V2Enhanced': {
        'enable_innovation1': True,
        'enable_innovation2': True,
        'enable_innovation3': True,
        'enable_innovation4': True,
        'enable_innovation5': True,
        'enable_innovation6': True,
        'description': '+Xavier 初始化 (完整版)'
    }
}

def run_single_variant(variant_name, variant_config, dataset_name):
    """运行单个变体的消融实验"""
    print(f"\n{'='*80}")
    print(f"运行：{variant_name} on {dataset_name}")
    print(f"{'='*80}")
    print(f"配置：{variant_config['description']}")
    
    # 数据集路径
    if dataset_name == 'coco':
        dataset_path = 'datasets/COCO/processed'
        img_dim, txt_dim, label_dim = 2048, 1000, 80
    elif dataset_name == 'mirflickr25k':
        dataset_path = 'datasets/MIRFLICKR25K/processed'
        img_dim, txt_dim, label_dim = 2048, 1000, 24
    elif dataset_name == 'nuswide_tc10':
        dataset_path = 'datasets/NUS-WIDE/processed'
        img_dim, txt_dim, label_dim = 2048, 1000, 10
    elif dataset_name == 'wikipedia':
        dataset_path = 'datasets/WIKI/processed'
        img_dim, txt_dim, label_dim = 2048, 10, 10
    
    # 检查数据集
    if not os.path.exists(os.path.join(dataset_path, 'dataset_split.npz')):
        print(f"✗ 数据集不存在：{dataset_path}")
        return None
    
    # 加载数据
    print(f"加载数据集：{dataset_path}")
    data = np.load(os.path.join(dataset_path, 'dataset_split.npz'), allow_pickle=True)
    label_data = np.load(os.path.join(dataset_path, 'label_split.npz'), allow_pickle=True)
    
    query = data['query'].item()
    init_train = data['init_train'].item()
    stream_batches = data['stream_batches']
    
    label_dict = label_data['rate_10%'].item()
    init_train_mask = label_dict['init_train_mask']
    stream_masks = label_dict['stream_masks']
    
    # 创建模型
    model = ProposedMethodV2Enhanced(
        img_dim=img_dim,
        txt_dim=txt_dim,
        hash_len=64,
        lr=0.01,
        lambda_reg=0.001,
        anchor_num=50,
        T_l=50,
        T_u=500,
        tau=0.6,
        dual_weight=0.15,
        enable_innovation1=variant_config['enable_innovation1'],
        enable_innovation2=variant_config['enable_innovation2'],
        enable_innovation3=variant_config['enable_innovation3'],
        enable_innovation4=variant_config['enable_innovation4'],
        enable_innovation5=variant_config['enable_innovation5'],
        enable_innovation6=variant_config['enable_innovation6'],
        use_adam=True,
        use_memory_optimization=True,
        batch_size=32
    )
    
    # 开始实验
    start_time = time.time()
    
    # 初始训练
    print("开始初始训练...")
    model.init_train(init_train['img_feat'], init_train['txt_feat'], init_train['labels'])
    
    # 在线更新
    print("开始在线更新...")
    n_batches = len(stream_batches)
    for batch_idx in range(n_batches):
        batch = stream_batches[batch_idx]
        batch_mask = stream_masks[batch_idx]
        
        model.online_update(
            batch['img_feat'],
            batch['txt_feat'],
            batch['labels'],
            batch_mask
        )
        
        if (batch_idx + 1) % 50 == 0 or batch_idx == n_batches - 1:
            # 生成哈希码
            query_img_hash = discrete_hash(query['img_feat'], model.W_img)
            query_txt_hash = discrete_hash(query['txt_feat'], model.W_txt)
            db_img_hash = discrete_hash(init_train['img_feat'], model.W_img)
            db_txt_hash = discrete_hash(init_train['txt_feat'], model.W_txt)
            
            # 计算 mAP
            i2t_map = calc_mAP(query_txt_hash, query['labels'], db_img_hash, init_train['labels'], top_k=50)
            t2i_map = calc_mAP(query_img_hash, query['labels'], db_txt_hash, init_train['labels'], top_k=50)
            print(f"批次 {batch_idx + 1}: I2T={i2t_map:.4f}, T2I={t2i_map:.4f}")
    
    # 最终评估
    total_time = time.time() - start_time
    
    # 生成哈希码
    query_img_hash = discrete_hash(query['img_feat'], model.W_img)
    query_txt_hash = discrete_hash(query['txt_feat'], model.W_txt)
    db_img_hash = discrete_hash(init_train['img_feat'], model.W_img)
    db_txt_hash = discrete_hash(init_train['txt_feat'], model.W_txt)
    
    # 计算 mAP
    i2t_map = calc_mAP(query_txt_hash, query['labels'], db_img_hash, init_train['labels'], top_k=50)
    t2i_map = calc_mAP(query_img_hash, query['labels'], db_txt_hash, init_train['labels'], top_k=50)
    avg_map = (i2t_map + t2i_map) / 2
    
    print(f"\n✓ {variant_name} on {dataset_name} 完成:")
    print(f"  I2T mAP: {i2t_map:.4f}")
    print(f"  T2I mAP: {t2i_map:.4f}")
    print(f"  Avg mAP: {avg_map:.4f}")
    print(f"  时间：{total_time:.2f}s")
    
    # 保存结果
    results = {
        'variant': variant_name,
        'dataset': dataset_name,
        'i2t_map': i2t_map,
        't2i_map': t2i_map,
        'avg_map': avg_map,
        'total_time': total_time,
        'peak_memory': 0,  # 简化版本不统计内存
        'avg_update_time': total_time / n_batches * 1000,
        'config': variant_config['description']
    }
    
    return results

def main():
    """主函数"""
    print("="*80)
    print("V2 增强版消融实验")
    print("="*80)
    print(f"开始时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 创建结果目录
    results_dir = "results/ablation"
    os.makedirs(results_dir, exist_ok=True)
    
    # 存储所有结果
    all_results = {}
    
    # 遍历所有数据集和变体
    for dataset_name in DATASETS:
        all_results[dataset_name] = {}
        
        for variant_name, variant_config in VARIANTS.items():
            # 运行变体实验
            results = run_single_variant(variant_name, variant_config, dataset_name)
            
            if results:
                all_results[dataset_name][variant_name] = results
                
                # 保存结果
                result_file = os.path.join(results_dir, f"ablation_{variant_name}_{dataset_name}.npy")
                np.save(result_file, results)
                print(f"  结果已保存：{result_file}")
    
    # 生成消融实验总结
    print("\n" + "="*80)
    print("消融实验总结")
    print("="*80)
    
    # 打印汇总表
    print("\n消融实验结果汇总表 (Avg mAP)")
    print("="*120)
    
    header = f"{'数据集':<20}"
    for variant_name in VARIANTS.keys():
        short_name = variant_name.replace('Variant_', '').replace('_', ' ')
        header += f"{short_name:<15}"
    print(header)
    print("-"*120)
    
    for dataset_name in DATASETS:
        if dataset_name in all_results:
            row = f"{dataset_name:<20}"
            for variant_name in VARIANTS.keys():
                if variant_name in all_results[dataset_name]:
                    avg_map = all_results[dataset_name][variant_name]['avg_map']
                    row += f"{avg_map:<15.4f}"
                else:
                    row += f"{'-':<15}"
            print(row)
    
    print("="*120)
    
    # 保存汇总结果
    summary_file = os.path.join(results_dir, 'ablation_summary.npy')
    np.save(summary_file, all_results)
    print(f"\n汇总结果已保存：{summary_file}")
    
    print(f"\n完成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)

if __name__ == '__main__':
    main()
