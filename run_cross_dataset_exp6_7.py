"""
跨数据集泛化实验 - Exp-6 和 Exp-7
验证模型在不同数据集之间的泛化能力
# -*- coding: utf-8 -*-

实验设计:
- Exp-6: 在 MIR-Flickr25K 上训练，在 NUS-WIDE-TC10 上测试
- Exp-7: 在 NUS-WIDE-TC10 上训练，在 MIR-Flickr25K 上测试
- 对比方法：Baseline vs V2 Full
- 运行次数：5 次独立运行
"""
import numpy as np
import os
import time
import warnings
import sys
from datetime import datetime

# 设置控制台编码和日志
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer)
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer)

warnings.filterwarnings("ignore")
sys.path.insert(0, '1_model')

from proposed_method import ProposedMethod, calc_mAP

ROOT_PATH = "D:/OCMH_Semi_Supervise"

# 设置日志文件
log_file = os.path.join(ROOT_PATH, 'cross_dataset_experiment.log')
log_handle = open(log_file, 'w', encoding='utf-8')

def log_message(msg):
    """记录日志到文件和控制台"""
    print(msg)
    log_handle.write(msg + '\n')
    log_handle.flush()

# ============================================================================
# 实验配置
# ============================================================================

CROSS_DATASET_CONFIG = {
    'Exp-6': {
        'name': 'MIR-Flickr25K → NUS-WIDE-TC10',
        'train_dataset': 'mirflickr25k',
        'test_dataset': 'nuswide_tc10',
    },
    'Exp-7': {
        'name': 'NUS-WIDE-TC10 → MIR-Flickr25K',
        'train_dataset': 'nuswide_tc10',
        'test_dataset': 'mirflickr25k',
    }
}

METHODS = {
    'Baseline': {
        'enable_innovation1': False,
        'enable_innovation2': False,
        'enable_innovation3': False,
    },
    'V2_Full': {
        'enable_innovation1': True,
        'enable_innovation2': True,
        'enable_innovation3': True,
    }
}

# 超参数
HASH_LENGTH = 64
NUM_RUNS = 5
ANCHOR_NUM = 50

# 创建结果目录
results_dir = os.path.join(ROOT_PATH, 'results', 'cross_dataset')
os.makedirs(results_dir, exist_ok=True)

print("="*80)
log_message("跨数据集泛化实验 - Exp-6 和 Exp-7")
log_message("="*80)
log_message(f"开始时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
log_message(f"结果目录：{results_dir}")
log_message("="*80)

# ============================================================================
# 数据加载函数
# ============================================================================

def load_dataset(dataset_name):
    """
    加载数据集
    """
    if dataset_name == "nuswide":
        ds_path = os.path.join(ROOT_PATH, "dataset", "nuswide_tc10")
    else:
        ds_path = os.path.join(ROOT_PATH, "dataset", dataset_name)
    
    split_data = np.load(os.path.join(ds_path, "dataset_split.npz"), allow_pickle=True)
    
    query_data = split_data["query"].item()
    init_train_data = split_data["init_train"].item()
    stream_batches = split_data["stream_batches"].tolist()
    
    # 加载 10% 标记率的掩码
    label_split_data = np.load(os.path.join(ds_path, "label_split.npz"), allow_pickle=True)
    init_train_mask = label_split_data["rate_10%"].item()["init_train_mask"]
    stream_masks = label_split_data["rate_10%"].item()["stream_masks"]
    
    return query_data, init_train_data, stream_batches, init_train_mask, stream_masks

# ============================================================================
# 实验执行函数
# ============================================================================

def run_single_experiment(train_dataset, test_dataset, method_name, method_config, run_idx, hash_len=HASH_LENGTH, anchor_num=ANCHOR_NUM):
    """
    运行单个跨数据集实验
    """
    print(f"\n[{method_name}] Run {run_idx}/{NUM_RUNS}: {train_dataset} → {test_dataset}")
    
    start_time = time.time()
    
    try:
        # 加载训练数据集
        train_query, train_init, train_stream, train_mask, train_stream_masks = load_dataset(train_dataset)
        
        # 加载测试数据集
        test_query, test_init, test_stream, test_mask, test_stream_masks = load_dataset(test_dataset)
        
        # 检查特征维度
        train_img_dim = train_init["img_feat"].shape[1]
        train_txt_dim = train_init["txt_feat"].shape[1]
        test_img_dim = test_init["img_feat"].shape[1]
        test_txt_dim = test_init["txt_feat"].shape[1]
        
        # 确定目标维度（取较小的维度）
        target_img_dim = min(train_img_dim, test_img_dim)
        target_txt_dim = min(train_txt_dim, test_txt_dim)
        
        # 模型初始化
        model = ProposedMethod(
            img_dim=target_img_dim,
            txt_dim=target_txt_dim,
            hash_len=hash_len,
            **method_config
        )
        
        # 特征维度转换
        from sklearn.decomposition import PCA
        
        # 转换训练数据到目标维度
        if train_img_dim != target_img_dim:
            pca_img = PCA(n_components=target_img_dim)
            train_init_img = pca_img.fit_transform(train_init["img_feat"])
            train_query_img = pca_img.transform(train_query["img_feat"])
        else:
            pca_img = None
            train_init_img = train_init["img_feat"]
            train_query_img = train_query["img_feat"]
        
        if train_txt_dim != target_txt_dim:
            pca_txt = PCA(n_components=target_txt_dim)
            train_init_txt = pca_txt.fit_transform(train_init["txt_feat"])
            train_query_txt = pca_txt.transform(train_query["txt_feat"])
        else:
            pca_txt = None
            train_init_txt = train_init["txt_feat"]
            train_query_txt = train_query["txt_feat"]
        
        # 限制训练数据量
        max_train_samples = 1000
        if len(train_init_img) > max_train_samples:
            train_init_img = train_init_img[:max_train_samples]
            train_init_txt = train_init_txt[:max_train_samples]
            train_init_labels = train_init["labels"][:max_train_samples]
        else:
            train_init_labels = train_init["labels"]
        
        # 初始训练
        model.init_train(
            init_img=train_init_img,
            init_txt=train_init_txt,
            init_label=train_init_labels,
            anchor_num=anchor_num
        )
        
        # 在训练数据集上测试
        train_query_img_hash, train_query_txt_hash = model.generate_hash(
            train_query_img[:200] if len(train_query_img) > 200 else train_query_img,
            train_query_txt[:200] if len(train_query_txt) > 200 else train_query_txt
        )
        train_database_img_hash, train_database_txt_hash = model.generate_hash(
            train_init_img, train_init_txt
        )
        
        train_i2t_map = calc_mAP(
            train_query_img_hash, 
            train_query_labels[:200] if len(train_query_labels) > 200 else train_query_labels,
            train_database_txt_hash, 
            train_init_labels
        )
        train_t2i_map = calc_mAP(
            train_query_txt_hash,
            train_query_labels[:200] if len(train_query_labels) > 200 else train_query_labels,
            train_database_img_hash,
            train_init_labels
        )
        
        # 转换测试数据到目标维度
        if pca_img is not None:
            test_query_img = pca_img.transform(
                test_query["img_feat"][:200] if len(test_query["img_feat"]) > 200 else test_query["img_feat"]
            )
            test_init_img = pca_img.transform(
                test_init["img_feat"][:1000] if len(test_init["img_feat"]) > 1000 else test_init["img_feat"]
            )
        else:
            test_query_img = test_query["img_feat"][:200] if len(test_query["img_feat"]) > 200 else test_query["img_feat"]
            test_init_img = test_init["img_feat"][:1000] if len(test_init["img_feat"]) > 1000 else test_init["img_feat"]
        
        if pca_txt is not None:
            test_query_txt = pca_txt.transform(
                test_query["txt_feat"][:200] if len(test_query["txt_feat"]) > 200 else test_query["txt_feat"]
            )
            test_init_txt = pca_txt.transform(
                test_init["txt_feat"][:1000] if len(test_init["txt_feat"]) > 1000 else test_init["txt_feat"]
            )
        else:
            test_query_txt = test_query["txt_feat"][:200] if len(test_query["txt_feat"]) > 200 else test_query["txt_feat"]
            test_init_txt = test_init["txt_feat"][:1000] if len(test_init["txt_feat"]) > 1000 else test_init["txt_feat"]
        
        test_query_labels = test_query["labels"][:200] if len(test_query["labels"]) > 200 else test_query["labels"]
        test_init_labels = test_init["labels"][:1000] if len(test_init["labels"]) > 1000 else test_init["labels"]
        
        # 在测试数据集上测试（未适应）
        test_query_img_hash, test_query_txt_hash = model.generate_hash(test_query_img, test_query_txt)
        test_database_img_hash, test_database_txt_hash = model.generate_hash(test_init_img, test_init_txt)
        
        test_i2t_map = calc_mAP(test_query_img_hash, test_query_labels, test_database_txt_hash, test_init_labels)
        test_t2i_map = calc_mAP(test_query_txt_hash, test_query_labels, test_database_img_hash, test_init_labels)
        
        training_time = time.time() - start_time
        
        result = {
            'train_dataset': train_dataset,
            'test_dataset': test_dataset,
            'method': method_name,
            'run': run_idx,
            'train_i2t': train_i2t_map,
            'train_t2i': train_t2i_map,
            'train_avg': (train_i2t_map + train_t2i_map) / 2,
            'test_i2t': test_i2t_map,
            'test_t2i': test_t2i_map,
            'test_avg': (test_i2t_map + test_t2i_map) / 2,
            'training_time': training_time,
            'success': True
        }
        
        print(f"  ✓ 训练集：I2T={train_i2t_map:.4f}, T2I={train_t2i_map:.4f}")
        print(f"  ✓ 测试集：I2T={test_i2t_map:.4f}, T2I={test_t2i_map:.4f}, 时间={training_time:.1f}s")
        
        return result
        
    except Exception as e:
        print(f"  ✗ 实验失败：{str(e)}")
        import traceback
        traceback.print_exc()
        return {
            'train_dataset': train_dataset,
            'test_dataset': test_dataset,
            'method': method_name,
            'run': run_idx,
            'train_i2t': 0.0,
            'train_t2i': 0.0,
            'train_avg': 0.0,
            'test_i2t': 0.0,
            'test_t2i': 0.0,
            'test_avg': 0.0,
            'training_time': time.time() - start_time,
            'success': False,
            'error': str(e)
        }

# ============================================================================
# 主实验流程
# ============================================================================

def main():
    """主实验流程"""
    
    all_results = {}
    
    # 遍历所有实验配置
    for exp_id, config in CROSS_DATASET_CONFIG.items():
        print(f"\n{'='*80}")
        print(f"开始实验：{config['name']} ({exp_id})")
        print(f"{'='*80}")
        
        train_dataset = config['train_dataset']
        test_dataset = config['test_dataset']
        
        all_results[exp_id] = {
            'config': config,
            'results': {}
        }
        
        # 遍历所有方法
        for method_name, method_config in METHODS.items():
            print(f"\n  方法：{method_name}")
            print(f"  {'-'*60}")
            
            method_results = []
            
            # 运行多次独立实验
            for run_idx in range(1, NUM_RUNS + 1):
                result = run_single_experiment(
                    train_dataset, test_dataset,
                    method_name, method_config, run_idx
                )
                method_results.append(result)
            
            # 计算统计信息
            test_avgs = [r['test_avg'] for r in method_results if r['success']]
            times = [r['training_time'] for r in method_results if r['success']]
            
            if test_avgs:
                stats = {
                    'test_avg_mean': np.mean(test_avgs),
                    'test_avg_std': np.std(test_avgs),
                    'test_i2t_mean': np.mean([r['test_i2t'] for r in method_results if r['success']]),
                    'test_t2i_mean': np.mean([r['test_t2i'] for r in method_results if r['success']]),
                    'time_mean': np.mean(times),
                    'time_std': np.std(times),
                    'runs': method_results
                }
            else:
                stats = {
                    'test_avg_mean': 0.0,
                    'test_avg_std': 0.0,
                    'test_i2t_mean': 0.0,
                    'test_t2i_mean': 0.0,
                    'time_mean': 0.0,
                    'time_std': 0.0,
                    'runs': method_results
                }
            
            all_results[exp_id]['results'][method_name] = stats
            
            print(f"\n  {method_name} 统计结果:")
            print(f"    测试集 mAP: {stats['test_avg_mean']:.4f} ± {stats['test_avg_std']:.4f}")
            print(f"    I2T: {stats['test_i2t_mean']:.4f}, T2I: {stats['test_t2i_mean']:.4f}")
            print(f"    时间：{stats['time_mean']:.1f} ± {stats['time_std']:.1f} 秒")
        
        # 保存该实验的汇总结果
        np.save(
            os.path.join(results_dir, f'{exp_id}_summary.npy'),
            all_results[exp_id],
            allow_pickle=True
        )
        print(f"\n  ✓ {exp_id} 实验完成，结果已保存")
    
    # 保存所有结果
    np.save(
        os.path.join(results_dir, 'cross_dataset_summary.npy'),
        all_results,
        allow_pickle=True
    )
    
    print(f"\n{'='*80}")
    print("跨数据集泛化实验全部完成！")
    print(f"{'='*80}")
    print(f"完成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"总实验数：{len(CROSS_DATASET_CONFIG) * len(METHODS) * NUM_RUNS}")
    print(f"结果保存：{results_dir}/cross_dataset_summary.npy")
    print(f"{'='*80}")
    
    return all_results

if __name__ == '__main__':
    results = main()
