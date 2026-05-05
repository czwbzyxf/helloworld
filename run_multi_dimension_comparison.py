"""
V2 增强版 - 多维度性能对比实验
评估指标：mAP@K, Precision@K, Recall@K, F1-Score, NDCG
效率指标：训练时间、推理时间、内存占用
"""
import numpy as np
import os
import time
import psutil
from datetime import datetime

# 添加模型路径
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '1_model'))
from proposed_method_v2_enhanced import ProposedMethodV2Enhanced
from utils import calc_mAP, discrete_hash

# 实验配置
DATASETS = ['coco', 'mirflickr25k']
METHODS = {
    'Baseline': {
        'enable_innovation1': False,
        'enable_innovation2': False,
        'enable_innovation3': False,
        'enable_innovation4': False,
        'enable_innovation5': False,
        'enable_innovation6': False,
    },
    'V2_Full': {
        'enable_innovation1': True,
        'enable_innovation2': True,
        'enable_innovation3': True,
        'enable_innovation4': True,
        'enable_innovation5': True,
        'enable_innovation6': True,
    },
    'V2_Fusion': {
        'enable_innovation1': False,
        'enable_innovation2': False,
        'enable_innovation3': False,
        'enable_innovation4': False,
        'enable_innovation5': True,
        'enable_innovation6': False,
    }
}
HASH_LENGTH = 64
NUM_RUNS = 5
K_VALUES = [10, 20, 50, 100]

def get_memory_usage():
    """获取当前内存使用（MB）"""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024

def calc_precision(query_hash, query_labels, db_hash, db_labels, top_k=50):
    """计算 Precision@K"""
    # 计算哈希距离
    dist = np.dot(query_hash, db_hash.T)
    # 获取 top_k 索引
    top_k_indices = np.argsort(-dist, axis=1)[:, :top_k]
    
    precisions = []
    for i, indices in enumerate(top_k_indices):
        query_label = query_labels[i]
        db_labels_topk = db_labels[indices]
        # 计算相关样本数
        relevant = np.sum(np.all(db_labels_topk == query_label, axis=1))
        precision = relevant / top_k
        precisions.append(precision)
    
    return np.mean(precisions)

def calc_recall(query_hash, query_labels, db_hash, db_labels, top_k=50):
    """计算 Recall@K"""
    dist = np.dot(query_hash, db_hash.T)
    top_k_indices = np.argsort(-dist, axis=1)[:, :top_k]
    
    recalls = []
    for i, indices in enumerate(top_k_indices):
        query_label = query_labels[i]
        db_labels_topk = db_labels[indices]
        
        # 数据库中总相关样本数
        total_relevant = np.sum(np.all(db_labels == query_label, axis=1))
        # 检索到的相关样本数
        retrieved_relevant = np.sum(np.all(db_labels_topk == query_label, axis=1))
        
        recall = retrieved_relevant / max(total_relevant, 1)
        recalls.append(recall)
    
    return np.mean(recalls)

def calc_f1_score(precision, recall):
    """计算 F1-Score"""
    if precision + recall == 0:
        return 0
    return 2 * (precision * recall) / (precision + recall)

def calc_ndcg(query_hash, query_labels, db_hash, db_labels, top_k=50):
    """计算 NDCG@K"""
    dist = np.dot(query_hash, db_hash.T)
    top_k_indices = np.argsort(-dist, axis=1)[:, :top_k]
    
    ndcgs = []
    for i, indices in enumerate(top_k_indices):
        query_label = query_labels[i]
        db_labels_topk = db_labels[indices]
        
        # 计算相关性（0 或 1）
        relevances = np.array([np.all(db_labels_topk[j] == query_label) for j in range(top_k)]).astype(float)
        
        # DCG
        discounts = np.log2(np.arange(2, top_k + 2))
        dcg = np.sum(relevances / discounts)
        
        # 理想 DCG
        ideal_relevances = np.sort(relevances)[::-1]
        idcg = np.sum(ideal_relevances / discounts)
        
        if idcg == 0:
            ndcg = 0
        else:
            ndcg = dcg / idcg
        
        ndcgs.append(ndcg)
    
    return np.mean(ndcgs)

def run_multi_dimension_evaluation(method_name, method_config, dataset_name, seed):
    """运行多维度性能评估"""
    np.random.seed(seed)
    
    print(f"\n{'='*80}")
    print(f"运行：{method_name} on {dataset_name} (Seed: {seed})")
    print(f"{'='*80}")
    
    # 数据集配置
    if dataset_name == 'coco':
        dataset_path = 'datasets/COCO/processed'
        img_dim, txt_dim, label_dim = 2048, 1000, 80
    elif dataset_name == 'mirflickr25k':
        dataset_path = 'datasets/MIRFLICKR25K/processed'
        img_dim, txt_dim, label_dim = 2048, 1000, 24
    
    # 加载数据
    data = np.load(os.path.join(dataset_path, 'dataset_split.npz'), allow_pickle=True)
    label_data = np.load(os.path.join(dataset_path, 'label_split.npz'), allow_pickle=True)
    
    query = data['query'].item()
    init_train = data['init_train'].item()
    stream_batches = data['stream_batches']
    
    label_dict = label_data['rate_10%'].item()
    stream_masks = label_dict['stream_masks']
    
    # 创建模型
    model = ProposedMethodV2Enhanced(
        img_dim=img_dim,
        txt_dim=txt_dim,
        hash_len=HASH_LENGTH,
        lr=0.01,
        lambda_reg=0.001,
        anchor_num=50,
        T_l=50,
        T_u=500,
        tau=0.6,
        dual_weight=0.15,
        **method_config,
        use_adam=True,
        use_memory_optimization=True,
        batch_size=32
    )
    
    # 记录内存
    initial_memory = get_memory_usage()
    
    # 开始实验
    start_time = time.time()
    
    # 初始训练
    print("开始初始训练...")
    train_start = time.time()
    model.init_train(init_train['img_feat'], init_train['txt_feat'], init_train['labels'])
    init_train_time = time.time() - train_start
    
    # 在线更新
    print("开始在线更新...")
    n_batches = len(stream_batches)
    batch_times = []
    
    for batch_idx in range(n_batches):
        batch = stream_batches[batch_idx]
        batch_mask = stream_masks[batch_idx]
        
        batch_start = time.time()
        model.online_update(
            batch['img_feat'],
            batch['txt_feat'],
            batch['labels'],
            batch_mask
        )
        batch_time = (time.time() - batch_start) * 1000  # 毫秒
        batch_times.append(batch_time)
        
        if (batch_idx + 1) % 50 == 0 or batch_idx == n_batches - 1:
            print(f"批次 {batch_idx + 1}/{n_batches}")
    
    total_train_time = time.time() - start_time
    
    # 推理时间测试
    print("测试推理时间...")
    infer_start = time.time()
    query_img_hash = discrete_hash(query['img_feat'], model.W_img)
    query_txt_hash = discrete_hash(query['txt_feat'], model.W_txt)
    db_img_hash = discrete_hash(init_train['img_feat'], model.W_img)
    db_txt_hash = discrete_hash(init_train['txt_feat'], model.W_txt)
    infer_time = time.time() - infer_start
    
    # 峰值内存
    peak_memory = get_memory_usage() - initial_memory
    
    # 多维度评估
    print("计算多维度指标...")
    metrics = {}
    
    # mAP@K
    for k in K_VALUES:
        i2t_map = calc_mAP(query_txt_hash, query['labels'], db_img_hash, init_train['labels'], top_k=k)
        t2i_map = calc_mAP(query_img_hash, query['labels'], db_txt_hash, init_train['labels'], top_k=k)
        metrics[f'map_{k}_i2t'] = i2t_map
        metrics[f'map_{k}_t2i'] = t2i_map
        metrics[f'map_{k}_avg'] = (i2t_map + t2i_map) / 2
    
    # Precision@50
    prec_i2t = calc_precision(query_txt_hash, query['labels'], db_img_hash, init_train['labels'], top_k=50)
    prec_t2i = calc_precision(query_img_hash, query['labels'], db_txt_hash, init_train['labels'], top_k=50)
    metrics['precision_50_i2t'] = prec_i2t
    metrics['precision_50_t2i'] = prec_t2i
    metrics['precision_50_avg'] = (prec_i2t + prec_t2i) / 2
    
    # Recall@50
    rec_i2t = calc_recall(query_txt_hash, query['labels'], db_img_hash, init_train['labels'], top_k=50)
    rec_t2i = calc_recall(query_img_hash, query['labels'], db_txt_hash, init_train['labels'], top_k=50)
    metrics['recall_50_i2t'] = rec_i2t
    metrics['recall_50_t2i'] = rec_t2i
    metrics['recall_50_avg'] = (rec_i2t + rec_t2i) / 2
    
    # F1-Score@50
    metrics['f1_50_i2t'] = calc_f1_score(prec_i2t, rec_i2t)
    metrics['f1_50_t2i'] = calc_f1_score(prec_t2i, rec_t2i)
    metrics['f1_50_avg'] = (metrics['f1_50_i2t'] + metrics['f1_50_t2i']) / 2
    
    # NDCG@50
    ndcg_i2t = calc_ndcg(query_txt_hash, query['labels'], db_img_hash, init_train['labels'], top_k=50)
    ndcg_t2i = calc_ndcg(query_img_hash, query['labels'], db_txt_hash, init_train['labels'], top_k=50)
    metrics['ndcg_50_i2t'] = ndcg_i2t
    metrics['ndcg_50_t2i'] = ndcg_t2i
    metrics['ndcg_50_avg'] = (ndcg_i2t + ndcg_t2i) / 2
    
    # 效率指标
    metrics['init_train_time'] = init_train_time
    metrics['avg_batch_time'] = np.mean(batch_times)
    metrics['total_train_time'] = total_train_time
    metrics['infer_time'] = infer_time
    metrics['peak_memory'] = peak_memory
    
    # 保存结果
    results = {
        'method': method_name,
        'dataset': dataset_name,
        'seed': seed,
        'hash_length': HASH_LENGTH,
        'retrieval_metrics': metrics,
        'efficiency_metrics': {
            'init_train_time': init_train_time,
            'avg_batch_time': np.mean(batch_times),
            'total_train_time': total_train_time,
            'infer_time': infer_time,
            'peak_memory': peak_memory,
        },
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }
    
    print(f"\n✓ {method_name} on {dataset_name} (Seed {seed}) 完成:")
    print(f"  mAP@50: {metrics['map_50_avg']:.4f}")
    print(f"  Precision@50: {metrics['precision_50_avg']:.4f}")
    print(f"  Recall@50: {metrics['recall_50_avg']:.4f}")
    print(f"  F1-Score@50: {metrics['f1_50_avg']:.4f}")
    print(f"  训练时间：{total_train_time:.2f}s")
    print(f"  内存：{peak_memory:.1f}MB")
    
    return results

def main():
    """主函数"""
    print("="*80)
    print("V2 增强版 - 多维度性能对比实验")
    print("="*80)
    print(f"开始时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"方法数：{len(METHODS)}")
    print(f"数据集数：{len(DATASETS)}")
    print(f"运行次数：{NUM_RUNS}")
    print(f"总实验数：{len(METHODS) * len(DATASETS) * NUM_RUNS}")
    print("="*80)
    
    # 创建结果目录
    results_dir = "results/multi_dimension"
    os.makedirs(results_dir, exist_ok=True)
    
    # 存储所有结果
    all_results = {}
    
    total_experiments = len(METHODS) * len(DATASETS) * NUM_RUNS
    current_experiment = 0
    
    for dataset in DATASETS:
        all_results[dataset] = {}
        
        for method_name, method_config in METHODS.items():
            method_runs = []
            
            for seed in range(NUM_RUNS):
                current_experiment += 1
                print(f"\n[{current_experiment}/{total_experiments}] 运行 {method_name} - Seed {seed}")
                
                # 运行实验
                results = run_multi_dimension_evaluation(method_name, method_config, dataset, seed)
                
                if results:
                    method_runs.append(results)
                    
                    # 保存单次结果
                    result_file = os.path.join(
                        results_dir,
                        f"multi_{method_name}_{dataset}_seed{seed}.npy"
                    )
                    np.save(result_file, results)
            
            # 计算统计
            if method_runs:
                # 提取指标
                map_50_values = [r['retrieval_metrics']['map_50_avg'] for r in method_runs]
                prec_values = [r['retrieval_metrics']['precision_50_avg'] for r in method_runs]
                rec_values = [r['retrieval_metrics']['recall_50_avg'] for r in method_runs]
                f1_values = [r['retrieval_metrics']['f1_50_avg'] for r in method_runs]
                time_values = [r['efficiency_metrics']['total_train_time'] for r in method_runs]
                
                all_results[dataset][method_name] = {
                    'runs': method_runs,
                    'statistics': {
                        'map_50': {
                            'mean': np.mean(map_50_values),
                            'std': np.std(map_50_values),
                        },
                        'precision_50': {
                            'mean': np.mean(prec_values),
                            'std': np.std(prec_values),
                        },
                        'recall_50': {
                            'mean': np.mean(rec_values),
                            'std': np.std(rec_values),
                        },
                        'f1_50': {
                            'mean': np.mean(f1_values),
                            'std': np.std(f1_values),
                        },
                        'train_time': {
                            'mean': np.mean(time_values),
                            'std': np.std(time_values),
                        },
                    }
                }
                
                # 打印统计
                stats = all_results[dataset][method_name]['statistics']
                print(f"\n{'='*60}")
                print(f"{method_name} on {dataset} - 统计结果")
                print(f"{'='*60}")
                print(f"  mAP@50: {stats['map_50']['mean']:.4f} ± {stats['map_50']['std']:.4f}")
                print(f"  Precision@50: {stats['precision_50']['mean']:.4f} ± {stats['precision_50']['std']:.4f}")
                print(f"  F1-Score@50: {stats['f1_50']['mean']:.4f} ± {stats['f1_50']['std']:.4f}")
                print(f"  训练时间：{stats['train_time']['mean']:.2f} ± {stats['train_time']['std']:.2f}s")
    
    # 保存汇总
    summary_file = os.path.join(results_dir, 'multi_dimension_summary.npy')
    np.save(summary_file, all_results)
    print(f"\n汇总结果已保存：{summary_file}")
    
    print(f"\n完成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)

if __name__ == '__main__':
    main()
