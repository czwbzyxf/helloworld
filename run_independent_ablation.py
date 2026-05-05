"""
V2 增强版 - 独立消融实验脚本
每个创新点单独评估（正交设计），支持多次运行取平均
"""
import numpy as np
import os
import time
from datetime import datetime
import json

# 添加模型路径
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '1_model'))
from proposed_method_v2_enhanced import ProposedMethodV2Enhanced
from utils import calc_mAP, discrete_hash

# 数据集配置
DATASETS = ['coco', 'mirflickr25k', 'nuswide_tc10', 'wikipedia']

# 独立消融变体配置（每个创新点单独评估）
INDEPENDENT_VARIANTS = {
    'Baseline': {
        'enable_innovation1': False,
        'enable_innovation2': False,
        'enable_innovation3': False,
        'enable_innovation4': False,
        'enable_innovation5': False,
        'enable_innovation6': False,
        'description': '基础 V2 模型（无任何创新）'
    },
    'Attention_Only': {
        'enable_innovation1': True,
        'enable_innovation2': False,
        'enable_innovation3': False,
        'enable_innovation4': False,
        'enable_innovation5': False,
        'enable_innovation6': False,
        'description': '仅注意力机制'
    },
    'Distillation_Only': {
        'enable_innovation1': False,
        'enable_innovation2': True,
        'enable_innovation3': False,
        'enable_innovation4': False,
        'enable_innovation5': False,
        'enable_innovation6': False,
        'description': '仅知识蒸馏'
    },
    'DualConstraint_Only': {
        'enable_innovation1': False,
        'enable_innovation2': False,
        'enable_innovation3': True,
        'enable_innovation4': False,
        'enable_innovation5': False,
        'enable_innovation6': False,
        'description': '仅对偶约束'
    },
    'Fusion_Only': {
        'enable_innovation1': False,
        'enable_innovation2': False,
        'enable_innovation3': False,
        'enable_innovation4': False,
        'enable_innovation5': True,
        'enable_innovation6': False,
        'description': '仅多模态融合'
    },
    'DynamicAnchor_Only': {
        'enable_innovation1': False,
        'enable_innovation2': False,
        'enable_innovation3': False,
        'enable_innovation4': False,
        'enable_innovation5': False,
        'enable_innovation6': True,
        'description': '仅动态锚点'
    },
    'Xavier_Only': {
        'enable_innovation1': False,
        'enable_innovation2': False,
        'enable_innovation3': False,
        'enable_innovation4': True,
        'enable_innovation5': False,
        'enable_innovation6': False,
        'description': '仅 Xavier 初始化'
    },
    'Full_V2Enhanced': {
        'enable_innovation1': True,
        'enable_innovation2': True,
        'enable_innovation3': True,
        'enable_innovation4': True,
        'enable_innovation5': True,
        'enable_innovation6': True,
        'description': '完整 V2 增强版（所有创新）'
    }
}

# 运行次数配置
NUM_RUNS = 5  # 每个变体运行 5 次

# 暂停配置（可选）
ENABLE_PAUSE = False  # 是否启用自动暂停（已关闭，继续完成所有实验）
PAUSE_AFTER_EXPERIMENTS = 40  # 完成多少个实验后暂停

def set_random_seed(seed):
    """设置随机种子以确保可重复性"""
    np.random.seed(seed)

def run_single_variant(variant_name, variant_config, dataset_name, seed):
    """运行单个变体的独立消融实验"""
    # 设置随机种子
    set_random_seed(seed)
    
    print(f"\n{'='*80}")
    print(f"运行：{variant_name} on {dataset_name} (Seed: {seed})")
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
    
    print(f"\n✓ {variant_name} on {dataset_name} (Seed {seed}) 完成:")
    print(f"  I2T mAP: {i2t_map:.4f}")
    print(f"  T2I mAP: {t2i_map:.4f}")
    print(f"  Avg mAP: {avg_map:.4f}")
    print(f"  时间：{total_time:.2f}s")
    
    # 保存结果
    results = {
        'variant': variant_name,
        'dataset': dataset_name,
        'seed': seed,
        'i2t_map': i2t_map,
        't2i_map': t2i_map,
        'avg_map': avg_map,
        'total_time': total_time,
        'peak_memory': 0,
        'avg_update_time': total_time / n_batches * 1000,
        'config': variant_config['description']
    }
    
    return results

def calculate_statistics(run_results):
    """计算统计指标（均值、标准差、置信区间）"""
    avg_maps = [r['avg_map'] for r in run_results]
    times = [r['total_time'] for r in run_results]
    
    mean_map = np.mean(avg_maps)
    std_map = np.std(avg_maps)
    
    # 95% 置信区间
    from scipy import stats
    if len(run_results) > 1:
        ci = stats.t.interval(0.95, len(run_results)-1, loc=mean_map, scale=stats.sem(avg_maps))
    else:
        ci = (mean_map, mean_map)
    
    return {
        'mean_map': mean_map,
        'std_map': std_map,
        'ci_95': ci,
        'min_map': np.min(avg_maps),
        'max_map': np.max(avg_maps),
        'mean_time': np.mean(times),
        'std_time': np.std(times)
    }

def main():
    """主函数"""
    print("="*80)
    print("V2 增强版 - 独立消融实验（正交设计 + 多次运行）")
    print("="*80)
    print(f"开始时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"变体数量：{len(INDEPENDENT_VARIANTS)}")
    print(f"数据集数量：{len(DATASETS)}")
    print(f"运行次数：{NUM_RUNS}")
    print(f"总实验数：{len(INDEPENDENT_VARIANTS) * len(DATASETS) * NUM_RUNS}")
    print("="*80)
    
    # 创建结果目录
    results_dir = "results/independent_ablation"
    os.makedirs(results_dir, exist_ok=True)
    
    # 存储所有结果
    all_results = {}
    
    # 遍历所有数据集和变体
    total_experiments = len(INDEPENDENT_VARIANTS) * len(DATASETS) * NUM_RUNS
    current_experiment = 0
    
    # 加载已完成的实验进度
    completed_experiments = set()
    if os.path.exists(results_dir):
        existing_files = [f for f in os.listdir(results_dir) if f.startswith('independent_') and f.endswith('.npy')]
        for f in existing_files:
            completed_experiments.add(f)
        print(f"检测到已存在的实验结果：{len(completed_experiments)} 个")
    
    for dataset_name in DATASETS:
        all_results[dataset_name] = {}
        
        for variant_name, variant_config in INDEPENDENT_VARIANTS.items():
            variant_runs = []
            
            # 多次运行
            for seed in range(NUM_RUNS):
                current_experiment += 1
                
                # 检查是否已完成
                result_filename = f"independent_{variant_name}_{dataset_name}_seed{seed}.npy"
                if result_filename in completed_experiments:
                    print(f"\n[跳过] {variant_name} on {dataset_name} (Seed {seed}) - 已完成")
                    # 加载已有结果
                    result_file = os.path.join(results_dir, result_filename)
                    results = np.load(result_file, allow_pickle=True).item()
                    variant_runs.append(results)
                    continue
                
                print(f"\n[{current_experiment}/{total_experiments}] 运行 {variant_name} - Seed {seed}")
                
                # 运行实验
                results = run_single_variant(variant_name, variant_config, dataset_name, seed)
                
                if results:
                    variant_runs.append(results)
                    
                    # 保存单次运行结果
                    result_file = os.path.join(
                        results_dir, 
                        f"independent_{variant_name}_{dataset_name}_seed{seed}.npy"
                    )
                    np.save(result_file, results)
                
                # 检查是否需要暂停（在保存结果后检查）
                if results:
                    variant_runs.append(results)
                    
                    # 保存单次运行结果
                    result_file = os.path.join(
                        results_dir, 
                        f"independent_{variant_name}_{dataset_name}_seed{seed}.npy"
                    )
                    np.save(result_file, results)
                    
                    # 检查是否已达到暂停点
                    total_completed = len([f for f in os.listdir(results_dir) if f.startswith('independent_') and f.endswith('.npy')])
                    if ENABLE_PAUSE and total_completed >= PAUSE_AFTER_EXPERIMENTS:
                        print(f"\n{'='*80}")
                        print(f"已达到暂停点（完成 {PAUSE_AFTER_EXPERIMENTS} 个实验）")
                        print(f"进度已保存，明天可继续运行")
                        print(f"{'='*80}")
                        
                        # 保存当前汇总结果
                        summary_file = os.path.join(results_dir, 'independent_ablation_summary.npy')
                        np.save(summary_file, all_results)
                        print(f"汇总结果已保存：{summary_file}")
                        
                        # 保存进度文件
                        progress_file = os.path.join(results_dir, 'pause_progress.txt')
                        with open(progress_file, 'w', encoding='utf-8') as f:
                            f.write(f"暂停时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                            f.write(f"已完成：{total_completed}/{total_experiments}\n")
                            f.write(f"下次从当前断点继续\n")
                        print(f"进度文件已保存：{progress_file}")
                        
                        return  # 退出主函数
            
            # 计算统计指标
            if variant_runs:
                stats = calculate_statistics(variant_runs)
                all_results[dataset_name][variant_name] = {
                    'runs': variant_runs,
                    'statistics': stats,
                    'config': variant_config['description']
                }
                
                # 保存汇总结果
                summary_file = os.path.join(
                    results_dir,
                    f"summary_{variant_name}_{dataset_name}.npy"
                )
                np.save(summary_file, {
                    'runs': variant_runs,
                    'statistics': stats
                })
                
                # 打印统计结果
                print(f"\n{'='*60}")
                print(f"{variant_name} on {dataset_name} - 统计结果")
                print(f"{'='*60}")
                print(f"  运行次数：{len(variant_runs)}")
                print(f"  Avg mAP: {stats['mean_map']:.4f} ± {stats['std_map']:.4f}")
                print(f"  95% CI: [{stats['ci_95'][0]:.4f}, {stats['ci_95'][1]:.4f}]")
                print(f"  范围：[{stats['min_map']:.4f}, {stats['max_map']:.4f}]")
                print(f"  时间：{stats['mean_time']:.2f} ± {stats['std_time']:.2f}s")
    
    # 生成汇总报告
    print("\n" + "="*80)
    print("独立消融实验总结")
    print("="*80)
    
    # 打印汇总表
    print("\n独立消融实验结果汇总表 (Avg mAP)")
    print("="*140)
    
    header = f"{'数据集':<20}"
    for variant_name in INDEPENDENT_VARIANTS.keys():
        header += f"{variant_name:<20}"
    print(header)
    print("-"*140)
    
    for dataset_name in DATASETS:
        if dataset_name in all_results:
            row = f"{dataset_name:<20}"
            for variant_name in INDEPENDENT_VARIANTS.keys():
                if variant_name in all_results[dataset_name]:
                    stats = all_results[dataset_name][variant_name]['statistics']
                    row += f"{stats['mean_map']:.4f}±{stats['std_map']:.3f} "
                else:
                    row += f"{'-':<20}"
            print(row)
    
    print("="*140)
    
    # 保存汇总结果
    summary_file = os.path.join(results_dir, 'independent_ablation_summary.npy')
    np.save(summary_file, all_results)
    print(f"\n汇总结果已保存：{summary_file}")
    
    # 保存 JSON 格式报告
    json_report = {
        'metadata': {
            'start_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'num_variants': len(INDEPENDENT_VARIANTS),
            'num_datasets': len(DATASETS),
            'num_runs': NUM_RUNS,
            'total_experiments': total_experiments
        },
        'results': {}
    }
    
    for dataset_name in DATASETS:
        json_report['results'][dataset_name] = {}
        for variant_name in INDEPENDENT_VARIANTS.keys():
            if variant_name in all_results[dataset_name]:
                stats = all_results[dataset_name][variant_name]['statistics']
                json_report['results'][dataset_name][variant_name] = {
                    'mean_map': float(stats['mean_map']),
                    'std_map': float(stats['std_map']),
                    'ci_95': [float(stats['ci_95'][0]), float(stats['ci_95'][1])],
                    'min_map': float(stats['min_map']),
                    'max_map': float(stats['max_map']),
                    'mean_time': float(stats['mean_time']),
                    'std_time': float(stats['std_time'])
                }
    
    json_file = os.path.join(results_dir, 'independent_ablation_report.json')
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(json_report, f, indent=2, ensure_ascii=False)
    print(f"JSON 报告已保存：{json_file}")
    
    print(f"\n完成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)

if __name__ == '__main__':
    main()
