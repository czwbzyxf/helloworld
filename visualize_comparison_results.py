import numpy as np
import matplotlib.pyplot as plt
import os
import seaborn as sns

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 结果目录
RESULTS_DIR = "results/comparison"
FIGURES_DIR = "results/figures/enhanced"

os.makedirs(FIGURES_DIR, exist_ok=True)

# 加载所有结果
results = []
result_files = [f for f in os.listdir(RESULTS_DIR) if f.endswith('_result.npy')]

print(f"找到 {len(result_files)} 个结果文件")

for file in result_files:
    file_path = os.path.join(RESULTS_DIR, file)
    try:
        result = np.load(file_path, allow_pickle=True)
        if isinstance(result, np.ndarray) and result.size == 1:
            result = result.item()
        elif not isinstance(result, dict):
            print(f"{file} 不是有效的结果文件")
            continue
        results.append(result)
        print(f"加载 {file} 成功")
    except Exception as e:
        print(f"加载 {file} 失败：{e}")

print(f"加载了 {len(results)} 个结果")

# 按数据集和模型分组
results_by_dataset = {}
for result in results:
    dataset = result['dataset']
    if dataset not in results_by_dataset:
        results_by_dataset[dataset] = []
    results_by_dataset[dataset].append(result)

# 模型名称映射
model_names = {
    "OCMH": "OCMH",
    "SSOCH": "SSOCH",
    "OESH": "OESH",
    "OGNMFH": "OGNMFH",
    "Proposed": "自研模型 V2",
    "ProposedV2": "自研模型 V2",
    "ProposedV2Enhanced": "自研模型 V2 增强版"
}

model_order = ["OCMH", "SSOCH", "OESH", "OGNMFH", "ProposedV2Enhanced"]

dataset_names = {
    "wikipedia": "Wikipedia",
    "mirflickr25k": "MIR-Flickr25K",
    "nuswide_tc10": "NUS-WIDE-TC10",
    "coco": "MS-COCO"
}

colors = {
    "OCMH": "#4C78A8",
    "SSOCH": "#F58518",
    "OESH": "#72B7B2",
    "OGNMFH": "#54A24B",
    "Proposed": "#E45756",
    "ProposedV2": "#9C755F",
    "ProposedV2Enhanced": "#FFD700"
}

plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.titlesize'] = 16

def plot_individual_dataset_performance():
    datasets = list(results_by_dataset.keys())
    
    for dataset in datasets:
        dataset_results = results_by_dataset[dataset]
        model_results = {}
        for result in dataset_results:
            model = result['model']
            if model == 'ProposedV2Enhanced':
                model_key = 'ProposedV2Enhanced'
            elif model == 'Proposed' or model == 'ProposedV2':
                model_key = 'ProposedV2'
            else:
                model_key = model
            if model_key not in model_results or result['avg_map'] > model_results[model_key]['avg_map']:
                model_results[model_key] = result
        
        model_list = []
        i2t_map = []
        t2i_map = []
        avg_map = []
        
        for model in model_order:
            if model in model_results:
                model_list.append(model_names[model])
                i2t_map.append(model_results[model]['i2t_map'])
                t2i_map.append(model_results[model]['t2i_map'])
                avg_map.append(model_results[model]['avg_map'])
        
        plt.figure(figsize=(14, 7))
        x = np.arange(len(model_list))
        width = 0.25
        
        plt.grid(True, alpha=0.3, linestyle='--')
        
        bars1 = plt.bar(x - width, i2t_map, width, label='I2T mAP', color=colors['OCMH'], edgecolor='black', linewidth=1.5)
        bars2 = plt.bar(x, t2i_map, width, label='T2I mAP', color=colors['SSOCH'], edgecolor='black', linewidth=1.5)
        bars3 = plt.bar(x + width, avg_map, width, label='Avg mAP', color=colors['Proposed'], edgecolor='black', linewidth=1.5)
        
        for bars in [bars1, bars2, bars3]:
            for bar in bars:
                height = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                         f'{height:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        plt.xlabel('模型', fontsize=14)
        plt.ylabel('mAP@50', fontsize=14)
        plt.title(f'{dataset_names[dataset]} 数据集性能对比', fontsize=16, fontweight='bold')
        plt.xticks(x, model_list, rotation=45, ha='right', fontsize=12)
        plt.ylim(0, max(max(i2t_map, default=0), max(t2i_map, default=0), max(avg_map, default=0)) * 1.15)
        plt.legend(loc='upper left', bbox_to_anchor=(1, 1), fontsize=12)
        plt.tight_layout()
        
        filename = f'{dataset}_performance.png'
        plt.savefig(os.path.join(FIGURES_DIR, filename), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"{dataset_names[dataset]} 数据集性能图表已生成：{filename}")

def plot_performance_by_dataset():
    datasets = list(results_by_dataset.keys())
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    axes = axes.flatten()
    
    for i, dataset in enumerate(datasets):
        ax = axes[i]
        dataset_results = results_by_dataset[dataset]
        model_results = {}
        for result in dataset_results:
            model = result['model']
            if model == 'Proposed' or model == 'ProposedV2':
                model_key = 'ProposedV2'
            else:
                model_key = model
            if model_key not in model_results or result['avg_map'] > model_results[model_key]['avg_map']:
                model_results[model_key] = result
        
        model_list = []
        i2t_map = []
        t2i_map = []
        avg_map = []
        
        for model in model_order:
            if model in model_results and model != 'Proposed':
                model_list.append(model_names[model])
                i2t_map.append(model_results[model]['i2t_map'])
                t2i_map.append(model_results[model]['t2i_map'])
                avg_map.append(model_results[model]['avg_map'])
        
        x = np.arange(len(model_list))
        width = 0.25
        
        ax.grid(True, alpha=0.3, linestyle='--')
        
        bars1 = ax.bar(x - width, i2t_map, width, label='I2T mAP', color=colors['OCMH'], edgecolor='black', linewidth=1.5)
        bars2 = ax.bar(x, t2i_map, width, label='T2I mAP', color=colors['SSOCH'], edgecolor='black', linewidth=1.5)
        bars3 = ax.bar(x + width, avg_map, width, label='Avg mAP', color=colors['Proposed'], edgecolor='black', linewidth=1.5)
        
        for bars in [bars1, bars2, bars3]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                         f'{height:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        ax.set_xlabel('模型', fontsize=14)
        ax.set_ylabel('mAP@50', fontsize=14)
        ax.set_title(f'{dataset_names[dataset]} 数据集性能对比', fontsize=16, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(model_list, rotation=45, ha='right', fontsize=12)
        ax.set_ylim(0, max(max(i2t_map, default=0), max(t2i_map, default=0), max(avg_map, default=0)) * 1.15)
        ax.legend(loc='upper left', bbox_to_anchor=(1, 1), fontsize=12)
    
    for i in range(len(datasets), 4):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'performance_by_dataset.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("性能对比图表已生成：performance_by_dataset.png")

def plot_overall_performance():
    model_avg_performance = {}
    for model in model_names.keys():
        if model == "Proposed":
            continue
        model_results = [r for r in results if r['model'] == model]
        if model == "ProposedV2":
            proposed_results = [r for r in results if r['model'] == "Proposed"]
            model_results.extend(proposed_results)
        if model_results:
            avg_map = np.mean([r['avg_map'] for r in model_results])
            model_avg_performance[model] = avg_map
    
    sorted_models = []
    sorted_avg_map = []
    for model in model_order:
        if model in model_avg_performance and model != "Proposed":
            sorted_models.append(model)
            sorted_avg_map.append(model_avg_performance[model])
    
    plt.figure(figsize=(14, 8))
    model_labels = [model_names[model] for model in sorted_models]
    
    plt.grid(True, alpha=0.3, linestyle='--')
    
    bars = plt.bar(model_labels, sorted_avg_map, color=[colors[model] for model in sorted_models], edgecolor='black', linewidth=1.5)
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                 f'{height:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.xlabel('模型', fontsize=14)
    plt.ylabel('平均 mAP@50', fontsize=14)
    plt.title('所有数据集上的平均性能对比', fontsize=16, fontweight='bold')
    plt.xticks(rotation=45, ha='right', fontsize=12)
    plt.ylim(0, max(sorted_avg_map) * 1.15)
    plt.tight_layout()
    
    plt.savefig(os.path.join(FIGURES_DIR, 'overall_performance.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("总体性能对比图表已生成：overall_performance.png")

def plot_efficiency_comparison():
    model_efficiency = {}
    for model in model_names.keys():
        if model == "Proposed":
            continue
        model_results = [r for r in results if r['model'] == model]
        if model == "ProposedV2":
            proposed_results = [r for r in results if r['model'] == "Proposed"]
            model_results.extend(proposed_results)
        if model_results:
            avg_time = np.mean([r['total_time'] for r in model_results])
            avg_memory = np.mean([r['peak_memory'] for r in model_results])
            model_efficiency[model] = {'time': avg_time, 'memory': avg_memory}
    
    sorted_models = []
    sorted_times = []
    sorted_memory = []
    for model in model_order:
        if model in model_efficiency and model != "Proposed":
            sorted_models.append(model)
            sorted_times.append(model_efficiency[model]['time'])
            sorted_memory.append(model_efficiency[model]['memory'])
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
    model_labels = [model_names[model] for model in sorted_models]
    
    ax1.grid(True, alpha=0.3, linestyle='--')
    bars1 = ax1.bar(model_labels, sorted_times, color=[colors[model] for model in sorted_models], edgecolor='black', linewidth=1.5)
    
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                 f'{height:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax1.set_xlabel('模型', fontsize=14)
    ax1.set_ylabel('平均运行时间 (秒)', fontsize=14)
    ax1.set_title('运行时间对比', fontsize=16, fontweight='bold')
    ax1.set_xticks(range(len(model_labels)))
    ax1.set_xticklabels(model_labels, rotation=45, ha='right', fontsize=12)
    ax1.set_ylim(0, max(sorted_times) * 1.1)
    
    ax2.grid(True, alpha=0.3, linestyle='--')
    bars2 = ax2.bar(model_labels, sorted_memory, color=[colors[model] for model in sorted_models], edgecolor='black', linewidth=1.5)
    
    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 5,
                 f'{height:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax2.set_xlabel('模型', fontsize=14)
    ax2.set_ylabel('平均峰值内存 (MB)', fontsize=14)
    ax2.set_title('内存使用对比', fontsize=16, fontweight='bold')
    ax2.set_xticks(range(len(model_labels)))
    ax2.set_xticklabels(model_labels, rotation=45, ha='right', fontsize=12)
    ax2.set_ylim(0, max(sorted_memory) * 1.1)
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'efficiency_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("效率对比图表已生成：efficiency_comparison.png")

def plot_best_model_by_dataset():
    best_models = {}
    for dataset in results_by_dataset.keys():
        dataset_results = results_by_dataset[dataset]
        best_result = max(dataset_results, key=lambda x: x['avg_map'])
        best_models[dataset] = best_result
    
    plt.figure(figsize=(14, 7))
    datasets = list(best_models.keys())
    best_maps = [best_models[dataset]['avg_map'] for dataset in datasets]
    best_model_names_list = [model_names[best_models[dataset]['model']] for dataset in datasets]
    dataset_labels = [dataset_names[dataset] for dataset in datasets]
    
    plt.grid(True, alpha=0.2, linestyle='--')
    
    bars = plt.bar(dataset_labels, best_maps, color=[colors[best_models[dataset]['model']] for dataset in datasets], edgecolor='black', linewidth=0.5)
    
    for i, (bar, model_name) in enumerate(zip(bars, best_model_names_list)):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                 f'{height:.4f}\n({model_name})', ha='center', va='bottom', fontsize=10)
    
    plt.xlabel('数据集', fontsize=12)
    plt.ylabel('最佳 mAP@50', fontsize=12)
    plt.title('各数据集上的最佳模型性能', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right', fontsize=10)
    plt.ylim(0, max(best_maps) * 1.1)
    plt.tight_layout()
    
    plt.savefig(os.path.join(FIGURES_DIR, 'best_model_by_dataset.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("最佳模型对比图表已生成：best_model_by_dataset.png")

def plot_performance_radar():
    models_with_multiple_results = {}
    for model in model_names.keys():
        model_results = [r for r in results if r['model'] == model]
        if len(model_results) >= 2:
            models_with_multiple_results[model] = model_results
    
    datasets = list(results_by_dataset.keys())
    
    plt.figure(figsize=(18, 16))
    ax = plt.subplot(111, polar=True)
    
    angles = np.linspace(0, 2*np.pi, len(datasets), endpoint=False).tolist()
    angles = [angles[i] + np.pi/len(datasets) for i in range(len(angles))]
    angles += angles[:1]
    
    ax.grid(True, alpha=0.4, linestyle='--', linewidth=1.2, color='gray')
    ax.set_axisbelow(True)
    
    max_value = max([max([r['avg_map'] for r in model_results]) 
                     for model, model_results in models_with_multiple_results.items()])
    max_value = np.ceil(max_value * 10) / 10
    
    for i in range(1, 6):
        ax.plot(np.linspace(0, 2*np.pi, 100), [max_value * i/5] * 100,
                color='gray', linestyle='--', alpha=0.3, linewidth=1)
    
    line_styles = ['-', '--', '-.', ':']
    for idx, (model, model_results) in enumerate(models_with_multiple_results.items()):
        model_results_by_dataset = {r['dataset']: r for r in model_results}
        values = [model_results_by_dataset.get(dataset, {'avg_map': 0})['avg_map'] 
                  for dataset in datasets]
        values += values[:1]
        
        line_style = line_styles[idx % len(line_styles)]
        
        ax.plot(angles, values, label=model_names[model],
               color=colors[model], linewidth=3.5,
               marker='o', markersize=10,
               markerfacecolor=colors[model],
               markeredgecolor='white',
               markeredgewidth=2,
               linestyle=line_style)
        
        ax.fill(angles, values, alpha=0.15, color=colors[model],
               edgecolor=colors[model], linewidth=2)
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([dataset_names[d] for d in datasets],
                      fontsize=16, fontweight='bold')
    
    ax.set_ylim(0, max_value * 1.15)
    ax.set_yticks([max_value * i/5 for i in range(6)])
    ax.set_yticklabels([f'{max_value * i/5:.2f}' for i in range(6)],
                      fontsize=12, fontweight='bold')
    
    ax.set_title('模型在各数据集上的性能雷达图',
                fontsize=20, fontweight='bold', pad=30)
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.15),
             fontsize=14, frameon=True, shadow=True, borderpad=1.5)
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'performance_radar.png'),
               dpi=300, bbox_inches='tight')
    plt.close()
    print("性能雷达图已生成：performance_radar.png")

def plot_performance_efficiency_scatter():
    model_data = {}
    for model in model_names.keys():
        if model == "Proposed":
            continue
        model_results = [r for r in results if r['model'] == model]
        if model == "ProposedV2":
            proposed_results = [r for r in results if r['model'] == "Proposed"]
            model_results.extend(proposed_results)
        if model_results:
            model_data[model] = {
                'performance': [r['avg_map'] for r in model_results],
                'time': [r['total_time'] for r in model_results],
                'memory': [r['peak_memory'] for r in model_results],
                'datasets': [r['dataset'] for r in model_results]
            }
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
    
    for model, data in model_data.items():
        ax1.scatter(data['performance'], data['time'], 
                   s=150, c=colors[model], label=model_names[model],
                   alpha=0.7, edgecolors='white', linewidth=2)
        
        for i, dataset in enumerate(data['datasets']):
            ax1.annotate(dataset_names[dataset], 
                        (data['performance'][i], data['time'][i]),
                        fontsize=8, alpha=0.6, xytext=(5, 5), 
                        textcoords='offset points')
    
    ax1.set_xlabel('Avg mAP', fontsize=14, fontweight='bold')
    ax1.set_ylabel('运行时间 (秒)', fontsize=14, fontweight='bold')
    ax1.set_title('性能 vs 运行时间', fontsize=16, fontweight='bold')
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.legend(loc='best', fontsize=11)
    
    for model, data in model_data.items():
        ax2.scatter(data['performance'], data['memory'],
                   s=150, c=colors[model], label=model_names[model],
                   alpha=0.7, edgecolors='white', linewidth=2)
    
    ax2.set_xlabel('Avg mAP', fontsize=14, fontweight='bold')
    ax2.set_ylabel('峰值内存 (MB)', fontsize=14, fontweight='bold')
    ax2.set_title('性能 vs 内存使用', fontsize=16, fontweight='bold')
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.legend(loc='best', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'performance_efficiency_scatter.png'),
               dpi=300, bbox_inches='tight')
    plt.close()
    print("模型性能与效率散点图已生成：performance_efficiency_scatter.png")

def plot_performance_improvement():
    baseline_models = ["OCMH", "SSOCH", "OESH", "OGNMFH"]
    
    dataset_results_map = {}
    for dataset in results_by_dataset.keys():
        dataset_results = results_by_dataset[dataset]
        
        best_baseline = None
        best_baseline_map = 0
        for result in dataset_results:
            if result['model'] in baseline_models:
                if result['avg_map'] > best_baseline_map:
                    best_baseline_map = result['avg_map']
                    best_baseline = result['model']
        
        v2_enhanced_result = None
        for result in dataset_results:
            if result['model'] == 'ProposedV2Enhanced':
                v2_enhanced_result = result
                break
        
        if best_baseline and v2_enhanced_result:
            dataset_results_map[dataset] = {
                'best_baseline': best_baseline,
                'best_baseline_map': best_baseline_map,
                'v2_enhanced_map': v2_enhanced_result['avg_map'],
                'improvement': v2_enhanced_result['avg_map'] - best_baseline_map
            }
    
    if not dataset_results_map:
        print("没有足够的数据生成性能提升图")
        return
    
    datasets = list(dataset_results_map.keys())
    improvements = [dataset_results_map[d]['improvement'] for d in datasets]
    v2_maps = [dataset_results_map[d]['v2_enhanced_map'] for d in datasets]
    baseline_maps = [dataset_results_map[d]['best_baseline_map'] for d in datasets]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
    
    x = np.arange(len(datasets))
    width = 0.35
    
    ax1.grid(True, alpha=0.3, linestyle='--')
    bars1 = ax1.bar(x, baseline_maps, width, label='最佳基线模型', color='#95A5A6', edgecolor='black', linewidth=1.5)
    bars2 = ax1.bar(x, v2_maps, width, label='自研模型 V2 增强版', color=colors['ProposedV2Enhanced'], edgecolor='black', linewidth=1.5)
    
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                     f'{height:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax1.set_xlabel('数据集', fontsize=14)
    ax1.set_ylabel('Avg mAP', fontsize=14)
    ax1.set_title('V2 增强版 vs 最佳基线模型', fontsize=16, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels([dataset_names[d] for d in datasets], rotation=45, ha='right', fontsize=12)
    ax1.set_ylim(0, max(max(baseline_maps), max(v2_maps)) * 1.15)
    ax1.legend(fontsize=12)
    
    colors_improvement = ['#E74C3C' if imp < 0 else '#27AE60' for imp in improvements]
    ax2.grid(True, alpha=0.3, linestyle='--')
    bars3 = ax2.bar(x, improvements, color=colors_improvement, edgecolor='black', linewidth=1.5)
    
    for bar in bars3:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                 f'{height:+.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax2.set_xlabel('数据集', fontsize=14)
    ax2.set_ylabel('性能提升', fontsize=14)
    ax2.set_title('V2 增强版相对于最佳基线的性能提升', fontsize=16, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels([dataset_names[d] for d in datasets], rotation=45, ha='right', fontsize=12)
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=1)
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'performance_improvement.png'),
               dpi=300, bbox_inches='tight')
    plt.close()
    print("模型性能提升对比图已生成：performance_improvement.png")

def plot_i2t_t2i_comparison():
    datasets = list(results_by_dataset.keys())
    
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    axes = axes.flatten()
    
    for i, dataset in enumerate(datasets):
        ax = axes[i]
        dataset_results = results_by_dataset[dataset]
        
        model_results = {}
        for result in dataset_results:
            model = result['model']
            if model == 'Proposed' or model == 'ProposedV2':
                model_key = 'ProposedV2'
            else:
                model_key = model
            if model_key not in model_results or result['avg_map'] > model_results[model_key]['avg_map']:
                model_results[model_key] = result
        
        model_list = []
        i2t_map = []
        t2i_map = []
        
        for model in model_order:
            if model in model_results and model != 'Proposed':
                model_list.append(model_names[model])
                i2t_map.append(model_results[model]['i2t_map'])
                t2i_map.append(model_results[model]['t2i_map'])
        
        x = np.arange(len(model_list))
        width = 0.35
        
        ax.grid(True, alpha=0.3, linestyle='--')
        
        bars1 = ax.bar(x - width/2, i2t_map, width, label='I2T mAP', color=colors['OCMH'], edgecolor='black', linewidth=1.5)
        bars2 = ax.bar(x + width/2, t2i_map, width, label='T2I mAP', color=colors['SSOCH'], edgecolor='black', linewidth=1.5)
        
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{height:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        ax.set_xlabel('模型', fontsize=14)
        ax.set_ylabel('mAP@50', fontsize=14)
        ax.set_title(f'{dataset_names[dataset]}: I2T vs T2I 性能对比', fontsize=16, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(model_list, rotation=45, ha='right', fontsize=12)
        ax.set_ylim(0, max(max(i2t_map, default=0), max(t2i_map, default=0)) * 1.15)
        ax.legend(fontsize=12)
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'i2t_t2i_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("I2T 和 T2I 性能对比图已生成：i2t_t2i_comparison.png")

def plot_performance_heatmap():
    datasets = list(results_by_dataset.keys())
    
    model_results_map = {}
    for model in model_names.keys():
        if model == "Proposed":
            continue
        model_results_map[model] = {}
        for dataset in datasets:
            model_results = [r for r in results if r['model'] == model and r['dataset'] == dataset]
            if model == "ProposedV2":
                proposed_results = [r for r in results if r['model'] == "Proposed" and r['dataset'] == dataset]
                model_results.extend(proposed_results)
            if model_results:
                best_result = max(model_results, key=lambda x: x['avg_map'])
                model_results_map[model][dataset] = best_result['avg_map']
            else:
                model_results_map[model][dataset] = 0
    
    sorted_models = []
    performance_matrix = []
    for model in model_order:
        if model in model_results_map and model != "Proposed":
            sorted_models.append(model)
            model_performance = [model_results_map[model][dataset] for dataset in datasets]
            performance_matrix.append(model_performance)
    
    plt.figure(figsize=(16, 10))
    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad('white')
    
    im = plt.imshow(performance_matrix, cmap=cmap, aspect='auto',
                   extent=[0.5, len(datasets)+0.5, 0.5, len(sorted_models)+0.5])
    
    for i in range(len(sorted_models)+1):
        plt.axhline(i+0.5, color='white', linewidth=2)
    for j in range(len(datasets)+1):
        plt.axvline(j+0.5, color='white', linewidth=2)
    
    for i in range(len(sorted_models)):
        for j in range(len(datasets)):
            value = performance_matrix[i][j]
            color = 'black' if value > np.max(performance_matrix) * 0.6 else 'white'
            plt.text(j+1, i+1, f'{value:.4f}', ha='center', va='center',
                    fontsize=11, fontweight='bold', color=color)
    
    plt.xticks(np.arange(1, len(datasets)+1), [dataset_names[d] for d in datasets],
              fontsize=14, rotation=45, ha='right')
    plt.yticks(np.arange(1, len(sorted_models)+1), [model_names[m] for m in sorted_models],
              fontsize=13)
    
    plt.xlabel('数据集', fontsize=16, fontweight='bold')
    plt.ylabel('模型', fontsize=16, fontweight='bold')
    plt.title('模型在各数据集上的性能热力图',
             fontsize=18, fontweight='bold', pad=20)
    
    cbar = plt.colorbar(im, fraction=0.046, pad=0.04)
    cbar.set_label('Avg mAP', fontsize=14, fontweight='bold')
    cbar.ax.tick_params(labelsize=12)
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'performance_heatmap.png'),
               dpi=300, bbox_inches='tight')
    plt.close()
    print("模型性能热力图已生成：performance_heatmap.png")

def plot_runtime_distribution():
    runtime_data = {}
    for model in model_names.keys():
        if model == "Proposed":
            continue
        model_results = [r for r in results if r['model'] == model]
        if model == "ProposedV2":
            proposed_results = [r for r in results if r['model'] == "Proposed"]
            model_results.extend(proposed_results)
        if model_results:
            runtime_data[model] = [r['total_time'] for r in model_results]
    
    plt.figure(figsize=(14, 8))
    
    model_labels = [model_names[model] for model in model_order if model in runtime_data and model != "Proposed"]
    data_to_plot = [runtime_data[model] for model in model_order if model in runtime_data and model != "Proposed"]
    
    bp = plt.boxplot(data_to_plot, labels=model_labels, patch_artist=True,
                     showmeans=True, meanline=True)
    
    for patch, model in zip(bp['boxes'], model_order):
        if model in colors and model != "Proposed":
            patch.set_facecolor(colors[model])
            patch.set_edgecolor('black')
            patch.set_linewidth(1.5)
    
    plt.xlabel('模型', fontsize=14)
    plt.ylabel('运行时间 (秒)', fontsize=14)
    plt.title('模型运行时间分布', fontsize=16, fontweight='bold')
    plt.xticks(rotation=45, ha='right', fontsize=12)
    plt.grid(True, alpha=0.3, linestyle='--', axis='y')
    plt.tight_layout()
    
    plt.savefig(os.path.join(FIGURES_DIR, 'runtime_distribution.png'),
               dpi=300, bbox_inches='tight')
    plt.close()
    print("模型运行时间分布图已生成：runtime_distribution.png")

def main():
    print("开始生成可视化图表...")
    
    plot_individual_dataset_performance()
    plot_performance_by_dataset()
    plot_overall_performance()
    plot_efficiency_comparison()
    plot_best_model_by_dataset()
    plot_performance_radar()
    plot_performance_efficiency_scatter()
    plot_performance_improvement()
    plot_i2t_t2i_comparison()
    plot_performance_heatmap()
    plot_runtime_distribution()
    
    print("\n所有图表已生成，保存在 results/figures/enhanced 目录中")

if __name__ == "__main__":
    main()
