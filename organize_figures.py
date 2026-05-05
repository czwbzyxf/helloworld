"""
图表整理脚本
将 enhanced 目录下的图表按模块分类整理到不同子目录
"""

import os
import shutil

# 定义源目录和目标目录
source_dir = 'results/figures/enhanced'
base_dir = 'results/figures'

# 定义图表分类
categories = {
    'performance_comparison': {
        'name': '性能对比',
        'files': [
            'final_vs_baseline.png',
            'overall_performance.png',
            'performance_by_dataset.png',
            'performance_improvement.png',
            'best_model_by_dataset.png',
            'mir_flickr25k_performance.png',
            'nus_wide_tc10_performance.png',
            'wikipedia_performance.png',
            'coco_performance.png',
            'mirflickr25k_performance.png',
            'nuswide_tc10_performance.png'
        ]
    },
    'ablation_study': {
        'name': '消融实验',
        'files': [
            'performance_stages_comparison.png',
            'performance_waterfall_analysis.png',
            'ensemble_learning_effect.png'
        ]
    },
    'parameter_analysis': {
        'name': '参数分析',
        'files': [
            'parameter_tuning_heatmap.png',
            'efficiency_comparison.png',
            'training_time_comparison.png',
            'runtime_distribution.png'
        ]
    },
    'multi_dimension': {
        'name': '多维度对比',
        'files': [
            'multi_dimension_radar.png',
            'performance_efficiency_scatter.png',
            'performance_efficiency_scatter_updated.png',
            'performance_radar.png',
            'performance_heatmap.png',
            'comprehensive_radar_chart.png',
            'i2t_t2i_comparison.png',
            'i2t_t2i_multi_dataset_comparison.png'
        ]
    },
    'comprehensive_tables': {
        'name': '综合表格',
        'files': [
            'comprehensive_comparison_table.png',
            'performance_by_dataset.png'
        ]
    },
    'robustness_v1': {
        'name': '鲁棒性实验 v1.0',
        'files': [
            'robustness_gaussian_noise.png',
            'robustness_gaussian_noise_full.png',
            'robustness_bit_perturbation.png',
            'robustness_bit_perturbation_full.png',
            'robustness_noise_dropout.png',
            'robustness_performance_decay.png',
            'robustness_comprehensive_radar.png',
            'robustness_summary_table.png'
        ]
    },
    'robustness_v2': {
        'name': '鲁棒性实验 v2.0',
        'files': [
            'robustness_noise_enhanced.png',
            'robustness_bit_enhanced.png',
            'robustness_comprehensive_enhanced.png',
            'robustness_radar_enhanced.png',
            'robustness_summary_table_enhanced.png',
            'distribution_shift_robustness.png',
            'cross_modal_drift_robustness.png'
        ]
    },
    'domain_adaptation': {
        'name': '域适应改进',
        'files': [
            'domain_adaptation_improvement.png',
            'feature_shift_improvement.png',
            'bit_drop_improvement.png',
            'improvement_radar_comparison.png',
            'improvement_summary_table.png'
        ]
    }
}

print("=" * 80)
print("图表整理开始")
print("=" * 80)

# 创建目录结构
print("\n创建目录结构...")
for category_id, category_info in categories.items():
    target_dir = os.path.join(base_dir, category_id)
    os.makedirs(target_dir, exist_ok=True)
    print(f"✓ 创建目录：{category_id}/ ({category_info['name']})")

# 移动文件
print("\n移动图表文件...")
moved_count = 0
duplicated_count = 0

for category_id, category_info in categories.items():
    target_dir = os.path.join(base_dir, category_id)
    
    for filename in category_info['files']:
        source_file = os.path.join(source_dir, filename)
        target_file = os.path.join(target_dir, filename)
        
        if os.path.exists(source_file):
            # 检查目标文件是否已存在
            if os.path.exists(target_file):
                print(f"⚠ 跳过（已存在）: {filename}")
                duplicated_count += 1
            else:
                # 移动文件
                shutil.move(source_file, target_file)
                print(f"✓ 移动：{filename} → {category_id}/")
                moved_count += 1
        else:
            print(f"⚠ 未找到：{filename}")

# 复制 cross_dataset_generalization.png（如果存在）
source_file = os.path.join(base_dir, 'cross_dataset_generalization.png')
if os.path.exists(source_file):
    target_file = os.path.join(base_dir, 'cross_dataset', 'cross_dataset_generalization.png')
    if not os.path.exists(target_file):
        shutil.copy2(source_file, target_file)
        print(f"✓ 复制：cross_dataset_generalization.png → cross_dataset/")
        moved_count += 1

# 统计信息
print("\n" + "=" * 80)
print("图表整理完成")
print("=" * 80)
print(f"\n移动文件数：{moved_count}")
print(f"跳过文件数：{duplicated_count}")

# 保留的文件
remaining_files = os.listdir(source_dir)
if remaining_files:
    print(f"\nenhanced 目录剩余文件：{len(remaining_files)}")
    for f in remaining_files:
        print(f"  - {f}")

print("\n目录结构:")
for category_id, category_info in categories.items():
    target_dir = os.path.join(base_dir, category_id)
    if os.path.exists(target_dir):
        files = os.listdir(target_dir)
        print(f"\n{category_id}/ ({category_info['name']}): {len(files)} 个文件")
        for f in sorted(files)[:5]:  # 显示前 5 个
            print(f"  - {f}")
        if len(files) > 5:
            print(f"  ... 还有 {len(files) - 5} 个文件")

print("\n" + "=" * 80)
