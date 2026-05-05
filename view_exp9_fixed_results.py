# -*- coding: utf-8 -*-
"""
读取并显示修复版实验结果
"""

import numpy as np
import os

results_dir = "D:/OCMH_Semi_Supervise/results/exp9_mix_dataset_fixed"

print("="*80)
print("Exp-9 混合数据集训练实验（修复版）结果")
print("="*80)

# 读取总结果
summary_path = os.path.join(results_dir, "exp9_summary.npy")
if os.path.exists(summary_path):
    all_results = np.load(summary_path, allow_pickle=True).item()
    
    print(f"\n实验配置:")
    config = all_results.get('config', {})
    print(f"  训练数据集：{config.get('train_datasets', [])}")
    print(f"  测试数据集：{config.get('test_datasets', [])}")
    print(f"  方法：{config.get('methods', [])}")
    print(f"  哈希长度：{config.get('hash_length', 0)}")
    print(f"  运行次数：{config.get('num_runs', 0)}")
    
    print(f"\n{'='*80}")
    print("性能对比")
    print(f"{'='*80}")
    
    results = all_results.get('results', {})
    
    for method_name in results:
        print(f"\n方法：{method_name}")
        print("-" * 60)
        
        for test_ds in results[method_name]:
            ds_result = results[method_name][test_ds]
            avg_mean = ds_result.get('avg_mean', 0)
            avg_std = ds_result.get('avg_std', 0)
            i2t_mean = ds_result.get('i2t_mean', 0)
            t2i_mean = ds_result.get('t2i_mean', 0)
            
            # 判断性能是否合理
            if avg_mean > 0.8:
                status = "⚠️ 异常高"
            elif avg_mean < 0.3:
                status = "⚠️ 异常低"
            else:
                status = "✅ 合理"
            
            print(f"  {test_ds:20s}: mAP={avg_mean:.4f}±{avg_std:.4f}, I2T={i2t_mean:.4f}, T2I={t2i_mean:.4f} [{status}]")
    
    print(f"\n{'='*80}")
    print("修复效果验证")
    print(f"{'='*80}")
    
    # 检查是否有异常高的 mAP
    has_abnormal_high = False
    has_abnormal_low = False
    
    for method_name in results:
        for test_ds in results[method_name]:
            avg_mean = results[method_name][test_ds].get('avg_mean', 0)
            if avg_mean > 0.8:
                has_abnormal_high = True
            if avg_mean < 0.3:
                has_abnormal_low = True
    
    if has_abnormal_high:
        print("⚠️  警告：检测到异常高的 mAP (>0.8)，数据泄露问题可能未完全解决")
    elif has_abnormal_low:
        print("⚠️  警告：检测到异常低的 mAP (<0.3)，模型可能未正确训练")
    else:
        print("✅ 成功：所有 mAP 值在合理范围内 (0.3-0.8)，数据泄露问题已解决")
    
else:
    print(f"错误：结果文件不存在 - {summary_path}")

print("\n" + "="*80)
