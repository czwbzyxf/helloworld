import numpy as np
import os
import time

ROOT_PATH = "D:/OCMH_Semi_Supervise"

# 导入模型和工具
import sys
sys.path.append('1_model')
from proposed_method import ProposedMethod
from utils import calc_mAP

# 数据集配置
dataset_config = {
    "path": "dataset/mirflickr25k",
    "label_rate": "rate_10%"
}

# 基础参数
base_params = {
    "lambda_reg": 0.01,
    "lr": 0.001,
    "anchor_num": 50,
    "T_l": 50,
    "T_u": 500,
    "tau": 0.5,
    "dual_weight": 0.05,
    "enable_innovation1": True,
    "enable_innovation2": True,
    "enable_innovation3": True,
    "use_adam": True,
    "use_memory_optimization": True
}

# 参数敏感性测试参数
param_tests = [
    {
        "param_name": "hash_length",
        "param_values": [16, 32, 64],
        "description": "哈希码长度"
    },
    {
        "param_name": "batch_size",
        "param_values": [64, 128, 256],
        "description": "批次大小"
    },
    {
        "param_name": "label_rate",
        "param_values": ["rate_5%", "rate_10%", "rate_20%"],
        "description": "标记率"
    },
    {
        "param_name": "lr",
        "param_values": [0.0001, 0.001, 0.01],
        "description": "学习率"
    },
    {
        "param_name": "anchor_num",
        "param_values": [25, 50, 100],
        "description": "锚点数量"
    }
]

def run_param_test(param_name, param_value, dataset_config, label_rate=None):
    """运行特定参数测试"""
    print(f"\n=== 测试 {param_name} = {param_value} ===")
    
    # 加载数据
    ds_path = os.path.join(ROOT_PATH, dataset_config["path"])
    split_data = np.load(os.path.join(ds_path, "dataset_split.npz"), allow_pickle=True)
    
    # 使用指定的标记率
    if label_rate is None:
        label_rate = dataset_config["label_rate"]
    
    label_split_data = np.load(os.path.join(ds_path, "label_split.npz"), allow_pickle=True)
    
    query_data = split_data["query"].item()
    init_train_data = split_data["init_train"].item()
    stream_batches = split_data["stream_batches"].tolist()
    
    init_train_mask = label_split_data[label_rate].item()["init_train_mask"]
    stream_masks = label_split_data[label_rate].item()["stream_masks"]
    
    # 模型初始化
    img_dim = init_train_data["img_feat"].shape[1]
    txt_dim = init_train_data["txt_feat"].shape[1]
    
    # 设置参数
    model_params = base_params.copy()
    
    if param_name == "hash_length":
        hash_len = param_value
    else:
        hash_len = 32
        if param_name != "label_rate":
            model_params[param_name] = param_value
    
    model = ProposedMethod(
        img_dim=img_dim,
        txt_dim=txt_dim,
        hash_len=hash_len,
        **model_params
    )
    
    # 记录开始时间
    start_time = time.time()
    
    # 初始训练
    model.init_train(
        init_train_data["img_feat"],
        init_train_data["txt_feat"],
        init_train_data["labels"]
    )
    
    # 初始测试
    query_img_hash, query_txt_hash = model.generate_hash(
        query_data["img_feat"], query_data["txt_feat"]
    )
    database_img_hash, database_txt_hash = model.generate_hash(
        init_train_data["img_feat"], init_train_data["txt_feat"]
    )
    
    i2t_map = calc_mAP(query_img_hash, query_data["labels"], 
                       database_txt_hash, init_train_data["labels"])
    t2i_map = calc_mAP(query_txt_hash, query_data["labels"],
                       database_img_hash, init_train_data["labels"])
    
    print(f"初始精度：I2T={i2t_map:.4f}, T2I={t2i_map:.4f}")
    
    # 流数据在线更新
    map_history = []
    update_times = []
    
    for batch_idx, (batch, batch_mask) in enumerate(zip(stream_batches, stream_masks)):
        batch_start = time.time()
        
        model.online_update(
            batch["img_feat"], batch["txt_feat"], batch["labels"], batch_mask
        )
        
        batch_time = time.time() - batch_start
        update_times.append(batch_time)
        
        # 每10个批次测试一次
        if (batch_idx + 1) % 10 == 0 or batch_idx == len(stream_batches) - 1:
            # 生成数据库哈希码
            database_img = np.concatenate(
                [init_train_data["img_feat"]] + [b["img_feat"] for b in stream_batches[:batch_idx + 1]]
            )
            database_txt = np.concatenate(
                [init_train_data["txt_feat"]] + [b["txt_feat"] for b in stream_batches[:batch_idx + 1]]
            )
            database_label = np.concatenate(
                [init_train_data["labels"]] + [b["labels"] for b in stream_batches[:batch_idx + 1]]
            )
            
            query_img_hash, query_txt_hash = model.generate_hash(
                query_data["img_feat"], query_data["txt_feat"]
            )
            database_img_hash, database_txt_hash = model.generate_hash(database_img, database_txt)
            
            i2t_map = calc_mAP(query_img_hash, query_data["labels"],
                             database_txt_hash, database_label)
            t2i_map = calc_mAP(query_txt_hash, query_data["labels"],
                             database_img_hash, database_label)
            
            map_history.append([batch_idx + 1, i2t_map, t2i_map])
            
            print(f"批次 {batch_idx + 1}: I2T={i2t_map:.4f}, T2I={t2i_map:.4f}")
    
    # 记录结束时间
    end_time = time.time()
    
    # 计算统计信息
    total_time = end_time - start_time
    avg_update_time = np.mean(update_times) * 1000 if update_times else 0
    
    # 获取最终性能
    if map_history:
        final_batch, final_i2t, final_t2i = map_history[-1]
        final_avg = (final_i2t + final_t2i) / 2
    else:
        final_i2t, final_t2i, final_avg = 0, 0, 0
    
    result = {
        "param_name": param_name,
        "param_value": param_value,
        "i2t_map": final_i2t,
        "t2i_map": final_t2i,
        "avg_map": final_avg,
        "total_time": total_time,
        "avg_update_time": avg_update_time
    }
    
    print(f"\n测试完成：")
    print(f"  最终精度：I2T={final_i2t:.4f}, T2I={final_t2i:.4f}, Avg={final_avg:.4f}")
    print(f"  总时间：{total_time:.2f}秒")
    print(f"  平均更新时间：{avg_update_time:.2f}毫秒")
    
    return result

def main():
    """主函数"""
    print("=== 参数敏感性分析 ===")
    print(f"开始时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    all_results = []
    
    # 遍历所有参数测试
    for param_test in param_tests:
        param_name = param_test["param_name"]
        param_values = param_test["param_values"]
        description = param_test["description"]
        
        print(f"\n\n=================== 测试 {description} ===================")
        
        for param_value in param_values:
            try:
                # 对于标记率，需要特殊处理
                if param_name == "label_rate":
                    result = run_param_test(
                        param_name,
                        param_value,
                        dataset_config,
                        label_rate=param_value
                    )
                else:
                    result = run_param_test(
                        param_name,
                        param_value,
                        dataset_config
                    )
                
                all_results.append(result)
                
                # 保存中间结果
                os.makedirs(os.path.join(ROOT_PATH, "results", "param_sensitivity"), exist_ok=True)
                np.save(
                    os.path.join(ROOT_PATH, "results", "param_sensitivity", f"{param_name}_{param_value}.npy"),
                    np.array(result)
                )
            except Exception as e:
                print(f"测试 {param_name}={param_value} 时出错：{e}")
                continue
    
    # 生成详细的参数敏感性报告
    print("\n\n=== 参数敏感性分析结果汇总 ===")
    print("=" * 90)
    print(f"{'参数':<15} {'值':<10} {'I2T mAP':<10} {'T2I mAP':<10} {'Avg mAP':<10} {'时间(s)':<10} {'更新时间(ms)':<15}")
    print("=" * 90)
    
    for result in all_results:
        print(f"{result['param_name']:<15} {result['param_value']:<10} {result['i2t_map']:<10.4f} {result['t2i_map']:<10.4f} {result['avg_map']:<10.4f} {result['total_time']:<10.2f} {result['avg_update_time']:<15.2f}")
    
    # 分析最优参数
    print("\n\n=== 最优参数分析 ===")
    print("=" * 60)
    
    for param_test in param_tests:
        param_name = param_test["param_name"]
        param_results = [r for r in all_results if r["param_name"] == param_name]
        
        if param_results:
            # 按平均mAP排序
            param_results.sort(key=lambda x: x["avg_map"], reverse=True)
            best_result = param_results[0]
            
            print(f"{param_test['description']}最优值：{best_result['param_value']}")
            print(f"  对应性能：Avg mAP={best_result['avg_map']:.4f}")
            print(f"  时间：{best_result['total_time']:.2f}秒")
            print()
    
    # 保存所有结果
    os.makedirs(os.path.join(ROOT_PATH, "results", "param_sensitivity"), exist_ok=True)
    np.save(
        os.path.join(ROOT_PATH, "results", "param_sensitivity", "all_param_results.npy"),
        np.array(all_results, dtype=object)
    )
    
    print("\n" + "=" * 90)
    print(f"实验完成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")

if __name__ == "__main__":
    main()
