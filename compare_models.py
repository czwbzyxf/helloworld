import numpy as np
import os
import time
import psutil

ROOT_PATH = "D:/OCMH_Semi_Supervise"

# 导入所有模型
import sys
sys.path.append('1_model')
from baseline_ocmh import OCMH as OCMH_baseline
from baseline_ssoch import SSOCH
from baseline_oesh import OESH
from baseline_ognmfh import OGNMFH
from proposed_method import ProposedMethod
from proposed_method_v2 import ProposedMethodV2
from proposed_method_v2_enhanced import ProposedMethodV2Enhanced
from proposed_method_v3 import ProposedMethodV3
from utils import calc_mAP

# 数据集配置
datasets = {
    "coco": {
        "path": "datasets/COCO/processed",
        "init_train_num": 200,
        "query_num": 100,
        "batch_size": 32,
        "label_rate": "rate_10%"
    },
    "mirflickr25k": {
        "path": "datasets/MIRFLICKR25K/processed",
        "init_train_num": 200,
        "query_num": 100,
        "batch_size": 32,
        "label_rate": "rate_10%"
    },
    "nuswide_tc10": {
        "path": "datasets/NUS-WIDE/processed",
        "init_train_num": 200,
        "query_num": 100,
        "batch_size": 32,
        "label_rate": "rate_10%"
    },
    "wikipedia": {
        "path": "datasets/WIKI/processed",
        "init_train_num": 200,
        "query_num": 100,
        "batch_size": 32,
        "label_rate": "rate_10%"
    }
}

# 模型配置
models = {
    "OCMH": {
        "class": OCMH_baseline,
        "params": {}
    },
    "SSOCH": {
        "class": SSOCH,
        "params": {}
    },
    "OESH": {
        "class": OESH,
        "params": {}
    },
    "OGNMFH": {
        "class": OGNMFH,
        "params": {
            "lambda_reg": 0.01,
            "graph_lambda": 0.001,
            "lr": 0.01
        }
    },
    "ProposedV2": {
        "class": ProposedMethodV2,
        "params": {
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
            "enable_innovation4": True,
            "enable_innovation5": True,
            "enable_innovation6": True,
            "use_adam": True,
            "use_memory_optimization": True
        }
    },
    "ProposedV2Enhanced": {
        "class": ProposedMethodV2Enhanced,
        "params": {
            "lambda_reg": 0.001,
            "lr": 0.01,
            "anchor_num": 50,
            "T_l": 50,
            "T_u": 500,
            "tau": 0.6,
            "dual_weight": 0.15,
            "enable_innovation1": True,
            "enable_innovation2": True,
            "enable_innovation3": True,
            "enable_innovation4": True,
            "enable_innovation5": True,
            "enable_innovation6": True,
            "use_adam": True,
            "use_memory_optimization": True
        }
    }
}

def get_memory_usage():
    """获取当前内存使用（MB）"""
    process = psutil.Process()
    return process.memory_info().rss / 1024 / 1024

def run_model_on_dataset(model_name, model_class, model_params, dataset_name, dataset_config):
    """在指定数据集上运行模型"""
    print(f"\n=== 运行 {model_name} on {dataset_name} ===")
    
    # 加载数据
    ds_path = os.path.join(ROOT_PATH, dataset_config["path"])
    print(f"数据集路径: {ds_path}")
    print(f"检查文件是否存在:")
    print(f"  dataset_split.npz: {os.path.exists(os.path.join(ds_path, 'dataset_split.npz'))}")
    print(f"  label_split.npz: {os.path.exists(os.path.join(ds_path, 'label_split.npz'))}")
    
    split_data = np.load(os.path.join(ds_path, "dataset_split.npz"), allow_pickle=True)
    label_split_data = np.load(os.path.join(ds_path, "label_split.npz"), allow_pickle=True)
    
    query_data = split_data["query"].item()
    init_train_data = split_data["init_train"].item()
    stream_batches = split_data["stream_batches"].tolist()
    
    # 对于大型数据集，使用更小的初始化训练集大小
    max_init_train_size = 200
    init_train_size = init_train_data["img_feat"].shape[0]
    if init_train_size > max_init_train_size:
        print(f"警告：数据集 {dataset_name} 的初始化训练集过大 ({init_train_size} 样本)，将减少到 {max_init_train_size} 样本")
        # 随机选择max_init_train_size个样本
        np.random.seed(42)
        indices = np.random.choice(init_train_size, size=max_init_train_size, replace=False)
        init_train_data["img_feat"] = init_train_data["img_feat"][indices]
        init_train_data["txt_feat"] = init_train_data["txt_feat"][indices]
        init_train_data["labels"] = init_train_data["labels"][indices]
    
    label_rate = dataset_config["label_rate"]
    init_train_mask = label_split_data[label_rate].item()["init_train_mask"]
    stream_masks = label_split_data[label_rate].item()["stream_masks"]
    
    # 确保init_train_mask的大小与init_train_data一致
    init_train_size = init_train_data["img_feat"].shape[0]
    if init_train_mask.shape[0] > init_train_size:
        init_train_mask = init_train_mask[:init_train_size]
        print(f"警告：调整init_train_mask大小为 {init_train_size}")
    
    # 模型初始化
    img_dim = init_train_data["img_feat"].shape[1]
    txt_dim = init_train_data["txt_feat"].shape[1]
    
    # 根据数据集设置合适的哈希长度，确保不超过特征维度
    if dataset_name == "wikipedia":
        hash_len = min(10, img_dim, txt_dim)  # Wikipedia文本特征只有10维
    else:
        hash_len = min(32, img_dim, txt_dim)  # 其他数据集使用32维
    
    if model_name == "Proposed":
        model = model_class(
            img_dim=img_dim,
            txt_dim=txt_dim,
            hash_len=hash_len,
            **model_params
        )
    else:
        model = model_class(
            img_dim=img_dim,
            txt_dim=txt_dim,
            hash_len=hash_len,
            **model_params
        )
    
    # 记录开始时间和内存
    start_time = time.time()
    start_memory = get_memory_usage()
    
    # 初始训练
    if model_name == "SSOCH":
        model.init_train(
            init_train_data["img_feat"],
            init_train_data["txt_feat"],
            init_train_data["labels"],
            init_train_mask
        )
    else:
        model.init_train(
            init_train_data["img_feat"],
            init_train_data["txt_feat"],
            init_train_data["labels"]
        )
    
    # 初始测试
    gen_hash_result = model.generate_hash(
        query_data["img_feat"], query_data["txt_feat"]
    )
    if len(gen_hash_result) == 3:
        # V2版本带融合哈希
        query_img_hash, query_txt_hash, query_fused_hash = gen_hash_result
    else:
        # 普通版本
        query_img_hash, query_txt_hash = gen_hash_result
    
    gen_hash_result = model.generate_hash(
        init_train_data["img_feat"], init_train_data["txt_feat"]
    )
    if len(gen_hash_result) == 3:
        # V2版本带融合哈希
        database_img_hash, database_txt_hash, database_fused_hash = gen_hash_result
    else:
        # 普通版本
        database_img_hash, database_txt_hash = gen_hash_result
    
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
        
        if model_name == "Proposed" or model_name == "ProposedV2" or model_name == "ProposedV3" or model_name == "ProposedV2Enhanced":
            model.online_update(
                batch["img_feat"], batch["txt_feat"], batch["labels"], batch_mask
            )
        elif model_name == "SSOCH":
            model.online_update(
                batch["img_feat"], batch["txt_feat"], batch["labels"], batch_mask
            )
        else:
            # 其他模型使用全部数据作为标记数据
            model.online_update(
                batch["img_feat"], batch["txt_feat"], batch["labels"]
            )
        
        batch_time = time.time() - batch_start
        update_times.append(batch_time)
        
        # 每50个批次测试一次，减少内存使用
        if (batch_idx + 1) % 50 == 0 or batch_idx == len(stream_batches) - 1:
            # 只使用初始训练集和最近的10个批次来测试，减少内存使用
            recent_batches = stream_batches[max(0, batch_idx - 9):batch_idx + 1]
            database_img = np.concatenate(
                [init_train_data["img_feat"]] + [b["img_feat"] for b in recent_batches]
            )
            database_txt = np.concatenate(
                [init_train_data["txt_feat"]] + [b["txt_feat"] for b in recent_batches]
            )
            database_label = np.concatenate(
                [init_train_data["labels"]] + [b["labels"] for b in recent_batches]
            )
            
            gen_hash_result = model.generate_hash(
                query_data["img_feat"], query_data["txt_feat"]
            )
            if len(gen_hash_result) == 3:
                # V2版本带融合哈希
                query_img_hash, query_txt_hash, query_fused_hash = gen_hash_result
            else:
                # 普通版本
                query_img_hash, query_txt_hash = gen_hash_result
            
            gen_hash_result = model.generate_hash(database_img, database_txt)
            if len(gen_hash_result) == 3:
                # V2版本带融合哈希
                database_img_hash, database_txt_hash, database_fused_hash = gen_hash_result
            else:
                # 普通版本
                database_img_hash, database_txt_hash = gen_hash_result
            
            i2t_map = calc_mAP(query_img_hash, query_data["labels"],
                             database_txt_hash, database_label)
            t2i_map = calc_mAP(query_txt_hash, query_data["labels"],
                             database_img_hash, database_label)
            
            map_history.append([batch_idx + 1, i2t_map, t2i_map])
            
            print(f"批次 {batch_idx + 1}: I2T={i2t_map:.4f}, T2I={t2i_map:.4f}")
    
    # 记录结束时间和内存
    end_time = time.time()
    end_memory = get_memory_usage()
    
    # 计算统计信息
    total_time = end_time - start_time
    peak_memory = end_memory - start_memory
    avg_update_time = np.mean(update_times) * 1000 if update_times else 0
    
    # 获取最终性能
    if map_history:
        final_batch, final_i2t, final_t2i = map_history[-1]
        final_avg = (final_i2t + final_t2i) / 2
    else:
        final_i2t, final_t2i, final_avg = 0, 0, 0
    
    result = {
        "model": model_name,
        "dataset": dataset_name,
        "i2t_map": final_i2t,
        "t2i_map": final_t2i,
        "avg_map": final_avg,
        "total_time": total_time,
        "avg_update_time": avg_update_time,
        "peak_memory": peak_memory
    }
    
    print(f"\n{model_name} on {dataset_name} 完成：")
    print(f"  最终精度：I2T={final_i2t:.4f}, T2I={final_t2i:.4f}, Avg={final_avg:.4f}")
    print(f"  总时间：{total_time:.2f}秒")
    print(f"  平均更新时间：{avg_update_time:.2f}毫秒")
    print(f"  峰值内存：{peak_memory:.2f}MB")
    
    return result

def main():
    """主函数"""
    print("=== 模型对比实验 ===")
    print(f"开始时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    all_results = []
    
    # 遍历所有数据集
    for dataset_name, dataset_config in datasets.items():
        print(f"\n\n=================== 数据集：{dataset_name} ===================")
        
        # 只运行 ProposedV2Enhanced 模型
        model_name = "ProposedV2Enhanced"
        if model_name in models:
            try:
                model_config = models[model_name]
                result = run_model_on_dataset(
                    model_name,
                    model_config["class"],
                    model_config["params"],
                    dataset_name,
                    dataset_config
                )
                all_results.append(result)
                
                # 保存中间结果
                os.makedirs(os.path.join(ROOT_PATH, "results", "comparison"), exist_ok=True)
                np.save(
                    os.path.join(ROOT_PATH, "results", "comparison", f"{model_name}_{dataset_name}_result.npy"),
                    np.array(result)
                )
            except Exception as e:
                print(f"运行 {model_name} on {dataset_name} 时出错：{e}")
                import traceback
                traceback.print_exc()
                continue
    
    # 生成详细的对比报告
    print("\n\n=== 对比实验结果汇总 ===")
    print("=" * 80)
    print(f"{'模型':<10} {'数据集':<15} {'I2T mAP':<10} {'T2I mAP':<10} {'Avg mAP':<10} {'时间(s)':<10} {'内存(MB)':<10}")
    print("=" * 80)
    
    for result in all_results:
        print(f"{result['model']:<10} {result['dataset']:<15} {result['i2t_map']:<10.4f} {result['t2i_map']:<10.4f} {result['avg_map']:<10.4f} {result['total_time']:<10.2f} {result['peak_memory']:<10.2f}")
    
    # 保存所有结果
    os.makedirs(os.path.join(ROOT_PATH, "results", "comparison"), exist_ok=True)
    np.save(
        os.path.join(ROOT_PATH, "results", "comparison", "all_results.npy"),
        np.array(all_results, dtype=object)
    )
    
    print("\n" + "=" * 80)
    print(f"实验完成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")

if __name__ == "__main__":
    main()
