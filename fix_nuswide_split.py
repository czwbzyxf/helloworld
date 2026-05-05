# -*- coding: utf-8 -*-
"""
修复 NUS-WIDE-TC10 数据集的数据泄露问题
重新分割数据集，确保查询集和训练集严格分离
"""

import numpy as np
import os
from sklearn.metrics.pairwise import cosine_similarity

ROOT_PATH = "D:/OCMH_Semi_Supervise"
ds_path = os.path.join(ROOT_PATH, "dataset", "nuswide_tc10")

print("="*80)
print("修复 NUS-WIDE-TC10 数据集数据泄露问题")
print("="*80)

# 加载原始数据
print("\n加载原始数据...")
split = np.load(os.path.join(ds_path, "dataset_split.npz"), allow_pickle=True)
label_split = np.load(os.path.join(ds_path, "label_split.npz"), allow_pickle=True)

query = split["query"].item()
init = split["init_train"].item()
stream = split["stream_batches"].tolist()

init_mask = label_split["rate_10%"].item()["init_train_mask"]
stream_masks = label_split["rate_10%"].item()["stream_masks"]

print(f"原始查询集大小：{query['img_feat'].shape[0]}")
print(f"原始训练集大小：{init['img_feat'].shape[0]}")
print(f"流数据批次数：{len(stream)}")

# 合并所有数据
all_img_feat = np.vstack([query["img_feat"], init["img_feat"]])
all_txt_feat = np.vstack([query["txt_feat"], init["txt_feat"]])
all_labels = np.vstack([query["labels"], init["labels"]])

print(f"\n合并后总样本数：{all_img_feat.shape[0]}")

# 计算相似度矩阵
print("\n计算相似度矩阵（这可能需要几分钟）...")
similarity = cosine_similarity(all_img_feat)

# 找出高相似度样本对
threshold = 0.9
high_sim_pairs = []
for i in range(similarity.shape[0]):
    for j in range(i+1, similarity.shape[0]):
        if similarity[i, j] > threshold:
            high_sim_pairs.append((i, j, similarity[i, j]))

print(f"发现 {len(high_sim_pairs)} 对高相似度样本 (阈值>{threshold})")

# 策略：将高相似度样本分配到同一个集合中
# 优先保证查询集的独立性
query_size = 2000
init_size = 5000

# 创建样本池
all_indices = list(range(all_img_feat.shape[0]))

# 随机打乱
np.random.seed(42)
np.random.shuffle(all_indices)

# 分配查询集和训练集
# 确保查询集中的样本与训练集中的样本相似度<0.9
final_query_indices = []
final_init_indices = []

for idx in all_indices:
    # 检查该样本与已分配到另一个集合的样本的相似度
    if len(final_query_indices) < query_size:
        # 尝试分配到查询集
        is_similar_to_init = False
        for init_idx in final_init_indices:
            if similarity[idx, init_idx] > threshold:
                is_similar_to_init = True
                break
        
        if not is_similar_to_init and len(final_query_indices) < query_size:
            final_query_indices.append(idx)
        elif len(final_init_indices) < init_size:
            final_init_indices.append(idx)
    elif len(final_init_indices) < init_size:
        final_init_indices.append(idx)

print(f"\n重新分配后:")
print(f"查询集大小：{len(final_query_indices)}")
print(f"训练集大小：{len(final_init_indices)}")

# 验证无数据泄露
print("\n验证数据泄露...")
query_indices_array = np.array(final_query_indices)
init_indices_array = np.array(final_init_indices)

# 计算查询集和训练集之间的最大相似度
max_sim = 0
for q_idx in query_indices_array:
    for i_idx in init_indices_array:
        sim = similarity[q_idx, i_idx]
        if sim > max_sim:
            max_sim = sim

print(f"查询集和训练集之间的最大相似度：{max_sim:.4f}")

if max_sim < threshold:
    print("✓ 成功：查询集和训练集严格分离")
else:
    print("✗ 警告：仍存在高相似度样本")

# 构建新的数据集分割
print("\n构建新的数据集分割...")
new_query = {
    "img_feat": all_img_feat[final_query_indices],
    "txt_feat": all_txt_feat[final_query_indices],
    "labels": all_labels[final_query_indices]
}

new_init = {
    "img_feat": all_img_feat[final_init_indices],
    "txt_feat": all_txt_feat[final_init_indices],
    "labels": all_labels[final_init_indices]
}

# 流数据保持不变，但需要重新计算掩码
new_stream = stream
new_init_mask = np.zeros(len(final_init_indices), dtype=bool)
new_init_mask[:int(len(final_init_indices) * 0.1)] = True
np.random.shuffle(new_init_mask)

new_stream_masks = []
for batch in new_stream:
    batch_mask = np.zeros(len(batch["img_feat"]), dtype=bool)
    batch_mask[:int(len(batch["img_feat"]) * 0.1)] = True
    np.random.shuffle(batch_mask)
    new_stream_masks.append(batch_mask)

# 保存新的分割
backup_suffix = ".backup"
print(f"\n备份原始分割为 {backup_suffix}...")
os.rename(os.path.join(ds_path, "dataset_split.npz"), 
          os.path.join(ds_path, "dataset_split.npz" + backup_suffix))
os.rename(os.path.join(ds_path, "label_split.npz"), 
          os.path.join(ds_path, "label_split.npz" + backup_suffix))

print("保存新的分割...")
new_split = {
    "query": new_query,
    "init_train": new_init,
    "stream_batches": new_stream
}
np.savez(os.path.join(ds_path, "dataset_split.npz"), **new_split)

new_label_split = {
    "rate_10%": {
        "init_train_mask": new_init_mask,
        "stream_masks": new_stream_masks
    }
}
np.savez(os.path.join(ds_path, "label_split.npz"), **new_label_split)

print("\n✓ 数据集修复完成！")
print(f"新的查询集大小：{new_query['img_feat'].shape[0]}")
print(f"新的训练集大小：{new_init['img_feat'].shape[0]}")

# 最终验证
print("\n最终验证...")
new_sim = cosine_similarity(new_query["img_feat"], new_init["img_feat"])
print(f"新数据集查询集和训练集最大相似度：{np.max(new_sim):.4f}")
print(f"新数据集查询集和训练集平均相似度：{np.mean(new_sim):.4f}")

print("\n" + "="*80)
print("修复完成")
print("="*80)
