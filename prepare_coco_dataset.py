import numpy as np
import os

# COCO数据集路径
COCO_PATH = "datasets/COCO/processed"

# 加载COCO数据集特征
img_feat = np.load(os.path.join(COCO_PATH, "img_features.npy"))
txt_feat = np.load(os.path.join(COCO_PATH, "txt_features.npy"))
labels = np.load(os.path.join(COCO_PATH, "labels.npy"))

print(f"COCO数据集加载完成：")
print(f"  图像特征形状: {img_feat.shape}")
print(f"  文本特征形状: {txt_feat.shape}")
print(f"  标签形状: {labels.shape}")
print(f"  总样本数: {img_feat.shape[0]}")

# 设置数据集分割参数
query_num = 100  # 查询集大小
init_train_num = 200  # 初始训练集大小
batch_size = 32  # 批次大小

# 确保数据集大小足够
if img_feat.shape[0] < query_num + init_train_num:
    raise ValueError(f"数据集大小不足，需要至少 {query_num + init_train_num} 个样本")

# 随机打乱数据
np.random.seed(42)  # 固定随机种子
total_samples = img_feat.shape[0]
indices = np.random.permutation(total_samples)

# 分割数据
query_indices = indices[:query_num]
init_train_indices = indices[query_num:query_num + init_train_num]
stream_indices = indices[query_num + init_train_num:]

# 构建查询集
query_data = {
    "img_feat": img_feat[query_indices],
    "txt_feat": txt_feat[query_indices],
    "labels": labels[query_indices]
}

# 构建初始训练集
init_train_data = {
    "img_feat": img_feat[init_train_indices],
    "txt_feat": txt_feat[init_train_indices],
    "labels": labels[init_train_indices]
}

# 构建流数据批次
stream_batches = []
for i in range(0, len(stream_indices), batch_size):
    batch_indices = stream_indices[i:i + batch_size]
    batch_data = {
        "img_feat": img_feat[batch_indices],
        "txt_feat": txt_feat[batch_indices],
        "labels": labels[batch_indices]
    }
    stream_batches.append(batch_data)

print(f"\n数据集分割完成：")
print(f"  查询集大小: {len(query_indices)}")
print(f"  初始训练集大小: {len(init_train_indices)}")
print(f"  流数据大小: {len(stream_indices)}")
print(f"  流数据批次数: {len(stream_batches)}")

# 保存dataset_split.npz
dataset_split = {
    "query": query_data,
    "init_train": init_train_data,
    "stream_batches": stream_batches
}

np.savez(os.path.join(COCO_PATH, "dataset_split.npz"), **dataset_split)
print(f"\ndataset_split.npz 保存完成")

# 生成label_split.npz
label_rates = ["rate_10%"]  # 10%的标签率
label_split = {}

for rate in label_rates:
    # 计算标签数量
    if rate == "rate_10%":
        labeled_ratio = 0.1
    elif rate == "rate_20%":
        labeled_ratio = 0.2
    elif rate == "rate_30%":
        labeled_ratio = 0.3
    else:
        labeled_ratio = 0.1
    
    # 为初始训练集生成掩码
    init_train_labeled_num = int(init_train_num * labeled_ratio)
    init_train_mask = np.zeros(init_train_num, dtype=bool)
    init_train_mask[:init_train_labeled_num] = True
    np.random.shuffle(init_train_mask)
    
    # 为流数据批次生成掩码
    stream_masks = []
    for batch in stream_batches:
        batch_size = len(batch["labels"])
        batch_labeled_num = int(batch_size * labeled_ratio)
        batch_mask = np.zeros(batch_size, dtype=bool)
        batch_mask[:batch_labeled_num] = True
        np.random.shuffle(batch_mask)
        stream_masks.append(batch_mask)
    
    label_split[rate] = {
        "init_train_mask": init_train_mask,
        "stream_masks": stream_masks
    }

# 保存label_split.npz
np.savez(os.path.join(COCO_PATH, "label_split.npz"), **label_split)
print(f"label_split.npz 保存完成")

print("\nCOCO数据集准备完成！")
