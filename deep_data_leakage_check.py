# -*- coding: utf-8 -*-
"""
深入检查数据泄露问题
特别关注 NUS-WIDE-TC10 的重叠样本
"""

import numpy as np
import os

ROOT_PATH = "D:/OCMH_Semi_Supervise"

def load_dataset(ds_name):
    """加载数据集"""
    if ds_name == "nuswide":
        ds_path = os.path.join(ROOT_PATH, "dataset", "nuswide_tc10")
    else:
        ds_path = os.path.join(ROOT_PATH, "dataset", ds_name)
    
    split = np.load(os.path.join(ds_path, "dataset_split.npz"), allow_pickle=True)
    query = split["query"].item()
    init = split["init_train"].item()
    stream = split["stream_batches"].tolist()
    
    return query, init, stream

print("="*80)
print("深入数据泄露检查")
print("="*80)

# 重点检查 NUS-WIDE-TC10
ds_name = "nuswide_tc10"
ds_path = os.path.join(ROOT_PATH, "dataset", ds_name)
query, init, stream = load_dataset(ds_name)

print(f"\n数据集：{ds_name}")
print(f"查询集大小：{query['img_feat'].shape[0]}")
print(f"初始训练集大小：{init['img_feat'].shape[0]}")

# 计算所有查询样本和训练样本的相似度
query_img = query['img_feat']
train_img = init['img_feat']

# 归一化
query_norm = query_img / (np.linalg.norm(query_img, axis=1, keepdims=True) + 1e-10)
train_norm = train_img / (np.linalg.norm(train_img, axis=1, keepdims=True) + 1e-10)

# 计算相似度矩阵
similarity = np.dot(query_norm, train_norm.T)

# 找出高相似度样本对
threshold = 0.95
overlap_pairs = []
for i in range(query_norm.shape[0]):
    for j in range(train_norm.shape[0]):
        if similarity[i, j] > threshold:
            overlap_pairs.append((i, j, similarity[i, j]))

print(f"\n发现 {len(overlap_pairs)} 对高相似度样本 (阈值>{threshold}):")
for i, j, sim in overlap_pairs[:20]:  # 只显示前 20 个
    print(f"  查询样本 {i} <-> 训练样本 {j}, 相似度={sim:.6f}")

# 检查这些样本的标签是否相同
print("\n检查重叠样本的标签:")
for i, j, sim in overlap_pairs[:5]:
    query_labels = np.where(query['labels'][i] > 0)[0]
    train_labels = np.where(init['labels'][j] > 0)[0]
    print(f"  查询样本 {i} 标签：{query_labels}")
    print(f"  训练样本 {j} 标签：{train_labels}")
    print(f"  标签重叠：{set(query_labels) & set(train_labels)}")

# 检查 COCO 数据集
print("\n" + "="*80)
print("检查 COCO 数据集")
print("="*80)

coco_path = os.path.join(ROOT_PATH, "dataset", "coco")
if os.path.exists(coco_path):
    coco_split = np.load(os.path.join(coco_path, "dataset_split.npz"), allow_pickle=True)
    coco_query = coco_split["query"].item()
    coco_init = coco_split["init_train"].item()
    
    print(f"COCO 查询集大小：{coco_query['img_feat'].shape[0]}")
    print(f"COCO 初始训练集大小：{coco_init['img_feat'].shape[0]}")
    
    # 检查 COCO 内部的数据泄露
    coco_query_norm = coco_query['img_feat'] / (np.linalg.norm(coco_query['img_feat'], axis=1, keepdims=True) + 1e-10)
    coco_init_norm = coco_init['img_feat'] / (np.linalg.norm(coco_init['img_feat'], axis=1, keepdims=True) + 1e-10)
    coco_similarity = np.dot(coco_query_norm, coco_init_norm.T)
    
    coco_overlaps = np.where(coco_similarity > threshold)
    print(f"COCO 内部训练集和查询集重叠样本数：{len(coco_overlaps[0])}")
    
    # 检查 COCO 与其他数据集的重叠
    print("\n检查 COCO 与其他数据集的重叠:")
    for other_ds in ['mirflickr25k', 'nuswide_tc10', 'wikipedia']:
        other_path = os.path.join(ROOT_PATH, "dataset", other_ds)
        if not os.path.exists(other_path):
            continue
        
        other_query, other_init, _ = load_dataset(other_ds)
        
        # 检查 COCO 训练集与其他数据集查询集的重叠
        other_query_norm = other_query['img_feat'] / (np.linalg.norm(other_query['img_feat'], axis=1, keepdims=True) + 1e-10)
        coco_other_sim = np.dot(other_query_norm, coco_init_norm.T)
        
        overlaps = np.where(coco_other_sim > threshold)
        if len(overlaps[0]) > 0:
            print(f"  COCO 训练集与 {other_ds} 查询集重叠：{len(overlaps[0])} 个样本")
        else:
            print(f"  COCO 训练集与 {other_ds} 查询集无重叠")
else:
    print("COCO 数据集不存在")

print("\n" + "="*80)
print("检查完成")
print("="*80)
