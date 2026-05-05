# -*- coding: utf-8 -*-
"""
诊断数据泄露问题
检查训练数据和测试数据是否有重叠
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
    
    label_split = np.load(os.path.join(ds_path, "label_split.npz"), allow_pickle=True)
    init_mask = label_split["rate_10%"].item()["init_train_mask"]
    stream_masks = label_split["rate_10%"].item()["stream_masks"]
    
    return query, init, stream, init_mask, stream_masks

def check_data_overlap(train_data, test_data, threshold=0.99):
    """
    检查训练数据和测试数据是否有重叠
    通过计算特征相似度来判断
    """
    train_img = train_data["img_feat"]
    test_img = test_data["img_feat"]
    
    # 计算样本间的余弦相似度
    train_norm = train_img / (np.linalg.norm(train_img, axis=1, keepdims=True) + 1e-10)
    test_norm = test_img / (np.linalg.norm(test_img, axis=1, keepdims=True) + 1e-10)
    
    # 计算相似度矩阵
    similarity = np.dot(test_norm, train_norm.T)
    
    # 找出高相似度样本
    max_similarities = np.max(similarity, axis=1)
    overlap_indices = np.where(max_similarities > threshold)[0]
    
    return len(overlap_indices), max_similarities

print("="*80)
print("数据泄露诊断")
print("="*80)

# 检查各个数据集
datasets = ['mirflickr25k', 'nuswide_tc10', 'wikipedia', 'coco']

for ds_name in datasets:
    ds_path = os.path.join(ROOT_PATH, "dataset", ds_name)
    if not os.path.exists(ds_path):
        print(f"\n{ds_name}: 数据集不存在，跳过")
        continue
    
    print(f"\n{'='*60}")
    print(f"检查数据集：{ds_name}")
    print(f"{'='*60}")
    
    try:
        query, init, stream, init_mask, stream_masks = load_dataset(ds_name)
        
        print(f"查询集大小：{query['img_feat'].shape[0]}")
        print(f"初始训练集大小：{init['img_feat'].shape[0]}")
        print(f"流数据批次数：{len(stream)}")
        
        # 检查查询集和训练集是否有重叠
        overlap_num, max_sims = check_data_overlap(init, query)
        print(f"\n训练集和查询集重叠样本数：{overlap_num}")
        print(f"最大相似度统计：min={np.min(max_sims):.4f}, max={np.max(max_sims):.4f}, mean={np.mean(max_sims):.4f}")
        
        # 检查流数据和查询集是否有重叠
        if len(stream) > 0:
            stream_img = np.vstack([s["img_feat"] for s in stream])
            overlap_num, max_sims = check_data_overlap(stream_img, query)
            print(f"流数据和查询集重叠样本数：{overlap_num}")
        
        # 检查标签空间
        print(f"\n标签空间分析:")
        print(f"查询集标签形状：{query['labels'].shape}")
        print(f"训练集标签形状：{init['labels'].shape}")
        print(f"查询集唯一标签数：{np.sum(np.any(query['labels'] > 0, axis=0))}")
        print(f"训练集唯一标签数：{np.sum(np.any(init['labels'] > 0, axis=0))}")
        
    except Exception as e:
        print(f"错误：{e}")

print("\n" + "="*80)
print("混合数据集场景模拟")
print("="*80)

# 模拟混合数据集训练场景
print("\n场景：使用 MIR-Flickr25K + COCO 混合训练，在 Wikipedia 上测试")

# 加载 MIR-Flickr25K
mir_query, mir_init, mir_stream, mir_mask, mir_smasks = load_dataset('mirflickr25k')
print(f"\nMIR-Flickr25K 训练集大小：{mir_init['img_feat'].shape[0]}")

# 加载 COCO（如果存在）
coco_path = os.path.join(ROOT_PATH, "dataset", "coco")
if os.path.exists(coco_path):
    coco_split = np.load(os.path.join(coco_path, "dataset_split.npz"), allow_pickle=True)
    coco_init = coco_split["init_train"].item()
    print(f"COCO 训练集大小：{coco_init['img_feat'].shape[0]}")
    
    # 混合训练数据
    mixed_img = np.vstack([mir_init["img_feat"], coco_init["img_feat"]])
    mixed_labels = np.vstack([mir_init["labels"], coco_init["labels"]])
    print(f"混合后训练集大小：{mixed_img.shape[0]}")
else:
    mixed_img = mir_init["img_feat"]
    mixed_labels = mir_init["labels"]
    print("COCO 数据集不存在，仅使用 MIR-Flickr25K")

# 加载 Wikipedia 测试数据
wiki_query, wiki_init, wiki_stream, wiki_mask, wiki_smasks = load_dataset('wikipedia')
print(f"\nWikipedia 查询集大小：{wiki_query['img_feat'].shape[0]}")
print(f"Wikipedia 数据库大小：{wiki_init['img_feat'].shape[0]}")

# 关键检查：混合训练数据的标签是否与 Wikipedia 测试标签有重叠
print(f"\n标签空间重叠检查:")
print(f"混合训练集唯一标签数：{np.sum(np.any(mixed_labels > 0, axis=0))}")
print(f"Wikipedia 查询集唯一标签数：{np.sum(np.any(wiki_query['labels'] > 0, axis=0))}")
print(f"Wikipedia 数据库唯一标签数：{np.sum(np.any(wiki_init['labels'] > 0, axis=0))}")

# 计算标签重叠
train_label_set = set(np.where(mixed_labels > 0)[1])
wiki_query_label_set = set(np.where(wiki_query['labels'] > 0)[1])
wiki_db_label_set = set(np.where(wiki_init['labels'] > 0)[1])

print(f"\n训练集与 Wikipedia 查询集标签重叠数：{len(train_label_set & wiki_query_label_set)}")
print(f"训练集与 Wikipedia 数据库标签重叠数：{len(train_label_set & wiki_db_label_set)}")
print(f"Wikipedia 查询集与数据库标签重叠数：{len(wiki_query_label_set & wiki_db_label_set)}")

print("\n" + "="*80)
print("诊断完成")
print("="*80)
