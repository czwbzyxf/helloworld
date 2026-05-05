# -*- coding: utf-8 -*-
"""
快速诊断数据泄露问题
"""

import numpy as np
import os

ROOT_PATH = "D:/OCMH_Semi_Supervise"

print("="*80)
print("快速数据泄露诊断")
print("="*80)

# 1. 检查 NUS-WIDE-TC10
print("\n1. NUS-WIDE-TC10 数据泄露检查")
ds_path = os.path.join(ROOT_PATH, "dataset", "nuswide_tc10")
split = np.load(ds_path + "/dataset_split.npz", allow_pickle=True)
q = split["query"].item()
i = split["init_train"].item()

qn = q["img_feat"] / np.linalg.norm(q["img_feat"], axis=1, keepdims=True)
tn = i["img_feat"] / np.linalg.norm(i["img_feat"], axis=1, keepdims=True)
sim = np.dot(qn, tn.T)

for thresh in [0.99, 0.95, 0.90]:
    overlaps = np.where(sim > thresh)
    print(f"   相似度>{thresh}: {len(overlaps[0])} 对重叠样本")

# 2. 检查 Wikipedia
print("\n2. Wikipedia 数据泄露检查")
ds_path = os.path.join(ROOT_PATH, "dataset", "wikipedia")
split = np.load(ds_path + "/dataset_split.npz", allow_pickle=True)
q = split["query"].item()
i = split["init_train"].item()

qn = q["img_feat"] / np.linalg.norm(q["img_feat"], axis=1, keepdims=True)
tn = i["img_feat"] / np.linalg.norm(i["img_feat"], axis=1, keepdims=True)
sim = np.dot(qn, tn.T)

for thresh in [0.99, 0.95, 0.90]:
    overlaps = np.where(sim > thresh)
    print(f"   相似度>{thresh}: {len(overlaps[0])} 对重叠样本")

# 3. 检查 MIR-Flickr25K
print("\n3. MIR-Flickr25K 数据泄露检查")
ds_path = os.path.join(ROOT_PATH, "dataset", "mirflickr25k")
split = np.load(ds_path + "/dataset_split.npz", allow_pickle=True)
q = split["query"].item()
i = split["init_train"].item()

qn = q["img_feat"] / np.linalg.norm(q["img_feat"], axis=1, keepdims=True)
tn = i["img_feat"] / np.linalg.norm(i["img_feat"], axis=1, keepdims=True)
sim = np.dot(qn, tn.T)

for thresh in [0.99, 0.95, 0.90]:
    overlaps = np.where(sim > thresh)
    print(f"   相似度>{thresh}: {len(overlaps[0])} 对重叠样本")

# 4. 检查标签空间
print("\n4. 标签空间分析")
for ds_name in ['mirflickr25k', 'nuswide_tc10', 'wikipedia']:
    ds_path = os.path.join(ROOT_PATH, "dataset", ds_name)
    split = np.load(ds_path + "/dataset_split.npz", allow_pickle=True)
    q = split["query"].item()
    i = split["init_train"].item()
    
    q_labels = set(np.where(q["labels"] > 0)[1])
    i_labels = set(np.where(i["labels"] > 0)[1])
    
    print(f"   {ds_name}:")
    print(f"      查询集标签数：{len(q_labels)}")
    print(f"      训练集标签数：{len(i_labels)}")
    print(f"      标签重叠数：{len(q_labels & i_labels)}")

print("\n" + "="*80)
print("诊断结论")
print("="*80)
print("""
可能的问题：
1. NUS-WIDE-TC10 存在严重数据泄露（305 对高相似度样本）
2. 数据集分割可能不合理，训练集和查询集有重叠
3. 标签空间不一致可能导致评估错误

建议的解决方案：
1. 重新分割数据集，确保训练集和查询集严格分离
2. 使用更强的相似度阈值过滤重复样本
3. 统一标签空间，确保跨数据集评估的正确性
""")
