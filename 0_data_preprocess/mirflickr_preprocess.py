import numpy as np
import scipy.io as sio
import os
import warnings

warnings.filterwarnings("ignore")


ROOT_PATH = "D:/OCMH_Semi_Supervise"
SEED = 42
np.random.seed(SEED)

QUERY_NUM = 1000  # 固定查询集1000样本
INIT_TRAIN_NUM = 2000  # 初始训练集2000样本
BATCH_SIZE = 128  # 流数据单批次128样本
LABEL_RATES = [0.05, 0.1, 0.2]  # 3组标记率


def l2_normalize(feat):
    """L2归一化，保证每个样本特征模长=1"""
    norm = np.linalg.norm(feat, axis=1, keepdims=True)
    norm[norm == 0] = 1e-8
    return feat / norm


def main():
    print("开始处理MIR-Flickr 25K数据集...")
    ds_path = os.path.join(ROOT_PATH, "dataset", "mirflickr25k")

    # 1. 加载原始数据 + 修复特征维度
    print("1. 加载数据并修复特征维度...")
    # 加载图像特征，4维展平为2维
    img_feat_4d = np.load(os.path.join(ds_path, "images.cnnf5.npy"))
    img_feat = img_feat_4d.reshape(img_feat_4d.shape[0], -1)  # 展平为(N, 9216)，适配模型
    # 加载文本特征和标签
    txt_feat = sio.loadmat(os.path.join(ds_path, "texts.flickr25k.mat"))["texts"]
    labels = sio.loadmat(os.path.join(ds_path, "labels.flickr25k.mat"))["labels"]

    # 统一样本数（取最小的样本数，避免维度不匹配）
    min_sample = min(img_feat.shape[0], txt_feat.shape[0], labels.shape[0])
    img_feat = img_feat[:min_sample]
    txt_feat = txt_feat[:min_sample]
    labels = labels[:min_sample]

    # 2. 标准化处理
    print("2. 标准化特征与标签...")
    img_feat_norm = l2_normalize(img_feat)
    txt_feat_norm = l2_normalize(txt_feat)
    labels_onehot = np.where(labels >= 1, 1, 0)  # 标签转为0/1格式

    # 校验维度
    print(f"✅ 数据维度校验：")
    print(f"  图像特征：{img_feat_norm.shape}")
    print(f"  文本特征：{txt_feat_norm.shape}")
    print(f"  标签矩阵：{labels_onehot.shape}")

    # 3. 固定划分数据集
    print("3. 划分查询集/初始训练集/流数据...")
    total_samples = img_feat_norm.shape[0]
    indices = np.arange(total_samples)
    np.random.shuffle(indices)

    # 划分查询集（全程不参与训练，仅用于测试）
    query_indices = indices[:QUERY_NUM]
    remain_indices = indices[QUERY_NUM:]

    # 划分初始训练集（冷启动）
    init_train_indices = remain_indices[:INIT_TRAIN_NUM]
    stream_indices = remain_indices[INIT_TRAIN_NUM:]

    # 划分流数据批次
    stream_batches = []
    for i in range(0, len(stream_indices), BATCH_SIZE):
        batch_indices = stream_indices[i:i + BATCH_SIZE]
        stream_batches.append({
            "img_feat": img_feat_norm[batch_indices],
            "txt_feat": txt_feat_norm[batch_indices],
            "labels": labels_onehot[batch_indices]
        })

    # 4. 半监督标记/未标记划分（修复标记率错误）
    print("4. 生成半监督标记掩码...")
    label_split_result = {}
    total_train_samples = len(init_train_indices) + len(stream_indices)

    for rate in LABEL_RATES:
        # 初始训练集标记划分
        init_train_size = len(init_train_indices)
        init_label_num = max(1, int(init_train_size * rate))
        init_label_indices = np.random.choice(init_train_size, size=init_label_num, replace=False)
        init_mask = np.zeros(init_train_size)
        init_mask[init_label_indices] = 1

        # 流数据每个批次的标记划分
        stream_masks = []
        total_stream_label = 0
        for batch in stream_batches:
            batch_size = batch["img_feat"].shape[0]
            batch_label_num = max(1, int(batch_size * rate))
            batch_label_indices = np.random.choice(batch_size, size=batch_label_num, replace=False)
            batch_mask = np.zeros(batch_size)
            batch_mask[batch_label_indices] = 1
            stream_masks.append(batch_mask)
            total_stream_label += np.sum(batch_mask)

        # 计算实际标记率
        actual_rate = (np.sum(init_mask) + total_stream_label) / total_train_samples
        label_split_result[f"rate_{int(rate * 100)}%"] = {
            "init_train_mask": init_mask,
            "stream_masks": stream_masks
        }
        print(f"  ✅ {int(rate * 100)}%标记率划分完成，实际标记率：{actual_rate:.4f}")

    # 5. 保存所有处理结果
    print("5. 保存处理结果...")
    # 保存标准化特征
    np.save(os.path.join(ds_path, "img_feat.npy"), img_feat_norm)
    np.save(os.path.join(ds_path, "txt_feat.npy"), txt_feat_norm)
    np.save(os.path.join(ds_path, "labels.npy"), labels_onehot)

    # 保存数据集划分结果（修复保存格式，避免加载报错）
    split_result = {
        "query": {
            "img_feat": img_feat_norm[query_indices],
            "txt_feat": txt_feat_norm[query_indices],
            "labels": labels_onehot[query_indices]
        },
        "init_train": {
            "img_feat": img_feat_norm[init_train_indices],
            "txt_feat": txt_feat_norm[init_train_indices],
            "labels": labels_onehot[init_train_indices]
        },
        "stream_batches": stream_batches
    }
    np.savez(os.path.join(ds_path, "dataset_split.npz"), **split_result, allow_pickle=True)

    # 保存半监督划分结果
    np.savez(os.path.join(ds_path, "label_split.npz"), **label_split_result, allow_pickle=True)

    print("\n🎉 MIR-Flickr 25K数据集预处理完成！所有实验所需数据已准备好，可以开始跑实验了！")


if __name__ == "__main__":
    main()