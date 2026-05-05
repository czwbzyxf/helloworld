import numpy as np
import os
import warnings

warnings.filterwarnings("ignore")


ROOT_PATH = "D:/OCMH_Semi_Supervise"


# ========================================================================

class OCMH:
    def __init__(self, img_dim, txt_dim, hash_len, lambda_reg=0.01, lr=0.01):
        """
        OCMH在线跨模态哈希基线模型
        :param img_dim: 图像特征维度
        :param txt_dim: 文本特征维度
        :param hash_len: 哈希码长度
        :param lambda_reg: 正则化系数
        :param lr: 学习率
        """
        self.hash_len = hash_len
        self.lambda_reg = lambda_reg
        self.lr = lr

        # 初始化哈希投影矩阵
        self.W_img = np.random.randn(img_dim, hash_len) * 0.01
        self.W_txt = np.random.randn(txt_dim, hash_len) * 0.01

        # 锚点库（用于增量更新）
        self.anchor_img = None
        self.anchor_txt = None
        self.anchor_label = None

    def _calc_similarity(self, label1, label2):
        """计算语义相似性矩阵：同类别为1，不同为-1"""
        # 多标签场景，有共同标签即为相似
        sim = np.dot(label1, label2.T)
        sim = np.where(sim > 0, 1, -1)
        return sim

    def _discrete_hash(self, feat, W):
        """生成离散哈希码（-1/1）"""
        hash_val = np.dot(feat, W)
        return np.sign(hash_val)

    def init_train(self, init_img, init_txt, init_label, anchor_num=50):
        """模型冷启动：用初始训练集初始化模型"""
        print("开始模型初始化训练...")
        # 随机选择锚点
        anchor_idx = np.random.choice(init_img.shape[0], size=anchor_num, replace=False)
        self.anchor_img = init_img[anchor_idx]
        self.anchor_txt = init_txt[anchor_idx]
        self.anchor_label = init_label[anchor_idx]

        # 计算相似性矩阵
        S = self._calc_similarity(init_label, self.anchor_label)

        # 初始化投影矩阵（闭式解）
        for _ in range(3):
            # 更新图像投影矩阵
            H_txt = self._discrete_hash(self.anchor_txt, self.W_txt)
            term1 = np.dot(init_img.T, np.dot(S, H_txt))
            term2 = self.lambda_reg * self.W_img
            self.W_img = self.W_img + self.lr * (term1 - term2)

            # 更新文本投影矩阵
            H_img = self._discrete_hash(self.anchor_img, self.W_img)
            term1 = np.dot(init_txt.T, np.dot(S, H_img))
            term2 = self.lambda_reg * self.W_txt
            self.W_txt = self.W_txt + self.lr * (term1 - term2)

        print("✅ 模型初始化完成！")

    def online_update(self, batch_img, batch_txt, batch_label):
        """在线增量更新：流数据批次到达后更新模型"""
        # 计算批次与锚点的相似性矩阵
        S = self._calc_similarity(batch_label, self.anchor_label)

        # 增量更新投影矩阵
        for _ in range(3):
            H_txt = self._discrete_hash(self.anchor_txt, self.W_txt)
            term1 = np.dot(batch_img.T, np.dot(S, H_txt))
            term2 = self.lambda_reg * self.W_img
            self.W_img = self.W_img + self.lr * (term1 - term2)

            H_img = self._discrete_hash(self.anchor_img, self.W_img)
            term1 = np.dot(batch_txt.T, np.dot(S, H_img))
            term2 = self.lambda_reg * self.W_txt
            self.W_txt = self.W_txt + self.lr * (term1 - term2)

    def generate_hash(self, img_feat, txt_feat):
        """生成图像和文本的哈希码"""
        img_hash = self._discrete_hash(img_feat, self.W_img)
        txt_hash = self._discrete_hash(txt_feat, self.W_txt)
        return img_hash, txt_hash


# ===================== 检索精度指标计算函数 =====================
def calc_mAP(query_hash, query_label, database_hash, database_label, top_k=50):
    """计算mAP（平均精度均值），核心检索精度指标"""
    num_query = query_hash.shape[0]
    ap_list = []

    for i in range(num_query):
        # 计算汉明距离
        hamming_dist = np.sum(np.abs(query_hash[i] - database_hash) / 2, axis=1)
        # 按距离从小到大排序
        sorted_idx = np.argsort(hamming_dist)[:top_k]
        # 计算相关样本
        sorted_label = database_label[sorted_idx]
        rel = np.dot(sorted_label, query_label[i].T) > 0
        rel_num = np.sum(rel)

        if rel_num == 0:
            ap_list.append(0)
            continue

        # 计算AP
        precision = np.cumsum(rel) / (np.arange(len(rel)) + 1)
        ap = np.sum(precision * rel) / rel_num
        ap_list.append(ap)

    return np.mean(ap_list)


# ===================== 主实验流程 =====================
if __name__ == "__main__":
    print("========== OCMH基线模型实验 ==========")
    # 1. 加载预处理好的MIR-Flickr数据集（修复加载逻辑）
    ds_path = os.path.join(ROOT_PATH, "dataset", "mirflickr25k")
    split_data = np.load(os.path.join(ds_path, "dataset_split.npz"), allow_pickle=True)

    # 加载数据（修复后的正确写法）
    query_data = split_data["query"].item()
    init_train_data = split_data["init_train"].item()
    stream_batches = split_data["stream_batches"].tolist()

    # 2. 模型初始化
    img_dim = init_train_data["img_feat"].shape[1]
    txt_dim = init_train_data["txt_feat"].shape[1]
    hash_len = 32  # 32位哈希码，领域主流设置

    model = OCMH(img_dim=img_dim, txt_dim=txt_dim, hash_len=hash_len)

    # 3. 初始训练（冷启动）
    model.init_train(
        init_img=init_train_data["img_feat"],
        init_txt=init_train_data["txt_feat"],
        init_label=init_train_data["labels"]
    )

    # 4. 初始模型精度测试
    query_img_hash, query_txt_hash = model.generate_hash(query_data["img_feat"], query_data["txt_feat"])
    database_img_hash, database_txt_hash = model.generate_hash(init_train_data["img_feat"], init_train_data["txt_feat"])

    i2t_map = calc_mAP(query_img_hash, query_data["labels"], database_txt_hash, init_train_data["labels"])
    t2i_map = calc_mAP(query_txt_hash, query_data["labels"], database_img_hash, init_train_data["labels"])
    print(f"初始训练完成，初始精度：")
    print(f"  图像检索文本(I2T) mAP@50: {i2t_map:.4f}")
    print(f"  文本检索图像(T2I) mAP@50: {t2i_map:.4f}")

    # 5. 流数据在线增量更新实验
    print("\n开始流数据在线更新...")
    map_history = []
    for batch_idx, batch in enumerate(stream_batches):
        # 在线更新模型
        model.online_update(batch["img_feat"], batch["txt_feat"], batch["labels"])

        # 每10个批次测试一次精度
        if (batch_idx + 1) % 10 == 0:
            # 生成数据库哈希码（初始训练集+已处理的流数据）
            database_img = np.concatenate(
                [init_train_data["img_feat"]] + [b["img_feat"] for b in stream_batches[:batch_idx + 1]])
            database_txt = np.concatenate(
                [init_train_data["txt_feat"]] + [b["txt_feat"] for b in stream_batches[:batch_idx + 1]])
            database_label = np.concatenate(
                [init_train_data["labels"]] + [b["labels"] for b in stream_batches[:batch_idx + 1]])

            query_img_hash, query_txt_hash = model.generate_hash(query_data["img_feat"], query_data["txt_feat"])
            database_img_hash, database_txt_hash = model.generate_hash(database_img, database_txt)

            i2t_map = calc_mAP(query_img_hash, query_data["labels"], database_txt_hash, database_label)
            t2i_map = calc_mAP(query_txt_hash, query_data["labels"], database_img_hash, database_label)
            map_history.append([batch_idx + 1, i2t_map, t2i_map])

            print(f"第{batch_idx + 1}批次更新完成：")
            print(f"  I2T mAP@50: {i2t_map:.4f} | T2I mAP@50: {t2i_map:.4f}")

    # 6. 保存实验结果
    os.makedirs(os.path.join(ROOT_PATH, "results"), exist_ok=True)
    np.save(os.path.join(ROOT_PATH, "results", "ocmh_baseline_result.npy"), np.array(map_history))
    print("\n🎉 OCMH基线模型实验完成！结果已保存。")
    print(f"最终精度：I2T mAP@50: {map_history[-1][1]:.4f} | T2I mAP@50: {map_history[-1][2]:.4f}")