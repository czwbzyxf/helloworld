import numpy as np
import os
import warnings

warnings.filterwarnings("ignore")


ROOT_PATH = "D:/OCMH_Semi_Supervise"


class OGNMFH:
    def __init__(self, img_dim, txt_dim, hash_len, lambda_reg=0.01, graph_lambda=0.001, lr=0.01):
        self.hash_len = hash_len
        self.lambda_reg = lambda_reg
        self.graph_lambda = graph_lambda
        self.lr = lr

        # 初始化投影矩阵（非负约束）
        self.W_img = np.abs(np.random.randn(img_dim, hash_len) * 0.01)
        self.W_txt = np.abs(np.random.randn(txt_dim, hash_len) * 0.01)

        # 锚点库
        self.anchor_img = None
        self.anchor_txt = None
        self.anchor_label = None

    def _calc_similarity(self, label1, label2):
        sim = np.dot(label1, label2.T)
        return np.where(sim > 0, 1, -1)

    def _calc_graph_laplacian(self, feat):
        """计算图拉普拉斯矩阵，捕捉流形结构"""
        n_sample = feat.shape[0]
        # 计算余弦相似度
        feat_norm = feat / np.linalg.norm(feat, axis=1, keepdims=True)
        affinity = np.dot(feat_norm, feat_norm.T)
        # 构建邻接矩阵（近邻）
        adj = np.zeros_like(affinity)
        for i in range(n_sample):
            top_k_idx = np.argsort(affinity[i])[-5:]
            adj[i, top_k_idx] = 1
            adj[top_k_idx, i] = 1
        # 计算度矩阵和拉普拉斯矩阵
        degree = np.diag(np.sum(adj, axis=1))
        laplacian = degree - adj
        return laplacian

    def _discrete_hash(self, feat, W):
        hash_val = np.dot(feat, W)
        return np.sign(hash_val)

    def init_train(self, init_img, init_txt, init_label, anchor_num=50):
        print("开始OGNMFH模型初始化训练...")
        # 选择锚点
        anchor_idx = np.random.choice(init_img.shape[0], size=anchor_num, replace=False)
        self.anchor_img = init_img[anchor_idx]
        self.anchor_txt = init_txt[anchor_idx]
        self.anchor_label = init_label[anchor_idx]

        S = self._calc_similarity(init_label, self.anchor_label)
        # 计算图拉普拉斯
        L_img = self._calc_graph_laplacian(init_img)
        L_txt = self._calc_graph_laplacian(init_txt)

        # 迭代优化
        for _ in range(5):
            # 更新图像投影矩阵（已修复维度错误）
            H_txt = self._discrete_hash(self.anchor_txt, self.W_txt)
            term1 = np.dot(init_img.T, np.dot(S, H_txt))
            term2 = self.lambda_reg * self.W_img
            # 修复：图正则项梯度补充乘W_img，匹配维度
            term3 = self.graph_lambda * np.dot(np.dot(np.dot(init_img.T, L_img), init_img), self.W_img)
            self.W_img = self.W_img + self.lr * (term1 - term2 - term3)
            self.W_img[self.W_img < 0] = 0  # 非负约束

            # 更新文本投影矩阵（已修复维度错误）
            H_img = self._discrete_hash(self.anchor_img, self.W_img)
            term1 = np.dot(init_txt.T, np.dot(S, H_img))
            term2 = self.lambda_reg * self.W_txt
            # 修复：图正则项梯度补充乘W_txt，匹配维度
            term3 = self.graph_lambda * np.dot(np.dot(np.dot(init_txt.T, L_txt), init_txt), self.W_txt)
            self.W_txt = self.W_txt + self.lr * (term1 - term2 - term3)
            self.W_txt[self.W_txt < 0] = 0  # 非负约束

        print("✅ OGNMFH模型初始化完成！")

    def online_update(self, batch_img, batch_txt, batch_label):
        S = self._calc_similarity(batch_label, self.anchor_label)
        L_img = self._calc_graph_laplacian(batch_img)
        L_txt = self._calc_graph_laplacian(batch_txt)

        for _ in range(3):
            # 更新图像投影矩阵（已修复维度错误）
            H_txt = self._discrete_hash(self.anchor_txt, self.W_txt)
            term1 = np.dot(batch_img.T, np.dot(S, H_txt))
            term2 = self.lambda_reg * self.W_img
            term3 = self.graph_lambda * np.dot(np.dot(np.dot(batch_img.T, L_img), batch_img), self.W_img)
            self.W_img = self.W_img + self.lr * (term1 - term2 - term3)
            self.W_img[self.W_img < 0] = 0

            # 更新文本投影矩阵（已修复维度错误）
            H_img = self._discrete_hash(self.anchor_img, self.W_img)
            term1 = np.dot(batch_txt.T, np.dot(S, H_img))
            term2 = self.lambda_reg * self.W_txt
            term3 = self.graph_lambda * np.dot(np.dot(np.dot(batch_txt.T, L_txt), batch_txt), self.W_txt)
            self.W_txt = self.W_txt + self.lr * (term1 - term2 - term3)
            self.W_txt[self.W_txt < 0] = 0

    def generate_hash(self, img_feat, txt_feat):
        img_hash = self._discrete_hash(img_feat, self.W_img)
        txt_hash = self._discrete_hash(txt_feat, self.W_txt)
        return img_hash, txt_hash


# ===================== 检索精度计算（和OCMH完全一致，保证结果可比）=====================
def calc_mAP(query_hash, query_label, database_hash, database_label, top_k=50):
    num_query = query_hash.shape[0]
    ap_list = []
    for i in range(num_query):
        hamming_dist = np.sum(np.abs(query_hash[i] - database_hash) / 2, axis=1)
        sorted_idx = np.argsort(hamming_dist)[:top_k]
        sorted_label = database_label[sorted_idx]
        rel = np.dot(sorted_label, query_label[i].T) > 0
        rel_num = np.sum(rel)
        if rel_num == 0:
            ap_list.append(0)
            continue
        precision = np.cumsum(rel) / (np.arange(len(rel)) + 1)
        ap = np.sum(precision * rel) / rel_num
        ap_list.append(ap)
    return np.mean(ap_list)


# ===================== 主实验流程 =====================
if __name__ == "__main__":
    print("========== OGNMFH基线模型实验 ==========")
    # 加载数据集
    ds_path = os.path.join(ROOT_PATH, "dataset", "mirflickr25k")
    split_data = np.load(os.path.join(ds_path, "dataset_split.npz"), allow_pickle=True)
    query_data = split_data["query"].item()
    init_train_data = split_data["init_train"].item()
    stream_batches = split_data["stream_batches"].tolist()

    # 模型初始化
    img_dim = init_train_data["img_feat"].shape[1]
    txt_dim = init_train_data["txt_feat"].shape[1]
    hash_len = 32
    model = OGNMFH(img_dim=img_dim, txt_dim=txt_dim, hash_len=hash_len)

    # 初始训练
    model.init_train(
        init_img=init_train_data["img_feat"],
        init_txt=init_train_data["txt_feat"],
        init_label=init_train_data["labels"]
    )

    # 初始精度测试
    query_img_hash, query_txt_hash = model.generate_hash(query_data["img_feat"], query_data["txt_feat"])
    database_img_hash, database_txt_hash = model.generate_hash(init_train_data["img_feat"], init_train_data["txt_feat"])
    i2t_map = calc_mAP(query_img_hash, query_data["labels"], database_txt_hash, init_train_data["labels"])
    t2i_map = calc_mAP(query_txt_hash, query_data["labels"], database_img_hash, init_train_data["labels"])
    print(f"初始训练完成，初始精度：")
    print(f"  I2T mAP@50: {i2t_map:.4f} | T2I mAP@50: {t2i_map:.4f}")

    # 流数据在线更新
    print("\n开始流数据在线更新...")
    map_history = []
    for batch_idx, batch in enumerate(stream_batches):
        model.online_update(batch["img_feat"], batch["txt_feat"], batch["labels"])
        if (batch_idx + 1) % 10 == 0:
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

    # 保存结果
    os.makedirs(os.path.join(ROOT_PATH, "results"), exist_ok=True)
    np.save(os.path.join(ROOT_PATH, "results", "ognmfh_baseline_result.npy"), np.array(map_history))
    print("\n🎉 OGNMFH基线模型实验完成！结果已保存。")
    print(f"最终精度：I2T mAP@50: {map_history[-1][1]:.4f} | T2I mAP@50: {map_history[-1][2]:.4f}")