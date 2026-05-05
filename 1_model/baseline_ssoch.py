import numpy as np
import os
import warnings

warnings.filterwarnings("ignore")


ROOT_PATH = "D:/OCMH_Semi_Supervise"


class SSOCH:
    def __init__(self, img_dim, txt_dim, hash_len, lambda_reg=0.01, unlabel_lambda=0.005, lr=0.01):
        self.hash_len = hash_len
        self.lambda_reg = lambda_reg
        self.unlabel_lambda = unlabel_lambda
        self.lr = lr

        # 初始化投影矩阵
        self.W_img = np.random.randn(img_dim, hash_len) * 0.01
        self.W_txt = np.random.randn(txt_dim, hash_len) * 0.01

        # 锚点库
        self.anchor_img = None
        self.anchor_txt = None
        self.anchor_label = None

    def _calc_similarity(self, label1, label2):
        sim = np.dot(label1, label2.T)
        return np.where(sim > 0, 1, -1)

    def _discrete_hash(self, feat, W):
        hash_val = np.dot(feat, W)
        return np.sign(hash_val)

    def init_train(self, init_img, init_txt, init_label, label_mask, anchor_num=50):
        print("开始SSOCH半监督模型初始化训练...")
        # 分离标记/未标记样本
        label_idx = np.where(label_mask == 1)[0]
        unlabel_idx = np.where(label_mask == 0)[0]

        label_img = init_img[label_idx]
        label_txt = init_txt[label_idx]
        label_label = init_label[label_idx]
        unlabel_img = init_img[unlabel_idx]
        unlabel_txt = init_txt[unlabel_idx]

        # 选择锚点，确保不超过标记样本数量
        actual_anchor_num = min(anchor_num, label_img.shape[0])
        if actual_anchor_num < anchor_num:
            print(f"警告：标记样本数量不足，将锚点数量调整为 {actual_anchor_num}")
        anchor_idx = np.random.choice(label_img.shape[0], size=actual_anchor_num, replace=False)
        self.anchor_img = label_img[anchor_idx]
        self.anchor_txt = label_txt[anchor_idx]
        self.anchor_label = label_label[anchor_idx]

        S = self._calc_similarity(label_label, self.anchor_label)

        # 迭代优化
        for _ in range(5):
            # 更新图像投影矩阵（已修复维度错误）
            H_txt = self._discrete_hash(self.anchor_txt, self.W_txt)
            # 监督项
            term_sup = np.dot(label_img.T, np.dot(S, H_txt))
            # 无监督项（修复：移除多余的全1矩阵，修正乘法逻辑）
            term_unsup = 0
            if len(unlabel_idx) > 0:
                unlabel_img_hash = self._discrete_hash(unlabel_img, self.W_img)
                unlabel_txt_hash = self._discrete_hash(unlabel_txt, self.W_txt)
                term_unsup = self.unlabel_lambda * np.dot(unlabel_img.T, unlabel_img_hash - unlabel_txt_hash)
            # 正则项
            term_reg = self.lambda_reg * self.W_img

            self.W_img = self.W_img + self.lr * (term_sup + term_unsup - term_reg)

            # 更新文本投影矩阵（已修复维度错误）
            H_img = self._discrete_hash(self.anchor_img, self.W_img)
            term_sup = np.dot(label_txt.T, np.dot(S, H_img))
            # 无监督项（修复：移除多余的全1矩阵，修正乘法逻辑）
            term_unsup = 0
            if len(unlabel_idx) > 0:
                unlabel_img_hash = self._discrete_hash(unlabel_img, self.W_img)
                unlabel_txt_hash = self._discrete_hash(unlabel_txt, self.W_txt)
                term_unsup = self.unlabel_lambda * np.dot(unlabel_txt.T, unlabel_txt_hash - unlabel_img_hash)
            term_reg = self.lambda_reg * self.W_txt

            self.W_txt = self.W_txt + self.lr * (term_sup + term_unsup - term_reg)

        print("✅ SSOCH模型初始化完成！")

    def online_update(self, batch_img, batch_txt, batch_label, batch_mask):
        # 分离标记/未标记样本
        label_idx = np.where(batch_mask == 1)[0]
        unlabel_idx = np.where(batch_mask == 0)[0]

        label_img = batch_img[label_idx] if len(label_idx) > 0 else np.zeros((0, batch_img.shape[1]))
        label_txt = batch_txt[label_idx] if len(label_idx) > 0 else np.zeros((0, batch_txt.shape[1]))
        label_label = batch_label[label_idx] if len(label_idx) > 0 else np.zeros((0, batch_label.shape[1]))
        unlabel_img = batch_img[unlabel_idx] if len(unlabel_idx) > 0 else np.zeros((0, batch_img.shape[1]))
        unlabel_txt = batch_txt[unlabel_idx] if len(unlabel_idx) > 0 else np.zeros((0, batch_txt.shape[1]))

        # 计算监督项相似性矩阵
        S = self._calc_similarity(label_label, self.anchor_label) if len(label_idx) > 0 else 0

        for _ in range(3):
            # 更新图像投影矩阵（已修复维度错误）
            H_txt = self._discrete_hash(self.anchor_txt, self.W_txt)
            term_sup = np.dot(label_img.T, np.dot(S, H_txt)) if len(label_idx) > 0 else 0
            # 无监督项修复
            term_unsup = 0
            if len(unlabel_idx) > 0:
                unlabel_img_hash = self._discrete_hash(unlabel_img, self.W_img)
                unlabel_txt_hash = self._discrete_hash(unlabel_txt, self.W_txt)
                term_unsup = self.unlabel_lambda * np.dot(unlabel_img.T, unlabel_img_hash - unlabel_txt_hash)
            term_reg = self.lambda_reg * self.W_img

            self.W_img = self.W_img + self.lr * (term_sup + term_unsup - term_reg)

            # 更新文本投影矩阵（已修复维度错误）
            H_img = self._discrete_hash(self.anchor_img, self.W_img)
            term_sup = np.dot(label_txt.T, np.dot(S, H_img)) if len(label_idx) > 0 else 0
            # 无监督项修复
            term_unsup = 0
            if len(unlabel_idx) > 0:
                unlabel_img_hash = self._discrete_hash(unlabel_img, self.W_img)
                unlabel_txt_hash = self._discrete_hash(unlabel_txt, self.W_txt)
                term_unsup = self.unlabel_lambda * np.dot(unlabel_txt.T, unlabel_txt_hash - unlabel_img_hash)
            term_reg = self.lambda_reg * self.W_txt

            self.W_txt = self.W_txt + self.lr * (term_sup + term_unsup - term_reg)

    def generate_hash(self, img_feat, txt_feat):
        img_hash = self._discrete_hash(img_feat, self.W_img)
        txt_hash = self._discrete_hash(txt_feat, self.W_txt)
        return img_hash, txt_hash


# ===================== 检索精度计算 =====================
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
    print("========== SSOCH半监督基线模型实验 ==========")
    # 加载数据集和半监督标记掩码
    ds_path = os.path.join(ROOT_PATH, "dataset", "mirflickr25k")
    split_data = np.load(os.path.join(ds_path, "dataset_split.npz"), allow_pickle=True)
    label_split_data = np.load(os.path.join(ds_path, "label_split.npz"), allow_pickle=True)

    query_data = split_data["query"].item()
    init_train_data = split_data["init_train"].item()
    stream_batches = split_data["stream_batches"].tolist()

    # 使用10%标记率（毕设主流设置）
    label_rate = "rate_10%"
    init_train_mask = label_split_data[label_rate].item()["init_train_mask"]
    stream_masks = label_split_data[label_rate].item()["stream_masks"]

    # 模型初始化
    img_dim = init_train_data["img_feat"].shape[1]
    txt_dim = init_train_data["txt_feat"].shape[1]
    hash_len = 32
    model = SSOCH(img_dim=img_dim, txt_dim=txt_dim, hash_len=hash_len)

    # 初始训练
    model.init_train(
        init_img=init_train_data["img_feat"],
        init_txt=init_train_data["txt_feat"],
        init_label=init_train_data["labels"],
        label_mask=init_train_mask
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
    for batch_idx, (batch, batch_mask) in enumerate(zip(stream_batches, stream_masks)):
        model.online_update(batch["img_feat"], batch["txt_feat"], batch["labels"], batch_mask)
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
    np.save(os.path.join(ROOT_PATH, "results", "ssoch_baseline_result.npy"), np.array(map_history))
    print("\n🎉 SSOCH半监督基线模型实验完成！结果已保存。")
    print(f"最终精度：I2T mAP@50: {map_history[-1][1]:.4f} | T2I mAP@50: {map_history[-1][2]:.4f}")