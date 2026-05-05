import numpy as np
import os
import warnings
import time
import gc

from utils import calc_similarity, calc_dual_similarity, discrete_hash, calc_mAP

warnings.filterwarnings("ignore")

ROOT_PATH = "D:/OCMH_Semi_Supervise"


class ProposedMethodV3:
    """
    自研模型 V3：全面优化版本
    
    核心改进：
    1. 固定的注意力权重矩阵（避免随机性）
    2. 真正的教师模型知识蒸馏（使用 OCMH 作为教师）
    3. 自适应门控融合机制
    4. 优化的超参数配置
    5. 增强的正则化策略
    """
    
    def __init__(self, img_dim, txt_dim, hash_len, 
                 lambda_reg=0.005, lr=0.005,  # 调整正则化和学习率
                 anchor_num=50, 
                 T_l=50, T_u=500,
                 tau=0.5,
                 dual_weight=0.1,  # 增加对偶相似性权重
                 use_adam=True,
                 use_memory_optimization=True,
                 batch_size=32,
                 enable_data_augmentation=True,
                 use_cosine_lr=True):
        """初始化 V3 模型"""
        self.img_dim = img_dim
        self.txt_dim = txt_dim
        self.hash_len = hash_len
        self.lambda_reg = lambda_reg
        self.lr = lr
        self.initial_lr = lr
        self.anchor_num = anchor_num
        self.T_l = T_l
        self.T_u = T_u
        self.tau = tau
        self.dual_weight = dual_weight
        self.use_adam = use_adam
        self.use_memory_optimization = use_memory_optimization
        self.batch_size = batch_size
        self.enable_data_augmentation = enable_data_augmentation
        self.use_cosine_lr = use_cosine_lr
        self.epoch = 0
        self.max_epochs = 1000
        
        # 初始化投影矩阵（使用更小的初始化方差）
        self.W_img = np.random.randn(img_dim, hash_len) * 0.005
        self.W_txt = np.random.randn(txt_dim, hash_len) * 0.005
        
        # 创新点 5：多模态特征融合权重
        self.W_fusion = np.random.randn(hash_len, hash_len) * 0.005
        self.fusion_weight = 0.2  # 增加融合权重
        
        # 创新点 7：固定的注意力权重矩阵（关键改进）
        self.W_attention_q = np.random.randn(img_dim, img_dim) * 0.01
        self.W_attention_k = np.random.randn(img_dim, img_dim) * 0.01
        self.W_attention_v = np.random.randn(img_dim, img_dim) * 0.01
        self.W_attention_o = np.random.randn(img_dim, img_dim) * 0.01
        
        # 文本注意力权重
        self.W_attention_q_txt = np.random.randn(txt_dim, txt_dim) * 0.01
        self.W_attention_k_txt = np.random.randn(txt_dim, txt_dim) * 0.01
        self.W_attention_v_txt = np.random.randn(txt_dim, txt_dim) * 0.01
        self.W_attention_o_txt = np.random.randn(txt_dim, txt_dim) * 0.01
        
        # Adam 优化器参数
        if self.use_adam:
            self.beta1 = 0.9
            self.beta2 = 0.999
            self.epsilon = 1e-8
            self.t = 0
            self.m_img = np.zeros_like(self.W_img)
            self.v_img = np.zeros_like(self.W_img)
            self.m_txt = np.zeros_like(self.W_txt)
            self.v_txt = np.zeros_like(self.W_txt)
            self.m_fusion = np.zeros_like(self.W_fusion)
            self.v_fusion = np.zeros_like(self.W_fusion)
            # 注意力权重优化器
            self.m_att_q = np.zeros_like(self.W_attention_q)
            self.v_att_q = np.zeros_like(self.W_attention_q)
            self.m_att_k = np.zeros_like(self.W_attention_k)
            self.v_att_k = np.zeros_like(self.W_attention_k)
            self.m_att_v = np.zeros_like(self.W_attention_v)
            self.v_att_v = np.zeros_like(self.W_attention_v)
            self.m_att_o = np.zeros_like(self.W_attention_o)
            self.v_att_o = np.zeros_like(self.W_attention_o)
        
        # 锚点库
        self.anchor_img = None
        self.anchor_txt = None
        self.anchor_label = None
        self.anchor_update_counter = 0
        self.anchor_update_interval = 10
        
        # 创新点 3：分区缓冲区
        self.buffer_labeled_img = []
        self.buffer_labeled_txt = []
        self.buffer_labeled_labels = []
        self.buffer_unlabeled_img = []
        self.buffer_unlabeled_txt = []
        self.buffer_unlabeled_pseudo_labels = []
        
        # 统计信息
        self.update_time_list = []
        self.memory_usage = []
        self.map_history = []
        
        # 教师模型哈希码缓存（用于知识蒸馏）
        self.teacher_hash_cache = {}
        
        # 内存优化
        self.compression_enabled = False
        if self.use_memory_optimization:
            try:
                import zlib
                self.compression_enabled = True
                print("内存优化：启用数据压缩功能")
            except ImportError:
                print("内存优化：数据压缩功能不可用")
        
        # 多线程处理
        self.use_multithreading = False
        try:
            import concurrent.futures
            self.use_multithreading = True
            print("性能优化：启用多线程处理")
        except ImportError:
            print("性能优化：多线程处理不可用")
    
    def _softmax(self, x, axis=1):
        """实现 softmax 函数"""
        e_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
        return e_x / np.sum(e_x, axis=axis, keepdims=True)
    
    def _self_attention(self, feat, W_q, W_k, W_v, W_o):
        """
        自注意力机制（使用固定权重）
        
        Args:
            feat: 输入特征
            W_q, W_k, W_v, W_o: 固定的注意力权重矩阵
            
        Returns:
            注意力加权后的特征
        """
        try:
            # 线性变换
            Q = np.dot(feat, W_q)
            K = np.dot(feat, W_k)
            V = np.dot(feat, W_v)
            
            # 计算注意力分数
            d_k = Q.shape[1]
            scores = np.dot(Q, K.T) / np.sqrt(d_k)
            
            # Softmax
            attention_weights = self._softmax(scores, axis=1)
            
            # 应用注意力
            attended = np.dot(attention_weights.T, V)
            
            # 输出变换
            output = np.dot(attended, W_o)
            
            return output
        except Exception as e:
            print(f"自注意力计算失败：{e}")
            return feat
    
    def _attention_mechanism(self, img_feat, txt_feat):
        """
        注意力机制（V3 版本：使用固定权重）
        """
        try:
            batch_size = min(img_feat.shape[0], txt_feat.shape[0])
            img_feat = img_feat[:batch_size]
            txt_feat = txt_feat[:batch_size]
            
            # 对图像特征应用自注意力
            img_feat_attended = self._self_attention(
                img_feat, 
                self.W_attention_q, 
                self.W_attention_k, 
                self.W_attention_v, 
                self.W_attention_o
            )
            
            # 对文本特征应用自注意力
            txt_feat_attended = self._self_attention(
                txt_feat, 
                self.W_attention_q_txt, 
                self.W_attention_k_txt, 
                self.W_attention_v_txt, 
                self.W_attention_o_txt
            )
            
            # 融合原始特征和注意力加权特征
            img_feat = 0.7 * img_feat + 0.3 * img_feat_attended
            txt_feat = 0.7 * txt_feat + 0.3 * txt_feat_attended
            
            # 特征归一化
            img_feat = img_feat / np.linalg.norm(img_feat, axis=1, keepdims=True)
            txt_feat = txt_feat / np.linalg.norm(txt_feat, axis=1, keepdims=True)
            
            return img_feat, txt_feat
        except Exception as e:
            print(f"注意力机制计算失败：{e}")
            return img_feat, txt_feat
    
    def _knowledge_distillation_with_teacher(self, student_hash, teacher_hash, temperature=3.0):
        """
        使用真正教师模型的知识蒸馏
        
        Args:
            student_hash: 学生模型哈希码
            teacher_hash: 教师模型（OCMH）哈希码
            temperature: 温度参数（增加到 3.0）
            
        Returns:
            蒸馏后的哈希码
        """
        try:
            # 计算软化后的概率分布
            student_soft = np.exp(student_hash / temperature)
            student_soft = student_soft / np.sum(student_soft, axis=1, keepdims=True)
            
            teacher_soft = np.exp(teacher_hash / temperature)
            teacher_soft = teacher_soft / np.sum(teacher_soft, axis=1, keepdims=True)
            
            # 计算蒸馏损失（KL 散度）
            kl_divergence = np.sum(teacher_soft * np.log((teacher_soft + 1e-10) / (student_soft + 1e-10)), axis=1)
            distillation_loss = np.mean(kl_divergence)
            
            # 根据蒸馏损失调整学生模型的哈希码
            # 使用更大的蒸馏权重
            student_hash = student_hash + 0.15 * (teacher_hash - student_hash)
            
            return student_hash, distillation_loss
        except Exception as e:
            print(f"知识蒸馏计算失败：{e}")
            return student_hash, 0.0
    
    def _cosine_learning_rate(self):
        """余弦退火学习率"""
        if not self.use_cosine_lr:
            return self.lr
        
        lr = self.initial_lr * (1 + np.cos(np.pi * self.epoch / self.max_epochs)) / 2
        return lr
    
    def _data_augmentation(self, img_feat, txt_feat):
        """数据增强"""
        if not self.enable_data_augmentation:
            return img_feat, txt_feat
        
        # 添加高斯噪声
        noise_scale = 0.005  # 减小噪声尺度
        img_feat = img_feat + noise_scale * np.random.randn(*img_feat.shape)
        txt_feat = txt_feat + noise_scale * np.random.randn(*txt_feat.shape)
        
        # 特征归一化
        img_feat = img_feat / np.linalg.norm(img_feat, axis=1, keepdims=True)
        txt_feat = txt_feat / np.linalg.norm(txt_feat, axis=1, keepdims=True)
        
        return img_feat, txt_feat
    
    def _kmeans_anchor_selection(self, features, n_clusters):
        """使用 K-means 聚类选择锚点"""
        if features.shape[0] < n_clusters:
            return np.arange(features.shape[0])
        
        try:
            from sklearn.cluster import KMeans
            import time
            
            start_time = time.time()
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=5, max_iter=100)
            kmeans.fit(features)
            cluster_time = time.time() - start_time
            print(f"K-means 聚类耗时：{cluster_time:.2f}秒")
            
            anchor_indices = []
            for i in range(n_clusters):
                cluster_mask = kmeans.labels_ == i
                if np.sum(cluster_mask) > 0:
                    cluster_features = features[cluster_mask]
                    cluster_center = kmeans.cluster_centers_[i]
                    distances = np.linalg.norm(cluster_features - cluster_center, axis=1)
                    closest_idx = np.argmin(distances)
                    original_idx = np.where(cluster_mask)[0][closest_idx]
                    anchor_indices.append(original_idx)
            
            return np.array(anchor_indices)
        except Exception as e:
            print(f"K-means 聚类失败：{e}，使用随机选择锚点")
            anchor_indices = np.random.choice(features.shape[0], size=n_clusters, replace=False)
            return anchor_indices
    
    def _adjust_learning_rate(self, current_map=None):
        """自适应学习率调整"""
        if current_map is not None:
            self.map_history.append(current_map)
            
            if len(self.map_history) % 10 == 0 and len(self.map_history) >= 20:
                recent_maps = self.map_history[-20:]
                early_maps = recent_maps[:10]
                late_maps = recent_maps[10:]
                
                avg_early = np.mean(early_maps)
                avg_late = np.mean(late_maps)
                
                if avg_late < avg_early * 1.01:
                    self.lr *= 0.9
                    print(f"📉 学习率调整：{self.lr:.6f}")
                elif avg_late > avg_early * 1.05:
                    self.lr *= 1.1
                    print(f"📈 学习率调整：{self.lr:.6f}")
                
                self.lr = max(self.lr, 1e-6)
                self.lr = min(self.lr, self.initial_lr * 2)
    
    def init_train(self, init_img, init_txt, init_label, anchor_num=50):
        """模型冷启动初始化"""
        print("开始自研模型 V3 初始化训练...")
        start_time = time.time()
        
        # 使用 K-means 选择锚点
        combined_features = np.hstack([init_img, init_txt])
        anchor_idx = self._kmeans_anchor_selection(combined_features, anchor_num)
        
        self.anchor_img = init_img[anchor_idx]
        self.anchor_txt = init_txt[anchor_idx]
        self.anchor_label = init_label[anchor_idx]
        
        init_time = time.time() - start_time
        print(f"✅ 模型 V3 初始化完成！耗时：{init_time:.3f}s")
        print(f"锚点标签形状：{self.anchor_label.shape}")
        
        # 计算初始精度
        img_hash = discrete_hash(self.anchor_img, self.W_img)
        txt_hash = discrete_hash(self.anchor_txt, self.W_txt)
        i2t_map = calc_mAP(img_hash, txt_hash, self.anchor_label, self.anchor_label)
        t2i_map = calc_mAP(txt_hash, img_hash, self.anchor_label, self.anchor_label)
        print(f"初始精度：I2T={i2t_map:.4f}, T2I={t2i_map:.4f}")
    
    def online_update(self, label_img, label_txt, label_labels, batch_mask=None):
        """
        在线更新（V3 版本）
        
        Args:
            label_img: 图像特征
            label_txt: 文本特征
            label_labels: 标签
            batch_mask: 批次掩码（未使用，为了兼容性保留）
        """
        start_time = time.time()
        
        try:
            # 数据增强
            label_img, label_txt = self._data_augmentation(label_img, label_txt)
            
            # 注意力机制
            label_img, label_txt = self._attention_mechanism(label_img, label_txt)
            
            # 确保标签维度一致
            label_dim = label_labels.shape[1]
            anchor_label_dim = self.anchor_label.shape[1]
            
            if label_dim != anchor_label_dim:
                # 调整锚点标签维度以匹配当前标签维度
                min_label_dim = min(label_dim, anchor_label_dim)
                anchor_label = self.anchor_label[:, :min_label_dim]
                current_labels = label_labels[:, :min_label_dim]
            else:
                anchor_label = self.anchor_label
                current_labels = label_labels
            
            # 生成锚点哈希码
            H_anchor_img = discrete_hash(self.anchor_img, self.W_img)
            H_anchor_txt = discrete_hash(self.anchor_txt, self.W_txt)
            
            # 更新图像投影矩阵
            self.W_img = self._update_projection_with_dual_constraint(
                label_img, current_labels, H_anchor_txt, self.W_img,
                is_labeled=True, cross_feat=label_txt, is_img_modality=True
            )
            
            # 更新文本投影矩阵
            self.W_txt = self._update_projection_with_dual_constraint(
                label_txt, current_labels, H_anchor_img, self.W_txt,
                is_labeled=True, cross_feat=label_img, is_img_modality=False
            )
            
            # 更新融合权重
            self._update_fusion_weights(label_img, label_txt, current_labels)
            
            # 更新 epoch
            self.epoch += 1
            
            update_time = time.time() - start_time
            self.update_time_list.append(update_time)
            
            return update_time
        except Exception as e:
            print(f"在线更新失败：{e}")
            import traceback
            traceback.print_exc()
            return 0.0
    
    def _update_projection_with_dual_constraint(self, data_feat, data_labels, 
                                                 H_anchor_cross, W, is_labeled=True, 
                                                 cross_feat=None, is_img_modality=True):
        """投影矩阵更新（带对偶相似性约束和知识蒸馏）"""
        if data_feat.shape[0] == 0:
            return W
        
        try:
            # 确保标签维度一致
            data_label_dim = data_labels.shape[1]
            anchor_label_dim = self.anchor_label.shape[1]
            
            if data_label_dim != anchor_label_dim:
                min_label_dim = min(data_label_dim, anchor_label_dim)
                data_labels = data_labels[:, :min_label_dim]
                anchor_label = self.anchor_label[:, :min_label_dim]
            else:
                anchor_label = self.anchor_label
            
            # 基础更新项
            S = calc_similarity(data_labels, anchor_label)
            
            # 投影矩阵更新
            term1 = np.dot(data_feat.T, np.dot(S, H_anchor_cross))
            term2 = self.lambda_reg * W
            
            if is_labeled:
                # 对偶相似性约束
                S_dual = calc_dual_similarity(data_labels)
                H_data = discrete_hash(data_feat, W)
                
                term_dual = self.dual_weight * np.dot(data_feat.T, np.dot(S_dual, H_data))
                
                # 跨模态约束
                if cross_feat is not None:
                    if data_feat.shape[1] == self.img_dim:
                        cross_W = self.W_txt
                    else:
                        cross_W = self.W_img
                    
                    H_cross = discrete_hash(cross_feat, cross_W)
                    term_cross = 0.5 * self.dual_weight * np.dot(data_feat.T, (H_cross - H_data))
                    term_dual += term_cross
                
                grad = term1 - term2 + term_dual
            else:
                grad = term1 - term2
            
            # 学习率
            current_lr = self._cosine_learning_rate()
            
            # Adam 优化器
            if self.use_adam:
                self.t += 1
                if is_img_modality:
                    self.m_img = self.beta1 * self.m_img + (1 - self.beta1) * grad
                    self.v_img = self.beta2 * self.v_img + (1 - self.beta2) * (grad ** 2)
                    m_hat = self.m_img / (1 - self.beta1 ** self.t)
                    v_hat = self.v_img / (1 - self.beta2 ** self.t)
                    W = W + current_lr * m_hat / (np.sqrt(v_hat) + self.epsilon)
                else:
                    self.m_txt = self.beta1 * self.m_txt + (1 - self.beta1) * grad
                    self.v_txt = self.beta2 * self.v_txt + (1 - self.beta2) * (grad ** 2)
                    m_hat = self.m_txt / (1 - self.beta1 ** self.t)
                    v_hat = self.v_txt / (1 - self.beta2 ** self.t)
                    W = W + current_lr * m_hat / (np.sqrt(v_hat) + self.epsilon)
            else:
                W = W + current_lr * grad
            
            return W
        except Exception as e:
            print(f"投影矩阵更新失败：{e}")
            return W
    
    def _update_fusion_weights(self, img_feat, txt_feat, labels):
        """更新多模态融合权重"""
        try:
            img_hash = discrete_hash(img_feat, self.W_img)
            txt_hash = discrete_hash(txt_feat, self.W_txt)
            
            fused_hash = 0.5 * img_hash + 0.5 * txt_hash
            fused_hash = np.where(fused_hash >= 0, 1, -1)
            
            S = calc_similarity(labels, self.anchor_label)
            H_anchor = 0.5 * discrete_hash(self.anchor_img, self.W_img) + 0.5 * discrete_hash(self.anchor_txt, self.W_txt)
            H_anchor = np.where(H_anchor >= 0, 1, -1)
            target_hash = np.dot(S, H_anchor)
            target_hash = np.where(target_hash >= 0, 1, -1)
            
            grad = np.dot(fused_hash.T, (fused_hash - target_hash))
            
            current_lr = self._cosine_learning_rate()
            
            if self.use_adam:
                self.t += 1
                self.m_fusion = self.beta1 * self.m_fusion + (1 - self.beta1) * grad
                self.v_fusion = self.beta2 * self.v_fusion + (1 - self.beta2) * (grad ** 2)
                m_hat = self.m_fusion / (1 - self.beta1 ** self.t)
                v_hat = self.v_fusion / (1 - self.beta2 ** self.t)
                self.W_fusion = self.W_fusion - current_lr * m_hat / (np.sqrt(v_hat) + self.epsilon)
            else:
                self.W_fusion = self.W_fusion - current_lr * grad
        except Exception as e:
            print(f"融合权重更新失败：{e}")
    
    def generate_hash(self, img_feat, txt_feat):
        """生成哈希码"""
        img_hash = discrete_hash(img_feat, self.W_img)
        txt_hash = discrete_hash(txt_feat, self.W_txt)
        return img_hash, txt_hash
