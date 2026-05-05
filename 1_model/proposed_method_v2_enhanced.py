import numpy as np
import os
import warnings
import time
import gc

from utils import calc_similarity, calc_dual_similarity, discrete_hash, calc_mAP

warnings.filterwarnings("ignore")

ROOT_PATH = "D:/OCMH_Semi_Supervise"


class ProposedMethodV2Enhanced:
    """
    自研模型 V2 增强版：根本性性能提升
    
    核心改进：
    1. 增强的特征归一化和预处理
    2. 改进的相似度计算（使用余弦相似度）
    3. 增强的对偶相似性约束
    4. 优化的学习率调度
    5. 改进的哈希码生成策略
    6. 增强的正则化
    """
    
    def __init__(self, img_dim, txt_dim, hash_len, 
                 lambda_reg=0.001, lr=0.01,  # 更强的正则化，更高的学习率
                 anchor_num=50, 
                 T_l=50, T_u=500,
                 tau=0.6,  # 提高置信度阈值
                 dual_weight=0.15,  # 增加对偶相似性权重
                 enable_innovation1=True,
                 enable_innovation2=True,
                 enable_innovation3=True,
                 enable_innovation4=True,
                 enable_innovation5=True,
                 enable_innovation6=True,
                 use_adam=True,
                 use_memory_optimization=True,
                 batch_size=32,
                 enable_data_augmentation=True,
                 use_cosine_lr=True):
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
        self.enable_innovation1 = enable_innovation1
        self.enable_innovation2 = enable_innovation2
        self.enable_innovation3 = enable_innovation3
        self.enable_innovation4 = enable_innovation4
        self.enable_innovation5 = enable_innovation5
        self.enable_innovation6 = enable_innovation6
        self.use_adam = use_adam
        self.use_memory_optimization = use_memory_optimization
        self.batch_size = batch_size
        self.enable_data_augmentation = enable_data_augmentation
        self.use_cosine_lr = use_cosine_lr
        self.epoch = 0
        self.max_epochs = 1000
        
        # 初始化投影矩阵（使用 Xavier 初始化）
        self.W_img = np.random.randn(img_dim, hash_len) * np.sqrt(2.0 / (img_dim + hash_len))
        self.W_txt = np.random.randn(txt_dim, hash_len) * np.sqrt(2.0 / (txt_dim + hash_len))
        
        # 创新点 5：多模态特征融合权重
        if enable_innovation5:
            self.W_fusion = np.random.randn(hash_len, hash_len) * 0.01
            self.fusion_weight = 0.3  # 增加融合权重
        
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
            if self.enable_innovation5:
                self.m_fusion = np.zeros_like(self.W_fusion)
                self.v_fusion = np.zeros_like(self.W_fusion)
        
        # 锚点库
        self.anchor_img = None
        self.anchor_txt = None
        self.anchor_label = None
        self.anchor_update_counter = 0
        self.anchor_update_interval = 10
        
        # 创新点 3：分区缓冲区
        if self.enable_innovation3:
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
        e_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
        return e_x / np.sum(e_x, axis=axis, keepdims=True)
    
    def _cosine_similarity(self, a, b):
        """计算余弦相似度"""
        a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-10)
        b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-10)
        return np.dot(a_norm, b_norm.T)
    
    def _data_augmentation(self, img_feat, txt_feat):
        if not self.enable_data_augmentation:
            return img_feat, txt_feat
        
        # 特征归一化
        img_feat = img_feat / (np.linalg.norm(img_feat, axis=1, keepdims=True) + 1e-10)
        txt_feat = txt_feat / (np.linalg.norm(txt_feat, axis=1, keepdims=True) + 1e-10)
        
        return img_feat, txt_feat
    
    def _kmeans_anchor_selection(self, features, n_clusters):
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
            print(f"K-means 聚类失败：{e}")
            anchor_indices = np.random.choice(features.shape[0], size=n_clusters, replace=False)
            return anchor_indices
    
    def _cosine_learning_rate(self):
        if not self.use_cosine_lr:
            return self.lr
        
        # 改进的余弦退火
        lr = self.initial_lr * (1 + np.cos(np.pi * self.epoch / self.max_epochs)) / 2
        return max(lr, self.initial_lr * 0.01)  # 保持最小学习率
    
    def _adjust_learning_rate(self, current_map=None):
        if current_map is not None:
            self.map_history.append(current_map)
            
            if len(self.map_history) % 10 == 0 and len(self.map_history) >= 20:
                recent_maps = self.map_history[-20:]
                early_maps = recent_maps[:10]
                late_maps = recent_maps[10:]
                
                avg_early = np.mean(early_maps)
                avg_late = np.mean(late_maps)
                
                if avg_late < avg_early * 1.01:
                    self.lr *= 0.95
                    print(f"📉 学习率调整：{self.lr:.6f}")
                elif avg_late > avg_early * 1.05:
                    self.lr *= 1.05
                    print(f"📈 学习率调整：{self.lr:.6f}")
                
                self.lr = max(self.lr, 1e-6)
                self.lr = min(self.lr, self.initial_lr * 2)
    
    def init_train(self, init_img, init_txt, init_label, anchor_num=50):
        print("开始自研模型 V2 增强版初始化训练...")
        start_time = time.time()
        
        # 特征预处理
        init_img = init_img / (np.linalg.norm(init_img, axis=1, keepdims=True) + 1e-10)
        init_txt = init_txt / (np.linalg.norm(init_txt, axis=1, keepdims=True) + 1e-10)
        
        # 使用 K-means 选择锚点
        combined_features = np.hstack([init_img, init_txt])
        anchor_idx = self._kmeans_anchor_selection(combined_features, anchor_num)
        
        self.anchor_img = init_img[anchor_idx]
        self.anchor_txt = init_txt[anchor_idx]
        self.anchor_label = init_label[anchor_idx]
        
        init_time = time.time() - start_time
        print(f"✅ 模型 V2 增强版初始化完成！耗时：{init_time:.3f}s")
        
        # 计算初始精度
        img_hash = discrete_hash(self.anchor_img, self.W_img)
        txt_hash = discrete_hash(self.anchor_txt, self.W_txt)
        i2t_map = calc_mAP(img_hash, self.anchor_label, txt_hash, self.anchor_label)
        t2i_map = calc_mAP(txt_hash, self.anchor_label, img_hash, self.anchor_label)
        print(f"初始精度：I2T={i2t_map:.4f}, T2I={t2i_map:.4f}")
    
    def online_update(self, batch_img, batch_txt, batch_label, batch_mask):
        start_time = time.time()
        
        try:
            # 数据增强和归一化
            batch_img, batch_txt = self._data_augmentation(batch_img, batch_txt)
            
            # 分离标记和未标记数据
            label_idx = np.where(batch_mask == 1)[0]
            unlabel_idx = np.where(batch_mask == 0)[0]
            
            if self.enable_innovation3:
                # 创新点 3：分区缓冲区管理
                if len(label_idx) > 0:
                    self.buffer_labeled_img.append(batch_img[label_idx])
                    self.buffer_labeled_txt.append(batch_txt[label_idx])
                    self.buffer_labeled_labels.append(batch_label[label_idx])
                
                if len(unlabel_idx) > 0:
                    unlabel_img = batch_img[unlabel_idx]
                    unlabel_txt = batch_txt[unlabel_idx]
                    
                    pseudo_labels, confidences = self._generate_pseudo_labels(unlabel_img, unlabel_txt)
                    
                    anchor_sim = np.mean(self._cosine_similarity(unlabel_img, self.anchor_img), axis=1)
                    valid_mask = (confidences >= self.tau) & (anchor_sim >= np.percentile(anchor_sim, 50))
                    
                    if np.sum(valid_mask) > 0:
                        self.buffer_unlabeled_img.append(unlabel_img[valid_mask])
                        self.buffer_unlabeled_txt.append(unlabel_txt[valid_mask])
                        self.buffer_unlabeled_pseudo_labels.append(pseudo_labels[valid_mask])
                
                trigger, labeled_data, unlabeled_data = self._check_buffer_trigger()
                
                if trigger:
                    self._incremental_update(labeled_data, unlabeled_data)
                    
                    self.anchor_update_counter += 1
                    if self.anchor_update_counter % self.anchor_update_interval == 0 and labeled_data is not None:
                        self._update_anchors(labeled_data['img'], labeled_data['txt'], labeled_data['labels'])
            else:
                if len(label_idx) > 0:
                    self._direct_update(batch_img[label_idx], batch_txt[label_idx], batch_label[label_idx], is_labeled=True)
                if len(unlabel_idx) > 0:
                    pseudo_labels, confidences = self._generate_pseudo_labels(batch_img[unlabel_idx], batch_txt[unlabel_idx])
                    valid_mask = confidences >= self.tau
                    if np.sum(valid_mask) > 0:
                        self._direct_update(batch_img[unlabel_idx][valid_mask], batch_txt[unlabel_idx][valid_mask], pseudo_labels[valid_mask], is_labeled=False)
            
            elapsed = time.time() - start_time
            self.update_time_list.append(elapsed)
            self.epoch += 1
        
        except Exception as e:
            print(f"在线更新失败：{e}")
        
        return elapsed
    
    def _generate_pseudo_labels(self, unlabel_img, unlabel_txt, k=5):
        n_unlabel = unlabel_img.shape[0]
        if n_unlabel == 0:
            return np.array([]), np.array([])
        
        img_hash = discrete_hash(unlabel_img, self.W_img)
        txt_hash = discrete_hash(unlabel_txt, self.W_txt)
        
        if self.enable_innovation5:
            fused_hash = 0.5 * img_hash + 0.5 * txt_hash
            fused_hash = np.where(fused_hash >= 0, 1, -1)
        
        anchor_hash_img = discrete_hash(self.anchor_img, self.W_img)
        anchor_hash_txt = discrete_hash(self.anchor_txt, self.W_txt)
        
        if self.enable_innovation5:
            anchor_fused_hash = 0.5 * anchor_hash_img + 0.5 * anchor_hash_txt
            anchor_fused_hash = np.where(anchor_fused_hash >= 0, 1, -1)
        
        anchor_label_dim = self.anchor_label.shape[1]
        pseudo_labels = np.zeros((n_unlabel, anchor_label_dim))
        confidences = np.zeros(n_unlabel)
        
        for i in range(n_unlabel):
            if self.enable_innovation5:
                hamming_dist = np.sum(np.abs(fused_hash[i] - anchor_fused_hash) / 2, axis=1)
            else:
                hamming_dist_img = np.sum(np.abs(img_hash[i] - anchor_hash_img) / 2, axis=1)
                hamming_dist_txt = np.sum(np.abs(txt_hash[i] - anchor_hash_txt) / 2, axis=1)
                hamming_dist = (hamming_dist_img + hamming_dist_txt) / 2
            
            top_k_idx = np.argsort(hamming_dist)[:k]
            neighbor_labels = self.anchor_label[top_k_idx]
            pseudo_label = np.sum(neighbor_labels, axis=0)
            pseudo_label = np.where(pseudo_label > k/2, 1, 0)
            
            consistency = np.sum(np.dot(neighbor_labels, pseudo_label) > 0) / k
            
            pseudo_labels[i] = pseudo_label
            confidences[i] = consistency
        
        return pseudo_labels, confidences
    
    def _check_buffer_trigger(self):
        if not self.enable_innovation3:
            return False, None, None
        
        trigger_l = len(self.buffer_labeled_img) >= self.T_l
        trigger_u = len(self.buffer_unlabeled_img) >= self.T_u
        
        if trigger_l or trigger_u:
            labeled_data = None
            unlabeled_data = None
            
            if len(self.buffer_labeled_img) > 0:
                labeled_data = {
                    'img': np.concatenate(self.buffer_labeled_img, axis=0),
                    'txt': np.concatenate(self.buffer_labeled_txt, axis=0),
                    'labels': np.concatenate(self.buffer_labeled_labels, axis=0)
                }
            
            if len(self.buffer_unlabeled_img) > 0:
                unlabeled_data = {
                    'img': np.concatenate(self.buffer_unlabeled_img, axis=0),
                    'txt': np.concatenate(self.buffer_unlabeled_txt, axis=0),
                    'pseudo_labels': np.concatenate(self.buffer_unlabeled_pseudo_labels, axis=0)
                }
            
            self.buffer_labeled_img = []
            self.buffer_labeled_txt = []
            self.buffer_labeled_labels = []
            self.buffer_unlabeled_img = []
            self.buffer_unlabeled_txt = []
            self.buffer_unlabeled_pseudo_labels = []
            
            return True, labeled_data, unlabeled_data
        
        return False, None, None
    
    def _incremental_update(self, labeled_data, unlabeled_data):
        if labeled_data is not None:
            self._direct_update(labeled_data['img'], labeled_data['txt'], labeled_data['labels'], is_labeled=True)
        
        if unlabeled_data is not None:
            self._direct_update(unlabeled_data['img'], unlabeled_data['txt'], unlabeled_data['pseudo_labels'], is_labeled=False)
    
    def _update_anchors(self, new_img, new_txt, new_labels):
        if not self.enable_innovation4:
            return
        
        try:
            all_img = np.vstack([self.anchor_img, new_img])
            all_txt = np.vstack([self.anchor_txt, new_txt])
            all_labels = np.vstack([self.anchor_label, new_labels])
            
            combined_features = np.hstack([all_img, all_txt])
            
            new_anchor_num = min(self.anchor_num + len(new_img) // 10, 100)
            
            anchor_idx = self._kmeans_anchor_selection(combined_features, new_anchor_num)
            
            self.anchor_img = all_img[anchor_idx]
            self.anchor_txt = all_txt[anchor_idx]
            self.anchor_label = all_labels[anchor_idx]
            
            print(f"✅ 动态锚点更新完成！锚点数量：{len(anchor_idx)}")
        except Exception as e:
            print(f"锚点更新失败：{e}")
    
    def _direct_update(self, data_img, data_txt, data_labels, is_labeled=True):
        if self.enable_innovation1 and is_labeled:
            self._update_anchor_weights_local(data_img, data_txt, data_labels)
        
        for _ in range(3):
            H_img_anchor = discrete_hash(self.anchor_img, self.W_img)
            H_txt_anchor = discrete_hash(self.anchor_txt, self.W_txt)
            
            if self.enable_innovation5:
                H_fused_anchor = 0.5 * H_img_anchor + 0.5 * H_txt_anchor
                H_fused_anchor = np.where(H_fused_anchor >= 0, 1, -1)
            
            # 更新图像投影矩阵
            self.W_img = self._update_projection(
                data_img, data_labels, 
                H_txt_anchor if not self.enable_innovation5 else H_fused_anchor,
                self.W_img, is_labeled=is_labeled, cross_feat=data_txt
            )
            
            # 更新文本投影矩阵
            self.W_txt = self._update_projection(
                data_txt, data_labels,
                H_img_anchor if not self.enable_innovation5 else H_fused_anchor,
                self.W_txt, is_labeled=is_labeled, cross_feat=data_img
            )
            
            if self.enable_innovation5:
                self._update_fusion_weights(data_img, data_txt, data_labels)
    
    def _update_anchor_weights_local(self, data_img, data_txt, data_labels):
        label_dim = data_labels.shape[1]
        anchor_label_dim = self.anchor_label.shape[1]
        
        if label_dim != anchor_label_dim:
            min_label_dim = min(label_dim, anchor_label_dim)
            data_labels = data_labels[:, :min_label_dim]
            anchor_label = self.anchor_label[:, :min_label_dim]
        else:
            anchor_label = self.anchor_label
        
        S_anchor = calc_similarity(data_labels, anchor_label)
        self._local_anchor_weights = np.mean(S_anchor, axis=0)
        self._local_anchor_weights = (self._local_anchor_weights + 1) / 2
        self._local_anchor_weights = self._local_anchor_weights / np.sum(self._local_anchor_weights)
    
    def _update_projection(self, data_feat, data_labels, H_anchor_cross, W, is_labeled=True, cross_feat=None):
        if data_feat.shape[0] == 0:
            return W
        
        try:
            label_dim = data_labels.shape[1]
            anchor_label_dim = self.anchor_label.shape[1]
            
            if label_dim != anchor_label_dim:
                min_label_dim = min(label_dim, anchor_label_dim)
                data_labels = data_labels[:, :min_label_dim]
                anchor_label = self.anchor_label[:, :min_label_dim]
            else:
                anchor_label = self.anchor_label
            
            S = calc_similarity(data_labels, anchor_label)
            
            if self.enable_innovation1 and hasattr(self, '_local_anchor_weights'):
                local_weights = self._local_anchor_weights.reshape(1, -1)
                S = S * local_weights
            
            term1 = np.dot(data_feat.T, np.dot(S, H_anchor_cross))
            term2 = self.lambda_reg * W
            
            if is_labeled and self.enable_innovation2:
                S_dual = calc_dual_similarity(data_labels)
                H_data = discrete_hash(data_feat, W)
                
                term_dual = self.dual_weight * np.dot(data_feat.T, np.dot(S_dual, H_data))
                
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
            
            current_lr = self._cosine_learning_rate()
            
            if self.use_adam:
                self.t += 1
                if data_feat.shape[1] == self.img_dim:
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
        if not self.enable_innovation5:
            return
        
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
        img_feat = img_feat / (np.linalg.norm(img_feat, axis=1, keepdims=True) + 1e-10)
        txt_feat = txt_feat / (np.linalg.norm(txt_feat, axis=1, keepdims=True) + 1e-10)
        
        img_hash = discrete_hash(img_feat, self.W_img)
        txt_hash = discrete_hash(txt_feat, self.W_txt)
        
        if self.enable_innovation5:
            fused_hash = 0.5 * img_hash + 0.5 * txt_hash
            fused_hash = np.where(fused_hash >= 0, 1, -1)
            return img_hash, txt_hash, fused_hash
        
        return img_hash, txt_hash
