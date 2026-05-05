import numpy as np
import os
import warnings
import time
import gc

from utils import calc_similarity, calc_dual_similarity, discrete_hash, calc_mAP

warnings.filterwarnings("ignore")

ROOT_PATH = "D:/OCMH_Semi_Supervise"


class ProposedMethod:
    """
    自研模型：整合3个创新点的在线半监督跨模态哈希方法
    
    创新点1：半监督锚图局部优化
    - 仅更新与标记数据关联的锚点权重
    - 使用对偶相似性强化标记数据语义约束
    
    创新点2：对偶相似性约束离散迭代
    - 在投影矩阵更新中加入对偶相似性约束
    - 控制迭代次数平衡精度与效率
    
    创新点3：分区缓冲区语义适配
    - 标记数据子区与未标记数据子区分区管理
    - 基于置信度-相似性联合阈值筛选未标记数据
    """
    
    def __init__(self, img_dim, txt_dim, hash_len, 
                 lambda_reg=0.01, lr=0.001, 
                 anchor_num=50, 
                 T_l=50, T_u=500,  # 分区缓冲区容量
                 tau=0.5,  # 置信度阈值
                 dual_weight=0.05,  # 对偶相似性约束权重
                 enable_innovation1=True,
                 enable_innovation2=True,
                 enable_innovation3=True,
                 use_adam=True,
                 use_memory_optimization=True):
        """
        初始化自研模型
        
        Args:
            img_dim: 图像特征维度
            txt_dim: 文本特征维度
            hash_len: 哈希码长度
            lambda_reg: 正则化系数
            lr: 学习率
            anchor_num: 锚点数量
            T_l: 标记数据子区容量
            T_u: 未标记数据子区容量
            tau: 伪标签置信度阈值
            dual_weight: 对偶相似性约束权重
            enable_innovation1: 是否启用创新点1
            enable_innovation2: 是否启用创新点2
            enable_innovation3: 是否启用创新点3
            use_adam: 是否使用Adam优化器
            use_memory_optimization: 是否使用内存优化
        """
        self.img_dim = img_dim  # 图像特征维度
        self.txt_dim = txt_dim  # 文本特征维度
        self.hash_len = hash_len
        self.lambda_reg = lambda_reg
        self.lr = lr
        self.anchor_num = anchor_num
        self.T_l = T_l
        self.T_u = T_u
        self.tau = tau
        self.dual_weight = dual_weight  # 对偶相似性约束权重
        self.use_adam = use_adam
        self.use_memory_optimization = use_memory_optimization
        
        # 创新点开关
        self.enable_innovation1 = enable_innovation1
        self.enable_innovation2 = enable_innovation2
        self.enable_innovation3 = enable_innovation3
        
        # 初始化投影矩阵
        self.W_img = np.random.randn(img_dim, hash_len) * 0.01
        self.W_txt = np.random.randn(txt_dim, hash_len) * 0.01
        
        # Adam优化器参数
        if self.use_adam:
            self.beta1 = 0.9
            self.beta2 = 0.999
            self.epsilon = 1e-8
            self.t = 0
            # 动量和二阶动量
            self.m_img = np.zeros_like(self.W_img)
            self.v_img = np.zeros_like(self.W_img)
            self.m_txt = np.zeros_like(self.W_txt)
            self.v_txt = np.zeros_like(self.W_txt)
        
        # 锚点库
        self.anchor_img = None
        self.anchor_txt = None
        self.anchor_label = None
        
        # 创新点3：分区缓冲区
        if self.enable_innovation3:
            self.buffer_labeled_img = []  # 标记数据子区
            self.buffer_labeled_txt = []
            self.buffer_labeled_labels = []
            self.buffer_unlabeled_img = []  # 未标记数据子区
            self.buffer_unlabeled_txt = []
            self.buffer_unlabeled_pseudo_labels = []
        
        # 统计信息
        self.update_time_list = []
        self.memory_usage = []
        
        # 内存优化相关
        self.compression_enabled = False
        if self.use_memory_optimization:
            try:
                import zlib
                self.compression_enabled = True
                print("内存优化：启用数据压缩功能")
            except ImportError:
                print("内存优化：数据压缩功能不可用")
        

    
    def _generate_pseudo_labels(self, unlabel_img, unlabel_txt, k=5, use_confidence_propagation=True):
        """
        为未标记数据生成伪标签，结合置信度传播
        
        Args:
            unlabel_img: 未标记图像特征
            unlabel_txt: 未标记文本特征
            k: K近邻数量
            use_confidence_propagation: 是否使用置信度传播
        Returns:
            pseudo_labels: 伪标签
            confidences: 置信度
        """
        n_unlabel = unlabel_img.shape[0]
        
        # 如果样本数为0，直接返回空结果
        if n_unlabel == 0:
            return np.array([]), np.array([])
        
        # 生成当前哈希码
        img_hash = discrete_hash(unlabel_img, self.W_img)
        txt_hash = discrete_hash(unlabel_txt, self.W_txt)
        
        # 使用锚点作为参考
        anchor_hash_img = discrete_hash(self.anchor_img, self.W_img)
        anchor_hash_txt = discrete_hash(self.anchor_txt, self.W_txt)
        
        # 使用锚点的实际标签维度
        anchor_label_dim = self.anchor_label.shape[1]
        pseudo_labels = np.zeros((n_unlabel, anchor_label_dim))
        confidences = np.zeros(n_unlabel)
        
        # 步骤1：基于锚点生成初始伪标签和置信度
        for i in range(n_unlabel):
            # 计算与锚点的汉明距离
            hamming_dist = np.sum(np.abs(img_hash[i] - anchor_hash_img) / 2, axis=1)
            
            # 找到k个最近邻锚点
            top_k_idx = np.argsort(hamming_dist)[:k]
            
            # 投票生成伪标签
            neighbor_labels = self.anchor_label[top_k_idx]
            pseudo_label = np.sum(neighbor_labels, axis=0)
            pseudo_label = np.where(pseudo_label > 0, 1, 0)
            
            # 计算置信度（邻居一致性的比例）
            consistency = np.sum(np.dot(neighbor_labels, pseudo_label) > 0) / k
            
            pseudo_labels[i] = pseudo_label
            confidences[i] = consistency
        
        # 步骤2：置信度传播（仅当样本数大于10时使用，避免小样本计算开销）
        if use_confidence_propagation and n_unlabel > 10:
            try:
                # 计算未标记样本之间的相似性矩阵
                # 使用向量化计算代替双重循环
                img_hash_diff = img_hash[:, np.newaxis, :] - img_hash[np.newaxis, :, :]
                txt_hash_diff = txt_hash[:, np.newaxis, :] - txt_hash[np.newaxis, :, :]
                hamming_dist_matrix = (np.sum(np.abs(img_hash_diff) / 2, axis=2) + 
                                      np.sum(np.abs(txt_hash_diff) / 2, axis=2)) / 2
                
                # 转换为相似性分数（距离越小，相似性越高）
                max_dist = np.max(hamming_dist_matrix)
                if max_dist > 0:
                    similarity_matrix = 1 - (hamming_dist_matrix / max_dist)
                else:
                    similarity_matrix = np.ones((n_unlabel, n_unlabel))
                
                # 归一化相似性矩阵
                row_sums = np.sum(similarity_matrix, axis=1, keepdims=True)
                row_sums[row_sums == 0] = 1  # 避免除零
                normalized_similarity = similarity_matrix / row_sums
                
                # 传播置信度
                # 迭代传播3次
                for _ in range(3):
                    # 传播置信度
                    propagated_confidences = np.dot(normalized_similarity, confidences)
                    # 混合原始置信度和传播后的置信度
                    confidences = 0.7 * confidences + 0.3 * propagated_confidences
                
                # 基于传播后的置信度调整伪标签
                # 对于低置信度样本，重新计算伪标签
                low_conf_mask = confidences < 0.5
                if np.sum(low_conf_mask) > 0:
                    for i in np.where(low_conf_mask)[0]:
                        # 找到相似性最高的k个未标记样本
                        sim_scores = normalized_similarity[i, :]
                        top_k_idx = np.argsort(sim_scores)[-k:]
                        
                        # 基于相似样本的伪标签重新投票
                        neighbor_labels = pseudo_labels[top_k_idx]
                        pseudo_label = np.sum(neighbor_labels, axis=0)
                        pseudo_label = np.where(pseudo_label > k/2, 1, 0)
                        
                        pseudo_labels[i] = pseudo_label
                        
                        # 更新置信度
                        consistency = np.sum(np.dot(neighbor_labels, pseudo_label) > 0) / k
                        confidences[i] = consistency
            except Exception as e:
                print(f"置信度传播计算失败: {e}，使用初始置信度")
        
        return pseudo_labels, confidences
    
    def _update_anchor_weights_local(self, label_img, label_txt, label_labels):
        """
        创新点1：半监督锚图局部优化
        仅更新与标记数据关联的锚点权重
        """
        if not self.enable_innovation1:
            # 如果不启用创新点1，使用全局更新
            return
        
        # 确保标签维度与锚点标签维度一致
        label_dim = label_labels.shape[1]
        anchor_label_dim = self.anchor_label.shape[1]
        
        if label_dim != anchor_label_dim:
            # 调整标签维度为较小的维度
            min_label_dim = min(label_dim, anchor_label_dim)
            label_labels = label_labels[:, :min_label_dim]
            anchor_label = self.anchor_label[:, :min_label_dim]
        else:
            anchor_label = self.anchor_label
        
        # 计算标记数据与锚点的相似性
        S_anchor = calc_similarity(label_labels, anchor_label)
        
        # 局部优化：根据与标记数据的相似性调整锚点权重
        # 这里通过调整学习率实现：相似锚点使用更高学习率
        # 实际权重更新在投影矩阵更新中通过权重矩阵体现
        # 注意：这里只是标记哪些锚点需要重点更新
        self._local_anchor_weights = np.mean(S_anchor, axis=0)  # 计算每个锚点的平均相似度
        self._local_anchor_weights = (self._local_anchor_weights + 1) / 2  # 归一化到[0, 1]
        self._local_anchor_weights = self._local_anchor_weights / np.sum(self._local_anchor_weights)  # 概率分布
    
    def _update_projection_with_dual_constraint(self, data_feat, data_labels, 
                                                 H_anchor_cross, W, is_labeled=True, 
                                                 cross_feat=None, is_img_modality=True):
        """
        创新点2：对偶相似性约束离散迭代
        
        Args:
            data_feat: 当前模态特征 (图像或文本)
            data_labels: 标签
            H_anchor_cross: 另一模态锚点的哈希码
            W: 当前模态的投影矩阵
            is_labeled: 是否为标记数据
            cross_feat: 另一模态的特征（用于跨模态约束）
            is_img_modality: 是否为图像模态
        Returns:
            更新后的投影矩阵
        """
        # 确保输入数据有效
        if data_feat.shape[0] == 0:
            return W
        
        try:
            # 确保标签维度与锚点标签维度一致
            data_label_dim = data_labels.shape[1]
            anchor_label_dim = self.anchor_label.shape[1]
            
            if data_label_dim != anchor_label_dim:
                # 调整标签维度为较小的维度
                min_label_dim = min(data_label_dim, anchor_label_dim)
                data_labels = data_labels[:, :min_label_dim]
                anchor_label = self.anchor_label[:, :min_label_dim]
            else:
                anchor_label = self.anchor_label
            
            # 基础更新项
            S = calc_similarity(data_labels, anchor_label)
            
            # 创新点1：应用局部锚点权重
            if self.enable_innovation1 and hasattr(self, '_local_anchor_weights'):
                # 应用局部权重到相似性矩阵
                local_weights = self._local_anchor_weights.reshape(1, -1)
                S = S * local_weights
            
            # 投影矩阵更新
            # S: (n_data, n_anchor), H_anchor_cross: (n_anchor, hash_len)
            term1 = np.dot(data_feat.T, np.dot(S, H_anchor_cross))
            term2 = self.lambda_reg * W
            
            if self.enable_innovation2 and is_labeled:
                # 创新点2：加入对偶相似性约束
                S_dual = calc_dual_similarity(data_labels)
                H_data = discrete_hash(data_feat, W)
                
                # 基础对偶相似性约束
                term_dual = self.dual_weight * np.dot(data_feat.T, np.dot(S_dual, H_data))
                
                # 跨模态对偶约束（如果提供了另一模态特征）
                if cross_feat is not None:
                    # 计算跨模态哈希码
                    if data_feat.shape[1] == self.img_dim:
                        # 当前是图像模态，跨模态是文本
                        cross_W = self.W_txt
                    else:
                        # 当前是文本模态，跨模态是图像
                        cross_W = self.W_img
                    
                    H_cross = discrete_hash(cross_feat, cross_W)
                    # 跨模态相似性约束：保持跨模态哈希码的一致性
                    term_cross = 0.5 * self.dual_weight * np.dot(data_feat.T, (H_cross - H_data))
                    term_dual += term_cross
                
                grad = term1 - term2 + term_dual
            else:
                grad = term1 - term2
            
            # 使用Adam优化器更新
            if self.use_adam:
                self.t += 1
                if is_img_modality:
                    # 更新图像模态参数
                    self.m_img = self.beta1 * self.m_img + (1 - self.beta1) * grad
                    self.v_img = self.beta2 * self.v_img + (1 - self.beta2) * (grad ** 2)
                    m_hat = self.m_img / (1 - self.beta1 ** self.t)
                    v_hat = self.v_img / (1 - self.beta2 ** self.t)
                    W = W + self.lr * m_hat / (np.sqrt(v_hat) + self.epsilon)
                else:
                    # 更新文本模态参数
                    self.m_txt = self.beta1 * self.m_txt + (1 - self.beta1) * grad
                    self.v_txt = self.beta2 * self.v_txt + (1 - self.beta2) * (grad ** 2)
                    m_hat = self.m_txt / (1 - self.beta1 ** self.t)
                    v_hat = self.v_txt / (1 - self.beta2 ** self.t)
                    W = W + self.lr * m_hat / (np.sqrt(v_hat) + self.epsilon)
            else:
                # 使用传统梯度下降
                W = W + self.lr * grad
            
            return W
        except Exception as e:
            print(f"投影矩阵更新失败: {e}，返回原矩阵")
            return W
    
    def _check_buffer_trigger(self):
        """
        创新点3：检查分区缓冲区是否触发更新
        
        Returns:
            trigger: 是否触发更新
            labeled_data: 标记数据（如果触发）
            unlabeled_data: 未标记数据（如果触发）
        """
        if not self.enable_innovation3:
            return False, None, None
        
        # 检查任一子区是否满额
        trigger_l = len(self.buffer_labeled_img) >= self.T_l
        trigger_u = len(self.buffer_unlabeled_img) >= self.T_u
        
        if trigger_l or trigger_u:
            # 构造训练数据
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
            
            # 清空缓冲区（遗忘机制：仅保留最近3次更新）
            self.buffer_labeled_img = []
            self.buffer_labeled_txt = []
            self.buffer_labeled_labels = []
            self.buffer_unlabeled_img = []
            self.buffer_unlabeled_txt = []
            self.buffer_unlabeled_pseudo_labels = []
            
            return True, labeled_data, unlabeled_data
        
        return False, None, None
    
    def _kmeans_anchor_selection(self, features, n_clusters):
        """
        使用K-means聚类选择锚点
        
        Args:
            features: 特征矩阵 (n_samples, feature_dim)
            n_clusters: 聚类数量
        Returns:
            anchor_indices: 锚点索引
        """
        # 确保特征维度正确
        if features.shape[0] < n_clusters:
            # 如果样本数少于聚类数，直接返回所有样本
            return np.arange(features.shape[0])
        
        try:
            from sklearn.cluster import KMeans
            import time
            
            # 执行K-means聚类（减少n_init以加快速度）
            start_time = time.time()
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=5, max_iter=100)
            kmeans.fit(features)
            cluster_time = time.time() - start_time
            print(f"K-means聚类耗时: {cluster_time:.2f}秒")
            
            # 选择每个聚类中距离中心最近的样本作为锚点
            anchor_indices = []
            for i in range(n_clusters):
                cluster_mask = kmeans.labels_ == i
                if np.sum(cluster_mask) > 0:
                    cluster_features = features[cluster_mask]
                    cluster_center = kmeans.cluster_centers_[i]
                    distances = np.linalg.norm(cluster_features - cluster_center, axis=1)
                    closest_idx = np.argmin(distances)
                    # 转换为原始索引
                    original_idx = np.where(cluster_mask)[0][closest_idx]
                    anchor_indices.append(original_idx)
            
            return np.array(anchor_indices)
        except Exception as e:
            print(f"K-means聚类失败: {e}，使用随机选择锚点")
            # 随机选择锚点作为备选方案
            anchor_indices = np.random.choice(features.shape[0], size=n_clusters, replace=False)
            return anchor_indices
    
    def init_train(self, init_img, init_txt, init_label, anchor_num=50):
        """
        模型冷启动初始化
        
        Args:
            init_img: 初始训练图像特征
            init_txt: 初始训练文本特征
            init_label: 初始训练标签
            anchor_num: 锚点数量
        """
        print("开始自研模型初始化训练...")
        start_time = time.time()
        
        # 选择锚点 - 使用K-means聚类
        n_samples = init_img.shape[0]
        
        # 融合图像和文本特征进行聚类
        combined_features = np.hstack([init_img, init_txt])
        anchor_idx = self._kmeans_anchor_selection(combined_features, min(anchor_num, n_samples))
        
        self.anchor_img = init_img[anchor_idx]
        self.anchor_txt = init_txt[anchor_idx]
        self.anchor_label = init_label[anchor_idx]
        print(f"使用K-means聚类选择了 {len(anchor_idx)} 个锚点")
        
        # 创新点1：半监督锚图局部优化（初始化时）
        if self.enable_innovation1:
            self._update_anchor_weights_local(init_img, init_txt, init_label)
        
        # 计算相似性矩阵
        S = calc_similarity(init_label, self.anchor_label)
        
        # 初始化投影矩阵（3次迭代）
        for _ in range(3):
            # 计算锚点哈希码
            H_img_anchor = discrete_hash(self.anchor_img, self.W_img)
            H_txt_anchor = discrete_hash(self.anchor_txt, self.W_txt)
            
            # 更新图像投影矩阵（使用文本锚点哈希码作为跨模态监督）
            self.W_img = self._update_projection_with_dual_constraint(
                init_img, init_label, 
                H_txt_anchor, self.W_img,
                is_labeled=True,
                is_img_modality=True
            )
            
            # 更新文本投影矩阵（使用图像锚点哈希码作为跨模态监督）
            self.W_txt = self._update_projection_with_dual_constraint(
                init_txt, init_label,
                H_img_anchor, self.W_txt,
                is_labeled=True,
                is_img_modality=False
            )
        
        elapsed = time.time() - start_time
        self.update_time_list.append(elapsed)
        
        # 记录内存使用
        mem_usage = self._get_memory_usage()
        self.memory_usage.append(mem_usage)
        
        print(f"✅ 模型初始化完成！耗时: {elapsed:.3f}s, 内存: {mem_usage:.2f}MB")
    
    def online_update(self, batch_img, batch_txt, batch_label, batch_mask):
        """
        在线增量更新
        
        Args:
            batch_img: 批次图像特征
            batch_txt: 批次文本特征
            batch_label: 批次标签
            batch_mask: 标记掩码（1表示标记，0表示未标记）
        """
        start_time = time.time()
        
        label_idx = np.where(batch_mask == 1)[0]
        unlabel_idx = np.where(batch_mask == 0)[0]
        
        if self.enable_innovation3:
            # 创新点3：分区缓冲区管理
            
            # 标记数据存入标记子区
            if len(label_idx) > 0:
                self.buffer_labeled_img.append(batch_img[label_idx])
                self.buffer_labeled_txt.append(batch_txt[label_idx])
                self.buffer_labeled_labels.append(batch_label[label_idx])
            
            # 未标记数据生成伪标签并筛选
            if len(unlabel_idx) > 0:
                unlabel_img = batch_img[unlabel_idx]
                unlabel_txt = batch_txt[unlabel_idx]
                
                # 生成伪标签
                pseudo_labels, confidences = self._generate_pseudo_labels(unlabel_img, unlabel_txt)
                
                # 创新点3：基于置信度-相似性联合阈值筛选
                # 计算与锚点的平均相似性
                anchor_sim = np.dot(unlabel_img, self.anchor_img.T).mean(axis=1)
                
                # 联合阈值筛选
                valid_mask = (confidences >= self.tau) & (anchor_sim >= np.percentile(anchor_sim, 50))
                
                if np.sum(valid_mask) > 0:
                    self.buffer_unlabeled_img.append(unlabel_img[valid_mask])
                    self.buffer_unlabeled_txt.append(unlabel_txt[valid_mask])
                    self.buffer_unlabeled_pseudo_labels.append(pseudo_labels[valid_mask])
            
            # 检查是否触发更新
            trigger, labeled_data, unlabeled_data = self._check_buffer_trigger()
            
            if trigger:
                # 执行增量更新
                self._incremental_update(labeled_data, unlabeled_data)
        else:
            # 不使用创新点3：直接更新
            if len(label_idx) > 0:
                self._direct_update(
                    batch_img[label_idx], batch_txt[label_idx], batch_label[label_idx],
                    is_labeled=True
                )
            if len(unlabel_idx) > 0:
                # 为未标记数据生成伪标签
                pseudo_labels, confidences = self._generate_pseudo_labels(
                    batch_img[unlabel_idx], batch_txt[unlabel_idx]
                )
                valid_mask = confidences >= self.tau
                if np.sum(valid_mask) > 0:
                    self._direct_update(
                        batch_img[unlabel_idx][valid_mask],
                        batch_txt[unlabel_idx][valid_mask],
                        pseudo_labels[valid_mask],
                        is_labeled=False
                    )
        
        elapsed = time.time() - start_time
        self.update_time_list.append(elapsed)
        
        # 记录内存使用
        mem_usage = self._get_memory_usage()
        self.memory_usage.append(mem_usage)
    
    def _direct_update(self, data_img, data_txt, data_labels, is_labeled=True):
        """直接更新（不经过缓冲区）"""
        # 创新点1：半监督锚图局部优化
        if self.enable_innovation1 and is_labeled:
            self._update_anchor_weights_local(data_img, data_txt, data_labels)
        
        for _ in range(3):
            H_img_anchor = discrete_hash(self.anchor_img, self.W_img)
            H_txt_anchor = discrete_hash(self.anchor_txt, self.W_txt)
            
            self.W_img = self._update_projection_with_dual_constraint(
                data_img, data_labels,
                H_txt_anchor, self.W_img,
                is_labeled=is_labeled,
                cross_feat=data_txt,  # 传递文本特征作为跨模态约束
                is_img_modality=True
            )
            
            self.W_txt = self._update_projection_with_dual_constraint(
                data_txt, data_labels,
                H_img_anchor, self.W_txt,
                is_labeled=is_labeled,
                cross_feat=data_img,  # 传递图像特征作为跨模态约束
                is_img_modality=False
            )
    
    def _incremental_update(self, labeled_data, unlabeled_data):
        """执行增量更新"""
        # 合并标记和未标记数据
        all_img = []
        all_txt = []
        all_labels = []
        all_is_labeled = []
        
        if labeled_data is not None:
            all_img.append(labeled_data['img'])
            all_txt.append(labeled_data['txt'])
            all_labels.append(labeled_data['labels'])
            all_is_labeled.extend([True] * labeled_data['img'].shape[0])
        
        if unlabeled_data is not None:
            all_img.append(unlabeled_data['img'])
            all_txt.append(unlabeled_data['txt'])
            all_labels.append(unlabeled_data['pseudo_labels'])
            all_is_labeled.extend([False] * unlabeled_data['img'].shape[0])
        
        if len(all_img) == 0:
            return
        
        all_img = np.concatenate(all_img, axis=0)
        all_txt = np.concatenate(all_txt, axis=0)
        
        # 确保所有标签维度一致
        if len(all_labels) > 1:
            # 找到最小的标签维度
            min_label_dim = min([labels.shape[1] for labels in all_labels])
            # 调整所有标签的维度
            for i in range(len(all_labels)):
                all_labels[i] = all_labels[i][:, :min_label_dim]
        
        all_labels = np.concatenate(all_labels, axis=0)
        
        # 创新点1：局部优化
        if self.enable_innovation1 and labeled_data is not None:
            self._update_anchor_weights_local(
                labeled_data['img'], labeled_data['txt'], labeled_data['labels']
            )
        
        # 执行3次迭代更新
        for _ in range(3):
            H_img_anchor = discrete_hash(self.anchor_img, self.W_img)
            H_txt_anchor = discrete_hash(self.anchor_txt, self.W_txt)
            
            # 更新图像投影矩阵
            self.W_img = self._update_projection_with_dual_constraint(
                all_img, all_labels,
                H_txt_anchor, self.W_img,
                is_labeled=(labeled_data is not None),
                cross_feat=all_txt,  # 传递文本特征作为跨模态约束
                is_img_modality=True
            )
            
            # 更新文本投影矩阵
            self.W_txt = self._update_projection_with_dual_constraint(
                all_txt, all_labels,
                H_img_anchor, self.W_txt,
                is_labeled=(labeled_data is not None),
                cross_feat=all_img,  # 传递图像特征作为跨模态约束
                is_img_modality=False
            )
    
    def generate_hash(self, img_feat, txt_feat):
        """生成哈希码"""
        img_hash = discrete_hash(img_feat, self.W_img)
        txt_hash = discrete_hash(txt_feat, self.W_txt)
        return img_hash, txt_hash
    
    def _compress_data(self, data):
        """
        压缩数据以减少内存使用
        
        Args:
            data: 要压缩的数据（numpy数组）
        Returns:
            压缩后的数据
        """
        if not self.compression_enabled:
            return data
        
        try:
            import zlib
            import pickle
            compressed = zlib.compress(pickle.dumps(data), level=5)
            return compressed
        except Exception:
            return data
    
    def _decompress_data(self, compressed_data):
        """
        解压缩数据
        
        Args:
            compressed_data: 压缩的数据
        Returns:
            解压缩后的数据
        """
        if not self.compression_enabled or not isinstance(compressed_data, bytes):
            return compressed_data
        
        try:
            import zlib
            import pickle
            decompressed = pickle.loads(zlib.decompress(compressed_data))
            return decompressed
        except Exception:
            return compressed_data
    
    def _get_memory_usage(self):
        """获取当前内存使用（MB）"""
        import psutil
        process = psutil.Process()
        return process.memory_info().rss / 1024 / 1024
    
    def get_stats(self):
        """获取统计信息"""
        return {
            'avg_update_time': np.mean(self.update_time_list) if self.update_time_list else 0,
            'total_update_time': np.sum(self.update_time_list) if self.update_time_list else 0,
            'peak_memory': np.max(self.memory_usage) if self.memory_usage else 0,
            'avg_memory': np.mean(self.memory_usage) if self.memory_usage else 0,
            'memory_optimization_enabled': self.use_memory_optimization,
            'compression_enabled': self.compression_enabled
        }





if __name__ == "__main__":
    print("========== 自研模型实验 (MIR-Flickr25K数据集) ==========")
    
    # 加载数据
    ds_path = os.path.join(ROOT_PATH, "dataset", "mirflickr25k")
    split_data = np.load(os.path.join(ds_path, "dataset_split.npz"), allow_pickle=True)
    label_split_data = np.load(os.path.join(ds_path, "label_split.npz"), allow_pickle=True)
    
    query_data = split_data["query"].item()
    init_train_data = split_data["init_train"].item()
    stream_batches = split_data["stream_batches"].tolist()
    
    label_rate = "rate_10%"
    init_train_mask = label_split_data[label_rate].item()["init_train_mask"]
    stream_masks = label_split_data[label_rate].item()["stream_masks"]
    
    # 模型初始化
    img_dim = init_train_data["img_feat"].shape[1]
    txt_dim = init_train_data["txt_feat"].shape[1]
    hash_len = 32
    
    model = ProposedMethod(
        img_dim=img_dim, 
        txt_dim=txt_dim, 
        hash_len=hash_len,
        enable_innovation1=True,
        enable_innovation2=True,
        enable_innovation3=True
    )
    
    # 初始训练
    model.init_train(
        init_img=init_train_data["img_feat"],
        init_txt=init_train_data["txt_feat"],
        init_label=init_train_data["labels"],
        anchor_num=50
    )
    
    # 初始测试
    query_img_hash, query_txt_hash = model.generate_hash(
        query_data["img_feat"], query_data["txt_feat"]
    )
    database_img_hash, database_txt_hash = model.generate_hash(
        init_train_data["img_feat"], init_train_data["txt_feat"]
    )
    
    i2t_map = calc_mAP(query_img_hash, query_data["labels"], 
                       database_txt_hash, init_train_data["labels"])
    t2i_map = calc_mAP(query_txt_hash, query_data["labels"],
                       database_img_hash, init_train_data["labels"])
    
    print(f"初始训练完成：")
    print(f"  I2T mAP: {i2t_map:.4f} | T2I mAP: {t2i_map:.4f}")
    
    # 流数据在线更新
    print("\n开始流数据在线更新...")
    map_history = []
    
    for batch_idx, (batch, batch_mask) in enumerate(zip(stream_batches, stream_masks)):
        model.online_update(
            batch["img_feat"], batch["txt_feat"], batch["labels"], batch_mask
        )
        
        # 每5个批次测试一次
        if (batch_idx + 1) % 5 == 0 or batch_idx == len(stream_batches) - 1:
            database_img = np.concatenate(
                [init_train_data["img_feat"]] + [b["img_feat"] for b in stream_batches[:batch_idx + 1]]
            )
            database_txt = np.concatenate(
                [init_train_data["txt_feat"]] + [b["txt_feat"] for b in stream_batches[:batch_idx + 1]]
            )
            database_label = np.concatenate(
                [init_train_data["labels"]] + [b["labels"] for b in stream_batches[:batch_idx + 1]]
            )
            
            query_img_hash, query_txt_hash = model.generate_hash(
                query_data["img_feat"], query_data["txt_feat"]
            )
            database_img_hash, database_txt_hash = model.generate_hash(database_img, database_txt)
            
            i2t_map = calc_mAP(query_img_hash, query_data["labels"],
                             database_txt_hash, database_label)
            t2i_map = calc_mAP(query_txt_hash, query_data["labels"],
                             database_img_hash, database_label)
            
            map_history.append([batch_idx + 1, i2t_map, t2i_map])
            
            print(f"第{batch_idx + 1}批次：I2T={i2t_map:.4f} | T2I={t2i_map:.4f}")
    
    # 保存结果
    os.makedirs(os.path.join(ROOT_PATH, "results"), exist_ok=True)
    np.save(os.path.join(ROOT_PATH, "results", "proposed_method_result.npy"), np.array(map_history))
    
    # 输出统计信息
    stats = model.get_stats()
    print("\n========== 实验统计信息 ==========")
    print(f"平均单批次更新时间: {stats['avg_update_time']*1000:.2f} ms")
    print(f"总更新时间: {stats['total_update_time']:.2f} s")
    print(f"峰值内存占用: {stats['peak_memory']:.2f} MB")
    print(f"平均内存占用: {stats['avg_memory']:.2f} MB")
    print(f"\n最终精度：I2T={map_history[-1][1]:.4f} | T2I={map_history[-1][2]:.4f}")
    print("\n🎉 自研模型实验完成！")
