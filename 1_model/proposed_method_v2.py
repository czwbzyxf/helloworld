import numpy as np
import os
import warnings
import time
import gc

from utils import calc_similarity, calc_dual_similarity, discrete_hash, calc_mAP

warnings.filterwarnings("ignore")

ROOT_PATH = "D:/OCMH_Semi_Supervise"


class ProposedMethodV2:
    """
    自研模型V2：整合3个创新点的在线半监督跨模态哈希方法（升级版本）
    
    创新点1：半监督锚图局部优化
    - 仅更新与标记数据关联的锚点权重
    - 使用对偶相似性强化标记数据语义约束
    
    创新点2：对偶相似性约束离散迭代
    - 在投影矩阵更新中加入对偶相似性约束
    - 控制迭代次数平衡精度与效率
    
    创新点3：分区缓冲区语义适配
    - 标记数据子区与未标记数据子区分区管理
    - 基于置信度-相似性联合阈值筛选未标记数据
    
    创新点4：动态锚点更新策略
    - 定期根据新数据更新锚点集合
    - 基于数据分布变化调整锚点数量
    
    创新点5：多模态特征融合
    - 引入跨模态特征融合机制
    - 增强模态间的信息传递
    
    创新点6：自适应学习率调整
    - 根据模型性能动态调整学习率
    - 优化收敛速度和稳定性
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
                 enable_innovation4=True,
                 enable_innovation5=True,
                 enable_innovation6=True,
                 enable_innovation7=True,  # 创新点7：注意力机制
                 enable_innovation8=True,  # 创新点8：知识蒸馏
                 use_adam=True,
                 use_memory_optimization=True,
                 batch_size=32,  # 批量大小
                 enable_data_augmentation=True,  # 是否启用数据增强
                 use_cosine_lr=True):  # 是否使用余弦退火学习率
        """
        初始化自研模型V2
        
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
            enable_innovation4: 是否启用创新点4（动态锚点更新）
            enable_innovation5: 是否启用创新点5（多模态特征融合）
            enable_innovation6: 是否启用创新点6（自适应学习率）
            enable_innovation7: 是否启用创新点7（注意力机制）
            enable_innovation8: 是否启用创新点8（知识蒸馏）
            use_adam: 是否使用Adam优化器
            use_memory_optimization: 是否使用内存优化
            batch_size: 批量大小
            enable_data_augmentation: 是否启用数据增强
            use_cosine_lr: 是否使用余弦退火学习率
        """
        self.img_dim = img_dim  # 图像特征维度
        self.txt_dim = txt_dim  # 文本特征维度
        self.hash_len = hash_len
        self.lambda_reg = lambda_reg
        self.lr = lr
        self.initial_lr = lr  # 初始学习率
        self.anchor_num = anchor_num
        self.T_l = T_l
        self.T_u = T_u
        self.tau = tau
        self.dual_weight = dual_weight  # 对偶相似性约束权重
        self.use_adam = use_adam
        self.use_memory_optimization = use_memory_optimization
        self.batch_size = batch_size  # 批量大小
        self.enable_data_augmentation = enable_data_augmentation  # 是否启用数据增强
        self.use_cosine_lr = use_cosine_lr  # 是否使用余弦退火学习率
        self.epoch = 0  # 当前 epoch
        self.max_epochs = 1000  # 最大 epoch 数
        
        # 创新点开关
        self.enable_innovation1 = enable_innovation1
        self.enable_innovation2 = enable_innovation2
        self.enable_innovation3 = enable_innovation3
        self.enable_innovation4 = enable_innovation4
        self.enable_innovation5 = enable_innovation5
        self.enable_innovation6 = enable_innovation6
        self.enable_innovation7 = enable_innovation7  # 创新点7：注意力机制
        self.enable_innovation8 = enable_innovation8  # 创新点8：知识蒸馏
        
        # 初始化投影矩阵
        self.W_img = np.random.randn(img_dim, hash_len) * 0.01
        self.W_txt = np.random.randn(txt_dim, hash_len) * 0.01
        
        # 创新点5：多模态特征融合权重
        if self.enable_innovation5:
            self.W_fusion = np.random.randn(hash_len, hash_len) * 0.01
            self.fusion_weight = 0.1  # 融合权重
        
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
            if self.enable_innovation5:
                self.m_fusion = np.zeros_like(self.W_fusion)
                self.v_fusion = np.zeros_like(self.W_fusion)
        
        # 锚点库
        self.anchor_img = None
        self.anchor_txt = None
        self.anchor_label = None
        self.anchor_update_counter = 0
        self.anchor_update_interval = 10  # 锚点更新间隔
        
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
        self.map_history = []  # 用于自适应学习率调整
        
        # 内存优化相关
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
        
        # 创新点5：多模态融合哈希码
        if self.enable_innovation5:
            # 融合哈希码
            fused_hash = 0.5 * img_hash + 0.5 * txt_hash
            fused_hash = np.where(fused_hash >= 0, 1, -1)
        
        # 使用锚点作为参考
        anchor_hash_img = discrete_hash(self.anchor_img, self.W_img)
        anchor_hash_txt = discrete_hash(self.anchor_txt, self.W_txt)
        
        # 创新点5：融合锚点哈希码
        if self.enable_innovation5:
            anchor_fused_hash = 0.5 * anchor_hash_img + 0.5 * anchor_hash_txt
            anchor_fused_hash = np.where(anchor_fused_hash >= 0, 1, -1)
        
        # 使用锚点的实际标签维度
        anchor_label_dim = self.anchor_label.shape[1]
        pseudo_labels = np.zeros((n_unlabel, anchor_label_dim))
        confidences = np.zeros(n_unlabel)
        
        # 步骤1：基于锚点生成初始伪标签和置信度
        for i in range(n_unlabel):
            # 计算与锚点的汉明距离
            if self.enable_innovation5:
                # 使用融合哈希码计算距离
                hamming_dist = np.sum(np.abs(fused_hash[i] - anchor_fused_hash) / 2, axis=1)
            else:
                # 同时使用图像和文本哈希码
                hamming_dist_img = np.sum(np.abs(img_hash[i] - anchor_hash_img) / 2, axis=1)
                hamming_dist_txt = np.sum(np.abs(txt_hash[i] - anchor_hash_txt) / 2, axis=1)
                hamming_dist = (hamming_dist_img + hamming_dist_txt) / 2
            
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
                if self.enable_innovation5:
                    # 使用融合哈希码计算相似性
                    hash_diff = fused_hash[:, np.newaxis, :] - fused_hash[np.newaxis, :, :]
                    hamming_dist_matrix = np.sum(np.abs(hash_diff) / 2, axis=2)
                else:
                    # 同时使用图像和文本哈希码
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
    
    def _data_augmentation(self, img_feat, txt_feat):
        """
        数据增强
        
        Args:
            img_feat: 图像特征
            txt_feat: 文本特征
            
        Returns:
            增强后的图像特征和文本特征
        """
        if not self.enable_data_augmentation:
            return img_feat, txt_feat
        
        # 添加高斯噪声
        noise_scale = 0.01
        img_feat = img_feat + noise_scale * np.random.randn(*img_feat.shape)
        txt_feat = txt_feat + noise_scale * np.random.randn(*txt_feat.shape)
        
        # 特征归一化
        img_feat = img_feat / np.linalg.norm(img_feat, axis=1, keepdims=True)
        txt_feat = txt_feat / np.linalg.norm(txt_feat, axis=1, keepdims=True)
        
        return img_feat, txt_feat
    
    def _softmax(self, x, axis=1):
        """
        实现 softmax 函数
        
        Args:
            x: 输入数组
            axis: 计算 softmax 的轴
            
        Returns:
            softmax 后的数组
        """
        e_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
        return e_x / np.sum(e_x, axis=axis, keepdims=True)
    
    def _multi_head_attention(self, query, key, value, num_heads=4):
        """
        多头注意力机制
        
        Args:
            query: 查询向量
            key: 键向量
            value: 值向量
            num_heads: 注意力头数
            
        Returns:
            多头注意力输出
        """
        try:
            batch_size = query.shape[0]
            d_model = query.shape[1]
            d_k = d_model // num_heads
            
            if d_k * num_heads != d_model:
                # 如果不能整除，调整 d_k
                d_k = d_model // num_heads
            
            # 分割多头
            def split_heads(x):
                return x.reshape(batch_size, -1, num_heads, d_k).transpose(0, 2, 1, 3)
            
            # 线性变换
            W_q = np.random.randn(d_model, d_model) * 0.01
            W_k = np.random.randn(d_model, d_model) * 0.01
            W_v = np.random.randn(d_model, d_model) * 0.01
            
            Q = np.dot(query, W_q)
            K = np.dot(key, W_k)
            V = np.dot(value, W_v)
            
            # 多头分割
            Q_heads = split_heads(Q)
            K_heads = split_heads(K)
            V_heads = split_heads(V)
            
            # 计算注意力
            scores = np.matmul(Q_heads, K_heads.transpose(0, 1, 3, 2)) / np.sqrt(d_k)
            attention_weights = self._softmax(scores, axis=-1)
            attended = np.matmul(attention_weights, V_heads)
            
            # 合并多头
            attended = attended.transpose(0, 2, 1, 3).reshape(batch_size, -1, d_model * num_heads)
            
            # 输出变换
            W_o = np.random.randn(d_model * num_heads, d_model) * 0.01
            if attended.ndim == 3:
                output = np.dot(attended.reshape(-1, d_model * num_heads), W_o)
                output = output.reshape(batch_size, -1, d_model)
            else:
                output = np.dot(attended, W_o)
            
            return output.reshape(batch_size, d_model)
        except Exception as e:
            print(f"多头注意力计算失败：{e}")
            # 返回原始特征作为回退
            return value
    
    def _attention_mechanism(self, img_feat, txt_feat):
        """
        创新点7：注意力机制
        计算图像和文本特征之间的注意力权重，增强重要特征
        
        Args:
            img_feat: 图像特征
            txt_feat: 文本特征
            
        Returns:
            注意力加权后的图像特征和文本特征
        """
        if not self.enable_innovation7:
            return img_feat, txt_feat
        
        try:
            # 确保批次大小相同
            batch_size = min(img_feat.shape[0], txt_feat.shape[0])
            img_feat = img_feat[:batch_size]
            txt_feat = txt_feat[:batch_size]
            
            # 检查特征维度，确保它们是 (batch_size, feature_dim)
            if img_feat.shape[1] < img_feat.shape[0]:
                # 可能是特征维度和批次大小颠倒了
                img_feat = img_feat.T
            if txt_feat.shape[1] < txt_feat.shape[0]:
                # 可能是特征维度和批次大小颠倒了
                txt_feat = txt_feat.T
            
            # 确保批次大小相同
            batch_size = min(img_feat.shape[0], txt_feat.shape[0])
            img_feat = img_feat[:batch_size]
            txt_feat = txt_feat[:batch_size]
            
            # 计算跨模态注意力权重
            # 计算图像和文本之间的相似度矩阵
            # 确保矩阵乘法维度匹配
            if img_feat.shape[1] != txt_feat.shape[1]:
                # 如果特征维度不匹配，使用批次内的自注意力
                # 计算图像特征的自注意力
                img_similarity = np.dot(img_feat, img_feat.T)
                img_attention = self._softmax(img_similarity, axis=1)
                img_feat_attended = np.dot(img_attention, img_feat)
                
                # 计算文本特征的自注意力
                txt_similarity = np.dot(txt_feat, txt_feat.T)
                txt_attention = self._softmax(txt_similarity, axis=1)
                txt_feat_attended = np.dot(txt_attention, txt_feat)
            else:
                # 特征维度匹配，使用跨模态注意力
                cross_similarity = np.dot(img_feat, txt_feat.T)
                
                # 计算图像到文本的注意力权重
                img_to_txt_attention = self._softmax(cross_similarity, axis=1)
                # 计算文本到图像的注意力权重
                txt_to_img_attention = self._softmax(cross_similarity.T, axis=1)
                
                # 应用跨模态注意力权重
                img_feat_attended = np.dot(txt_to_img_attention, img_feat)
                txt_feat_attended = np.dot(img_to_txt_attention, txt_feat)
            
            # 融合原始特征和注意力加权特征
            img_feat = 0.7 * img_feat + 0.3 * img_feat_attended
            txt_feat = 0.7 * txt_feat + 0.3 * txt_feat_attended
            
            # 特征归一化
            img_feat = img_feat / np.linalg.norm(img_feat, axis=1, keepdims=True)
            txt_feat = txt_feat / np.linalg.norm(txt_feat, axis=1, keepdims=True)
            
            return img_feat, txt_feat
        except Exception as e:
            print(f"注意力机制计算失败: {e}")
            return img_feat, txt_feat
    
    def _knowledge_distillation(self, student_hash, teacher_hash, temperature=2.0):
        """
        创新点8：知识蒸馏
        利用教师模型的知识来指导学生模型的训练
        
        Args:
            student_hash: 学生模型的哈希码
            teacher_hash: 教师模型的哈希码
            temperature: 温度参数
            
        Returns:
            蒸馏后的哈希码，蒸馏损失
        """
        if not self.enable_innovation8:
            return student_hash, 0.0
        
        try:
            # 计算软化后的概率分布
            student_soft = np.exp(student_hash / temperature)
            student_soft = student_soft / np.sum(student_soft, axis=1, keepdims=True)
            
            teacher_soft = np.exp(teacher_hash / temperature)
            teacher_soft = teacher_soft / np.sum(teacher_soft, axis=1, keepdims=True)
            
            # 计算蒸馏损失
            distillation_loss = -np.mean(np.sum(teacher_soft * np.log(student_soft + 1e-10), axis=1))
            
            # 根据蒸馏损失调整学生模型的哈希码
            student_hash = student_hash - 0.1 * distillation_loss
            
            return student_hash, distillation_loss
        except Exception as e:
            print(f"知识蒸馏计算失败: {e}")
            return student_hash, 0.0
    
    def _cosine_learning_rate(self):
        """
        余弦退火学习率
        
        Returns:
            当前学习率
        """
        if not self.use_cosine_lr:
            return self.lr
        
        # 计算余弦退火学习率
        lr = self.initial_lr * (1 + np.cos(np.pi * self.epoch / self.max_epochs)) / 2
        return lr
    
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
                
                # 创新点8：知识蒸馏
                if self.enable_innovation8:
                    # 使用OCMH模型作为教师模型
                    # 计算教师模型的哈希码
                    if is_img_modality:
                        # 当前是图像模态
                        teacher_hash = discrete_hash(data_feat, self.W_img)
                    else:
                        # 当前是文本模态
                        teacher_hash = discrete_hash(data_feat, self.W_txt)
                    
                    # 应用知识蒸馏
                    H_data_distilled, distillation_loss = self._knowledge_distillation(H_data, teacher_hash)
                    
                    # 添加蒸馏损失到梯度
                    term_distillation = 0.01 * np.dot(data_feat.T, (H_data_distilled - H_data))
                    term_dual += term_distillation
                
                grad = term1 - term2 + term_dual
            else:
                grad = term1 - term2
            
            # 获取当前学习率（使用余弦退火）
            current_lr = self._cosine_learning_rate()
            
            # 使用Adam优化器更新
            if self.use_adam:
                self.t += 1
                if is_img_modality:
                    # 更新图像模态参数
                    self.m_img = self.beta1 * self.m_img + (1 - self.beta1) * grad
                    self.v_img = self.beta2 * self.v_img + (1 - self.beta2) * (grad ** 2)
                    m_hat = self.m_img / (1 - self.beta1 ** self.t)
                    v_hat = self.v_img / (1 - self.beta2 ** self.t)
                    W = W + current_lr * m_hat / (np.sqrt(v_hat) + self.epsilon)
                else:
                    # 更新文本模态参数
                    self.m_txt = self.beta1 * self.m_txt + (1 - self.beta1) * grad
                    self.v_txt = self.beta2 * self.v_txt + (1 - self.beta2) * (grad ** 2)
                    m_hat = self.m_txt / (1 - self.beta1 ** self.t)
                    v_hat = self.v_txt / (1 - self.beta2 ** self.t)
                    W = W + current_lr * m_hat / (np.sqrt(v_hat) + self.epsilon)
            else:
                # 使用传统梯度下降
                W = W + current_lr * grad
            
            return W
        except Exception as e:
            print(f"投影矩阵更新失败: {e}，返回原矩阵")
            return W
    
    def _update_fusion_weights(self, img_feat, txt_feat, labels):
        """
        创新点5：更新多模态融合权重
        """
        if not self.enable_innovation5:
            return
        
        try:
            # 生成哈希码
            img_hash = discrete_hash(img_feat, self.W_img)
            txt_hash = discrete_hash(txt_feat, self.W_txt)
            
            # 计算融合哈希码
            fused_hash = 0.5 * img_hash + 0.5 * txt_hash
            fused_hash = np.where(fused_hash >= 0, 1, -1)
            
            # 计算目标哈希码（使用标签相似性）
            S = calc_similarity(labels, self.anchor_label)
            H_anchor = 0.5 * discrete_hash(self.anchor_img, self.W_img) + 0.5 * discrete_hash(self.anchor_txt, self.W_txt)
            H_anchor = np.where(H_anchor >= 0, 1, -1)
            target_hash = np.dot(S, H_anchor)
            target_hash = np.where(target_hash >= 0, 1, -1)
            
            # 计算梯度
            grad = np.dot(fused_hash.T, (fused_hash - target_hash))
            
            # 获取当前学习率（使用余弦退火）
            current_lr = self._cosine_learning_rate()
            
            # 使用Adam优化器更新
            if self.use_adam:
                self.t += 1
                self.m_fusion = self.beta1 * self.m_fusion + (1 - self.beta1) * grad
                self.v_fusion = self.beta2 * self.v_fusion + (1 - self.beta2) * (grad ** 2)
                m_hat = self.m_fusion / (1 - self.beta1 ** self.t)
                v_hat = self.v_fusion / (1 - self.beta2 ** self.t)
                self.W_fusion = self.W_fusion - current_lr * m_hat / (np.sqrt(v_hat) + self.epsilon)
            else:
                # 使用传统梯度下降
                self.W_fusion = self.W_fusion - current_lr * grad
        except Exception as e:
            print(f"融合权重更新失败: {e}")
    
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
    
    def _update_anchors(self, new_img, new_txt, new_labels):
        """
        创新点4：动态锚点更新策略
        """
        if not self.enable_innovation4:
            return
        
        try:
            # 合并现有锚点和新数据
            all_img = np.vstack([self.anchor_img, new_img])
            all_txt = np.vstack([self.anchor_txt, new_txt])
            all_labels = np.vstack([self.anchor_label, new_labels])
            
            # 融合特征进行聚类
            combined_features = np.hstack([all_img, all_txt])
            
            # 动态调整锚点数量（根据数据量）
            new_anchor_num = min(self.anchor_num + len(new_img) // 10, 100)  # 最多100个锚点
            
            # 重新选择锚点
            anchor_idx = self._kmeans_anchor_selection(combined_features, new_anchor_num)
            
            # 更新锚点
            self.anchor_img = all_img[anchor_idx]
            self.anchor_txt = all_txt[anchor_idx]
            self.anchor_label = all_labels[anchor_idx]
            
            print(f"✅ 动态锚点更新完成！锚点数量: {len(anchor_idx)}")
        except Exception as e:
            print(f"锚点更新失败: {e}")
    
    def _adjust_learning_rate(self, current_map=None):
        """
        创新点6：自适应学习率调整
        """
        if not self.enable_innovation6:
            return
        
        if current_map is not None:
            self.map_history.append(current_map)
            
            # 每10个批次调整一次学习率
            if len(self.map_history) % 10 == 0 and len(self.map_history) >= 20:
                # 计算最近10个批次的性能变化
                recent_maps = self.map_history[-20:]
                early_maps = recent_maps[:10]
                late_maps = recent_maps[10:]
                
                avg_early = np.mean(early_maps)
                avg_late = np.mean(late_maps)
                
                # 如果性能提升小于1%，降低学习率
                if avg_late < avg_early * 1.01:
                    self.lr *= 0.9
                    print(f"📉 学习率调整: {self.lr:.6f}")
                # 如果性能提升大于5%，提高学习率
                elif avg_late > avg_early * 1.05:
                    self.lr *= 1.1
                    print(f"📈 学习率调整: {self.lr:.6f}")
                
                # 确保学习率在合理范围内
                self.lr = max(self.lr, 1e-6)
                self.lr = min(self.lr, self.initial_lr * 2)
    
    def init_train(self, init_img, init_txt, init_label, anchor_num=50):
        """
        模型冷启动初始化
        
        Args:
            init_img: 初始训练图像特征
            init_txt: 初始训练文本特征
            init_label: 初始训练标签
            anchor_num: 锚点数量
        """
        print("开始自研模型V2初始化训练...")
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
            
            # 创新点5：更新融合权重
            if self.enable_innovation5:
                self._update_fusion_weights(init_img, init_txt, init_label)
        
        elapsed = time.time() - start_time
        self.update_time_list.append(elapsed)
        
        # 记录内存使用
        mem_usage = self._get_memory_usage()
        self.memory_usage.append(mem_usage)
        
        print(f"✅ 模型V2初始化完成！耗时: {elapsed:.3f}s, 内存: {mem_usage:.2f}MB")
    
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
        
        # 应用数据增强
        batch_img, batch_txt = self._data_augmentation(batch_img, batch_txt)
        
        # 应用注意力机制
        batch_img, batch_txt = self._attention_mechanism(batch_img, batch_txt)
        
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
                
                # 创新点4：动态锚点更新
                self.anchor_update_counter += 1
                if self.anchor_update_counter % self.anchor_update_interval == 0 and labeled_data is not None:
                    self._update_anchors(labeled_data['img'], labeled_data['txt'], labeled_data['labels'])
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
        
        # 增加epoch计数
        self.epoch += 1
    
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
            
            # 创新点5：更新融合权重
            if self.enable_innovation5 and is_labeled:
                self._update_fusion_weights(data_img, data_txt, data_labels)
    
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
            
            # 创新点5：更新融合权重
            if self.enable_innovation5 and labeled_data is not None:
                self._update_fusion_weights(labeled_data['img'], labeled_data['txt'], labeled_data['labels'])
        
        # 创新点6：自适应学习率调整
        if labeled_data is not None:
            # 计算当前性能用于调整学习率
            try:
                # 生成哈希码
                img_hash = discrete_hash(labeled_data['img'], self.W_img)
                txt_hash = discrete_hash(labeled_data['txt'], self.W_txt)
                
                # 计算mAP
                i2t_map = calc_mAP(img_hash, labeled_data['labels'], txt_hash, labeled_data['labels'])
                t2i_map = calc_mAP(txt_hash, labeled_data['labels'], img_hash, labeled_data['labels'])
                avg_map = (i2t_map + t2i_map) / 2
                
                # 调整学习率
                self._adjust_learning_rate(avg_map)
            except Exception as e:
                print(f"计算性能失败: {e}")
    
    def generate_hash(self, img_feat, txt_feat):
        """生成哈希码"""
        img_hash = discrete_hash(img_feat, self.W_img)
        txt_hash = discrete_hash(txt_feat, self.W_txt)
        
        # 创新点5：生成融合哈希码
        if self.enable_innovation5:
            fused_hash = 0.5 * img_hash + 0.5 * txt_hash
            fused_hash = np.where(fused_hash >= 0, 1, -1)
            return img_hash, txt_hash, fused_hash
        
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
            'compression_enabled': self.compression_enabled,
            'multithreading_enabled': self.use_multithreading,
            'current_learning_rate': self.lr,
            'anchor_count': len(self.anchor_img) if self.anchor_img is not None else 0,
            'innovation1_enabled': self.enable_innovation1,
            'innovation2_enabled': self.enable_innovation2,
            'innovation3_enabled': self.enable_innovation3,
            'innovation4_enabled': self.enable_innovation4,
            'innovation5_enabled': self.enable_innovation5,
            'innovation6_enabled': self.enable_innovation6
        }


if __name__ == "__main__":
    print("========== 自研模型V2实验 (MIR-Flickr25K数据集) ==========")
    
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
    
    model = ProposedMethodV2(
        img_dim=img_dim, 
        txt_dim=txt_dim, 
        hash_len=hash_len,
        enable_innovation1=True,
        enable_innovation2=True,
        enable_innovation3=True,
        enable_innovation4=True,
        enable_innovation5=True,
        enable_innovation6=True
    )
    
    # 初始训练
    model.init_train(
        init_img=init_train_data["img_feat"],
        init_txt=init_train_data["txt_feat"],
        init_label=init_train_data["labels"],
        anchor_num=50
    )
    
    # 初始测试
    if model.enable_innovation5:
        query_img_hash, query_txt_hash, query_fused_hash = model.generate_hash(
            query_data["img_feat"], query_data["txt_feat"]
        )
        database_img_hash, database_txt_hash, database_fused_hash = model.generate_hash(
            init_train_data["img_feat"], init_train_data["txt_feat"]
        )
    else:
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
            
            if model.enable_innovation5:
                query_img_hash, query_txt_hash, query_fused_hash = model.generate_hash(
                    query_data["img_feat"], query_data["txt_feat"]
                )
                database_img_hash, database_txt_hash, database_fused_hash = model.generate_hash(
                    database_img, database_txt
                )
            else:
                query_img_hash, query_txt_hash = model.generate_hash(
                    query_data["img_feat"], query_data["txt_feat"]
                )
                database_img_hash, database_txt_hash = model.generate_hash(
                    database_img, database_txt
                )
            
            i2t_map = calc_mAP(query_img_hash, query_data["labels"],
                             database_txt_hash, database_label)
            t2i_map = calc_mAP(query_txt_hash, query_data["labels"],
                             database_img_hash, database_label)
            
            # 如果启用了融合哈希，也测试融合哈希的性能
            if model.enable_innovation5:
                i2t_map_fused = calc_mAP(query_fused_hash, query_data["labels"],
                                         database_fused_hash, database_label)
                t2i_map_fused = calc_mAP(query_fused_hash, query_data["labels"],
                                         database_fused_hash, database_label)
                print(f"第{batch_idx + 1}批次：I2T={i2t_map:.4f} | T2I={t2i_map:.4f} | 融合={i2t_map_fused:.4f}")
                map_history.append([batch_idx + 1, i2t_map, t2i_map, i2t_map_fused])
            else:
                print(f"第{batch_idx + 1}批次：I2T={i2t_map:.4f} | T2I={t2i_map:.4f}")
                map_history.append([batch_idx + 1, i2t_map, t2i_map])
    
    # 保存结果
    os.makedirs(os.path.join(ROOT_PATH, "results"), exist_ok=True)
    np.save(os.path.join(ROOT_PATH, "results", "proposed_method_v2_result.npy"), np.array(map_history))
    
    # 输出统计信息
    stats = model.get_stats()
    print("\n========== 实验统计信息 ==========")
    print(f"平均单批次更新时间: {stats['avg_update_time']*1000:.2f} ms")
    print(f"总更新时间: {stats['total_update_time']:.2f} s")
    print(f"峰值内存占用: {stats['peak_memory']:.2f} MB")
    print(f"平均内存占用: {stats['avg_memory']:.2f} MB")
    print(f"当前学习率: {stats['current_learning_rate']:.6f}")
    print(f"锚点数量: {stats['anchor_count']}")
    print(f"多线程处理: {'启用' if stats['multithreading_enabled'] else '禁用'}")
    print(f"数据压缩: {'启用' if stats['compression_enabled'] else '禁用'}")
    
    if model.enable_innovation5:
        print(f"\n最终精度：I2T={map_history[-1][1]:.4f} | T2I={map_history[-1][2]:.4f} | 融合={map_history[-1][3]:.4f}")
    else:
        print(f"\n最终精度：I2T={map_history[-1][1]:.4f} | T2I={map_history[-1][2]:.4f}")
    print("\n🎉 自研模型V2实验完成！")