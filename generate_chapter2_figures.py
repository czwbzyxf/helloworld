"""
生成第 2 章 相关理论与技术基础 所需的示意图
1. 跨模态检索流程图
2. 哈希编码原理图
3. 半监督学习框架图
4. 相似性度量方法对比图
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
import os

# 设置中文字体
rcParams['font.family'] = ['simhei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

# 创建输出目录
output_dir = 'results/figures/chapter2'
os.makedirs(output_dir, exist_ok=True)

print("=" * 80)
print("生成第 2 章 理论示意图")
print("=" * 80)

# ==================== 图 2-1: 跨模态检索系统架构图 ====================
print("\n生成图 2-1: 跨模态检索系统架构图...")

fig, ax = plt.subplots(figsize=(14, 8))
ax.set_xlim(0, 14)
ax.set_ylim(0, 10)
ax.axis('off')
ax.set_title('图 2-1 跨模态检索系统架构图', fontsize=16, fontweight='bold', pad=20)

# 绘制数据库部分（左侧）
db_x, db_y = 1, 3
db_width, db_height = 3, 5

# 图像数据库
image_db = plt.Rectangle((db_x, db_y + 2.5), db_width, 2, linewidth=2, edgecolor='#3498DB', 
                         facecolor='#EBF5FB', linestyle='-')
ax.add_patch(image_db)
ax.text(db_x + db_width/2, db_y + 3.5, '图像数据库', fontsize=12, ha='center', va='center', fontweight='bold')
ax.text(db_x + db_width/2, db_y + 2.8, '(CNN 特征)', fontsize=10, ha='center', va='center', color='gray')

# 文本数据库
text_db = plt.Rectangle((db_x, db_y), db_width, 2, linewidth=2, edgecolor='#E74C3C', 
                        facecolor='#FDEDEC', linestyle='-')
ax.add_patch(text_db)
ax.text(db_x + db_width/2, db_y + 1, '文本数据库', fontsize=12, ha='center', va='center', fontweight='bold')
ax.text(db_x + db_width/2, db_y + 0.3, '(词嵌入特征)', fontsize=10, ha='center', va='center', color='gray')

# 哈希表
hash_table = plt.Rectangle((db_x, db_y - 1.5), db_width, 1, linewidth=2, edgecolor='#27AE60', 
                           facecolor='#E9F7EF', linestyle='--')
ax.add_patch(hash_table)
ax.text(db_x + db_width/2, db_y - 1, '哈希索引表', fontsize=11, ha='center', va='center', fontweight='bold')

# 特征提取模块（中间）
feat_x, feat_y = 5.5, 4
feat_width, feat_height = 3, 4

image_feat = plt.Rectangle((feat_x, feat_y + 2), feat_width, 1.5, linewidth=2, edgecolor='#3498DB', 
                           facecolor='#EBF5FB', linestyle='-')
ax.add_patch(image_feat)
ax.text(feat_x + feat_width/2, feat_y + 2.75, '图像特征提取', fontsize=11, ha='center', va='center')
ax.text(feat_x + feat_width/2, feat_y + 2.3, '(ResNet-50)', fontsize=10, ha='center', va='center', color='gray')

text_feat = plt.Rectangle((feat_x, feat_y), feat_width, 1.5, linewidth=2, edgecolor='#E74C3C', 
                          facecolor='#FDEDEC', linestyle='-')
ax.add_patch(text_feat)
ax.text(text_feat.get_x() + feat_width/2, feat_y + 0.75, '文本特征提取', fontsize=11, ha='center', va='center')
ax.text(text_feat.get_x() + feat_width/2, feat_y + 0.3, '(BoW/Word2Vec)', fontsize=10, ha='center', va='center', color='gray')

# 哈希函数学习模块（中右）
hash_learn_x, hash_learn_y = 10, 3.5
hash_learn_width, hash_learn_height = 3.5, 3

hash_learn = plt.Rectangle((hash_learn_x, hash_learn_y), hash_learn_width, hash_learn_height, 
                           linewidth=2, edgecolor='#F39C12', facecolor='#FEF9E7', linestyle='-')
ax.add_patch(hash_learn)
ax.text(hash_learn_x + hash_learn_width/2, hash_learn_y + 2.4, '哈希函数学习', fontsize=12, ha='center', va='center', fontweight='bold')
ax.text(hash_learn_x + hash_learn_width/2, hash_learn_y + 1.8, '(半监督学习)', fontsize=10, ha='center', va='center')
ax.text(hash_learn_x + hash_learn_width/2, hash_learn_y + 1.2, '• 锚点选择', fontsize=9, ha='center', va='center')
ax.text(hash_learn_x + hash_learn_width/2, hash_learn_y + 0.7, '• 哈希函数优化', fontsize=9, ha='center', va='center')
ax.text(hash_learn_x + hash_learn_width/2, hash_learn_y + 0.2, '• 相似性保持', fontsize=9, ha='center', va='center')

# 查询部分（右侧）
query_x, query_y = 10, 0.5
query_width, query_height = 3.5, 2

query_box = plt.Rectangle((query_x, query_y), query_width, query_height, linewidth=2, edgecolor='#9B59B6', 
                          facecolor='#F5EEF8', linestyle='-')
ax.add_patch(query_box)
ax.text(query_x + query_width/2, query_y + 1.3, '查询输入', fontsize=11, ha='center', va='center', fontweight='bold')
ax.text(query_x + query_width/2, query_y + 0.7, '(图像或文本)', fontsize=10, ha='center', va='center')

# 箭头连接
arrow_props = dict(arrowstyle='->', color='black', linewidth=1.5)

# 数据库到特征提取
ax.annotate('', xy=(feat_x, db_y + 3.5), xytext=(db_x + db_width, db_y + 3.5),
            arrowprops=dict(arrowstyle='->', color='#3498DB', linewidth=2))
ax.annotate('', xy=(feat_x, db_y + 1), xytext=(db_x + db_width, db_y + 1),
            arrowprops=dict(arrowstyle='->', color='#E74C3C', linewidth=2))

# 特征提取到哈希函数学习
ax.annotate('', xy=(hash_learn_x, feat_y + 2.75), xytext=(feat_x + feat_width, feat_y + 2.75),
            arrowprops=dict(arrowstyle='->', color='#3498DB', linewidth=2))
ax.annotate('', xy=(hash_learn_x, feat_y + 0.75), xytext=(feat_x + feat_width, feat_y + 0.75),
            arrowprops=dict(arrowstyle='->', color='#E74C3C', linewidth=2))

# 查询到哈希函数学习
ax.annotate('', xy=(hash_learn_x, hash_learn_y + 0.5), xytext=(query_x, query_y + 1),
            arrowprops=dict(arrowstyle='->', color='#9B59B6', linewidth=2))

# 哈希函数学习到哈希表
ax.annotate('', xy=(hash_learn_x + hash_learn_width/2, hash_learn_y), 
            xytext=(hash_learn_x + hash_learn_width/2, db_y - 0.5),
            arrowprops=dict(arrowstyle='->', color='#27AE60', linewidth=2))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_2_1_cross_modal_retrieval_architecture.png'), 
            dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 2-1 已保存")

# ==================== 图 2-2: 哈希编码原理示意图 ====================
print("\n生成图 2-2: 哈希编码原理示意图...")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 左图：原始特征空间
ax1 = axes[0]
np.random.seed(42)

# 生成两类数据
class1 = np.random.randn(30, 2) * 0.8 + np.array([2, 2])
class2 = np.random.randn(30, 2) * 0.8 + np.array([-2, -2])

ax1.scatter(class1[:, 0], class1[:, 1], c='#E74C3C', s=80, alpha=0.7, label='类别 A', edgecolors='white', linewidth=1.5)
ax1.scatter(class2[:, 0], class2[:, 1], c='#3498DB', s=80, alpha=0.7, label='类别 B', edgecolors='white', linewidth=1.5)

# 画决策边界
x = np.linspace(-5, 5, 100)
y = -x
ax1.plot(x, y, 'k--', linewidth=2, alpha=0.5)

ax1.set_xlabel('特征维度 1', fontsize=12)
ax1.set_ylabel('特征维度 2', fontsize=12)
ax1.set_title('(a) 原始特征空间', fontsize=14, fontweight='bold')
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.set_aspect('equal')

# 右图：哈希空间
ax2 = axes[1]

# 哈希码可视化
hash_codes_class1 = ['1011', '1010', '1001', '1011', '1001']
hash_codes_class2 = ['0100', '0101', '0110', '0100', '0110']

# 绘制哈希码
y_pos = np.arange(len(hash_codes_class1) + len(hash_codes_class2))

for i, code in enumerate(hash_codes_class1):
    ax2.text(0.5, len(hash_codes_class1) - 0.5 - i, code, fontsize=14, ha='center', va='center',
             bbox=dict(boxstyle='round', facecolor='#E74C3C', edgecolor='white', alpha=0.8))
    ax2.plot([0, 1], [len(hash_codes_class1) - 0.5 - i, len(hash_codes_class1) - 0.5 - i], 
             'w-', linewidth=3, alpha=0.5)

for i, code in enumerate(hash_codes_class2):
    ax2.text(0.5, len(hash_codes_class1) + 0.5 - i, code, fontsize=14, ha='center', va='center',
             bbox=dict(boxstyle='round', facecolor='#3498DB', edgecolor='white', alpha=0.8))
    ax2.plot([0, 1], [len(hash_codes_class1) + 0.5 - i, len(hash_codes_class1) + 0.5 - i], 
             'w-', linewidth=3, alpha=0.5)

ax2.set_xlim(-0.5, 1.5)
ax2.set_ylim(-1, len(hash_codes_class1) + len(hash_codes_class2))
ax2.set_xticks([])
ax2.set_yticks([])
ax2.set_title('(b) 哈希空间（汉明距离）', fontsize=14, fontweight='bold')
ax2.text(0.5, -0.7, '相似样本 → 哈希码相近', fontsize=12, ha='center', va='center', 
         bbox=dict(boxstyle='round', facecolor='#E8F8F5', edgecolor='#27AE60', alpha=0.6))

plt.suptitle('图 2-2 哈希编码原理示意图', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_2_2_hashing_principle.png'), dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 2-2 已保存")

# ==================== 图 2-3: 半监督学习框架图 ====================
print("\n生成图 2-3: 半监督学习框架图...")

fig, ax = plt.subplots(figsize=(14, 8))
ax.set_xlim(0, 14)
ax.set_ylim(0, 10)
ax.axis('off')
ax.set_title('图 2-3 半监督学习框架图', fontsize=16, fontweight='bold', pad=20)

# 标注数据（左上）
labeled_x, labeled_y = 1, 6
labeled_width, labeled_height = 3, 2.5

labeled_box = plt.Rectangle((labeled_x, labeled_y), labeled_width, labeled_height, linewidth=2, 
                            edgecolor='#E74C3C', facecolor='#FDEDEC', linestyle='-')
ax.add_patch(labeled_box)
ax.text(labeled_x + labeled_width/2, labeled_y + 1.8, '标注数据', fontsize=12, ha='center', 
        va='center', fontweight='bold', color='#C0392B')
ax.text(labeled_x + labeled_width/2, labeled_y + 1.2, '(少量)', fontsize=10, ha='center', 
        va='center', color='gray')
ax.text(labeled_x + labeled_width/2, labeled_y + 0.6, '• 成对样本', fontsize=9, ha='center', 
        va='center')
ax.text(labeled_x + labeled_width/2, labeled_y + 0.2, '• 语义标签', fontsize=9, ha='center', 
        va='center')

# 未标注数据（左下）
unlabeled_x, unlabeled_y = 1, 2
unlabeled_width, unlabeled_height = 3, 3

unlabeled_box = plt.Rectangle((unlabeled_x, unlabeled_y), unlabeled_width, unlabeled_height, 
                              linewidth=2, edgecolor='#3498DB', facecolor='#EBF5FB', linestyle='-')
ax.add_patch(unlabeled_box)
ax.text(unlabeled_x + unlabeled_width/2, unlabeled_y + 2.2, '未标注数据', fontsize=12, ha='center', 
        va='center', fontweight='bold', color='#2980B9')
ax.text(unlabeled_x + unlabeled_width/2, unlabeled_y + 1.5, '(大量)', fontsize=10, ha='center', 
        va='center', color='gray')
ax.text(unlabeled_x + unlabeled_width/2, unlabeled_y + 0.9, '• 无标签样本', fontsize=9, ha='center', 
        va='center')
ax.text(unlabeled_x + unlabeled_width/2, unlabeled_y + 0.4, '• 结构信息', fontsize=9, ha='center', 
        va='center')

# 半监督学习模块（中间）
ssl_x, ssl_y = 5.5, 3.5
ssl_width, ssl_height = 4, 5

ssl_box = plt.Rectangle((ssl_x, ssl_y), ssl_width, ssl_height, linewidth=2, edgecolor='#F39C12', 
                        facecolor='#FEF9E7', linestyle='-')
ax.add_patch(ssl_box)
ax.text(ssl_x + ssl_width/2, ssl_y + 4.3, '半监督学习模块', fontsize=13, ha='center', 
        va='center', fontweight='bold', color='#D68910')

# 三大假设
assumption_y = ssl_y + 3.2
ax.text(ssl_x + ssl_width/2, assumption_y, '三大基本假设', fontsize=11, ha='center', 
        va='center', fontweight='bold')

assumptions = [
    ('平滑假设', '邻近点同标签'),
    ('聚类假设', '同簇样本同标签'),
    ('流形假设', '数据在低维流形')
]

for i, (title, desc) in enumerate(assumptions):
    y_pos = assumption_y - 0.7 - i * 0.9
    ax.text(ssl_x + 0.8, y_pos, f'({i+1}) {title}', fontsize=10, ha='left', va='center', 
            fontweight='bold', bbox=dict(boxstyle='round', facecolor='white', edgecolor='#F39C12', alpha=0.7))
    ax.text(ssl_x + 2.5, y_pos, desc, fontsize=9, ha='left', va='center')

# 哈希函数学习（右下）
hash_x, hash_y = 11, 2
hash_width, hash_height = 2.5, 2.5

hash_box = plt.Rectangle((hash_x, hash_y), hash_width, hash_height, linewidth=2, 
                         edgecolor='#27AE60', facecolor='#E9F7EF', linestyle='-')
ax.add_patch(hash_box)
ax.text(hash_x + hash_width/2, hash_y + 1.5, '哈希函数', fontsize=11, ha='center', 
        va='center', fontweight='bold')
ax.text(hash_x + hash_width/2, hash_y + 0.9, 'h(x) ∈ {0,1}^k', fontsize=10, ha='center', 
        va='center')
ax.text(hash_x + hash_width/2, hash_y + 0.3, '(k 位哈希码)', fontsize=9, ha='center', 
        va='center', color='gray')

# 输出（右上）
output_x, output_y = 11, 6
output_width, output_height = 2.5, 2.5

output_box = plt.Rectangle((output_x, output_y), output_width, output_height, linewidth=2, 
                           edgecolor='#9B59B6', facecolor='#F5EEF8', linestyle='-')
ax.add_patch(output_box)
ax.text(output_x + output_width/2, output_y + 1.5, '输出', fontsize=12, ha='center', 
        va='center', fontweight='bold', color='#8E44AD')
ax.text(output_x + output_width/2, output_y + 0.9, '紧凑哈希码', fontsize=10, ha='center', 
        va='center')
ax.text(output_x + output_width/2, output_y + 0.3, '语义保持', fontsize=10, ha='center', 
        va='center')

# 箭头连接
arrow_props = dict(arrowstyle='->', color='black', linewidth=1.5)

# 标注数据到 SSL
ax.annotate('', xy=(ssl_x, labeled_y + 1.25), xytext=(labeled_x + labeled_width, labeled_y + 1.25),
            arrowprops=dict(arrowstyle='->', color='#E74C3C', linewidth=2))

# 未标注数据到 SSL
ax.annotate('', xy=(ssl_x, unlabeled_y + 1.5), xytext=(unlabeled_x + unlabeled_width, unlabeled_y + 1.5),
            arrowprops=dict(arrowstyle='->', color='#3498DB', linewidth=2))

# SSL 到哈希函数
ax.annotate('', xy=(hash_x, hash_y + 1.25), xytext=(ssl_x + ssl_width, ssl_y + 1.25),
            arrowprops=dict(arrowstyle='->', color='#27AE60', linewidth=2))

# SSL 到输出
ax.annotate('', xy=(output_x, output_y + 1.25), xytext=(ssl_x + ssl_width, ssl_y + 3),
            arrowprops=dict(arrowstyle='->', color='#9B59B6', linewidth=2))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_2_3_semi_supervised_framework.png'), dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 2-3 已保存")

# ==================== 图 2-4: 相似性度量方法对比图 ====================
print("\n生成图 2-4: 相似性度量方法对比图...")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# 左图：欧氏距离
ax1 = axes[0]
np.random.seed(42)

point1 = np.array([2, 3])
point2 = np.array([5, 6])

ax1.scatter(point1[0], point1[1], c='#E74C3C', s=150, label='点 A (2,3)', edgecolors='white', linewidth=2, zorder=5)
ax1.scatter(point2[0], point2[1], c='#3498DB', s=150, label='点 B (5,6)', edgecolors='white', linewidth=2, zorder=5)

# 画连线
ax1.plot([point1[0], point2[0]], [point1[1], point2[1]], 'k--', linewidth=2, alpha=0.5)

# 标注距离
mid_point = (point1 + point2) / 2
ax1.annotate('欧氏距离', xy=mid_point, xytext=(mid_point[0]+0.3, mid_point[1]+0.3),
             fontsize=10, ha='left', va='bottom',
             bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

# 计算欧氏距离
euclidean_dist = np.sqrt(np.sum((point1 - point2) ** 2))
ax1.text(0.5, 0.95, f'd = √[(x₁-x₂)² + (y₁-y₂)²] = {euclidean_dist:.2f}', 
         transform=ax1.transAxes, fontsize=11, ha='left', va='top',
         bbox=dict(boxstyle='round', facecolor='white', edgecolor='black', alpha=0.8))

ax1.set_xlabel('特征维度 1', fontsize=11)
ax1.set_ylabel('特征维度 2', fontsize=11)
ax1.set_title('(a) 欧氏距离', fontsize=13, fontweight='bold')
ax1.legend(fontsize=10, loc='upper left')
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.set_xlim(0, 8)
ax1.set_ylim(0, 8)
ax1.set_aspect('equal')

# 中图：余弦相似度
ax2 = axes[1]

# 两个向量
vec1 = np.array([3, 4])
vec2 = np.array([4, 3])

ax2.arrow(0, 0, vec1[0], vec1[1], head_width=0.3, head_length=0.4, fc='#E74C3C', ec='#E74C3C', 
          linewidth=2, length_includes_head=True)
ax2.arrow(0, 0, vec2[0], vec2[1], head_width=0.3, head_length=0.4, fc='#3498DB', ec='#3498DB', 
          linewidth=2, length_includes_head=True)

# 标注向量
ax2.text(vec1[0] + 0.2, vec1[1] + 0.2, '向量 A', fontsize=11, color='#E74C3C', fontweight='bold')
ax2.text(vec2[0] + 0.2, vec2[1] - 0.4, '向量 B', fontsize=11, color='#3498DB', fontweight='bold')

# 计算余弦相似度
cosine_sim = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
ax2.text(0.5, 0.95, f'cosθ = (A·B) / (||A||·||B||) = {cosine_sim:.3f}', 
         transform=ax2.transAxes, fontsize=11, ha='left', va='top',
         bbox=dict(boxstyle='round', facecolor='white', edgecolor='black', alpha=0.8))

ax2.set_xlabel('特征维度 1', fontsize=11)
ax2.set_ylabel('特征维度 2', fontsize=11)
ax2.set_title('(b) 余弦相似度', fontsize=13, fontweight='bold')
ax2.grid(True, alpha=0.3, linestyle='--')
ax2.set_xlim(-1, 6)
ax2.set_ylim(-1, 6)
ax2.set_aspect('equal')

# 右图：汉明距离
ax3 = axes[2]

hash_codes = [
    ('1011001', '#E74C3C'),
    ('1011001', '#E74C3C'),
    ('1011001', '#E74C3C'),
    ('0100110', '#3498DB'),
    ('0100111', '#3498DB'),
    ('0100100', '#3498DB')
]

for i, (code, color) in enumerate(hash_codes):
    y_pos = len(hash_codes) - i - 0.5
    ax3.text(0.5, y_pos, code, fontsize=14, ha='center', va='center',
             bbox=dict(boxstyle='round', facecolor=color, edgecolor='white', alpha=0.8))

ax3.set_xlim(-0.5, 1.5)
ax3.set_ylim(-1, len(hash_codes))
ax3.set_xticks([])
ax3.set_yticks([])
ax3.set_title('(c) 汉明距离', fontsize=13, fontweight='bold')

# 标注汉明距离
ax3.text(0.5, -0.7, '同类哈希码汉明距离 = 0', fontsize=11, ha='center', va='center',
         bbox=dict(boxstyle='round', facecolor='#FDEDEC', edgecolor='#E74C3C', alpha=0.6))
ax3.text(0.5, -1.3, '异类哈希码汉明距离 > 0', fontsize=11, ha='center', va='center',
         bbox=dict(boxstyle='round', facecolor='#EBF5FB', edgecolor='#3498DB', alpha=0.6))

plt.suptitle('图 2-4 相似性度量方法对比', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_2_4_similarity_metrics.png'), dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 2-4 已保存")

print("\n" + "=" * 80)
print("第 2 章 所有图表生成完成！")
print("=" * 80)
print("\n生成的图表：")
print("1. figure_2_1_cross_modal_retrieval_architecture.png - 跨模态检索系统架构图")
print("2. figure_2_2_hashing_principle.png - 哈希编码原理示意图")
print("3. figure_2_3_semi_supervised_framework.png - 半监督学习框架图")
print("4. figure_2_4_similarity_metrics.png - 相似性度量方法对比图")
print("\n" + "=" * 80)
