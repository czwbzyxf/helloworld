"""
重新设计图 6-1：实验结果目录组织结构图

使用全新的表现形式：
1. 水平树状图 - 更清晰、更易读
2. 径向树状图 - 美观、对称
3. 嵌套矩形图 - 规整、分组清晰
4. 垂直分层图 - 层次分明
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.patches import Wedge, Patch
import os

# 设置中文字体
rcParams['font.family'] = ['simhei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

# 创建输出目录
output_dir = 'results/figures/chapter6'
os.makedirs(output_dir, exist_ok=True)

print("=" * 80)
print("重新设计图 6-1：实验结果目录组织结构图")
print("=" * 80)

# ==================== 方案 1: 水平树状图（从左到右） ====================
print("\n生成方案 1: 水平树状图...")

fig, ax = plt.subplots(figsize=(18, 12))
ax.set_xlim(0, 16)
ax.set_ylim(0, 16)
ax.axis('off')

# 配色方案
root_color = '#2E86AB'
figures_color = '#E94F37'
models_color = '#44AF69'
logs_color = '#F39C12'
subfolder_color = '#BDC3C7'
text_color = '#2C3E50'

# 绘制根目录（左侧）
root_y = 8
ax.plot([0.5, 2.5], [root_y, root_y], 'k-', linewidth=3, alpha=0.7)
root_box = plt.Rectangle((0.5, root_y - 0.6), 2, 1.2, 
                         facecolor=root_color, edgecolor='black', 
                         linewidth=3, alpha=0.95)
ax.add_patch(root_box)
ax.text(1.5, root_y, 'results/', ha='center', va='center', 
       fontsize=18, fontweight='bold', color='white')

# 一级目录（中间）
main_dirs = [
    ('figures/', 4, 12, figures_color, 9),
    ('models/', 4, 8, models_color, 3),
    ('logs/', 4, 4, logs_color, 2)
]

for name, x, y, color, count in main_dirs:
    # 连接线
    ax.plot([2.5, x + 1.5], [root_y, y], 'k-', linewidth=2.5, alpha=0.6)
    
    # 目录框
    box = plt.Rectangle((x, y - 0.6), 3, 1.2, facecolor=color, 
                       edgecolor='black', linewidth=2.5, alpha=0.95)
    ax.add_patch(box)
    ax.text(x + 1.5, y, f'{name}\n({count}个)', ha='center', va='center', 
           fontsize=15, fontweight='bold', color='white')

# figures 子目录（右侧，分 3 列）
figure_subdirs = [
    'performance_comparison/',
    'ablation_study/',
    'parameter_analysis/',
    'multi_dimension/',
    'comprehensive_tables/',
    'cross_dataset/',
    'robustness_v1/',
    'robustness_v2/',
    'domain_adaptation/'
]

for i, subdir in enumerate(figure_subdirs):
    col = i % 3
    row = i // 3
    x = 9 + col * 2.2
    y = 13.5 - row * 1.5
    
    # 虚线连接
    ax.plot([7, x], [12, y], 'k--', linewidth=1.2, alpha=0.5)
    
    # 子目录框
    box = plt.Rectangle((x, y - 0.4), 2, 0.8, facecolor=subfolder_color, 
                       edgecolor=text_color, linewidth=1.5, alpha=0.85)
    ax.add_patch(box)
    ax.text(x + 1, y, subdir, ha='left', va='center',
           fontsize=10, color=text_color, fontweight='bold')

# models 子目录
model_subdirs = [
    'exp3_mirflickr/',
    'exp9_nuswide/',
    'exp9_coco/'
]

for i, subdir in enumerate(model_subdirs):
    x = 9
    y = 9 - i * 1.5
    
    # 虚线连接
    ax.plot([7, x], [8, y], 'k--', linewidth=1.2, alpha=0.5)
    
    # 子目录框
    box = plt.Rectangle((x, y - 0.4), 2, 0.8, facecolor=subfolder_color, 
                       edgecolor=text_color, linewidth=1.5, alpha=0.85)
    ax.add_patch(box)
    ax.text(x + 1, y, subdir, ha='left', va='center',
           fontsize=10, color=text_color, fontweight='bold')

# logs 子目录
logs_subdirs = [
    'training_logs/',
    'evaluation_logs/'
]

for i, subdir in enumerate(logs_subdirs):
    x = 9
    y = 5 - i * 1.5
    
    # 虚线连接
    ax.plot([7, x], [4, y], 'k--', linewidth=1.2, alpha=0.5)
    
    # 子目录框
    box = plt.Rectangle((x, y - 0.4), 2, 0.8, facecolor=subfolder_color, 
                       edgecolor=text_color, linewidth=1.5, alpha=0.85)
    ax.add_patch(box)
    ax.text(x + 1, y, subdir, ha='left', va='center',
           fontsize=10, color=text_color, fontweight='bold')

# 添加图例
legend_elements = [
    plt.Rectangle((0,0),1,1, facecolor=root_color, alpha=0.95, 
                 edgecolor='black', linewidth=2, label='根目录'),
    plt.Rectangle((0,0),1,1, facecolor=figures_color, alpha=0.95, 
                 edgecolor='black', linewidth=2, label='图表目录'),
    plt.Rectangle((0,0),1,1, facecolor=models_color, alpha=0.95, 
                 edgecolor='black', linewidth=2, label='模型目录'),
    plt.Rectangle((0,0),1,1, facecolor=logs_color, alpha=0.95, 
                 edgecolor='black', linewidth=2, label='日志目录'),
    plt.Rectangle((0,0),1,1, facecolor=subfolder_color, alpha=0.85, 
                 edgecolor=text_color, linewidth=1.5, label='子目录')
]
ax.legend(handles=legend_elements, loc='lower right', fontsize=13, 
         framealpha=0.95, edgecolor='black')

ax.set_title('图 6-1 实验结果目录组织结构图（水平树状图）', 
            fontsize=20, fontweight='bold', pad=30, y=1.02)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_6_1_horizontal_tree_v1.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 方案 1（水平树状图）已保存")

# ==================== 方案 2: 径向树状图（Radial Tree） ====================
print("\n生成方案 2: 径向树状图...")

fig, ax = plt.subplots(figsize=(16, 16), subplot_kw={'polar': True})

# 角度分配
angles_figures = np.linspace(0, np.pi/2, 10)[:-1]  # 9 个子目录
angles_models = np.linspace(np.pi/2, np.pi*3/4, 4)[:-1]  # 3 个子目录
angles_logs = np.linspace(np.pi*3/4, np.pi, 3)[:-1]  # 2 个子目录

# 绘制中心圆
center_circle = plt.Circle((0, 0), 0.8, facecolor=root_color, 
                          edgecolor='black', linewidth=3, alpha=0.95, zorder=5)
ax.add_patch(center_circle)
ax.text(0, 0, 'results/', ha='center', va='center', 
       fontsize=16, fontweight='bold', color='white', zorder=6)

# 绘制第一圈（主目录）- 使用弧形
main_dirs_polar = [
    ('figures/', angles_figures.mean(), 1.8, figures_color, 9, angles_figures[0], angles_figures[-1]),
    ('models/', angles_models.mean(), 1.8, models_color, 3, angles_models[0], angles_models[-1]),
    ('logs/', angles_logs.mean(), 1.8, logs_color, 2, angles_logs[0], angles_logs[-1])
]

for name, angle, radius, color, count, start, end in main_dirs_polar:
    # 楔形
    wedge = Wedge((0, 0), 2.2, np.degrees(start), np.degrees(end), 
                     width=0.8, facecolor=color, edgecolor='black', 
                     linewidth=2, alpha=0.95, zorder=3)
    ax.add_patch(wedge)
    
    # 文字
    ax.text(angle, radius, f'{name}\n({count}个)', ha='center', va='center', 
           fontsize=14, fontweight='bold', color='white', zorder=4)
    
    # 连接线
    ax.plot([0, angle], [0.8, 1.8], 'k-', linewidth=2.5, alpha=0.6, zorder=2)

# 绘制第二圈（子目录）- figures
figure_subdirs = [
    'performance_comparison/',
    'ablation_study/',
    'parameter_analysis/',
    'multi_dimension/',
    'comprehensive_tables/',
    'cross_dataset/',
    'robustness_v1/',
    'robustness_v2/',
    'domain_adaptation/'
]

for i, (subdir, angle) in enumerate(zip(figure_subdirs, angles_figures)):
    # 小楔形
    wedge = Wedge((0, 0), 3.2, np.degrees(angle)-10, np.degrees(angle)+10, 
                     width=0.6, facecolor=subfolder_color, edgecolor=text_color, 
                     linewidth=1.5, alpha=0.85, zorder=3)
    ax.add_patch(wedge)
    
    # 文字（径向排列）
    ax.text(angle, 2.9, subdir, ha='center', va='center',
           fontsize=9, color=text_color, fontweight='bold',
           rotation=np.degrees(angle)-90, zorder=4)
    
    # 虚线连接
    ax.plot([angle, angle], [1.8, 2.6], 'k--', linewidth=1.2, alpha=0.5, zorder=2)

# models 子目录
model_subdirs = [
    'exp3_mirflickr/',
    'exp9_nuswide/',
    'exp9_coco/'
]

for i, (subdir, angle) in enumerate(zip(model_subdirs, angles_models)):
    wedge = Wedge((0, 0), 3.2, np.degrees(angle)-15, np.degrees(angle)+15, 
                     width=0.6, facecolor=subfolder_color, edgecolor=text_color, 
                     linewidth=1.5, alpha=0.85, zorder=3)
    ax.add_patch(wedge)
    
    ax.text(angle, 2.9, subdir, ha='center', va='center',
           fontsize=9, color=text_color, fontweight='bold',
           rotation=np.degrees(angle)-90, zorder=4)
    
    ax.plot([angle, angle], [1.8, 2.6], 'k--', linewidth=1.2, alpha=0.5, zorder=2)

# logs 子目录
logs_subdirs = [
    'training_logs/',
    'evaluation_logs/'
]

for i, (subdir, angle) in enumerate(zip(logs_subdirs, angles_logs)):
    wedge = Wedge((0, 0), 3.2, np.degrees(angle)-20, np.degrees(angle)+20, 
                     width=0.6, facecolor=subfolder_color, edgecolor=text_color, 
                     linewidth=1.5, alpha=0.85, zorder=3)
    ax.add_patch(wedge)
    
    ax.text(angle, 2.9, subdir, ha='center', va='center',
           fontsize=9, color=text_color, fontweight='bold',
           rotation=np.degrees(angle)-90, zorder=4)
    
    ax.plot([angle, angle], [1.8, 2.6], 'k--', linewidth=1.2, alpha=0.5, zorder=2)

# 移除网格和坐标轴
ax.grid(False)
ax.set_xticks([])
ax.set_yticks([])
ax.set_ylim(0, 3.5)

# 添加图例
legend_elements = [
    Patch(facecolor=root_color, edgecolor='black', linewidth=2, label='根目录'),
    Patch(facecolor=figures_color, edgecolor='black', linewidth=2, label='图表目录'),
    Patch(facecolor=models_color, edgecolor='black', linewidth=2, label='模型目录'),
    Patch(facecolor=logs_color, edgecolor='black', linewidth=2, label='日志目录'),
    Patch(facecolor=subfolder_color, edgecolor=text_color, linewidth=1.5, label='子目录')
]
ax.legend(handles=legend_elements, loc='upper right', 
         fontsize=13, framealpha=0.95, edgecolor='black',
         bbox_to_anchor=(1.3, 1.1))

ax.set_title('图 6-1 实验结果目录组织结构图（径向树状图）', 
            fontsize=20, fontweight='bold', pad=30, y=1.02)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_6_1_radial_tree_v2.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 方案 2（径向树状图）已保存")

# ==================== 方案 3: 嵌套矩形图 ====================
print("\n生成方案 3: 嵌套矩形图...")

fig, ax = plt.subplots(figsize=(18, 12))
ax.set_xlim(0, 18)
ax.set_ylim(0, 12)
ax.axis('off')

# 根目录（最外层）
root_box = plt.Rectangle((0.5, 0.5), 17, 11, facecolor='#ECF0F1', 
                        edgecolor='black', linewidth=3, alpha=0.5, zorder=1)
ax.add_patch(root_box)
ax.text(1, 11, 'results/', fontsize=16, fontweight='bold', color=text_color)

# 一级目录（三个大矩形）
# figures/
fig_box = plt.Rectangle((1, 6.5), 10, 4.5, facecolor=figures_color, 
                       edgecolor='black', linewidth=2.5, alpha=0.9, zorder=2)
ax.add_patch(fig_box)
ax.text(1.5, 10.5, 'figures/ (9 个子目录)', fontsize=15, fontweight='bold', color='white')

# models/
mod_box = plt.Rectangle((1, 3), 10, 3, facecolor=models_color, 
                       edgecolor='black', linewidth=2.5, alpha=0.9, zorder=2)
ax.add_patch(mod_box)
ax.text(1.5, 5.5, 'models/ (3 个子目录)', fontsize=15, fontweight='bold', color='white')

# logs/
log_box = plt.Rectangle((1, 1), 10, 1.5, facecolor=logs_color, 
                       edgecolor='black', linewidth=2.5, alpha=0.9, zorder=2)
ax.add_patch(log_box)
ax.text(1.5, 2.25, 'logs/ (2 个子目录)', fontsize=15, fontweight='bold', color='white')

# figures 子目录（3×3 网格）
figure_subdirs = [
    'performance_comparison/',
    'ablation_study/',
    'parameter_analysis/',
    'multi_dimension/',
    'comprehensive_tables/',
    'cross_dataset/',
    'robustness_v1/',
    'robustness_v2/',
    'domain_adaptation/'
]

for i, subdir in enumerate(figure_subdirs):
    col = i % 3
    row = i // 3
    x = 3 + col * 3.3
    y = 9.5 - row * 1.3
    
    box = plt.Rectangle((x, y), 3, 1.1, facecolor='white', 
                       edgecolor=text_color, linewidth=1.5, alpha=0.9, zorder=3)
    ax.add_patch(box)
    ax.text(x + 1.5, y + 0.55, subdir, ha='center', va='center',
           fontsize=10, color=text_color, fontweight='bold')

# models 子目录（水平排列）
model_subdirs = [
    'exp3_mirflickr/',
    'exp9_nuswide/',
    'exp9_coco/'
]

for i, subdir in enumerate(model_subdirs):
    x = 3 + i * 3.3
    y = 4.5
    
    box = plt.Rectangle((x, y), 3, 1.1, facecolor='white', 
                       edgecolor=text_color, linewidth=1.5, alpha=0.9, zorder=3)
    ax.add_patch(box)
    ax.text(x + 1.5, y + 0.55, subdir, ha='center', va='center',
           fontsize=10, color=text_color, fontweight='bold')

# logs 子目录（水平排列）
logs_subdirs = [
    'training_logs/',
    'evaluation_logs/'
]

for i, subdir in enumerate(logs_subdirs):
    x = 3 + i * 3.3
    y = 1.5
    
    box = plt.Rectangle((x, y), 3, 1.1, facecolor='white', 
                       edgecolor=text_color, linewidth=1.5, alpha=0.9, zorder=3)
    ax.add_patch(box)
    ax.text(x + 1.5, y + 0.55, subdir, ha='center', va='center',
           fontsize=10, color=text_color, fontweight='bold')

# 添加图例
legend_elements = [
    plt.Rectangle((0,0),1,1, facecolor=figures_color, alpha=0.9, 
                 edgecolor='black', linewidth=2, label='图表目录'),
    plt.Rectangle((0,0),1,1, facecolor=models_color, alpha=0.9, 
                 edgecolor='black', linewidth=2, label='模型目录'),
    plt.Rectangle((0,0),1,1, facecolor=logs_color, alpha=0.9, 
                 edgecolor='black', linewidth=2, label='日志目录'),
    plt.Rectangle((0,0),1,1, facecolor='white', alpha=0.9, 
                 edgecolor=text_color, linewidth=1.5, label='子目录')
]
ax.legend(handles=legend_elements, loc='upper right', 
         fontsize=13, framealpha=0.95, edgecolor='black')

ax.set_title('图 6-1 实验结果目录组织结构图（嵌套矩形图）', 
            fontsize=20, fontweight='bold', pad=30, y=1.02)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_6_1_nested_rectangles_v3.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 方案 3（嵌套矩形图）已保存")

# ==================== 方案 4: 垂直分层图 ====================
print("\n生成方案 4: 垂直分层图...")

fig, ax = plt.subplots(figsize=(16, 14))
ax.set_xlim(0, 16)
ax.set_ylim(0, 14)
ax.axis('off')

# 第一层：根目录
ax.plot([8, 8], [12.5, 11.5], 'k-', linewidth=2.5, alpha=0.7)
root_box = plt.Rectangle((6.5, 11.5), 3, 1, facecolor=root_color, 
                        edgecolor='black', linewidth=3, alpha=0.95)
ax.add_patch(root_box)
ax.text(8, 12, 'results/', ha='center', va='center', 
       fontsize=18, fontweight='bold', color='white')

# 第二层：一级目录
main_dirs_v = [
    ('figures/', 2, 10, figures_color, 9),
    ('models/', 6.5, 10, models_color, 3),
    ('logs/', 11, 10, logs_color, 2)
]

for name, x, y, color, count in main_dirs_v:
    # 连接线到根目录
    ax.plot([8, x + 1.5], [11.5, y + 0.5], 'k-', linewidth=2, alpha=0.6)
    
    # 目录框
    box = plt.Rectangle((x, y), 3, 1, facecolor=color, 
                       edgecolor='black', linewidth=2.5, alpha=0.95)
    ax.add_patch(box)
    ax.text(x + 1.5, y + 0.5, f'{name}\n({count}个)', ha='center', va='center', 
           fontsize=14, fontweight='bold', color='white')

# 第三层：figures 子目录（3 行 3 列）
figure_subdirs = [
    'performance_comparison/',
    'ablation_study/',
    'parameter_analysis/',
    'multi_dimension/',
    'comprehensive_tables/',
    'cross_dataset/',
    'robustness_v1/',
    'robustness_v2/',
    'domain_adaptation/'
]

for i, subdir in enumerate(figure_subdirs):
    col = i % 3
    row = i // 3
    x = 0.5 + col * 3.3
    y = 8 - row * 1.3
    
    # 虚线连接
    ax.plot([3.5, x + 1.65], [10, y + 0.65], 'k--', linewidth=1.2, alpha=0.5)
    
    # 子目录框
    box = plt.Rectangle((x, y), 3, 1.1, facecolor=subfolder_color, 
                       edgecolor=text_color, linewidth=1.5, alpha=0.85)
    ax.add_patch(box)
    ax.text(x + 1.5, y + 0.55, subdir, ha='center', va='center',
           fontsize=9, color=text_color, fontweight='bold')

# models 子目录（水平排列）
model_subdirs = [
    'exp3_mirflickr/',
    'exp9_nuswide/',
    'exp9_coco/'
]

for i, subdir in enumerate(model_subdirs):
    x = 5 + i * 3
    y = 7
    
    # 虚线连接
    ax.plot([8, x + 1.5], [10, y + 0.55], 'k--', linewidth=1.2, alpha=0.5)
    
    # 子目录框
    box = plt.Rectangle((x, y), 2.8, 0.9, facecolor=subfolder_color, 
                       edgecolor=text_color, linewidth=1.5, alpha=0.85)
    ax.add_patch(box)
    ax.text(x + 1.4, y + 0.45, subdir, ha='center', va='center',
           fontsize=9, color=text_color, fontweight='bold')

# logs 子目录（水平排列）
logs_subdirs = [
    'training_logs/',
    'evaluation_logs/'
]

for i, subdir in enumerate(logs_subdirs):
    x = 9.5 + i * 3
    y = 7
    
    # 虚线连接
    ax.plot([12.5, x + 1.5], [10, y + 0.55], 'k--', linewidth=1.2, alpha=0.5)
    
    # 子目录框
    box = plt.Rectangle((x, y), 2.8, 0.9, facecolor=subfolder_color, 
                       edgecolor=text_color, linewidth=1.5, alpha=0.85)
    ax.add_patch(box)
    ax.text(x + 1.4, y + 0.45, subdir, ha='center', va='center',
           fontsize=9, color=text_color, fontweight='bold')

# 添加图例
legend_elements = [
    plt.Rectangle((0,0),1,1, facecolor=root_color, alpha=0.95, 
                 edgecolor='black', linewidth=2, label='根目录'),
    plt.Rectangle((0,0),1,1, facecolor=figures_color, alpha=0.95, 
                 edgecolor='black', linewidth=2, label='图表目录'),
    plt.Rectangle((0,0),1,1, facecolor=models_color, alpha=0.95, 
                 edgecolor='black', linewidth=2, label='模型目录'),
    plt.Rectangle((0,0),1,1, facecolor=logs_color, alpha=0.95, 
                 edgecolor='black', linewidth=2, label='日志目录'),
    plt.Rectangle((0,0),1,1, facecolor=subfolder_color, alpha=0.85, 
                 edgecolor=text_color, linewidth=1.5, label='子目录')
]
ax.legend(handles=legend_elements, loc='lower right', fontsize=13, 
         framealpha=0.95, edgecolor='black')

ax.set_title('图 6-1 实验结果目录组织结构图（垂直分层图）', 
            fontsize=20, fontweight='bold', pad=30, y=1.02)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_6_1_vertical_layers_v4.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 方案 4（垂直分层图）已保存")

print("\n" + "=" * 80)
print("所有方案生成完成！")
print("=" * 80)
print(f"\n输出目录：{os.path.abspath(output_dir)}")
print("\n生成的图表列表：")
print("  - figure_6_1_horizontal_tree_v1.png (水平树状图)")
print("  - figure_6_1_radial_tree_v2.png (径向树状图)")
print("  - figure_6_1_nested_rectangles_v3.png (嵌套矩形图)")
print("  - figure_6_1_vertical_layers_v4.png (垂直分层图)")
print("\n每种方案的特点：")
print("  方案 1：水平树状图 - 清晰、层次分明、从左到右阅读")
print("  方案 2：径向树状图 - 美观、对称、视觉冲击力强")
print("  方案 3：嵌套矩形图 - 规整、分组清晰、信息密度高")
print("  方案 4：垂直分层图 - 层次分明、从上到下阅读")
print("=" * 80)
