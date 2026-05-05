"""
优化图 6-4：图表命名规范示意图

优化目标：
1. 更清晰的布局
2. 更美观的配色
3. 更大的字体
4. 更好的视觉效果
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.patches import FancyBboxPatch, Rectangle
import os

# 设置中文字体
rcParams['font.family'] = ['simhei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

# 创建输出目录
output_dir = 'results/figures/chapter6'
os.makedirs(output_dir, exist_ok=True)

print("=" * 80)
print("优化图 6-4：图表命名规范示意图")
print("=" * 80)

# ==================== 优化版本 ====================
print("\n生成优化版图 6-4...")

fig, ax = plt.subplots(figsize=(18, 12))
ax.set_xlim(0, 18)
ax.set_ylim(0, 13)
ax.axis('off')

# 优化的配色方案
title_bg = '#2E86AB'      # 标题背景 - 深蓝色
title_text = '#FFFFFF'      # 标题文字 - 白色
box1_color = '#E94F37'    # 红色系
box2_color = '#F39C12'    # 橙色系
box3_color = '#44AF69'    # 绿色系
box4_color = '#3498DB'    # 蓝色系
text_color = '#2C3E50'    # 深蓝色文字
label_color = '#7F8C8D'   # 灰色标注
footer_bg = '#F1C40F'      # 页脚背景 - 黄色
footer_text = '#2C3E50'   # 页脚文字

# 添加主标题（带边框的矩形）
title_height = 1.2
title_y = 11
title_box = Rectangle((5, title_y), 8, title_height, 
                      facecolor=title_bg, edgecolor='black', 
                      linewidth=3, alpha=0.95, zorder=5)
ax.add_patch(title_box)
ax.text(9, title_y + title_height/2, '图表命名格式：{数据集}_{内容}_{版本}.png', 
       ha='center', va='center', fontsize=18, fontweight='bold', color=title_text)

# 示例数据
examples = [
    ('coco_performance.png', 'COCO\n数据集', '性能对比', '无版本', box1_color, '性能对比类'),
    ('nuswide_tc10_ablation_study.png', 'NUS-WIDE-TC10\n数据集', '消融实验', '无版本', box2_color, '消融实验类'),
    ('mirflickr25k_parameter_analysis_v2.png', 'MIR-Flickr25K\n数据集', '参数分析', '版本 2', box3_color, '参数分析类'),
    ('overall_performance_comparison_v3.png', '整体性能', '多维度对比', '版本 3', box4_color, '综合对比类')
]

# 绘制示例框和标注
box_width = 15
box_height = 1.0
start_y = 9.0
spacing = 1.6

for i, (filename, dataset, content, version, color, category) in enumerate(examples):
    y = start_y - i * spacing
    
    # 主文件名框（带阴影效果）
    # 阴影
    shadow_box = Rectangle((1.7, y - 0.08), box_width, box_height, 
                         facecolor='gray', edgecolor='none', 
                         alpha=0.3, zorder=3)
    ax.add_patch(shadow_box)
    
    # 主框
    main_box = Rectangle((1.5, y), box_width, box_height, 
                        facecolor=color, edgecolor='black', 
                        linewidth=2.5, alpha=0.95, zorder=4)
    ax.add_patch(main_box)
    
    # 添加高光效果
    highlight = Rectangle((1.5, y + box_height - 0.15), box_width, 0.15, 
                         facecolor='white', alpha=0.2, zorder=5)
    ax.add_patch(highlight)
    
    # 文件名文字
    ax.text(9, y + box_height/2, filename, ha='center', va='center', 
           fontsize=15, fontweight='bold', color='white')
    
    # 分解标注（使用箭头和文字框）
    label_y = y - 0.35
    
    # 数据集标注
    ax.text(3, label_y, dataset, ha='center', va='top', 
           fontsize=11, color=box1_color, fontweight='bold',
           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                    edgecolor=color, linewidth=1.5, alpha=0.95))
    
    # 内容标注
    ax.text(9, label_y, content, ha='center', va='top', 
           fontsize=11, color=box2_color, fontweight='bold',
           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                    edgecolor=color, linewidth=1.5, alpha=0.95))
    
    # 版本标注
    ax.text(15, label_y, version, ha='center', va='top', 
           fontsize=11, color=box3_color, fontweight='bold',
           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                    edgecolor=color, linewidth=1.5, alpha=0.95))
    
    # 虚线分隔符
    ax.plot([5.5, 5.5], [y, y - 0.5], 'k:', linewidth=2, alpha=0.4)
    ax.plot([12.5, 12.5], [y, y - 0.5], 'k:', linewidth=2, alpha=0.4)
    
    # 右侧类别标签
    category_x = 17.5
    category_box = Rectangle((category_x - 1.3, y + 0.15), 2.6, 0.7, 
                            facecolor=color, edgecolor='black', 
                            linewidth=1.5, alpha=0.9, zorder=3)
    ax.add_patch(category_box)
    ax.text(category_x, y + 0.5, category, ha='center', va='center', 
           fontsize=10, color='white', fontweight='bold')
    
    # 箭头指向主框
    ax.annotate('',
               xy=(16.2, y + 0.5),
               xytext=(17.5, y + 0.5),
               arrowprops=dict(arrowstyle='->', color=color, 
                              linewidth=2, alpha=0.8))

# 添加底部说明（带边框的矩形）
footer_height = 0.8
footer_y = 0.8
footer_box = Rectangle((6, footer_y), 6, footer_height, 
                      facecolor=footer_bg, edgecolor='black', 
                      linewidth=3, alpha=0.95, zorder=5)
ax.add_patch(footer_box)
ax.text(9, footer_y + footer_height/2, '命名规范：清晰、一致、可追溯', 
       ha='center', va='center', fontsize=16, fontweight='bold', color=footer_text)

# 添加图例（左下角）
legend_x = 1
legend_y = 2
legend_title = '图例说明'
ax.text(legend_x + 2, legend_y + 2.2, legend_title, 
       ha='center', va='center', fontsize=13, fontweight='bold', color=text_color)

legend_items = [
    (box1_color, '性能对比'),
    (box2_color, '消融实验'),
    (box3_color, '参数分析'),
    (box4_color, '综合对比')
]

for i, (color, label) in enumerate(legend_items):
    ly = legend_y + 1.7 - i * 0.5
    # 颜色块
    color_box = Rectangle((legend_x, ly - 0.2), 0.6, 0.4, 
                         facecolor=color, edgecolor='black', 
                         linewidth=1.5, alpha=0.9)
    ax.add_patch(color_box)
    # 文字
    ax.text(legend_x + 0.8, ly, label, ha='left', va='center', 
           fontsize=11, color=text_color, fontweight='bold')

# 添加装饰性元素 - 四个角的圆点
corner_dots = [
    (1, 12), (17, 12), (1, 1), (17, 1)
]
for x, y in corner_dots:
    dot = plt.Circle((x, y), 0.15, facecolor=text_color, alpha=0.3)
    ax.add_patch(dot)

# 添加标题
ax.set_title('图 6-4 图表命名规范示意图', fontsize=20, fontweight='bold', pad=30, y=1.02)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_6_4_naming_convention_optimized.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 优化版图 6-4 已保存")

print("\n" + "=" * 80)
print("图 6-4 优化完成！")
print("=" * 80)
print(f"\n输出目录：{os.path.abspath(output_dir)}")
print("\n优化内容：")
print("  ✓ 增大画布尺寸 (16×10 → 18×12)")
print("  ✓ 增大字体大小 (12-14pt → 15-18pt)")
print("  ✓ 优化配色方案（更鲜明、更协调）")
print("  ✓ 添加阴影效果（增强立体感）")
print("  ✓ 添加高光效果（增强立体感）")
print("  ✓ 添加图例说明（左下角）")
print("  ✓ 添加装饰元素（四角圆点）")
print("  ✓ 优化标注样式（带背景框）")
print("  ✓ 增加箭头指示（更清晰）")
print("=" * 80)
