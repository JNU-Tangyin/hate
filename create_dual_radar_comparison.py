import matplotlib.pyplot as plt
import numpy as np
import matplotlib as mpl
import matplotlib.patheffects as path_effects
from matplotlib.ticker import MultipleLocator
import seaborn as sns
import os

# 设置Nature风格，增大基础字体
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman'] + plt.rcParams['font.serif']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.size'] = 120  # 再次增大基础字体到原来的2倍
plt.rcParams['axes.linewidth'] = 6.0  # 增大线宽
plt.rcParams['xtick.major.width'] = 4.8  # 增大刻度线宽
plt.rcParams['ytick.major.width'] = 4.8  # 增大刻度线宽

# 数据
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-score', 'AUC']

# 融合前数据
text_before = [0.6968, 0.7023, 0.6968, 0.6968, 0.9538]
image_before = [0.6844, 0.6856, 0.6843, 0.6802, 0.9551]

# 融合后数据
text_after = [0.6520, 0.6344, 0.6519, 0.6353, 0.9455]
image_after = [0.6512, 0.6553, 0.6521, 0.6513, 0.9432]

# 计算角度
angles = np.linspace(0, 2*np.pi, len(metrics), endpoint=False).tolist()
angles += angles[:1]  # 闭合雷达图

# 准备数据 - 添加闭合点
text_before += text_before[:1]
text_after += text_after[:1]
image_before += image_before[:1]
image_after += image_after[:1]
metrics += metrics[:1]

# 设置Nature风格颜色
before_color = "#1f77b4"  # 深蓝色
after_color = "#d62728"   # 深红色
text_label = "Text Encoder"
image_label = "Visual Encoder"

# 创建图形
fig = plt.figure(figsize=(60, 40), dpi=200)  # 保持图形尺寸，但设置合理的DPI值

# 创建两个子图 - 文本编码器和视觉编码器
ax1 = fig.add_subplot(121, projection='polar')  # 文本编码器
ax2 = fig.add_subplot(122, projection='polar')  # 视觉编码器

# 设置雷达图属性
for ax, title in zip([ax1, ax2], [text_label, image_label]):
    # 设置角度标签
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics[:-1], fontsize=128, fontweight='bold')
    
    # 设置y轴范围从0.3到0.96
    ax.set_ylim(0.3, 0.96)
    ax.set_yticks(np.arange(0.3, 0.97, 0.15))
    ax.set_yticklabels([f'{val:.2f}' for val in np.arange(0.3, 0.97, 0.15)], fontsize=60)
    
    # 设置标题
    ax.set_title(title, fontsize=160, fontweight='bold', pad=120)
    
    # 添加网格
    ax.grid(True, linestyle='--', alpha=0.5, color='gray', linewidth=6.0)

# mse雷达图
ax1.fill(angles, text_before, color=before_color, alpha=0.25, label='Before Fusion')
ax1.plot(angles, text_before, color=before_color, linewidth=16.0, marker='o', markersize=48)
ax1.fill(angles, text_after, color=after_color, alpha=0.15, label='After Fusion')
ax1.plot(angles, text_after, color=after_color, linewidth=16.0, marker='s', markersize=48, linestyle='--')

# mae雷达图
ax2.fill(angles, image_before, color=before_color, alpha=0.25, label='Before Fusion')
ax2.plot(angles, image_before, color=before_color, linewidth=16.0, marker='o', markersize=48)
ax2.fill(angles, image_after, color=after_color, alpha=0.15, label='After Fusion')
ax2.plot(angles, image_after, color=after_color, linewidth=16.0, marker='s', markersize=48, linestyle='--')

# 为每个值添加唯一的偏移量，避免遮挡
def create_offsets(radius_offset=0.12, angle_offset=0.35):
    """创建不同的偏移量，避免标签重叠"""
    # 为五个指标创建半径和角度的偏移量
    radius_offsets = {
        # 对于before值的半径偏移
        'before': [radius_offset*1.0, radius_offset*1.5, radius_offset*1.0, radius_offset*1.5, radius_offset*1.0],
        # 对于after值的半径偏移
        'after': [-radius_offset*1.0, -radius_offset*1.5, -radius_offset*1.0, -radius_offset*1.5, -radius_offset*1.0],
    }
    
    # 角度偏移（正值表示向顺时针方向偏移）
    angle_offsets = {
        'before': [angle_offset*0.3, -angle_offset*0.3, angle_offset*0.4, -angle_offset*0.4, 0],
        'after': [-angle_offset*0.3, angle_offset*0.25, -angle_offset*0.4, angle_offset*0.3, 0],
    }
    
    return radius_offsets, angle_offsets

radius_offsets, angle_offsets = create_offsets()

# 标注准确的数值 - 采用改进的标注方法，减少遮挡
def add_values_improved(ax, values, color, is_before=True, fontsize=70):
    label_type = 'before' if is_before else 'after'
    
    # 调整文本对齐方式，使其更加远离数据点
    ha_settings = {
        0: 'center',  # Accuracy
        1: 'center',  # Precision
        2: 'center',  # Recall
        3: 'center',  # F1-score
        4: 'center',  # AUC
    }
    
    va_settings = {
        0: 'center',  # Accuracy
        1: 'center',  # Precision
        2: 'center',  # Recall
        3: 'center',  # F1-score
        4: 'center',  # AUC
    }
    
    for i, value in enumerate(values[:-1]):  # 跳过最后一个重复值
        angle = angles[i]
        radius_offset = radius_offsets[label_type][i]
        angle_offset = angle_offsets[label_type][i]
        
        # 特殊调整某些点避免重叠
        if is_before and i == 4:  # AUC before
            radius_offset *= 1.2
            angle_offset = 0.05
        elif not is_before and i == 4:  # AUC after
            radius_offset *= 1.3
            angle_offset = -0.05
        
        # 计算调整后的角度和半径
        adjusted_angle = angle + angle_offset
        adjusted_radius = value + radius_offset
        
        # 添加标签，移除白色背景框
        ax.annotate(
            f"{value:.4f}",
            xy=(angle, value),  # 数据点位置
            xytext=(adjusted_angle, adjusted_radius),  # 标签位置
            color=color,
            fontweight='bold',
            fontsize=fontsize,
            ha=ha_settings[i],
            va=va_settings[i],
            # 添加文字轮廓以提高可读性，替代白色背景框
            path_effects=[path_effects.withStroke(linewidth=12, foreground='white')]
        )

# 使用改进的方法添加数值标签
add_values_improved(ax1, text_before, before_color, is_before=True)
add_values_improved(ax1, text_after, after_color, is_before=False)
add_values_improved(ax2, image_before, before_color, is_before=True)
add_values_improved(ax2, image_after, after_color, is_before=False)

# 添加图例
handles, labels = ax1.get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.05),
           ncol=2, fontsize=128, frameon=True, fancybox=True, shadow=True, handlelength=3)

# 不使用tight_layout，改用手动调整子图位置
plt.subplots_adjust(bottom=0.15, top=0.9, wspace=0.25)  # 保持子图间距

# 保存为多种格式
plt.savefig('dual_radar_comparison.png', dpi=200, bbox_inches='tight', pad_inches=0.5)
plt.savefig('dual_radar_comparison.pdf', bbox_inches='tight', pad_inches=0.5)
plt.savefig('dual_radar_comparison.svg', bbox_inches='tight', pad_inches=0.5)
plt.savefig('dual_radar_comparison.tiff', dpi=200, bbox_inches='tight', pad_inches=0.5)

print("双雷达图已保存为多种格式：PNG, PDF, SVG和TIFF") 