import matplotlib.pyplot as plt
import matplotlib.patches as patches

# 1. 设置中文字体 (这是Matplotlib显示中文的关键)
# 我们尝试多种常见的中文字体，以适应不同的操作系统（Windows/Mac/Linux）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'PingFang SC', 'Heiti TC',
                                   'sans-serif']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 2. 创建画布
fig, ax = plt.subplots(figsize=(14, 10))
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis('off')  # 关闭坐标轴


# 3. 定义绘图函数：画框和文字
def draw_box(x, y, width, height, color, title, text_list):
    # 画矩形框
    rect = patches.FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.2",
                                  linewidth=2, edgecolor=color, facecolor='white')
    ax.add_patch(rect)

    # 标题背景
    title_rect = patches.FancyBboxPatch((x, y + height - 0.8), width, 0.8, boxstyle="round,pad=0.2",
                                        linewidth=0, color=color, alpha=0.3)
    ax.add_patch(title_rect)

    # 写标题
    ax.text(x + width / 2, y + height - 0.4, title, ha='center', va='center',
            fontsize=14, fontweight='bold', color='black')

    # 写内容
    content = "\n".join(text_list)
    ax.text(x + width / 2, y + height / 2 - 0.4, content, ha='center', va='center',
            fontsize=11, color='#333333', linespacing=1.8)


# 4. 绘制三个核心节点

# --- 康德 (顶层架构) ---
draw_box(3.5, 7.5, 3, 2, '#1f77b4', "康德 (Immanuel Kant)\n[理性架构师]",
         ["建立思维操作系统", "核心：形式、范畴、普世理性", "盲区：看不见阶级与权力的具体运作"])

# --- 马克思 (左下：经济批判) ---
draw_box(0.5, 3.5, 3, 2.5, '#d62728', "马克思 (Karl Marx)\n[唯物主义黑客]",
         ["揭穿'物自体' -> 商品拜物教", "揭穿'普世道德' -> 阶级利益", "核心：经济基础决定上层建筑",
          "解释：贫富差距、资本异化"])

# --- 福柯 (右下：权力批判) ---
draw_box(6.5, 3.5, 3, 2.5, '#9467bd', "福柯 (Michel Foucault)\n[权力分析师]",
         ["揭穿'理性主体' -> 被规训的肉体", "揭穿'知识分类' -> 权力技术", "核心：知识就是权力 (Power/Knowledge)",
          "解释：监控、内卷、社会规训"])

# --- 当代社会 (底部：您的困惑) ---
draw_box(3.5, 0.5, 3, 1.5, '#2ca02c', "当代现实 (Your Reality)",
         ["欲望、成功学、消费主义", "公司科层制、算法控制", "需要综合三种视角才能看清"])

# 5. 绘制连接箭头与关系说明

# 箭头样式
arrow_props = dict(facecolor='gray', edgecolor='gray', alpha=0.6, shrink=0.05)

# 康德 -> 马克思
ax.annotate('', xy=(2.0, 6.0), xytext=(3.5, 7.5), arrowprops=arrow_props)
ax.text(2.2, 6.8, "颠倒：从观念到物质\n(引入历史与阶级)", fontsize=10, color='#d62728', rotation=-25)

# 康德 -> 福柯
ax.annotate('', xy=(8.0, 6.0), xytext=(6.5, 7.5), arrowprops=arrow_props)
ax.text(7.0, 6.8, "解构：从理性到权力\n(引入身体与规训)", fontsize=10, color='#9467bd', rotation=25)

# 马克思 -> 当代
ax.annotate('', xy=(3.5, 1.5), xytext=(2.0, 3.5), arrowprops=arrow_props)
ax.text(2.0, 2.5, "解释资本运作\n(为何我们拜金?)", fontsize=10, color='#d62728')

# 福柯 -> 当代
ax.annotate('', xy=(6.5, 1.5), xytext=(8.0, 3.5), arrowprops=arrow_props)
ax.text(6.8, 2.5, "解释社会控制\n(为何我们焦虑?)", fontsize=10, color='#9467bd')

# 康德 -> 当代 (虚线，表示底层逻辑)
ax.annotate('', xy=(5.0, 2.0), xytext=(5.0, 7.5),
            arrowprops=dict(arrowstyle='->', linestyle='dashed', color='#1f77b4', alpha=0.5))
ax.text(5.1, 5.0, "提供基础逻辑/契约精神", fontsize=10, color='#1f77b4', alpha=0.8)

# 6. 添加总标题
plt.title("从康德到当代：哲学思想演变与现实关联图谱", fontsize=18, fontweight='bold', pad=20)

# 7. 保存图片 (关键步骤：不使用 plt.show())
filename = 'philosophy_map.png'
plt.savefig(filename, dpi=300, bbox_inches='tight')

print(f"绘图成功！图片已保存为: {filename}")
print("请在您的文件浏览器中打开该图片查看。")