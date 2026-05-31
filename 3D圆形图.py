import matplotlib.pyplot as plt
import numpy as np

# 数据（全英文）
labels = ['Abrasion', 'Groove', 'Scratch']
sizes = [6827, 6928, 6507]
colors = ['#66b3ff', '#99ff99', '#ff9999']

# 创建画布
plt.figure(figsize=(8, 8), dpi=120)

# 绘制 3D 风格饼图
wedges, texts, autotexts = plt.pie(
    sizes,
    labels=labels,
    colors=colors,
    autopct='%1.1f%%',
    startangle=90,
    explode=(0.05, 0.05, 0.05),  # 让每块分离一点，形成3D立体效果
    shadow=True,                 # 开启阴影 = 3D感
    textprops={'fontsize': 12}
)

# 英文标题
plt.title('Quantity Statistics of Each Defect Category', fontsize=16, fontweight='bold')

# 保证正圆形
plt.axis('equal')

# 显示图例（类别 + 数量）
legend_labels = [f'{label}: {size}' for label, size in zip(labels, sizes)]
plt.legend(wedges, legend_labels, title="Category & Quantity", loc="upper right")

plt.show()