import matplotlib.pyplot as plt

labels = ['Abrasion', 'Groove', 'Scratch']
sizes = [6049, 6928, 5516]
colors = ['#87CEEB', '#98FB98', '#FFB6C1']

plt.figure(figsize=(9, 9), dpi=120)

wedges, texts, autotexts = plt.pie(
    sizes,
    colors=colors,
    autopct='%1.1f%%',
    startangle=90,
    pctdistance=0.8,
    wedgeprops={'edgecolor': 'white', 'linewidth': 1.5}
)

# 自定义图例：同时显示类别和具体数量
legend_labels = [f'{label}: {size}' for label, size in zip(labels, sizes)]
plt.legend(wedges, legend_labels, title='Category & Quantity', loc='best', fontsize=10)

plt.title('Quantity Statistics of Each Defect Category', fontsize=14, fontweight='bold')
plt.axis('equal')

plt.show()