import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. 신규 데이터 구성 (Try 1, 2, 3 기반)
data = {
    'Model': 
        ['0.6B'] * 3 + 
        ['1.7B'] * 3 + 
        ['4B'] * 3 + 
        ['8B'] * 3 + 
        ['14B'] * 3 + 
        ['32B'] * 3,
    'Accuracy': [
        # 0.6B
        0.526, 0.474, 0.526,
        # 1.7B
        0.895, 0.895, 0.895,
        # 4B
        0.974, 0.947, 0.974,
        # 8B
        1.000, 1.000, 1.000,
        # 14B
        1.000, 1.000, 1.000,
        # 32B
        1.000, 1.000, 1.000
    ],
    'Avg_Thinking_Tokens': [
        # 0.6B
        5934.53, 5632.13, 5855.05,
        # 1.7B
        5289.13, 6274.13, 5929.23,
        # 4B
        5822.08, 5646.68, 5591.05,
        # 8B
        5943.44, 6126.13, 5792.18,
        # 14B
        5539.79, 4996.39, 5409.24,
        # 32B
        5101.08, 4992.00, 5132.79
    ],
    'Total_Evaluation_Time_s': [
        # 0.6B
        1320.47, 1456.17, 1028.99,
        # 1.7B
        1744.51, 1946.43, 1979.83,
        # 4B
        1561.99, 1936.46, 2118.08,
        # 8B
        3759.13, 3848.88, 3262.77,
        # 14B
        6012.82, 3414.97, 4684.45,
        # 32B
        5011.22, 5521.18, 5662.27
    ]
}

df = pd.DataFrame(data)

# 그래프 x축 순서 정의
model_order = ['0.6B', '1.7B', '4B', '8B', '14B', '32B']
df['Model'] = pd.Categorical(df['Model'], categories=model_order, ordered=True)

# 모델별 평균 계산
average_performance = df.groupby('Model', observed=True).mean().reset_index()

# -------------------------------------------------------------------
# 시각화 함수 정의 (바 위에 텍스트 추가 기능 포함)
# -------------------------------------------------------------------
sns.set_theme(style="whitegrid")

fig, axes = plt.subplots(1, 3, figsize=(20, 6))
fig.suptitle('Model Average Performance Comparison (New Trials)', fontsize=18, fontweight='bold')

titles = ['Average Accuracy', 'Average Thinking Tokens', 'Average Evaluation Time (s)']
columns = ['Accuracy', 'Avg_Thinking_Tokens', 'Total_Evaluation_Time_s']

for i, col in enumerate(columns):
    barplot = sns.barplot(
        ax=axes[i], 
        x='Model', 
        y=col, 
        data=average_performance, 
        palette='viridis',
        hue='Model',
        legend=False
    )
    axes[i].set_title(titles[i], fontsize=14)
    axes[i].set_xlabel('Model Size')
    axes[i].set_ylabel('')
    
    # 바 위에 값 표시 (핵심 기능)
    for p in barplot.patches:
        height = p.get_height()
        if col == 'Accuracy':
            # 정확도는 퍼센트로 표시 (예: 97.4%)
            label = f'{height*100:.1f}%'
        else:
            # 나머지는 소수점 첫째자리까지 수치로 표시
            label = f'{height:,.1f}'
            
        barplot.annotate(label, 
                         (p.get_x() + p.get_width() / 2., height), 
                         ha='center', va='center', 
                         xytext=(0, 9), 
                         textcoords='offset points',
                         fontsize=11,
                         fontweight='bold')

# Y축 범위 조정 (정확도 그래프만)
axes[0].set_ylim(0, 1.15) 

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig("updated_model_performance.png")
plt.show()