import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. 데이터 구성
data = {
    'Model': [
        '0.6B', '0.6B', '0.6B',
        '1.7B', '1.7B', '1.7B',
        '4B', '4B', '4B',
        '8B', '8B', '8B',
        '14B', '14B', '14B',
        '32B', '32B', '32B'
    ],
    'Accuracy': [
        0.551, 0.547, 0.556,
        0.749, 0.736, 0.749,
        0.814, 0.815, 0.820,
        0.841, 0.844, 0.834,
        0.843, 0.845, 0.843,
        0.853, 0.852, 0.858
    ],
    'Avg_Thinking_Tokens': [
        476.42, 465.93, 471.16,
        676.24, 675.94, 676.24,
        704.04, 704.14, 712.99,
        748.93, 737.79, 742.92,
        566.99, 573.28, 577.97,
        491.41, 493.31, 489.69
    ],
    'Total_Evaluation_Time_s': [
        485.86, 486.33, 489.26,
        1196.26, 1262.91, 1194.93,
        2574.01, 2588.66, 2795.36,
        4596.24, 4636.89, 4586.91,
        5603.15, 5628.27, 5586.32,
        10636.64, 10894.74, 11247.32
    ]
}

df = pd.DataFrame(data)

# 2. 모델 순서 정의
model_order = ['0.6B', '1.7B', '4B', '8B', '14B', '32B']
df['Model'] = pd.Categorical(df['Model'], categories=model_order, ordered=True)

# 3. 모델별 평균값 계산
average_performance = df.groupby('Model', observed=True).mean().reset_index()

# 4. 시각화 설정
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
fig.suptitle('Commonsense QA: Model Average Performance Comparison', fontsize=18, fontweight='bold')

titles = ['Average Accuracy', 'Average Thinking Tokens', 'Average Evaluation Time (s)']
columns = ['Accuracy', 'Avg_Thinking_Tokens', 'Total_Evaluation_Time_s']

# 5. 각 차트 생성 및 수치 기입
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
    
    # 가독성을 위해 Y축 상단 여백 확보
    current_ylim = axes[i].get_ylim()
    axes[i].set_ylim(current_ylim[0], current_ylim[1] * 1.15)
    
    # 바 위에 값 표시 로직
    for p in barplot.patches:
        height = p.get_height()
        # 정확도 차트라면 퍼센트(%)로 표시
        if col == 'Accuracy':
            label = f'{height*100:.1f}%'
        else:
            label = f'{height:,.1f}'
            
        barplot.annotate(label, 
                         (p.get_x() + p.get_width() / 2., height), 
                         ha='center', va='center', 
                         xytext=(0, 9), 
                         textcoords='offset points',
                         fontsize=11,
                         fontweight='bold')

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig("Commonsense_QA_labeled_charts.png")
plt.show()