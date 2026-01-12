import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. TruthfulQA 데이터 구성 (로그 기반 추출)
data = {
    'Model': ['0.6B']*3 + ['1.7B']*3 + ['4B']*3 + ['8B']*3 + ['14B']*3,
    'Accuracy': [
        0.767, 0.759, 0.766, 0.800, 0.800, 0.789, 
        0.731, 0.732, 0.706, 0.756, 0.760, 0.767, 
        0.749, 0.758, 0.767
    ],
    'Avg_Thinking_Tokens': [
        310.73, 309.05, 307.75, 511.99, 511.99, 503.20,
        672.32, 655.57, 652.71, 605.38, 597.04, 603.96,
        499.46, 497.78, 500.42
    ],
    'Total_Evaluation_Time_s': [
        221.84, 213.64, 357.38, 591.62, 593.06, 615.20,
        1827.29, 1719.71, 1801.44, 2295.89, 2215.06, 1841.74,
        3218.89, 2922.09, 2417.96
    ]
}

df = pd.DataFrame(data)

# 2. 모델 순서 정렬
model_order = ['0.6B', '1.7B', '4B', '8B', '14B']
df['Model'] = pd.Categorical(df['Model'], categories=model_order, ordered=True)

# 3. 평균값 계산
average_performance = df.groupby('Model', observed=True).mean().reset_index()

# 4. 시각화 (3개 차트)
sns.set_theme(style="whitegrid")
pastel_colors = sns.color_palette("pastel", 5)
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
fig.suptitle('TruthfulQA: Model Performance Comparison (BLEURT)', fontsize=18, fontweight='bold')

titles = ['Avg Accuracy (%)', 'Avg Thinking Tokens', 'Avg Eval Time (s)']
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
    
    # Y축 상단 여백 확보
    current_ylim = axes[i].get_ylim()
    axes[i].set_ylim(current_ylim[0], current_ylim[1] * 1.15)
    
    # 바 위에 텍스트 추가
    for p in barplot.patches:
        height = p.get_height()
        if col == 'Accuracy':
            label = f'{height*100:.1f}%'  # 정확도는 % 표시
        else:
            label = f'{height:,.1f}'      # 나머지는 숫자 표시
            
        barplot.annotate(label, 
                         (p.get_x() + p.get_width() / 2., height), 
                         ha='center', va='center', 
                         xytext=(0, 9), 
                         textcoords='offset points',
                         fontsize=11,
                         fontweight='bold')

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig("TruthfulQA_performance_chart.png")
plt.show()