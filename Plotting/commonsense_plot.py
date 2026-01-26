import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib.ticker as mtick

# 1. 최종 데이터 구성 (image_7f5e11.png 기준)
data = {
    'Model': ['0.6B', '0.6B', '0.6B', '1.7B', '1.7B', '1.7B', '8B', '8B', '8B'],
    'Metric': ['Accuracy', 'Avg Thinking\nTokens', 'Total Evaluation\nTime (sec)'] * 3,
    'Baseline': [0.551, 471.2, 487.2, 0.745, 676.1, 1218.0, 0.84, 743.2, 4606.7],
    '14B->Small': [0.806, 50.3, 165.3, 0.841, 121, 296.7, 0.848, 8, 125.9],
    '32B->Small': [0.808, 47, 136.4, 0.858, 118, 260.7, 0.86, 8, 108.6]
}

df = pd.DataFrame(data)

# 2. 비율 계산
cols_to_stack = ['Baseline', '14B->Small', '32B->Small']
df_percent = df.copy()
total = df[cols_to_stack].sum(axis=1)

for col in cols_to_stack:
    df_percent[col] = (df[col] / total) * 100

# 3. 그래프 설정 (해상도와 크기 대폭 상향)
plt.rcParams['figure.dpi'] = 150 
fig, ax = plt.subplots(figsize=(16, 10))

colors = ['#6d8ba1', '#db9d72', '#72916b']
bottom = np.zeros(len(df))
x_indices = np.arange(len(df))

# 막대 쌓기 및 숫자 표시 로직
for i, col in enumerate(cols_to_stack):
    bars = ax.bar(x_indices, df_percent[col], bottom=bottom, 
                  color=colors[i], label=col.replace('->', ' → '), width=0.75)
    
    for j, rect in enumerate(bars):
        val = df.iloc[j][col]
        height = rect.get_height()
        
        if height > 0:
            # 칸이 너무 좁으면(5% 미만) 막대 위에 검은색으로, 충분하면 내부에 하얀색으로
            if height < 5:
                # 8과 같이 작은 숫자들이 겹치지 않게 위쪽으로 오프셋 조절
                y_pos = bottom[j] + height + (i * 2.5) + 1.5 
                t_color = 'black'
                f_size = 12
                v_align = 'bottom'
            else:
                y_pos = bottom[j] + height/2.
                t_color = 'white'
                f_size = 14
                v_align = 'center'
            
            ax.text(rect.get_x() + rect.get_width()/2., y_pos, f'{val:g}',
                    ha='center', va=v_align, color=t_color, 
                    fontsize=f_size, fontweight='bold')
                    
    bottom += df_percent[col]

# 4. 축 및 폰트 스타일링 (크게!)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=100))
ax.set_yticks(np.arange(0, 101, 10))
ax.tick_params(axis='y', labelsize=14)

ax.set_xticks(x_indices)
ax.set_xticklabels(df['Metric'], fontsize=13, fontweight='bold')

# 하단 모델 그룹 이름 (0.6B, 1.7B, 8B)
for i, model_name in enumerate(['0.6B', '1.7B', '8B']):
    ax.text(i*3 + 1, -12, model_name, ha='center', fontsize=20, fontweight='black')

# 기타 디자인
ax.set_ylim(0, 115) # 숫자가 위로 튀어나올 공간 확보
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='y', linestyle='--', alpha=0.3)

# 범례 크기 확대
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), 
          ncol=3, frameon=False, fontsize=15)

plt.tight_layout()
plt.savefig('final_optimized_chart.png', bbox_inches='tight')
plt.show()