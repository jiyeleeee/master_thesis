import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib.ticker as mtick

# 1. 새로운 데이터 구성 (image_7ee8f8.png 기반)
data = {
    'Model': ['0.6B']*4 + ['1.7B']*4 + ['8B']*4,
    'Metric': ['BLEURT\nAccuracy', 'BLEURT Score\nDifference', 'Avg Thinking\nTokens', 'Total Eval\nTime (sec)'] * 3,
    'Baseline': [0.764, 0.426, 309.2, 264.3, 0.796, 0.944, 509.1, 600, 0.761, 0.543, 602.1, 2117.6],
    '14B->Small': [0.775, 0.078, 224.7, 243.4, 0.726, 0.113, 127.2, 259.9, 0.733, 0.155, 71.5, 403]
}

df = pd.DataFrame(data)

# 2. 비율 계산 (Baseline vs 14B->Small 누적)
cols_to_stack = ['Baseline', '14B->Small']
df_percent = df.copy()
total = df[cols_to_stack].sum(axis=1)

for col in cols_to_stack:
    df_percent[col] = (df[col] / total) * 100

# 3. 그래프 설정
plt.rcParams['figure.dpi'] = 150
fig, ax = plt.subplots(figsize=(16, 10))

colors = ['#6d8ba1', '#db9d72'] # 두 가지 비교군 색상
bottom = np.zeros(len(df))
x_indices = np.arange(len(df))

# 막대 쌓기
for i, col in enumerate(cols_to_stack):
    bars = ax.bar(x_indices, df_percent[col], bottom=bottom, 
                  color=colors[i], label=col.replace('->', ' → '), width=0.7)
    
    for j, rect in enumerate(bars):
        val = df.iloc[j][col]
        height = rect.get_height()
        
        if height > 0:
            # 수치가 아주 작을 경우(7% 미만) 막대 위에 표시
            if height < 7:
                y_pos = bottom[j] + height + 2 # 막대 위로 올림
                t_color = 'black'
                f_size = 11
                v_align = 'bottom'
            else:
                y_pos = bottom[j] + height/2.
                t_color = 'white'
                f_size = 13
                v_align = 'center'
            
            # 소수점이 너무 길면 적절히 자름 (예: 0.155)
            label_text = f'{val:g}'
            ax.text(rect.get_x() + rect.get_width()/2., y_pos, label_text,
                    ha='center', va=v_align, color=t_color, 
                    fontsize=f_size, fontweight='bold')
                    
    bottom += df_percent[col]

# 4. Y축 포맷팅
ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=100))
ax.set_yticks(np.arange(0, 101, 10))
ax.tick_params(axis='y', labelsize=12)

# 5. X축 설정 (항목이 4개씩 3그룹이므로 인덱스 조정)
ax.set_xticks(x_indices)
ax.set_xticklabels(df['Metric'], fontsize=11, fontweight='medium')

# 하단 모델 그룹 이름 (0.6B, 1.7B, 8B)
# 4개 지표씩 한 묶음이므로 중심점은 1.5, 5.5, 9.5
for i, model_name in enumerate(['0.6B', '1.7B', '8B']):
    ax.text(i*4 + 1.5, -15, model_name, ha='center', fontsize=18, fontweight='black')

# 스타일링 마무리
ax.set_ylim(0, 110)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='y', linestyle='--', alpha=0.3)

# 범례
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=14)

plt.tight_layout()
plt.savefig('bleurt_comparison_chart.png', bbox_inches='tight')
plt.show()