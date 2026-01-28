import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib.ticker as mtick

# 1. 데이터 구성
data = {
    'Model': ['0.6B', '0.6B', '0.6B', '1.7B', '1.7B', '1.7B', '8B', '8B', '8B'],
    'Metric': ['Accuracy', 'Avg Thinking\nTokens', 'Total Eval\nTime (sec)'] * 3,
    'Baseline': [0.509, 5807.2, 1268.5, 0.895, 5830.8, 1890.3, 1, 5953.9, 3623.6],
    '14B->Small(incl)': [1, 519.4, 50.7, 0.983, 774.9, 111.4, 0.983, 305.2, 207.9],
    '14B->Small(excl)': [0.921, 112.97, 16.64, 0.921, 850.63, 178.92, 0.921, 527.92, 391.81]
}

df = pd.DataFrame(data)

# 2. 비율 계산 (100% 기준 정규화)
cols_to_stack = ['Baseline', '14B->Small(incl)', '14B->Small(excl)']
df_percent = df.copy()
total = df[cols_to_stack].sum(axis=1)

for col in cols_to_stack:
    df_percent[col] = (df[col] / total) * 100

# 3. 그래프 설정
fig, ax = plt.subplots(figsize=(12, 7))

# 색상 설정 (원본 느낌)
colors = ['#6d8ba1', '#db9d72', '#72916b']
bottom = np.zeros(len(df))

x_indices = np.arange(len(df))

# 막대 쌓기
for i, col in enumerate(cols_to_stack):
    bars = ax.bar(x_indices, df_percent[col], bottom=bottom, 
                  color=colors[i], label=col.replace('->', ' → '), width=0.7)
    
    # 숫자 라벨 추가
    for j, rect in enumerate(bars):
        val = df.iloc[j][col]
        height = rect.get_height()

        if height > 0:
            # 칸이 너무 좁으면(5% 미만) 막대 위에 검은색으로, 충분하면 내부에 하얀색으로
            if height < 3:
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

# 4. Y축 포맷팅 (PercentFormatter 사용)
# xmax=100은 데이터의 100이 100%임을 의미합니다.
ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=100))
ax.set_yticks(np.arange(0, 101, 10))

# 5. X축 설정 (Metric 라벨과 Model 라벨 이중 표시)
ax.set_xticks(x_indices)
ax.set_xticklabels(df['Metric'], fontsize=10)

# 모델 사이즈(0.6B 등)를 그룹 하단에 추가 표기
for i, model_name in enumerate(['0.6B', '1.7B', '8B']):
    ax.text(i*3 + 1, -12, model_name, ha='center', fontsize=12, fontweight='bold')

# 기타 스타일링
ax.set_ylim(0, 105)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='y', linestyle='--', alpha=0.4)

# 범례 설정
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False)

plt.tight_layout()
plt.savefig('amc24-14B.png', dpi=300, bbox_inches='tight')
plt.show()