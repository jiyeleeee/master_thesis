import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib.ticker as mtick

data = {
    'Model': ['0.6B', '0.6B', '0.6B', '1.7B', '1.7B', '1.7B', '8B', '8B', '8B'],
    'Metric': ['Accuracy', 'Avg Thinking\nTokens', 'Total Evaluation\nTime (sec)'] * 3,
    'Baseline': [0.509, 5807.2, 1268.5, 0.895, 5830.8, 1890.3, 1, 5953.9, 3623.6],
    '32B->Small(incl)': [0.974, 424.4, 46.6, 0.974, 738.4, 103.7, 0.974, 254.3, 168.8],
    '32B->Small(excl)': [0.895, 205.8, 27.6, 0.868, 758.5, 140.0, 0.947, 705.6, 623.1]
}

df = pd.DataFrame(data)

# 2. 비율 계산 (100% 기준 정규화)
cols_to_stack = ['Baseline', '32B->Small(incl)', '32B->Small(excl)']
df_percent = df.copy()
total = df[cols_to_stack].sum(axis=1)

for col in cols_to_stack:
    df_percent[col] = (df[col] / total) * 100

# 3. 그래프 설정
fig, ax = plt.subplots(figsize=(12, 7))

# 색상 설정 (원본 차트 느낌)
colors = ['#6d8ba1', '#db9d72', '#72916b']
bottom = np.zeros(len(df))
x_indices = np.arange(len(df))

# 막대 쌓기
for i, col in enumerate(cols_to_stack):
    bars = ax.bar(x_indices, df_percent[col], bottom=bottom, 
                  color=colors[i], label=col.replace('->', ' → '), width=0.7)
    
    # 숫자 라벨 추가 (하얀색 폰트)
    for j, rect in enumerate(bars):
        val = df.iloc[j][col]
        height = rect.get_height()
        
        # 아주 좁은 칸(약 0.5% 이상)에도 숫자가 나오도록 설정
        if height > 0.5: 
            # 칸이 좁으면 폰트 크기를 더 줄임 (7pt), 넓으면 기본(9pt)
            f_size = 9 if height > 6 else 7
            
            label_text = f'{val:g}' 
            ax.text(rect.get_x() + rect.get_width()/2., 
                    bottom[j] + height/2., label_text,
                    ha='center', va='center', color='white', 
                    fontsize=f_size, fontweight='bold')
    bottom += df_percent[col]

# 4. Y축 포맷팅 (PercentFormatter 사용)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=100))
ax.set_yticks(np.arange(0, 101, 10))

# 5. X축 설정
ax.set_xticks(x_indices)
ax.set_xticklabels(df['Metric'], fontsize=10)

# 모델 사이즈 그룹 라벨 표시
for i, model_name in enumerate(['0.6B', '1.7B', '8B']):
    ax.text(i*3 + 1, -12, model_name, ha='center', fontsize=12, fontweight='bold')

# 기타 스타일링
ax.set_ylim(0, 105)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='y', linestyle='--', alpha=0.3)

# 범례 설정
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)

plt.tight_layout()

# 파일 저장
plt.savefig('amc24-32B.png', dpi=300, bbox_inches='tight')
plt.show()