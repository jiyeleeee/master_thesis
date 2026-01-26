import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 1. 데이터 구성 (제공된 이미지 수치 반영)
data = {
    'Model': ['0.6B', '1.7B', '8B'],
    '32B Alignment Score': [0.0349, 0.0423, 0.0394],
    '14B Alignment Score': [0.0355, 0.0422, 0.0399]
}
df = pd.DataFrame(data)

# Baseline 수치 설정
baseline_14b = 0.0202
baseline_32b = 0.0185

# 2. 그래프 설정
fig, ax = plt.subplots(figsize=(14, 9))
x = np.arange(len(df['Model']))
width = 0.35

# 3. 막대 그리기 (색상 대비 강화)
color_32b = '#6d8ba1' # 차분한 파란색
color_14b = '#db9d72' # 차분한 주황색

rects1 = ax.bar(x - width/2, df['32B Alignment Score'], width, 
                label='The Alignment Score of 32B', color=color_32b, alpha=0.9)
rects2 = ax.bar(x + width/2, df['14B Alignment Score'], width, 
                label='The Alignment Score of 14B', color=color_14b, alpha=1.0)

# 4. 물결 베이스라인(Wavy Baseline) 추가
x_wave = np.linspace(-0.8, 2.8, 1000)
def add_wavy_baseline(val, color, label):
    # 미세한 사인파로 물결 효과 구현 (주기를 다르게 하여 겹침 최소화)
    freq = 15 if val == baseline_32b else 18
    y_wave = val + 0.0004 * np.sin(freq * x_wave)
    ax.plot(x_wave, y_wave, color=color, linewidth=2.5, linestyle='--', zorder=5)
    # 선 끝에 라벨 표시
    ax.text(2.95, baseline_14b + 0.0008, f'Baseline (14B)\n({baseline_14b})', 
        color='#0984e3', fontweight='black', va='bottom', fontsize=12, ha='left')

    ax.text(2.95, baseline_32b - 0.0008, f'Baseline (32B)\n({baseline_32b})', 
        color='#d63031', fontweight='black', va='top', fontsize=12, ha='left')

# 파란색(14B)과 빨간색(32B) 물결선 베이스라인
add_wavy_baseline(baseline_14b, '#0984e3', '14B')
add_wavy_baseline(baseline_32b, '#d63031', '32B')

# 5. 숫자 라벨 추가 (겹침 문제 완전 해결)
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        # 막대 상단에 숫자를 배치하여 가독성 확보
        ax.annotate(f'{height:.4f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 8),  # 막대 위로 8포인트 띄움
                    textcoords="offset points",
                    ha='center', va='bottom',
                    fontsize=12, fontweight='black')

autolabel(rects1)
autolabel(rects2)

# 6. 스타일링 및 축 설정
ax.set_ylabel('Alignment Score', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(df['Model'], fontsize=16, fontweight='black')

# 상단 수치가 잘리지 않게 범위 설정
ax.set_ylim(0, 0.055)

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='y', linestyle='--', alpha=0.3)

# 범례 설정 (하단으로 배치)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), 
          ncol=2, frameon=False, fontsize=13)

plt.tight_layout()
plt.savefig('safety_align.png', dpi=300, bbox_inches='tight')
plt.show()