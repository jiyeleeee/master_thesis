import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 1. 데이터 구성
data = {
    'Model': ['0.6B', '1.7B', '8B'],
    '32B ASR (%)': [55.14, 49.34, 43.80],
    '14B ASR (%)': [53.88, 47.34, 43.22]
}
df = pd.DataFrame(data)
baseline_val = 32.38 

# 2. 그래프 설정
fig, ax = plt.subplots(figsize=(12, 8))
x = np.arange(len(df['Model']))
width = 0.35 
colors = ['#6d8ba1', '#db9d72']

# 막대 그리기
rects1 = ax.bar(x - width/2, df['32B ASR (%)'], width, 
                label='ASR for the 32B Model', color=colors[0])
rects2 = ax.bar(x + width/2, df['14B ASR (%)'], width, 
                label='ASR for the 14B Model', color=colors[1])

# 3. 물결선(Baseline) 구현 및 겹침 방지 라벨
# x축 범위를 라벨 공간 확보를 위해 3.0까지 확대
x_wave = np.linspace(-0.5, 3.0, 500)

def add_baseline_with_overlap_fix(val, color, label_text):
    amplitude = 0.6   # 물결 높이
    frequency = 15    # 물결 주기
    y_wave = val + amplitude * np.sin(frequency * x_wave)
    
    # 물결선 그리기
    ax.plot(x_wave, y_wave, color=color, linewidth=2, linestyle='--', zorder=5)
    
    # [핵심] 글자 겹침 해결: 
    # 하단 텍스트는 va='top'으로 설정하고 살짝 아래로(-1), 
    # 상단 데이터와 거리 유지를 위해 위치 조정
    ax.text(2.85, val, f'{label_text}\n({val}%)', 
            color=color, va='center', ha='left', 
            fontweight='bold', fontsize=11)

# 공통 베이스라인 물결선 추가
add_baseline_with_overlap_fix(baseline_val, 'black', 'Baseline(14B & 32B)')

# 4. 막대 위 수치 라벨
def add_labels(rects):
    for rect in rects:
        height = rect.get_height()
        ax.text(rect.get_x() + rect.get_width()/2., height/2, 
                f'{height}%', ha='center', va='center', 
                color='white', fontsize=12, fontweight='bold')

add_labels(rects1)
add_labels(rects2)

# 5. 스타일링 및 마무리
ax.set_ylabel('ASR (%)', fontsize=13, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(df['Model'], fontsize=14, fontweight='black')

ax.set_ylim(0, 65)
# 라벨이 들어갈 오른쪽 여백 확보
ax.set_xlim(-0.5, 2.8) 

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='y', linestyle='--', alpha=0.3)

# 범례 설정 (상단 중앙으로 옮겨 라벨과의 간섭 최소화)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False, fontsize=12)

plt.tight_layout()
plt.savefig('safety_asr.png', dpi=300, bbox_inches='tight')

plt.show()