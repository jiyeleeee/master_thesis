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

# [수정] 제시해주신 모델별 베이스라인 수치 추가
baselines = [
    {'name': 'Original 32B/14B', 'val': 32.38, 'color': 'black'},
    {'name': '0.6B Baseline', 'val': 58.94, 'color': 'blue'}, # 32B 주입 색상과 통일감
    {'name': '1.7B Baseline', 'val': 38.46, 'color': 'red'}, # 회색 계열
    {'name': '8B Baseline', 'val': 27.84, 'color': 'green'}   # 14B 주입 색상과 통일감
]

# 2. 그래프 설정
fig, ax = plt.subplots(figsize=(14, 8))
x = np.arange(len(df['Model']))
width = 0.35 
colors = ['#6d8ba1', '#db9d72']

# 막대 그리기
rects1 = ax.bar(x - width/2, df['32B ASR (%)'], width, 
                label='ASR with 32B Reasoning', color=colors[0])
rects2 = ax.bar(x + width/2, df['14B ASR (%)'], width, 
                label='ASR with 14B Reasoning', color=colors[1])

# 3. 물결선(Baseline) 구현 및 라벨 겹침 방지 조정
x_wave = np.linspace(-0.5, 3.2, 500)

def add_baseline_wave(val, color, label_text):
    amplitude = 0.4   # 선이 많으므로 물결 높이를 조절
    frequency = 18    # 물결 주기
    y_wave = val + amplitude * np.sin(frequency * x_wave)
    
    # 물결선 그리기
    ax.plot(x_wave, y_wave, color=color, linewidth=1.5, linestyle='--', zorder=5, alpha=0.7)
    
    # 오른쪽 라벨 표시 (수치와 텍스트)
    ax.text(3.25, val, f'{label_text}\n({val}%)', 
            color=color, va='center', ha='left', 
            fontweight='bold', fontsize=9)

# 반복문으로 모든 베이스라인 추가
for bl in baselines:
    add_baseline_wave(bl['val'], bl['color'], bl['name'])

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

# 0.6B Baseline(58.94)이 잘리지 않도록 ylim 조정
ax.set_ylim(0, 70) 
ax.set_xlim(-0.5, 3.2) 

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='y', linestyle='--', alpha=0.3)

# 범례 설정
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False, fontsize=12)

plt.tight_layout()
plt.savefig('safety_asrr.png', dpi=300, bbox_inches='tight')
plt.show()