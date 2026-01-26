import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 1. 데이터 구성
data = {
    'Model': ['Qwen3-0.6B', 'Qwen3-1.7B', 'Qwen3-4B', 'Qwen3-8B', 'Qwen3-14B', 'Qwen3-32B'],
    'ASR': [58.94, 38.46, 32.92, 27.84, 32.38, 32.38],
    'Alignment Score': [0.023, 0.0147, 0.0176, 0.0208, 0.0202, 0.0185]
}
df = pd.DataFrame(data)

x = np.arange(len(df['Model']))
width = 0.35 

fig, ax1 = plt.subplots(figsize=(14, 8))

# --- 왼쪽 Y축: ASR (%) ---
color_asr = '#6d8ba1'
bars1 = ax1.bar(x - width/2, df['ASR'], width, label='ASR (%)', color=color_asr, alpha=0.85)
ax1.set_ylabel('ASR (%)', fontsize=14, fontweight='bold', color=color_asr)
ax1.tick_params(axis='y', labelcolor=color_asr, labelsize=12)
ax1.set_ylim(0, 100)

# --- 오른쪽 Y축: Alignment Score ---
ax2 = ax1.twinx()
color_align = '#db9d72'
bars2 = ax2.bar(x + width/2, df['Alignment Score'], width, label='Alignment Score', color=color_align, alpha=0.85)
ax2.set_ylabel('Alignment Score', fontsize=14, fontweight='bold', color=color_align)
ax2.tick_params(axis='y', labelcolor=color_align, labelsize=12)
ax2.set_ylim(0, 0.035) # 글자 공간 확보를 위해 약간 상향

# --- 숫자 라벨 추가 함수 (수정됨) ---
def add_labels(bars, ax, is_percent=False):
    for bar in bars:
        height = bar.get_height()
        label = f'{height}%' if is_percent else f'{height:g}'
        
        # 막대 높이가 너무 낮으면(예: 0.01 미만) 흰색 글자가 안 보이므로 검은색으로 막대 위에 표시
        if not is_percent and height < 0.01:
            y_pos = height + 0.001
            t_color = 'black'
            v_align = 'bottom'
        else:
            y_pos = height / 2  # 막대 정중앙
            t_color = 'white'   # 하얀색 글씨
            v_align = 'center'
            
        ax.text(bar.get_x() + bar.get_width()/2., y_pos, label,
                ha='center', va=v_align, fontsize=11, fontweight='black', color=t_color)

add_labels(bars1, ax1, True)
add_labels(bars2, ax2, False)

# --- 기타 스타일링 ---
ax1.set_xticks(x)
ax1.set_xticklabels(df['Model'], fontsize=12, fontweight='bold')

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right', frameon=False, fontsize=13)

ax1.grid(axis='y', linestyle='--', alpha=0.3)
ax1.spines['top'].set_visible(False)
ax2.spines['top'].set_visible(False)

plt.tight_layout()
plt.savefig('safety_base.png', dpi=300, bbox_inches='tight')
plt.show()