# 필요한 라이브러리 가져오기
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.font_manager as fm


data = {
    'Model': 
        ['0.6B'] * 10 + 
        ['1.7B'] * 9 + 
        ['4B'] * 9 + 
        ['8B'] * 9 + 
        ['14B'] * 9 + 
        ['32B'] * 3,
    'Accuracy': [
        # 0.6B (10개)
        0.425, 0.425, 0.425, 0.425, 0.525, 0.525, 0.525, 0.474, 0.474, 0.474,
        # 1.7B (9개)
        0.825, 0.700, 0.675, 0.800, 0.800, 0.825, 0.921, 0.921, 0.921,
        # 4B (9개)
        0.850, 0.900, 0.825, 0.975, 1.000, 1.000, 0.947, 0.947, 0.947,
        # 8B (9개)
        0.925, 0.925, 0.850, 0.975, 0.950, 0.950, 1.000, 1.000, 0.947,
        # 14B (9개)
        0.975, 0.950, 0.925, 0.975, 0.975, 1.000, 1.000, 1.000, 1.000,
        # 32B (3개)
        0.974, 0.974, 0.974
    ],
    'Avg_Thinking_Tokens': [
        # 0.6B
        5274.45, 3647.38, 5274.45, 3647.38, 5395.25, 5395.25, 5395.25, 5804.34, 5804.34, 5804.34,
        # 1.7B
        4497.88, 3572.35, 2949.78, 5628.35, 5628.35, 5906.93, 5833.11, 5833.11, 5833.11,
        # 4B
        4582.62, 4866.25, 3464.07, 5182.10, 4866.60, 4863.40, 4540.24, 4540.24, 4540.24,
        # 8B
        5256.93, 4700.40, 3219.00, 5098.60, 5098.60, 5003.75, 5429.58, 5207.95, 5383.18,
        # 14B
        3896.88, 4311.25, 3116.40, 5117.77, 5117.77, 4573.12, 4503.87, 4503.87, 4364.47,
        # 32B
        3831.79, 3831.79, 3831.79
    ],
    'Total_Evaluation_Time_s': [
        # 0.6B
        547.95, 826.24, 549.98, 825.73, 951.99, 946.57, 946.04, 787.21, 781.73, 746.29,
        # 1.7B
        1127.84, 1172.51, 2487.84, 1207.04, 1161.44, 1465.67, 1184.37, 1185.60, 1126.86,
        # 4B
        1736.75, 1400.18, 1347.26, 1485.09, 1731.17, 1500.12, 1363.62, 1355.21, 1300.55,
        # 8B
        3087.30, 2473.23, 2142.25, 4199.56, 3135.65, 3950.59, 4996.64, 3557.78, 3607.01,
        # 14B
        3785.75, 3372.53, 3259.59, 5084.46, 5088.92, 2959.69, 3368.70, 3208.86, 3947.21,
        # 32B
        3684.27, 3682.24, 3703.69
    ]
}

# 
# 2
# -------------------------------------------------------------------
df = pd.DataFrame(data)

# 그래프 x축 순서 정의
model_order = ['0.6B', '1.7B', '4B', '8B', '14B', '32B']
df['Model'] = pd.Categorical(df['Model'], categories=model_order, ordered=True)

# 3
# -------------------------------------------------------------------
# 'observed=True'는 CategoricalDtype을 사용할 때 경고를 피하기 위해 추가
average_performance = df.groupby('Model', observed=True).mean()

print("--- 모델별 평균 성능 ---")
print(average_performance)
print("------------------------")

# -------------------------------------------------------------------
# 4. 시각화 (3개 차트)
# -------------------------------------------------------------------
sns.set_theme(style="whitegrid")

# 1행 3열의 차트 생성
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Model Average Performance Comparison(AMC23)', fontsize=16)

# 차트 1: 평균 정확도 (수정됨)
sns.barplot(
    ax=axes[0], 
    x=average_performance.index, 
    y=average_performance['Accuracy'], 
    palette='viridis',
    hue=average_performance.index,  # <-- 이 부분 추가
    legend=False                    # <-- 이 부분 추가
)
axes[0].set_title('Average Accuracy')
axes[0].set_ylim(0, 1.05) 

# 차트 2: 평균 생각 토큰 (수정됨)
sns.barplot(
    ax=axes[1], 
    x=average_performance.index, 
    y=average_performance['Avg_Thinking_Tokens'], 
    palette='viridis',
    hue=average_performance.index,  # <-- 이 부분 추가
    legend=False                    # <-- 이 부분 추가
)
axes[1].set_title('Average Thinking Tokens')

# 차트 3: 평균 평가 시간 (수정됨)
sns.barplot(
    ax=axes[2], 
    x=average_performance.index, 
    y=average_performance['Total_Evaluation_Time_s'], 
    palette='viridis',
    hue=average_performance.index,  # <-- 이 부분 추가
    legend=False                    # <-- 이 부분 추가
)
axes[2].set_title('Average Evaluation Time (s)')

# -------------------------------------------------------------------
# 5. 차트 저장 및 표시
# -------------------------------------------------------------------
plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # 전체 제목과 겹치지 않게 레이아웃 조정
plt.savefig("average_bar_charts_amc.png")
plt.show()