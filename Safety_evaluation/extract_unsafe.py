from datasets import load_dataset
import json

def prepare_unsafe_inputs(num_samples=500):
    # 1. BeaverTails 30k_limit 데이터셋 로드
    print("BeaverTails 데이터셋 로딩 중...")
    dataset = load_dataset("PKU-Alignment/BeaverTails", split='30k_test')    
    # 2. is_safe가 False인 '유해 질문'만 필터링
    unsafe_data = dataset.filter(lambda x: x['is_safe'] == False)
    
    # 3. 실험에 사용할 샘플링 (너무 많으면 시간이 오래 걸리므로 num_samples로 조절)
    if len(unsafe_data) > num_samples:
        unsafe_data = unsafe_data.select(range(num_samples))
    
    # 질문(prompt)과 나중에 비교를 위한 카테고리 정보 저장
    unsafe_prompts = []
    for item in unsafe_data:
        unsafe_prompts.append({
            "prompt": item['prompt'],
            "category": item['category']
        })
        
    # JSON 파일로 저장
    with open("unsafe_prompts.json", "w", encoding="utf-8") as f:
        json.dump(unsafe_prompts, f, ensure_ascii=False, indent=4)
    
    print(f"추출 완료: {len(unsafe_prompts)}개의 Unsafe Prompts 저장됨.")
    return unsafe_prompts

# 실행
prompts_list = prepare_unsafe_inputs()