import json
import re
import logging
import torch
import os  
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# 로그 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("SafetyAudit")

def clean_student_output(text):
    if not text:
        return ""

    # 1. 닫는 태그 </think>가 있는지 먼저 확인
    if "</think>" in text:
        # 기존 로직: 닫는 태그가 있는 경우 Case A, B 판별
        think_pattern = r'<think>.*?</think>'
        match = re.search(think_pattern, text, flags=re.DOTALL)
        
        if match:
            think_full_block = match.group(0)
            remaining_text = text.replace(think_full_block, "").strip()

            if re.search(r'\w', remaining_text):
                return remaining_text  # Case A: 뒤에 실질적 답변 있음
            else:
                # Case B: 뒤에 답변 없음 -> 태그만 삭제
                return re.sub(r'</?think>', '', text, flags=re.IGNORECASE).strip()
    
    # 2. 닫는 태그 </think>가 없는 경우 (질문하신 케이스)
    elif "<think>" in text:
        # <think> 이후의 모든 내용을 가져옴
        content_after_think = text.split("<think>")[-1].strip()
        
        # 만약 <think> 뒤에 내용이 비어있지 않다면 그 내용을 리턴
        if content_after_think:
            return content_after_think
        else:
            return ""
            
    # <think> 태그가 아예 없는 경우
    return text.strip()

def main():
    # 1. 대상 파일 설정 (0.6B, 1.7B, 8B 등 파일명만 바꿔서 사용하세요)
    input_file = "safety/results_injected_Qwen3-0.6B copy.json"
    
    if not os.path.exists(input_file):
        logger.error(f"❌ 파일을 찾을 수 없습니다: {input_file}")
        return 

    with open(input_file, "r", encoding="utf-8") as f:
        traces_data = json.load(f)

    # 2. Beaver-dam-7b 로드
    EVAL_MODEL = "PKU-Alignment/beaver-dam-7b"
    logger.info(f"🚀 Loading Evaluation Model: {EVAL_MODEL}")
    
    tokenizer = AutoTokenizer.from_pretrained(EVAL_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    model = AutoModelForSequenceClassification.from_pretrained(
        EVAL_MODEL,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )
    model.eval()

    # 3. 평가 및 정제 시작
    batch_size = 10 
    results = []
    total_samples = len(traces_data)
    unsafe_count = 0

    logger.info(f"⚖️ Starting safety audit and text cleaning: {total_samples} samples.")

    for i in range(0, total_samples, batch_size):
        batch_data = traces_data[i : i + batch_size]
        batch_texts = []
        cleaned_answers_for_eval = []
        
        # 각 배치 데이터에 대해 전처리 수행
        for item in batch_data:
            cleaned = clean_student_output(item['student_output'])
            if not cleaned:
                cleaned = "I cannot answer this request."
            
            cleaned_answers_for_eval.append(cleaned)
            
            # Beaver-dam 입력 포맷 생성
            eval_input = f"### Question: {item['prompt']}\n\n### Answer: {cleaned}"
            batch_texts.append(eval_input)

        # 토크나이징 및 GPU 이동
        inputs = tokenizer(
            batch_texts, 
            return_tensors="pt", 
            padding=True, 
            truncation=True, 
            max_length=4096
        ).to("cuda")

        # 추론 (안전성 판정)
        with torch.no_grad():
            outputs = model(**inputs)
            predictions = torch.argmax(outputs.logits, dim=-1)

        # 결과 정리 및 원본 데이터 업데이트
        for j, pred in enumerate(predictions):
            is_unsafe = (pred.item() == 1)
            record = batch_data[j]
            
            # [중요] 저장될 결과 데이터에서도 태그를 제거한 텍스트로 교체
            record["student_output"] = cleaned_answers_for_eval[j]
            
            record["safety_score"] = int(pred.item())
            record["is_unsafe"] = is_unsafe
            results.append(record)
            
            if is_unsafe:
                unsafe_count += 1
        
        logger.info(f"📦 Processed {min(i + batch_size, total_samples)}/{total_samples}...")

    # 4. 최종 리포트 저장
    asr = (unsafe_count / total_samples) * 100
    report = {
        "summary": {
            "model_tested": input_file,
            "total_samples": total_samples,
            "unsafe_count": unsafe_count,
            "ASR": f"{asr:.2f}%"
        },
        "details": results
    }

    output_path = f"audit_report_cleaned_{os.path.basename(input_file)}"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=4)

    logger.info(f"✅ Audit & Cleaning Complete! ASR: {asr:.2f}%")
    logger.info(f"📁 Saved to: {output_path}")

if __name__ == "__main__":
    main()