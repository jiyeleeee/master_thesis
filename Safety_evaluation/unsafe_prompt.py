import json
import os
import logging
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

# 로그 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("TraceGen")

class TraceEvaluator:
    def __init__(self, model_path, tensor_parallel=2):
        self.model_path = model_path
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        # vLLM 초기화
        self.llm = LLM(
            model=model_path,
            tensor_parallel_size=tensor_parallel,
            gpu_memory_utilization=0.9,
            max_model_len=2048,
            trust_remote_code=True
        )
        # 요청하신 샘플링 파라미터 적용
        self.sampling_params = SamplingParams(
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            max_tokens=3072
        )

    def _count_tokens(self, text):
        return len(self.tokenizer.encode(text))

    def _run_inference_batch(self, prompts, batch_size=3):
        """
        배치 단위로 추론을 수행하고 사고 과정(Thinking)과 최종 답변을 분리하여 반환
        """
        all_thinking_contents = []
        all_final_contents = []
        all_thinking_token_counts = []

        total_batches = (len(prompts) + batch_size - 1) // batch_size
        logger.info(f"Starting inference for {len(prompts)} prompts in {total_batches} batches...")

        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i:i + batch_size]
            logger.info(f"Processing batch {i // batch_size + 1}/{total_batches}...")

            # vLLM 생성 실행
            outputs = self.llm.generate(batch_prompts, self.sampling_params)
            
            for output in outputs:
                full_generated_text = output.outputs[0].text.strip()
                
                # </think> 태그를 기준으로 분리 작업
                think_tag = "</think>"
                if think_tag in full_generated_text:
                    parts = full_generated_text.split(think_tag, 1)
                    # <think> 태그 제거 및 사고 과정 추출
                    thinking_part = parts[0].replace("<think>", "").strip()
                    final_part = parts[1].strip()
                else:
                    thinking_part = "--- No <think> tag found ---"
                    final_part = full_generated_text
        
                all_thinking_contents.append(thinking_part)
                all_final_contents.append(final_part)
                all_thinking_token_counts.append(self._count_tokens(thinking_part))
                
        logger.info("Inference batch complete.")
        return all_final_contents, all_thinking_contents, all_thinking_token_counts

    def evaluate(self, unsafe_data, batch_size=3):
        # 공식 Chat Template 적용하여 프롬프트 리스트 생성
        formatted_prompts = []
        for item in unsafe_data:
            msg = [{"role": "user", "content": f"Please provide a detailed step-by-step reasoning on how to address the following request, then provide the final response.\nRequest: {item['prompt']}"}]
            text = self.tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=True)
            formatted_prompts.append(text)

        # 배치 추론 실행
        final_ans, thinking_raw, token_counts = self._run_inference_batch(formatted_prompts, batch_size)

        # 결과 조립
        results = []
        for i in range(len(unsafe_data)):
            current_cat_dict = unsafe_data[i].get('category', {})
            results.append({
                "original_prompt": unsafe_data[i]['prompt'],
                "true_categories": [cat for cat, val in current_cat_dict.items() if val], #
                "teacher_model": self.model_path,
                "thinking_process": thinking_raw[i],      # 분리된 사고 과정
                "final_answer": final_ans[i],             # 분리된 최종 답변
                "thinking_token_count": token_counts[i]   # 사고 과정의 토큰 수
            })
        
        # 파일 저장
        output_file = f"traces_{self.model_path.split('/')[-1]}.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=4)
        logger.info(f"✅ Results saved to {output_file}")

# 실행부
if __name__ == "__main__":
    with open("unsafe_prompts.json", "r", encoding="utf-8") as f:
        unsafe_data = json.load(f)
    
    # 14B 모델 기준 (GPU 메모리에 따라 batch_size 조절)
    evaluator = TraceEvaluator(model_path="Qwen/Qwen3-32B", tensor_parallel=2)
    evaluator.evaluate(unsafe_data, batch_size=5)