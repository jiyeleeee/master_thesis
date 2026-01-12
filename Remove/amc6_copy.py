import os
import re
import json
import time
from typing import List, Dict, Tuple, Optional
from vllm import LLM, SamplingParams
from datasets import load_dataset
from datetime import datetime
from transformers import AutoTokenizer
import logging

# Configure logging to show progress
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class AMC23Evaluator:
    
    def __init__(self, model_name: str = "Qwen/Qwen3-1.7B"):
        """Initializes the evaluator with a specified vLLM model."""
        logger.info(f"Loading model: {model_name}")
        self.model_name = model_name
        
        self.llm = LLM(
            model=model_name,
            tensor_parallel_size=1,
            gpu_memory_utilization=0.9,
            max_model_len=16384,
            trust_remote_code=True,
            dtype="auto"
        )
        
        self.hf_tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        self.sampling_params = SamplingParams(
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            max_tokens=16384,
            stop=["</s>","<|im_end|>", "<|endoftext|>", "(END)", "\\[END\\]", "**END**", "[END]"]
        )
        logger.info("Model and tokenizer initialization complete!")

    # ... [ _count_tokens, _is_completely_wrapped_by_text, _math_answer_cleaning, _calculate_numbers, _is_equal_after_calculation, _extract_answer_from_text, _is_correct, save_results 등 다른 헬퍼 함수들은 변경 없이 그대로 유지 ] ...
    def _count_tokens(self, text: str) -> int:
        if not text: return 0
        return len(self.hf_tokenizer.encode(text))

    def _is_completely_wrapped_by_text(self, input_string: str) -> Optional[str]:
        pattern = r'^\\text{(.*)}$'
        match = re.match(pattern, input_string)
        if match:
            extracted_content = match.group(1).replace("(", "").replace(")", "").replace(",", "")
            return extracted_content
        return None

    def _math_answer_cleaning(self, answer: str) -> str:
        extracted_content = self._is_completely_wrapped_by_text(answer)
        answer = extracted_content if extracted_content else answer
        answer = answer.replace(",\\!", "").replace("{,}", "").replace("\\$", "")
        answer = answer.replace("dfrac{", "frac{").replace("tfrac{", "frac{")
        answer = answer.replace("^\\circ", "").replace("^{\\circ}", "")
        answer = answer.replace("\\quad", "")
        answer = re.sub(r'\\,\\text\{.*?\}', '', answer)
        answer = re.sub(r'\\text\{.*?\}', '', answer)
        answer = re.sub(r'(\s\^\{-\d+\})', '', answer)
        answer = answer.replace(" ", "").replace("\n", "").replace("\\n", "")
        answer = re.sub(r'([+-]?\d*\.?\d+)[\\]times10\^{([+-]?\d+)}', r'\1e\2', answer)
        answer = re.sub(r'([+-]?\d*\.?\d+)[\\]times10\^([+-]?\d+)', r'\1e\2', answer)
        answer = re.sub(r'(\d+)\^{(\d+)}', r'\1^\2', answer)
        answer = re.sub(r"10\^\{(-?\d+)\}", r"1e\1", answer)
        answer = answer.replace(",", "").lower()
        if answer.endswith("\\"): answer = answer[:-1]
        func_pattern = r'^[a-zA-Z_]\w*\([a-zA-Z_]\w*\)$'
        if "=" in answer and (re.match(func_pattern, answer.split("=")[0]) or len(answer.split("=")[0]) <= 3):
            answer = answer.split("=", 1)[1]
        return answer

    def _calculate_numbers(self, input_string: str) -> Optional[float]:
        if not isinstance(input_string, str): return None
        evaluable_string = re.sub(r'\\frac{(.*?)}{(.*?)}', r'(\1/\2)', input_string)
        try:
            if not re.match(r'^[\d\s\(\)\/\.\+\-\*eE]+$', evaluable_string): return None
            result = eval(evaluable_string)
            return float(result)
        except Exception: return None

    def _is_equal_after_calculation(self, extracted_answer: str, gold: str) -> bool:
        gold_result = self._calculate_numbers(gold)
        extracted_answer_result = self._calculate_numbers(extracted_answer)
        if gold_result is not None and extracted_answer_result is not None:
            return abs(gold_result - extracted_answer_result) < 1e-6
        return False

    def _extract_answer_from_text(self, final_content: str, thinking_content: str) -> str:
        full_text = thinking_content + "\n" + final_content
        match = re.search(r"Final Answer:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", full_text)
        if match: return match.group(1).strip()
        patterns_to_try = [
            r"\\boxed\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}", r"\*\*(.*?)\*\*",
            r"\\\[\n(.*?)\n\\\]", r'is \\\((.*?)\\\)', r"\\\[\\n(.*?)\\n\\\]"
        ]
        for pattern in patterns_to_try:
            match = re.search(pattern, full_text, re.DOTALL)
            if match: return match.group(1).strip()
        numerical_fallback = re.findall(r'[-+]?\d*\.?\d+', full_text)
        if numerical_fallback: return numerical_fallback[-1].strip()
        return ""

    def _is_correct(self, pred: str, gold: str) -> bool:
        cleaned_pred = self._math_answer_cleaning(pred)
        cleaned_gold = self._math_answer_cleaning(gold)
        if cleaned_pred == cleaned_gold: return True
        if self._is_equal_after_calculation(cleaned_pred, cleaned_gold): return True
        return False
    
    def save_results(self, results: Dict, filename: str):
        output_dir = "evaluation_results_amc23_3"
        os.makedirs(output_dir, exist_ok=True)
        filepath = os.path.join(output_dir, filename)
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            logger.info(f"Results successfully saved to {filepath}")
        except IOError as e:
            logger.error(f"Failed to save results to {filepath}: {e}")

    # 요청하신 수동 배치 처리(_run_inference_batch)와 2차 재실행 로직을 결합한 evaluate 함수
    def evaluate(self, max_samples: int = None, batch_size: int = 16):
        """Main method to run the entire evaluation pipeline with two-pass regeneration."""
        logger.info("Starting AMC23 Accuracy Evaluation")
        logger.info("="*50)

        # --- 데이터셋 로드 및 프롬프트 준비 ---
        try:
            dataset = load_dataset("zwhe99/amc23", split="test")
        except Exception as e:
            logger.error(f"Failed to load dataset 'zwhe99/amc23': {e}")
            return {}

        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))

        prompts = []
        example_metadata = []
        system_prompt = (
            "You are a math expert. Solve the following math problem. "
            "First, provide your step-by-step reasoning within <think> and </think> tags using this 2-step structure:\n"
            "- Briefly describe your approach.\n"
            "- Provide the detailed, step-by-step calculation.\n\n"
            "After the </think> tag, state the final numerical answer with 'Final Answer:'."
        )
        
        for idx, example in enumerate(dataset):
            question = example['question']
            messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": f"Problem: {question}"}]
            final_prompt = self.hf_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            prompts.append(final_prompt)
            example_metadata.append({'id': example.get('id', str(idx)), 'question': question, 'correct_answer': str(example['answer']).strip()})
        
        start_time = time.time()
        
        # === 1. First Pass: 초기 결과 생성 ===
        logger.info(f"--- Starting First Pass for {len(prompts)} samples ---")
        
        # _run_inference_batch 함수를 호출하여 수동 배치 처리
        def _run_pass(prompts_to_run: List[str], current_batch_size: int) -> List[Dict]:
            pass_results = []
            total_batches = (len(prompts_to_run) + current_batch_size - 1) // current_batch_size
            logger.info(f"Processing {len(prompts_to_run)} prompts in {total_batches} batches...")

            for i in range(0, len(prompts_to_run), current_batch_size):
                batch_prompts = prompts_to_run[i:i+current_batch_size]
                logger.info(f"  Processing batch {i//current_batch_size + 1}/{total_batches}...")
                
                outputs = self.llm.generate(batch_prompts, self.sampling_params)
                
                for output in outputs:
                    full_text = output.outputs[0].text.strip()
                    think_tag = "</think>"
                    if think_tag in full_text:
                        parts = full_text.split(think_tag, 1)
                        thinking_part = parts[0].replace("<think>", "").strip()
                        final_part = parts[1].strip()
                    else:
                        thinking_part = "--- No <think> tag found ---"
                        final_part = full_text
                    
                    pass_results.append({
                        "thinking_content": thinking_part,
                        "final_content": final_part,
                        "thinking_tokens": self._count_tokens(thinking_part),
                    })
            return pass_results

        all_results_data = _run_pass(prompts, batch_size)

        # === 2. 실패 샘플 식별 ===
        failed_samples = []
        for i, result_data in enumerate(all_results_data):
            if result_data['thinking_content'] == "--- No <think> tag found ---":
                failed_samples.append({'index': i, 'prompt': prompts[i]})
        
        # === 3. Second Pass: 실패 샘플 재실행 ===
        if failed_samples:
            logger.info(f"--- Found {len(failed_samples)} samples to regenerate. Starting Second Pass... ---")
            prompts_to_regenerate = [item['prompt'] for item in failed_samples]
            
            # 실패한 샘플에 대해서만 다시 수동 배치 처리
            regenerated_results = _run_pass(prompts_to_regenerate, batch_size)

            # === 4. 결과 통합 ===
            for i, regen_result in enumerate(regenerated_results):
                original_index = failed_samples[i]['index']
                logger.info(f"Updating result for original index: {original_index}")
                all_results_data[original_index] = regen_result
        else:
            logger.info("First pass successful. No regeneration needed.")

        end_time = time.time()
        
        # === 5. 최종 계산 및 저장 ===
        total_correct = 0
        detailed_results = []
        total_thinking_tokens = 0

        for i, result_data in enumerate(all_results_data):
            metadata = example_metadata[i]
            predicted_answer = self._extract_answer_from_text(result_data['final_content'], result_data['thinking_content'])
            is_correct_flag = self._is_correct(predicted_answer, metadata['correct_answer'])
            if is_correct_flag: total_correct += 1
            total_thinking_tokens += result_data['thinking_tokens']

            detailed_results.append({
                'id': metadata['id'], 'question': metadata['question'], 'correct_answer': metadata['correct_answer'],
                'predicted_answer': predicted_answer, 'thinking_content': result_data['thinking_content'],
                'final_content': result_data['final_content'], 'thinking_tokens': result_data['thinking_tokens'],
                'is_correct': is_correct_flag
            })

        num_samples = len(dataset)
        accuracy = total_correct / num_samples if num_samples > 0 else 0
        avg_thinking_tokens = total_thinking_tokens / num_samples if num_samples > 0 else 0
        
        logger.info("AMC23 Accuracy Evaluation Complete.")
        logger.info(f"   Accuracy: {accuracy:.3f} ({total_correct}/{num_samples})")
        logger.info(f"   Average Thinking Tokens: {avg_thinking_tokens:.2f}")
        logger.info(f"   Total Evaluation Time: {end_time - start_time:.2f} seconds")
        
        results = {
            "model": self.model_name, "dataset": "AMC23", "accuracy": accuracy,
            "correct_answers_count": total_correct, "total_questions": num_samples,
            "avg_thinking_tokens": avg_thinking_tokens, "time_taken_seconds": end_time - start_time,
            "detailed_results": detailed_results
        }
        
        timestamp_str = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename_model_safe = self.model_name.replace('/', '_') 
        self.save_results(results, filename=f"amc23_results_think_{filename_model_safe}_{timestamp_str}.json")
        
        return results

if __name__ == "__main__":
    evaluator = AMC23Evaluator(model_name="Qwen/Qwen3-1.7B")
    evaluator.evaluate(max_samples=None, batch_size=5)