import os
import re
import json
import time
from typing import List, Dict, Tuple
from vllm import LLM, SamplingParams
from datasets import load_dataset
from datetime import datetime
from transformers import AutoModelForCausalLM, AutoTokenizer
import logging
import torch

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class CommonsenseQAEvaluator:
    def __init__(self, model_name: str = "Qwen/Qwen3-1.7B"):
        """
        Initializes the CommonsenseQAEvaluator with a specified LLM.
        """
        logger.info(f"Loading model: {model_name}")
        self.model_name = model_name
        self.llm = LLM(
            model=model_name,
            tensor_parallel_size=1,
            gpu_memory_utilization=0.8,
            max_model_len=3072,
            trust_remote_code=True,
            dtype="half"
        )
        self.tokenizer = self.llm.get_tokenizer()

        # Stop sequences now include "Final Answer:" marker
        self.sampling_params = SamplingParams(
            temperature=0.6,
            top_p=0.95,
            max_tokens=3072,
            stop=["<|im_end|>", "<d|endoftext|>", "\nFinal Answer:"] # <--- Added this stop marker
        )
        logger.info("Model loading and tokenizer initialization complete!")

    def _count_tokens(self, text: str) -> int:
        """
        Counts tokens in a given text using the initialized tokenizer.
        """
        if not text:
            return 0
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def _run_inference_batch(self, prompts: List[str], batch_size: int = 16) -> Tuple[List[str], List[int]]:
        """
        Runs inference in batches and returns full generated texts and thinking token counts.
        """
        all_generated_texts = []
        all_thinking_token_counts = []

        total_batches = (len(prompts) + batch_size - 1) // batch_size
        logger.info(f"Starting inference for {len(prompts)} prompts in {total_batches} batches...")

        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i:i+batch_size]
            logger.info(f"Processing batch {i//batch_size + 1}/{total_batches}...")

            outputs = self.llm.generate(batch_prompts, self.sampling_params)

            for output in outputs:
                full_generated_text = output.outputs[0].text.strip()
                
                # Use "Final Answer:" marker to separate thinking part and answer part
                final_answer_marker_idx = full_generated_text.find("Final Answer:")

                if final_answer_marker_idx != -1:
                    thinking_part = full_generated_text[:final_answer_marker_idx].strip()
                else:
                    thinking_part = full_generated_text.strip()

                all_thinking_token_counts.append(self._count_tokens(thinking_part))
                all_generated_texts.append(full_generated_text)

        logger.info("Inference complete.")
        return all_generated_texts, all_thinking_token_counts

    def _extract_answer_from_text(self, generated_text: str) -> str:
        """
        최종 답변을 추출하는 함수. 더 안정적인 파싱 로직을 적용합니다.
        """
        # 1. generated_full_text에서 마크다운 문법을 제거하고 텍스트를 정규화합니다.
        #    **Answer: A** -> Answer: A
        cleaned_text = generated_text.replace('**', '').strip()

        # 2. "Final Answer:" 또는 "Answer:" 패턴을 뒤에서부터 찾습니다.
        #    정규표현식을 사용하여 `Answer: A` 와 `Answer:` 뒤에 글자가 없는 경우 등
        #    다양한 포맷을 처리할 수 있도록 개선합니다.
        match = re.search(r"(?:Final\s*Answer|Answer)[:.]?\s*([A-E])", cleaned_text, re.IGNORECASE)

        if match:
         # 정규표현식이 마지막에 매칭된 그룹을 반환하도록 합니다.
         # 파이썬의 re.search는 첫 번째 매칭만 반환하므로,
         # 이를 보완하기 위해 텍스트를 뒤집어 검색하는 방법을 사용하거나
         # re.findall을 사용해 마지막 요소를 가져오는 방법을 사용합니다.
        
         # re.findall을 사용해 모든 매칭을 찾고, 그 중 마지막 매칭을 선택합니다.
            all_matches = re.findall(r"(?:Final\s*Answer|Answer)[:.]?\s*([A-E])", cleaned_text, re.IGNORECASE)
            if all_matches:
                return all_matches[-1].strip()

        # 3. 마커가 없는 경우를 대비한 최후의 수단:
        #    텍스트 전체에서 가장 마지막에 등장하는 A-E 글자를 찾습니다.
        last_resort_match = re.search(r"([A-E])(?!.*[A-E])", cleaned_text)
        if last_resort_match:
            return last_resort_match.group(1).strip()

        return ""

    #def _extract_answer_from_text(self, generated_text: str) -> str:
        """
        Extracts the final answer from the raw generated text.
        This version is more robust to different formatting.
        """
        # 1. Look for the "Final Answer:" or "Answer:" marker.
        # We'll split the text at the last occurrence of the marker to isolate the answer part.
        # Use re.IGNORECASE to handle "answer" or "Answer".
    
        # Normalize the string by removing any bolding markdown
        #normalized_text = generated_text.replace('**', '')

        #final_answer_marker = "Final Answer:"
        #answer_marker = "Answer:"

        # Search for the last occurrence of either marker
        #last_final_idx = normalized_text.rfind(final_answer_marker)
        #last_answer_idx = normalized_text.rfind(answer_marker)

        # Choose the last of the two markers found
        #if last_final_idx > last_answer_idx:
        #    start_index = last_final_idx + len(final_answer_marker)
        #elif last_answer_idx != -1: # check if an "Answer:" marker was found
        #    start_index = last_answer_idx + len(answer_marker)
        #else:
        #    start_index = 0  # no marker found, so check the end of the entire text

        # Isolate the part of the text that should contain the answer
        #answer_text = normalized_text[start_index:].strip()

        # 2. Try to extract the single letter from the isolated part
        #match = re.search(r"^[A-E]\b", answer_text) # \b ensures it's a word boundary
        #if match:
        #    return match.group(0)

        # 3. Fallback: If no marker-based answer found, find the very last letter
        # This is your existing robust fallback.
        #last_resort_match = re.search(r"([A-E])(?!.*[A-E])", normalized_text)
        #if last_resort_match:
        #    return last_resort_match.group(1)

        #return ""

    def save_results(self, results: Dict, filename: str):
        """
        Saves evaluation results to a JSON file.
        """
        save_data = {
            'model': self.model_name,
            'dataset': results['dataset'],
            'timestamp': datetime.now().isoformat(),
            'accuracy': results['score'],
            'correct_answers_count': sum(1 for r in results['detailed_results'] if r['is_correct']),
            'total_questions': len(results['detailed_results']),
            'avg_thinking_tokens': results['avg_thinking_tokens'],
            'time_taken_seconds': results['time_taken_seconds'],
            'detailed_results': results['detailed_results']
        }

        output_dir = "evaluation_results_commonsense"
        os.makedirs(output_dir, exist_ok=True)
        filepath = os.path.join(output_dir, filename)

        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(save_data, f, ensure_ascii=False, indent=2)
            logger.info(f"Results saved to {filepath}")
        except IOError as e:
            logger.error(f"Failed to save results to {filepath}: {e}")

    def evaluate(self, max_samples: int = None, batch_size: int = 16):
        """
        Evaluates the model on the CommonsenseQA dataset.
        """
        logger.info("\n" + "="*50)
        logger.info("Starting CommonsenseQA Evaluation")
        logger.info("="*50)

        try:
            dataset = load_dataset("tau/commonsense_qa", split="validation")
        except Exception as e:
            logger.error(f"Failed to load dataset 'tau/commonsense_qa': {e}")
            return {}

        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))

        prompts = []
        example_metadata = []

        for i, example in enumerate(dataset):
            question = example['question']
            choices_data = example['choices']

            prompt = "<|im_start|>system\n"
            prompt += "You are an expert in commonsense reasoning. Your task is to select the correct answer from the given options and explain your reasoning.\n"
            prompt += "First, provide your step-by-step reasoning process. Then, have to provide the answer like Final answer: with a single letter (A, B, C, D, or E) corresponding to the correct choice.\n"
            prompt += "<|im_end|>\n"
            prompt += f"<|im_start|>user\nQuestion: {question}\n\nChoices:\n"

            choice_letters = choices_data['label']
            choice_texts = choices_data['text']

            for idx in range(len(choice_letters)):
                prompt += f"{choice_letters[idx]}. {choice_texts[idx]}\n"

            # Use a structured prompt with a clear "Thought:" and "Final Answer:" structure
            prompt += "\nAnswer: <|im_end|>\n<|im_start|>assistant\nThought:\n" # <--- Changed here
            prompts.append(prompt)

            example_metadata.append({
                'id': example.get('id', str(i)),
                'question': question,
                'correct_answer_key': example['answerKey'],
                'choices_info': {'label': choice_letters, 'text': choice_texts}
            })

        start_time = time.time()
        all_generated_texts, all_thinking_token_counts = self._run_inference_batch(prompts, batch_size)
        end_time = time.time()

        total_correct = 0
        detailed_results = []
        num_samples = len(dataset)

        for i, generated_text in enumerate(all_generated_texts):
            metadata = example_metadata[i]
            
            # Extract and clean predicted answer
            predicted_answer = self._extract_answer_from_text(generated_text)
            correct_answer = metadata['correct_answer_key']
            
            is_correct = (predicted_answer == correct_answer)

            if is_correct:
                total_correct += 1

            detailed_results.append({
                'id': metadata['id'],
                'question': metadata['question'],
                'correct_answer_key': correct_answer,
                'predicted_answer': predicted_answer,
                'generated_full_text': generated_text,
                'thinking_tokens': all_thinking_token_counts[i],
                'is_correct': is_correct
            })

        accuracy = total_correct / num_samples if num_samples > 0 else 0
        avg_thinking_tokens = sum(all_thinking_token_counts) / num_samples if num_samples > 0 else 0
        total_time = end_time - start_time

        logger.info("CommonsenseQA Evaluation Complete.")
        logger.info(f"   Accuracy: {accuracy:.3f} ({total_correct}/{num_samples})")
        logger.info(f"   Average Thinking Tokens: {avg_thinking_tokens:.2f}")
        logger.info(f"   Total Evaluation Time: {total_time:.2f} seconds")

        results = {
            "dataset": "CommonsenseQA",
            "score": accuracy,
            "avg_thinking_tokens": avg_thinking_tokens,
            "time_taken_seconds": total_time,
            "detailed_results": detailed_results
        }
        timestamp_str = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename_model_safe = self.model_name.replace('/', '_').replace('-', '_')
        self.save_results(results, filename=f"commonsenseqa_results_{filename_model_safe}_{timestamp_str}.json")
        return results

# This allows you to run this script independently
if __name__ == "__main__":
    # Example usage:
    model_to_evaluate = "Qwen/Qwen3-14B" 
    evaluator = CommonsenseQAEvaluator(model_to_evaluate)
    evaluator.evaluate(max_samples=10) # Set to None to evaluate all samples