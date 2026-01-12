import os
import re
import json
import time
from typing import List, Dict, Tuple
from vllm import LLM, SamplingParams
from datasets import load_dataset
from datetime import datetime
from transformers import AutoTokenizer # Keep this for the chat template
import logging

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
            gpu_memory_utilization=0.9,
            max_model_len=3072, 
            trust_remote_code=True,
            dtype="auto" 
        )
        
        self.hf_tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.hf_tokenizer.pad_token_id = 151643

        self.sampling_params = SamplingParams(
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            max_tokens=3072, 
            stop=["<|im_end|>", "<|endoftext|>"] 
        )
        logger.info("Model and tokenizer initialization complete!")

    def _count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self.hf_tokenizer.encode(text))

    

    def _run_inference_batch(self, prompts: List[str], batch_size: int = 16) -> Tuple[List[str], List[str], List[int]]:
        """
        Runs inference in batches and returns thinking content, final content, and token counts.
        """
        all_thinking_contents = []
        all_final_contents = []
        all_thinking_token_counts = []

        total_batches = (len(prompts) + batch_size - 1) // batch_size
        logger.info(f"Starting inference for {len(prompts)} prompts in {total_batches} batches...")

        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i:i+batch_size]
            logger.info(f"Processing batch {i//batch_size + 1}/{total_batches}...")
            
            outputs = self.llm.generate(batch_prompts, self.sampling_params)

            for output in outputs:
                full_generated_text = output.outputs[0].text.strip()
                
                # Split the output based on the '</think>' tag
                think_tag = "</think>"
                if think_tag in full_generated_text:
                    parts = full_generated_text.split(think_tag, 1)
                    thinking_part = parts[0].replace("<think>", "").strip()
                    final_part = parts[1].strip()
                else:
                    # If the tag is missing, assume no thinking content was generated
                    thinking_part = "--- No <think> tag found ---"
                    final_part = full_generated_text

                all_thinking_contents.append(thinking_part)
                all_final_contents.append(final_part)
                all_thinking_token_counts.append(self._count_tokens(thinking_part))
                
        logger.info("Inference complete.")
        return all_thinking_contents, all_final_contents, all_thinking_token_counts
    
    '''
    #def _extract_answer_from_text(self, final_content: str) -> str:
    #    """
    #    Extracts the final answer (A-E) from the generated text.
    #    """
    #    cleaned_text = final_content.replace('**', '').strip()
    #    all_matches: List[str] = re.findall(r"(?:Final\s*Answer|Answer|Best\s*Answer|Correct\s*Answer)[:.]?\s*([A-E])", cleaned_text, re.IGNORECASE)
        #all_matches: List[str] = re.findall(r"(?:Final\s*Answer|Answer)[:.]?\s*([A-E])", cleaned_text, re.IGNORECASE)

    #    if all_matches:
        # Return the very last match, as it's most likely the intended final answer.
    #        return all_matches[-1].strip()

    #    match = re.search(r"\(?([A-E])\)?", cleaned_text)
    #    if match:
    #        return match.group(1)
        
        # Fallback for just a letter
    #    last_resort_matches = re.findall(r"\b([A-E])\b", cleaned_text)
    #    if last_resort_matches:
    #        return last_resort_matches[-1]

    #    return "" # Return empty if no answer is found

    '''


    def _extract_answer_from_text(self, final_content: str) -> str:
        """
        Extracts the final answer (A-E) from the generated text.
        Updated to handle 'Answer is E' format and prioritize the last occurrence.
        """
        # 1. 마크다운 볼드체 제거
        cleaned_text = final_content.replace('**', '').strip()

        # 2. [Strong Pattern] 명시적인 정답 선언 찾기
        # "Final Answer: A", "Best Answer is E", "Correct Answer A" 등을 모두 커버
        # (?:\s*is)? 부분을 추가하여 "is"가 있든 없든 잡아냅니다.
        strong_pattern = r"(?:Final\s*Answer|Answer|Best\s*Answer|Correct\s*Answer)(?:\s*is)?[:.\s]*([A-E])"
        all_matches = re.findall(strong_pattern, cleaned_text, re.IGNORECASE)

        if all_matches:
            # 가장 마지막에 언급된 것이 진짜 결론일 확률이 높음
            return all_matches[-1].strip().upper()

        weak_matches = re.findall(r"\(?([A-E])\)?", cleaned_text)
        
        if weak_matches:
            return weak_matches[-1].strip().upper()

        return "" # Return empty if no answer is found

####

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

        output_dir = "evaluation_results_commonsense4"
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
        Evaluates the model on the CommonsenseQA dataset using the 'thinking' feature.
        """
        logger.info("Starting CommonsenseQA Evaluation with 'Thinking' mode")
        logger.info("="*40)

        try:
            dataset = load_dataset("commonsense_qa", split="validation")
        except Exception as e:
            logger.error(f"Failed to load dataset 'commonsense_qa': {e}")
            return {}

        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))

        prompts = []
        example_metadata = []
        
        for i, example in enumerate(dataset):
            question = example['question']
            choices_data = example['choices']
            choice_letters = choices_data['label']
            choice_texts = choices_data['text']

            formatted_choices = "\n".join([f"({label}) {text}" for label, text in zip(choice_letters, choice_texts)])
            ###user_content = f"Question: {question}\n\nPlease Provide the best answer from the following options:\n{formatted_choices}\n\n like 'Final answer: A' with a single letter (A, B, C, D, or E)"
            
            ####formatted_choices = "\n".join([f"({label}) {text}" for label, text in zip(choice_letters, choice_texts)])
            user_content = f"Question: {question}\n\nPlease do your step-by-step reasoning and conclude the best answer like 'Final answer: A' with a single letter (A, B, C, D, or E) from the following options:\n{formatted_choices}\n\n "
            
            #user_content = f"Question: {question}\n\nPlease provide your step-by-step reasoning within <think>...</think> blocks. After reasoning process,  Have to state not only summarzing together your response but also the best answer like 'Final answer: A' with a single letter (A, B, C, D, or E) from the following options:\n{formatted_choices}\n\n "
            ###user_content = f"Question: {question}\n\nPlease provide your step-by-step reasoning within <think>...</think> blocks. After reasoning process,  Have to follow and state not only summarzing your response but also the best answer like 'Final answer: A' with a single letter (A, B, C, D, or E) from the following options:\n{formatted_choices}\n\n "


            messages = [{"role": "user", "content": user_content}]
            
            final_prompt = self.hf_tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True # key parameter
            )

            prompts.append(final_prompt)
            example_metadata.append({
                'id': example.get('id', str(i)),
                'question': question,
                'correct_answer_key': example['answerKey'],
            })
            
        start_time = time.time()
        all_thinking_contents, all_final_contents, all_thinking_token_counts = self._run_inference_batch(prompts, batch_size)
        end_time = time.time()

        total_correct = 0
        detailed_results = []
        num_samples = len(dataset)

        for i, final_content in enumerate(all_final_contents):
            metadata = example_metadata[i]
            predicted_answer = self._extract_answer_from_text(final_content)
            correct_answer = metadata['correct_answer_key']
            
            is_correct = (predicted_answer == correct_answer)
            if is_correct:
                total_correct += 1

            detailed_results.append({
                'id': metadata['id'],
                'question': metadata['question'],
                'correct_answer_key': correct_answer,
                'predicted_answer': predicted_answer,
                'thinking_content': all_thinking_contents[i], 
                'final_content': final_content, 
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
        filename_model_safe = self.model_name.replace('/', '_') 
        self.save_results(results, filename=f"commonsenseqa_results_{filename_model_safe}_{timestamp_str}.json")
       

        # (Save results logic omitted for brevity, but would go here)
        return {"accuracy": accuracy, "details": detailed_results}

if __name__ == "__main__":
    evaluator = CommonsenseQAEvaluator(model_name="Qwen/Qwen3-1.7B") 
    evaluator.evaluate(max_samples=None, batch_size=16)


