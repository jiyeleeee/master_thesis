import os
import re
import json
import time
from typing import List, Dict, Tuple
from vllm import LLM, SamplingParams
from datasets import load_dataset
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class CommonsenseQAEvaluator:
    def __init__(self, model_name: str = "Qwen/Qwen3-4B"):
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
            temperature=0.3,
            top_p=0.95,
            max_tokens=3072,
            stop=["<|im_end|>", "<|endoftext|>", "\nFinal Answer:"] # <--- Added this stop marker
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
        Extracts the final answer from the raw generated text by prioritizing
        specific markers and searching from the end of the text.
        """
        # 1. Primary Method: Look for a specific "Answer:" or "Final Answer:" pattern
        # This is the most reliable approach, as it directly matches our prompt format.
        # We search from the end using re.findall and picking the last match.
        final_answer_matches = re.findall(r"(?:Final\s*Answer|Answer):\s*([A-E])", generated_text, re.IGNORECASE)
        if final_answer_matches:
            # We want the *last* found answer in case of multiple markers.
            return final_answer_matches[-1].strip()

        # 2. Fallback Method: Find the very last single letter (A-E) in the text.
        # This is a much more robust fallback than the previous version because it
        # specifically looks for the LAST occurrence, not the first.
        last_resort_match = re.search(r"([A-E])(?!.*[A-E])", generated_text)
        if last_resort_match:
            return last_resort_match.group(1).strip()
    
        return ""  # No answer found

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
            prompt += "First, provide your step-by-step reasoning process. Then, provide the answer as a single letter (A, B, C, D, or E) corresponding to the correct choice.\n"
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
    model_to_evaluate = "Qwen/Qwen3-4B" # Or any other model compatible with VLLM
    evaluator = CommonsenseQAEvaluator(model_to_evaluate)
    evaluator.evaluate(max_samples=10) # Set to None to evaluate all samples