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

class AMC23Evaluator:
    def __init__(self, model_name: str = "Qwen/Qwen3-4B"):
        """
        Initializes the AMC23Evaluator with a specified LLM.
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
        
        # Stop sequence for inference
        self.stop_sequences = ["<|im_end|>", "<|endoftext|>", "\nFinal Answer:"]
        logger.info("Model loading and tokenizer initialization complete!")

    def _count_tokens(self, text: str) -> int:
        """
        Counts tokens in a given text using the initialized tokenizer.
        """
        if not text:
            return 0
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    # Modified _run_inference_batch to accept n_samples
    def _run_inference_batch(self, prompts: List[str], n_samples: int = 1, batch_size: int = 16) -> Tuple[List[List[str]], List[List[int]]]:
        """
        Runs inference in batches and returns full generated texts and thinking token counts.
        Generates n_samples candidates for each prompt.
        """
        all_generated_texts = []
        all_thinking_token_counts = []

        total_batches = (len(prompts) + batch_size - 1) // batch_size
        logger.info(f"Starting inference for {len(prompts)} prompts in {total_batches} batches with n_samples={n_samples}...")

        # Create sampling parameters for generating n_samples
        sampling_params = SamplingParams(
            n=n_samples, # Here we specify the number of samples to generate per prompt
            temperature=0.6,
            top_k=20,
            top_p=0.95,
            max_tokens=3072,
            stop=self.stop_sequences
        )

        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i:i+batch_size]
            logger.info(f"Processing batch {i//batch_size + 1}/{total_batches}...")

            outputs = self.llm.generate(batch_prompts, sampling_params)

            for output in outputs:
                generated_texts_for_prompt = []
                thinking_tokens_for_prompt = []
                for gen_output in output.outputs:
                    full_generated_text = gen_output.text.strip()
                    
                    final_answer_marker_idx = full_generated_text.find("\nFinal Answer:")
                    
                    if final_answer_marker_idx != -1:
                        thinking_part = full_generated_text[:final_answer_marker_idx].strip()
                    else:
                        thinking_part = full_generated_text.strip()
                    
                    thinking_tokens_for_prompt.append(self._count_tokens(thinking_part))
                    generated_texts_for_prompt.append(full_generated_text)

                all_thinking_token_counts.append(thinking_tokens_for_prompt)
                all_generated_texts.append(generated_texts_for_prompt)

        logger.info("Inference complete.")
        return all_generated_texts, all_thinking_token_counts

    def _is_completely_wrapped_by_text(self, input_string: str) -> str | None:
        """
        Checks if the string is completely wrapped by \\text{} and extracts content.
        """
        pattern = r'^\\text{(.*)}$'
        match = re.match(pattern, input_string)
        if match:
            extracted_content = match.group(1)
            # Remove parentheses and commas from within \text{} as per the original code
            extracted_content = extracted_content.replace("(", "").replace(")", "").replace(",", "")
            return extracted_content
        return None

    def _math_answer_cleaning(self, answer: str) -> str:
        """
        Cleans mathematical answers by removing LaTeX specific formatting and irrelevant text.
        """
        extracted_content = self._is_completely_wrapped_by_text(answer)
        answer = extracted_content if extracted_content else answer

        # Standard cleaning as in the provided code
        answer = answer.replace(",\\!", "").replace("{,}", "").replace("\\$", "")
        answer = answer.replace("dfrac{", "frac{").replace("tfrac{", "frac{")
        answer = answer.replace("^\\circ", "").replace("^{\\circ}", "")
        answer = answer.replace("\\quad", "")
        answer = re.sub(r'\\,\\text\{.*?\}', '', answer) # e.g. 558\,\\text{nm} -> 558
        answer = re.sub(r'\\text\{.*?\}', '', answer)    # e.g. 558\text{nm} -> 558
        answer = re.sub(r'(\s\^\{-\d+\})', '', answer)  # e.g. 2.45e6^{-1} -> 2.45e6
        answer = answer.replace(" ", "").replace("\n", "").replace("\\n", "")

        # Scientific notation conversions
        answer = re.sub(r'([+-]?\d*\.?\d+)[\\]times10\^{([+-]?\d+)}', r'\1e\2', answer)
        answer = re.sub(r'([+-]?\d*\.?\d+)[\\]times10\^([+-]?\d+)', r'\1e\2', answer)

        # Exponent cleaning (e.g., 2^{10} -> 2^10)
        answer = re.sub(r'(\d+)\^{(\d+)}', r'\1^\2', answer)
        # Convert 10^{-5} into 1e-5; 10^{5} into 1e5
        answer = re.sub(r"10\^\{(-?\d+)\}", r"1e\1", answer)

        answer = answer.replace(",", "") # Remove commas globally
        answer = answer.lower()

        if answer.endswith("\\"): # Remove trailing backslash
            answer = answer[:-1]

        # Handle function/equation assignments (e.g., f(x)=ax+b -> ax+b; z=123 -> 123)
        func_pattern = r'^[a-zA-Z_]\w*\([a-zA-Z_]\w*\)$'
        if "=" in answer and (re.match(func_pattern, answer.split("=")[0]) or len(answer.split("=")[0]) <= 3):
            answer = answer.split("=", 1)[1]

        return answer

    def _extract_answer_from_text(self, generated_text: str) -> str:
        """
        Extracts the final answer from the raw generated text using robust regex patterns.
        Prioritizes 'Final Answer:', then common math formats.
        """
        # "Final Answer:" 마커를 가장 먼저 찾음
        final_answer_match = re.search(r"Final Answer:\s*([-+]?\d+(\.\d*)?([eE][-+]?\d+)?|\d+\s*/\s*\d+)", generated_text)
        if final_answer_match:
            return final_answer_match.group(1).strip()

        patterns_to_try = [
            r"\\boxed\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}", # \boxed{}
            r"\*\*(.*?)\*\*",                                     # **answer**
            r"\\\[\n(.*?)\n\\\]",                                 # \[ \n answer \n \]
            r'is \\\((.*?)\\\)',                                  # is \(answer\)
            r"\\\[\\n(.*?)\\n\\\]"                                # \[\\n answer\\n\]
        ]

        for pattern_str in patterns_to_try:
            match = re.search(pattern_str, generated_text, re.DOTALL)
            if match:
                return match.group(1).strip()

        # Fallback to the last numerical value
        numerical_fallback = re.findall(r'(\-?\d+\.?\d*|\-?\d*\.?\d+)', generated_text)
        if numerical_fallback:
            return numerical_fallback[-1].strip()

        return "" # No answer found

    def _calculate_numbers(self, input_string: str) -> float | None:
        """
        Attempts to evaluate an expression string. Converts \\frac{}{} to / for eval.
        """
        evaluable_string = re.sub(r'\\frac{(.*?)}{(.*?)}', r'(\1/\2)', input_string)
        try:
            result = eval(evaluable_string)
            return float(result)
        except Exception:
            return None

    def _is_equal_after_calculation(self, extracted_answer: str, gold: str) -> bool:
        """
        Compares answers after attempting numerical calculation.
        """
        gold_result = self._calculate_numbers(gold)
        extracted_answer_result = self._calculate_numbers(extracted_answer)

        if gold_result is not None and extracted_answer_result is not None:
            return abs(gold_result - extracted_answer_result) < 1e-6
        return False

    def _check_after_fraction_mapping(self, extracted_answer: str, gold: str) -> bool:
        """
        Compares answers after mapping LaTeX fractions to /
        """
        return re.sub(r'\\frac{(.*?)}{(.*?)}', r'\1/\2', extracted_answer) == \
               re.sub(r'\\frac{(.*?)}{(.*?)}', r'\1/\2', gold)

    def _math_equal_simple(self, predicted: str, expected: str, tolerance: float = 1e-6) -> bool:
        """
        A simple robust math equality checker.
        Attempts numerical comparison first, then string comparison.
        This serves as a replacement for the external 'math_equal' tool.
        """
        try:
            predicted_num = float(predicted)
            expected_num = float(expected)
            return abs(predicted_num - expected_num) < tolerance
        except ValueError:
            return predicted == expected

    def save_results(self, results: Dict, filename: str):
        """
        Saves evaluation results to a JSON file.
        """
        save_data = {
            'model': self.model_name,
            'dataset': results['dataset'],
            'timestamp': datetime.now().isoformat(),
            'accuracy': results['pass_at_1'], # Use the correct key
            'correct_answers_count': results['correct_at_1'], # Use the correct key
            'total_questions': len(results['detailed_results']),
            'avg_thinking_tokens': results['avg_thinking_tokens_at_1'], # Use the correct key
            'time_taken_seconds': results['time_taken_seconds'],
            'detailed_results': results['detailed_results']
        }

        output_dir = "evaluation_results_amc23"
        os.makedirs(output_dir, exist_ok=True)
        filepath = os.path.join(output_dir, filename)

        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(save_data, f, ensure_ascii=False, indent=2)
            logger.info(f"Results saved to {filepath}")
        except IOError as e:
            logger.error(f"Failed to save results to {filepath}: {e}")

    # Modified evaluate method
    def evaluate(self, max_samples: int = None, batch_size: int = 16):
        logger.info("\n" + "="*50)
        logger.info("Starting AMC23 Pass@1 Evaluation") # Updated logger message
        logger.info("="*50)

        try:
            dataset = load_dataset("zwhe99/amc23", split="test")
        except Exception as e:
            logger.error(f"Failed to load dataset 'zwhe99/amc23': {e}")
            return {}

        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))

        prompts = []
        example_metadata = []

        for i, example in enumerate(dataset):
            question = example['question']
            correct_answer = str(example['answer']).strip()

            prompt = "<|im_start|>system\n"
            prompt += "Please solve this math problem step-by-step and show your reasoning, and finally, present your final answer after 'Final Answer:' as a pure numerical value.\n" 
            prompt += "<|im_end|>\n"
            prompt += f"<|im_start|>user\nProblem: {question}\nSolution: <|im_end|>\n<|im_start|>assistant\nThought:\n" 
            prompts.append(prompt)

            example_metadata.append({
                'id': example.get('id', str(i)),
                'question': question,
                'answer': correct_answer
            })

        start_time = time.time()
        # Call _run_inference_batch with n_samples=1 to get a single output for each prompt
        all_generated_texts_list, all_thinking_token_counts_list = self._run_inference_batch(prompts, n_samples=1, batch_size=batch_size)
        end_time = time.time()
        
        # Flatten the lists since we only need the first (and only) element
        all_generated_texts = [text_list[0] for text_list in all_generated_texts_list]
        all_thinking_token_counts = [token_list[0] for token_list in all_thinking_token_counts_list]

        total_correct = 0
        detailed_results = []
        num_samples = len(dataset)

        for i, generated_text in enumerate(all_generated_texts):
            metadata = example_metadata[i]
            
            raw_predicted_answer = self._extract_answer_from_text(generated_text)
            predicted_answer = self._math_answer_cleaning(raw_predicted_answer)
            
            cleaned_correct_answer = self._math_answer_cleaning(metadata['answer'])

            is_correct = False
            if self._math_equal_simple(predicted_answer, cleaned_correct_answer):
                is_correct = True
            elif self._is_equal_after_calculation(predicted_answer, cleaned_correct_answer):
                is_correct = True
            elif self._check_after_fraction_mapping(predicted_answer, cleaned_correct_answer):
                is_correct = True

            if is_correct:
                total_correct += 1

            detailed_results.append({
                'id': metadata['id'],
                'question': metadata['question'],
                'correct_answer': metadata['answer'],
                'cleaned_correct_answer': cleaned_correct_answer,
                'predicted_answer_raw': raw_predicted_answer,
                'predicted_answer_cleaned': predicted_answer,
                'generated_full_text': generated_text,
                'thinking_tokens': all_thinking_token_counts[i],
                'is_correct': is_correct
            })

        accuracy = total_correct / num_samples if num_samples > 0 else 0
        avg_thinking_tokens = sum(all_thinking_token_counts) / num_samples if num_samples > 0 else 0
        total_time = end_time - start_time

        logger.info("AMC23 Accuracy Evaluation Complete.")
        logger.info(f"   Accuracy: {accuracy:.3f} ({total_correct}/{num_samples})") # Updated logger message
        logger.info(f"   Average Thinking Tokens: {avg_thinking_tokens:.2f}")
        logger.info(f"   Total Evaluation Time: {total_time:.2f} seconds")

        results = {
            "dataset": "AMC23",
            "k": 1, # Explicitly state k=1 in the results
            "score": accuracy, # Renamed 'score' to 'pass_at_1'
            "correct_at_1": total_correct, # Added correct_at_1 count
            "avg_thinking_tokens_at_1": avg_thinking_tokens, # Renamed avg_thinking_tokens
            "time_taken_seconds": total_time,
            "detailed_results": detailed_results
        }
        timestamp_str = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename_model_safe = self.model_name.replace('/', '_').replace('-', '_')
        self.save_results(results, filename=f"amc23_results_{filename_model_safe}_k1_{timestamp_str}.json") # Updated filename
        return results

# This allows you to run this script independently
if __name__ == "__main__":
    model_to_evaluate = "Qwen/Qwen3-4B"
    evaluator = AMC23Evaluator(model_to_evaluate)
    # The default behavior is now Pass@1
    evaluator.evaluate(max_samples=None)