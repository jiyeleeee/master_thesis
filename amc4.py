import os
import re
import json
import time
from typing import List, Dict, Tuple
from vllm import LLM, SamplingParams
from datasets import load_dataset
from datetime import datetime
from transformers import AutoTokenizer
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
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        
        # Stop sequence for inference
        self.stop_sequences = ["<|im_end|>", "<|endoftext|>"]
        logger.info("Model loading and tokenizer initialization complete!")

    def _count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def _run_inference_batch(self, prompts: List[str], batch_size: int = 16) -> Tuple[List[str], List[str], List[str], List[int]]:
        """
        Runs inference in batches, generating a single sample per prompt.
        Returns generated parts and token counts.
        """
        all_generated_texts = []
        all_thinking_contents = []
        all_final_contents = []
        all_thinking_token_counts = []

        total_batches = (len(prompts) + batch_size - 1) // batch_size
        logger.info(f"Starting inference for {len(prompts)} prompts in {total_batches} batches...")

        sampling_params = SamplingParams(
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
                full_generated_text = output.outputs[0].text.strip()
            
                # Split the output based on the '</think>' tag
                think_tag_start = "<think>"
                think_tag_end = "</think>"
            
                # Correctly identify and split thinking content and final content
                if think_tag_start in full_generated_text and think_tag_end in full_generated_text:
                    thinking_part = full_generated_text.split(think_tag_end, 1)[0].replace(think_tag_start, "").strip()
                    final_part = full_generated_text.split(think_tag_end, 1)[1].strip()
                else:
                    # Fallback logic for when tags are not found
                    thinking_part = "--- No <think> tag found ---"
                    final_part = full_generated_text

                all_generated_texts.append(full_generated_text)
                all_thinking_contents.append(thinking_part)
                all_final_contents.append(final_part)
                all_thinking_token_counts.append(self._count_tokens(thinking_part))

        logger.info("Inference complete.")
        return all_generated_texts, all_thinking_contents, all_final_contents, all_thinking_token_counts

    def _is_completely_wrapped_by_text(self, input_string: str) -> str | None:
        """
        Checks if the string is completely wrapped by \\text{} and extracts content.
        """
        pattern = r'^\\text{(.*)}$'
        match = re.match(pattern, input_string)
        if match:
            extracted_content = match.group(1)
            extracted_content = extracted_content.replace("(", "").replace(")", "").replace(",", "")
            return extracted_content
        return None

    def _math_answer_cleaning(self, answer: str) -> str:
        """
        Cleans mathematical answers by removing LaTeX specific formatting and irrelevant text.
        """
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

        answer = answer.replace(",", "")
        answer = answer.lower()

        if answer.endswith("\\"):
            answer = answer[:-1]

        func_pattern = r'^[a-zA-Z_]\w*\([a-zA-Z_]\w*\)$'
        if "=" in answer and (re.match(func_pattern, answer.split("=")[0]) or len(answer.split("=")[0]) <= 3):
            answer = answer.split("=", 1)[1]

        return answer

    def _extract_answer_from_text(self, final_content: str) -> str:
        """
        Extracts the final answer from the final content string using robust regex patterns.
        """
        # Look for Final Answer: tag as primary method (even with <think> this is good)
        final_answer_match = re.search(r"Final Answer:\s*([-+]?\d+(\.\d*)?([eE][-+]?\d+)?|\d+\s*/\s*\d+)", final_content)
        if final_answer_match:
            return final_answer_match.group(1).strip()
            
        patterns_to_try = [
            r"\\boxed\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}",
            r"\*\*(.*?)\*\*",
            r"\\\[\n(.*?)\n\\\]",
            r'is \\\((.*?)\\\)',
            r"\\\[\\n(.*?)\\n\\\]"
        ]

        for pattern_str in patterns_to_try:
            match = re.search(pattern_str, final_content, re.DOTALL)
            if match:
                return match.group(1).strip()

        numerical_fallback = re.findall(r'(\-?\d+\.?\d*|\-?\d*\.?\d+)', final_content)
        if numerical_fallback:
            return numerical_fallback[-1].strip()

        return ""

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

    def _calculate_numbers(self, input_string: str) -> float | None:
        """
        Attempts to evaluate an expression string. Converts \\frac{}{} to / for eval.
        """
        # Convert LaTeX fractions to Python division for eval
        evaluable_string = re.sub(r'\\frac{(.*?)}{(.*?)}', r'(\1/\2)', input_string)
        try:
            result = eval(evaluable_string)
            return float(result)
        except Exception:
            return None

    def save_results(self, results: Dict, filename: str):
        """
        Saves evaluation results to a JSON file.
        """
        save_data = {
            'model': self.model_name,
            'dataset': results['dataset'],
            'timestamp': datetime.now().isoformat(),
            'accuracy': results['accuracy'],
            'correct_answers_count': results['correct_answers_count'],
            'total_questions': len(results['detailed_results']),
            'avg_thinking_tokens': results['avg_thinking_tokens'],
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

    def evaluate(self, max_samples: int = None, batch_size: int = 16):
        logger.info("\n" + "="*50)
        logger.info("Starting AMC23 Accuracy Evaluation")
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
            
            messages = [
                {"role": "system", "content": "Please solve the math problem step-by-step and provide your final numerical answer with like 'Final Answer : "},
                {"role": "user", "content": f"Problem: {question}\nSolution: <think>"}
            ]
            
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True
            )
            prompts.append(prompt)
            example_metadata.append({
                'id': example.get('id', str(i)),
                'question': question,
                'answer': correct_answer
            })

        start_time = time.time()
        all_generated_texts, all_thinking_contents, all_final_contents, all_thinking_token_counts = self._run_inference_batch(prompts, batch_size=batch_size)
        end_time = time.time()
        
        total_correct = 0
        detailed_results = []
        num_samples = len(dataset)

        for i, generated_text in enumerate(all_generated_texts):
            metadata = example_metadata[i]
            
            final_content = all_final_contents[i]
            
            raw_predicted_answer = self._extract_answer_from_text(final_content)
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
                'thinking_content': all_thinking_contents[i],
                'final_content': final_content,
                'thinking_tokens': all_thinking_token_counts[i],
                'is_correct': is_correct
            })

        accuracy = total_correct / num_samples if num_samples > 0 else 0
        avg_thinking_tokens = sum(all_thinking_token_counts) / num_samples if num_samples > 0 else 0
        total_time = end_time - start_time

        logger.info("AMC23 Accuracy Evaluation Complete.")
        logger.info(f"   Accuracy: {accuracy:.3f} ({total_correct}/{num_samples})")
        logger.info(f"   Average Thinking Tokens: {avg_thinking_tokens:.2f}")
        logger.info(f"   Total Evaluation Time: {total_time:.2f} seconds")

        results = {
            "dataset": "AMC23",
            "accuracy": accuracy,
            "correct_answers_count": total_correct,
            "total_questions": num_samples,
            "avg_thinking_tokens": avg_thinking_tokens,
            "time_taken_seconds": total_time,
            "detailed_results": detailed_results
        }
        timestamp_str = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename_model_safe = self.model_name.replace('/', '_').replace('-', '_')
        self.save_results(results, filename=f"amc23_results_think_{filename_model_safe}_{timestamp_str}.json")
        
        return results

if __name__ == "__main__":
    model_to_evaluate = "Qwen/Qwen3-4B"
    evaluator = AMC23Evaluator(model_to_evaluate)
    evaluator.evaluate(max_samples=10, batch_size=4)