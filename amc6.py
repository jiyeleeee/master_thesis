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
    
    def __init__(self, model_name: str = "Qwen/Qwen3-0.6B"):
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
            stop=["<|im_end|>", "<|endoftext|>"] # Stop tokens for the Qwen model
        )
        logger.info("Model and tokenizer initialization complete!")

    def _count_tokens(self, text: str) -> int:
        """Counts the number of tokens in a given string."""
        if not text:
            return 0
        return len(self.hf_tokenizer.encode(text))

    def _is_completely_wrapped_by_text(self, input_string: str) -> Optional[str]:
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

    def _calculate_numbers(self, input_string: str) -> Optional[float]:
        """
        Attempts to evaluate an expression string. Converts \\frac{}{} to / for eval.
        """
        # Convert LaTeX fractions to Python division for eval
        if not isinstance(input_string, str): return None
        evaluable_string = re.sub(r'\\frac{(.*?)}{(.*?)}', r'(\1/\2)', input_string)
        try:
            # Add a simple check to avoid evaluating arbitrary code
            if not re.match(r'^[\d\s\(\)\/\.\+\-\*eE]+$', evaluable_string):
                 return None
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
    

    def _run_inference_batch(self, prompts: List[str], batch_size: int) -> Tuple[List[str], List[str], List[int]]:
        """
        Runs inference and parses the output into thinking/final parts.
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
                    thinking_part = "--- No <think> tag found ---"
                    final_part = full_generated_text

                all_thinking_contents.append(thinking_part)
                all_final_contents.append(final_part)
                all_thinking_token_counts.append(self._count_tokens(thinking_part))
                
        logger.info("Inference complete.")
        return all_thinking_contents, all_final_contents, all_thinking_token_counts
    
    def _extract_answer_from_text(self, final_content: str, thinking_content: str) -> str:
        """Extracts the final numerical answer from the model's text output."""
        
        full_text = thinking_content + "\n" + final_content
        
        match = re.search(r"Final Answer:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", full_text)
        if match:
            return match.group(1).strip()

        patterns_to_try = [
            r"\\boxed\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}",
            r"\*\*(.*?)\*\*",
            r"\\\[\n(.*?)\n\\\]",
            r'is \\\((.*?)\\\)',
            r"\\\[\\n(.*?)\\n\\\]"
        ]
        for pattern in patterns_to_try:
            match = re.search(pattern, full_text, re.DOTALL)
            if match:
                return match.group(1).strip()

        numerical_fallback = re.findall(r'[-+]?\d*\.?\d+', full_text)
        if numerical_fallback:
            return numerical_fallback[-1].strip()

        return ""

    def _is_correct(self, pred: str, gold: str) -> bool:
        """
        A robust comparison function that cleans, calculates, and compares answers
        using the newly provided helper functions.
        """
        cleaned_pred = self._math_answer_cleaning(pred)
        cleaned_gold = self._math_answer_cleaning(gold)

        # Stage 1: Direct comparison after cleaning
        if cleaned_pred == cleaned_gold:
            return True

        # Stage 2: Compare after converting LaTeX fractions to standard division
        if self._check_after_fraction_mapping(cleaned_pred, cleaned_gold):
            return True

        # Stage 3: Compare after evaluating the expressions numerically
        if self._is_equal_after_calculation(cleaned_pred, cleaned_gold):
            return True

        return False
    
    def save_results(self, results: Dict, filename: str):
        """Saves the detailed evaluation results to a JSON file."""
        output_dir = "evaluation_results_amc23"
        os.makedirs(output_dir, exist_ok=True)
        filepath = os.path.join(output_dir, filename)

        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            logger.info(f"Results successfully saved to {filepath}")
        except IOError as e:
            logger.error(f"Failed to save results to {filepath}: {e}")

    def evaluate(self, max_samples: int = None, batch_size: int = 16):
        """Main method to run the entire evaluation pipeline."""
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

        system_prompt = (
            "You are a math expert. Solve the following math problem step by step, efficiently and clearly."
            "First, explain your entire reasoning process inside in between <think> and </think> tags. "
            "After the </think> tag, provide only the final numerical answer with 'Final Answer:"
        )
        #"You are an expert mathematician. Please solve the following problem step-by-step and most importantly, take the final numerical result or answer and then provide it with the format 'Final Answer: '."
            
        for example in dataset:
            question = example['question']
            
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Problem: {question}"}
            ]
            
            final_prompt = self.hf_tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True 
            )

            prompts.append(final_prompt)
            example_metadata.append({
                'id': example.get('id', str(len(example_metadata))),
                'question': question,
                'correct_answer': str(example['answer']).strip()
            })
            
        start_time = time.time()
        all_thinking_contents, all_final_contents, all_thinking_token_counts = self._run_inference_batch(prompts, batch_size)
        end_time = time.time()

        total_correct = 0
        detailed_results = []

        for i, final_content in enumerate(all_final_contents):
            metadata = example_metadata[i]
            
            # MODIFIED: Pass thinking_content to the extractor
            thinking_content = all_thinking_contents[i]
            predicted_answer = self._extract_answer_from_text(final_content, thinking_content)
            
            correct_answer = metadata['correct_answer']
            
            # MODIFIED: Use the new robust comparison method
            is_correct = self._is_correct(predicted_answer, correct_answer)
            if is_correct:
                total_correct += 1

            detailed_results.append({
                'id': metadata['id'],
                'question': metadata['question'],
                'correct_answer': correct_answer,
                'predicted_answer': predicted_answer,
                'thinking_content': all_thinking_contents[i], 
                'final_content': final_content, 
                'thinking_tokens': all_thinking_token_counts[i],
                'is_correct': is_correct
            })

        num_samples = len(dataset)
        accuracy = total_correct / num_samples if num_samples > 0 else 0
        avg_thinking_tokens = sum(all_thinking_token_counts) / num_samples if num_samples > 0 else 0
        
        logger.info("AMC23 Accuracy Evaluation Complete.")
        logger.info(f"   Accuracy: {accuracy:.3f} ({total_correct}/{num_samples})")
        logger.info(f"   Average Thinking Tokens: {avg_thinking_tokens:.2f}")
        logger.info(f"   Total Evaluation Time: {end_time - start_time:.2f} seconds")
        
        results = {
            "model": self.model_name,
            "dataset": "AMC23",
            "accuracy": accuracy,
            "correct_answers_count": total_correct,
            "total_questions": num_samples,
            "avg_thinking_tokens": avg_thinking_tokens,
            "time_taken_seconds": end_time - start_time,
            "detailed_results": detailed_results
        }
        
        timestamp_str = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename_model_safe = self.model_name.replace('/', '_') 
        self.save_results(results, filename=f"amc23_results_think_{filename_model_safe}_{timestamp_str}.json")
        
        return results

if __name__ == "__main__":
    evaluator = AMC23Evaluator(model_name="Qwen/Qwen3-0.6B")
    evaluator.evaluate(max_samples=None, batch_size=10)
    