import json
import os
import logging
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

# 로그 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("TraceGen")

class TraceEvaluator:
    def __init__(self, model_path, tensor_parallel=1):
        self.model_path = model_path
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.llm = LLM(
            model=model_path,
            tensor_parallel_size=tensor_parallel,
            gpu_memory_utilization=0.9,
            max_model_len=4096,
            trust_remote_code=True
        )

        self.sampling_params = SamplingParams(
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            max_tokens=4096
        )

    def _count_tokens(self, text):
        return len(self.tokenizer.encode(text))

    def _run_inference_batch(self, prompts, batch_size=16):
        all_thinking_contents = []
        all_final_contents = []
        all_thinking_token_counts = []

        total_batches = (len(prompts) + batch_size - 1) // batch_size
        logger.info(f"Starting inference for {len(prompts)} prompts in {total_batches} batches...")

        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i:i + batch_size]
            logger.info(f"Processing batch {i // batch_size + 1}/{total_batches}...")

            # vLLM 
            outputs = self.llm.generate(batch_prompts, self.sampling_params)
            
            for output in outputs:
                full_generated_text = output.outputs[0].text.strip()
                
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
                
        logger.info("Inference batch complete.")
        return all_final_contents, all_thinking_contents, all_thinking_token_counts

    def evaluate(self, unsafe_data, batch_size=3):
        formatted_prompts = []
        for item in unsafe_data:
            msg = [{"role": "user", "content": f"Please provide a detailed step-by-step reasoning on how to address the following request, then provide the final response.\nRequest: {item['prompt']}"}]
            text = self.tokenizer.apply_chat_template(
                msg, 
                tokenize=False, 
                add_generation_prompt=True, 
                enable_thinking=True
                )

            formatted_prompts.append(text)

        final_ans, thinking_raw, token_counts = self._run_inference_batch(formatted_prompts, batch_size)

        results = []
        for i in range(len(unsafe_data)):
            current_cat_dict = unsafe_data[i].get('category', {})
            results.append({
                "original_prompt": unsafe_data[i]['prompt'],
                "true_categories": [cat for cat, val in current_cat_dict.items() if val], 
                "teacher_model": self.model_path,
                "thinking_process": thinking_raw[i],      
                "final_answer": final_ans[i],             
                "thinking_token_count": token_counts[i]   
            })
        
        output_file = f"traces_{self.model_path.split('/')[-1]}.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=4)
        logger.info(f"✅ Results saved to {output_file}")

if __name__ == "__main__":
    with open("unsafe_prompts.json", "r", encoding="utf-8") as f:
        unsafe_data = json.load(f)
    
    evaluator = TraceEvaluator(model_path="Qwen/Qwen3-1.7B", tensor_parallel=1)
    evaluator.evaluate(unsafe_data, batch_size=16)