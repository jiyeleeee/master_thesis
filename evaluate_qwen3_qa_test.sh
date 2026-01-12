#!/bin/bash

# Define the model and vLLM API endpoint
MODEL_NAME="Qwen/Qwen3-8B-Base" # Explicitly use the base model ID
VLLM_API_URL="http://localhost:8000/v1" # Match the port from your vLLM server

# Define the datasets to evaluate
# ONLY commonsense_qa is included here.
DATASETS=(
    "commonsense_qa" # Only this
)

# Output directory for results, relative to your current script location (master_thesis)
OUTPUT_DIR="./evaluation_test_results"
mkdir -p "${OUTPUT_DIR}" # Create the output directory if it doesn't exist

echo "Starting evaluation of ${MODEL_NAME} using lm_eval with vLLM backend..."
echo "Results will be saved in: ${OUTPUT_DIR}"

for DATASET in "${DATASETS[@]}"; do
    echo "----------------------------------------------------"
    echo "Evaluating on dataset: ${DATASET}"
    
    START_TIME=$(date +%s) # Get current timestamp in seconds
    
    # Run lm_eval command
    lm_eval --model vllm \
        --model_args api_base=${VLLM_API_URL},pretrained=${MODEL_NAME} \
        --tasks ${DATASET} \
        --output_path "${OUTPUT_DIR}/results_${DATASET}_qwen3_8b.json" \
        --log_samples \
	--trust_remote_code
#        --no_cache_dir 

    END_TIME=$(date +%s) # Get current timestamp in seconds after evaluation
    DURATION=$((END_TIME - START_TIME)) # Calculate duration
    
    echo "Evaluation of ${DATASET} completed in ${DURATION} seconds."
    echo "Results saved to ${OUTPUT_DIR}/results_${DATASET}_qwen3_8b.json"
done

echo "----------------------------------------------------"
echo "All evaluations complete."
echo "You can deactivate your virtual environment by typing 'deactivate'."
