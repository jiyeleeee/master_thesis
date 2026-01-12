#!/bin/bash

# Check if a model name is provided

if [ -z "$1" ]; then

echo "Usage: ./fast_dl.sh MODEL_NAME"

exit 1

fi

MODEL_NAME=$1

# Enable hf_transfer for faster downloads

export HF_HUB_ENABLE_HF_TRANSFER=1

# Download the model

uv run huggingface-cli download "$MODEL_NAME"