#!/bin/bash

# ==============================================================================
# AWS EC2 Deployment Guide for Qwen2.5-Code
# Machine Specs: Ubuntu 24.04 | m7i-flex.large (Recommended)
# ==============================================================================

# 1. System Update & Dependencies
echo "Installing system dependencies..."
sudo apt-get update
sudo apt-get install -y python3-pip python3-venv build-essential

# 2. Python Environment Setup
echo "Setting up Virtual Environment..."
python3 -m venv venv
source venv/bin/activate

# 3. Install Python Libraries
# llama-cpp-python[server]: Provides the OpenAI-compatible API server
# huggingface_hub: For downloading models
pip install "llama-cpp-python[server]" huggingface_hub

# 4. Download Model (Requires Hugging Face Token)
# Run 'huggingface-cli login' manually before this step if private
echo "Downloading Model..."
# Replace with your specific model repo and filename
MODEL_REPO="HaisenLiao/Qwen2.5-7B-Expert-RL"
MODEL_FILE="my-model-q4_k_m.gguf"

huggingface-cli download $MODEL_REPO $MODEL_FILE --local-dir ./models --local-dir-use-symlinks False

# 5. Start the Server
# --host 0.0.0.0: Allows external access (Remember to open Security Group Port 8000)
# --n_ctx 4096: Context window size
# --chat_format chatml: Crucial for Qwen models to understand prompts correctly
echo "Starting API Server..."
python3 -m llama_cpp.server \
  --model ./models/$MODEL_FILE \
  --host 0.0.0.0 \
  --port 8000 \
  --n_ctx 4096 \
  --chat_format chatml