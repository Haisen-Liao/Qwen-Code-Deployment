# 🚀 Qwen2.5-Code: End-to-End MLOps & Cloud Deployment

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![AWS](https://img.shields.io/badge/Cloud-AWS%20EC2-orange)
![Model](https://img.shields.io/badge/LLM-Qwen2.5--7B-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

This project demonstrates a complete **LLM MLOps pipeline**, bridging the gap between HPC research and cloud production. It focuses on enhancing code generation capabilities through **Supervised Fine-Tuning (SFT)** and **Expert Iteration (Reinforcement Learning)**.

The final optimized model is quantized and deployed as a scalable, OpenAI-compatible API service on **AWS Cloud**.

## 🏗️ System Architecture

The workflow implements a **Data-Centric AI** approach. Instead of continuous fine-tuning, we use the SFT model as a "teacher" to generate high-quality data, which is then used to re-train the Base model for optimal performance.

```mermaid
graph LR
    subgraph HPC Cluster
    A[Base Model<br>Qwen2.5-Code-7B]
    
    %% Stage 1: SFT
    A -->|1. SFT Training| B(SFT Model)
    
    %% Stage 2: Data Generation (RL)
    B -.->|2. Generate & Filter| Data[(Augmented Dataset)]
    
    %% Stage 3: Expert Iteration
    A -->|3. Train on Augmented Data| C(Expert Model)
    end
    
    subgraph Model Optimization
    C -->|Merge Adapter| D[Merged FP16]
    D -->|llama.cpp| E[GGUF Int4 Quantization]
    end
    
    subgraph Cloud Deployment
    E -->|Upload| F[Hugging Face Hub]
    F -->|Download| G[AWS EC2 Instance]
    G -->|Inference Server| H[REST API :8000]
    end
```

## 📊 Benchmark & Performance (Evidence)

We evaluated the model's performance on the **MBPP (Mostly Basic Python Problems)** benchmark. The goal was to improve the Pass@1 (correct on first try) and Pass@k metrics.

### 📈 Results Visualization
![Benchmark Results](assets/benchmark_results.png)

### 🧐 Detailed Analysis

| Model Stage | Pass@1 | Pass@10 | Improvement (Pass@1) | Description |
| :--- | :---: | :---: | :---: | :--- |
| **Qwen2.5-Base** | 42.5% | 64.0% | - | The original pre-trained model. |
| **SFT (LoRA)** | 53.0% | 64.5% | **+10.5%** | Fine-tuned on high-quality instruct data. Significant stability improvement. |
| **Expert-RL** | **54.0%** | **66.0%** | **+1.0%** | Further refined using Rejection Sampling strategies. |

> **Key Insight**: The **SFT stage** provided the most significant jump in baseline capability by aligning the model with instruction formats. The **Expert Iteration stage** successfully pushed the model's upper limit (Pass@10) by learning from its own correct solutions.

## 📂 Project Structure

This repository is organized into three core modules:

```text
Qwen-Code-Deployment/
├── client/                 # 💻 Client-side Application
│   └── chat.py             # Interactive terminal chat interface
│
├── server/                 # ☁️ Cloud Deployment Ops
│   └── setup_aws.sh        # Deployment script for Ubuntu/AWS EC2
│
├── training/               # 🧠 Model Training Pipeline
│   ├── step1_prepare_data.py  # Data formatting & preprocessing
│   ├── step2_train_lora.py    # SFT training loop with PEFT/LoRA
│   ├── step3_merge_model.py   # Weight merging script
│   ├── step4_eval_single.py   # Single generation evaluation (Debugging)
│   ├── step5_eval_pass_k.py   # Rigorous Pass@k benchmarking
│   └── step6_generate_data.py # Data synthesis for Expert Iteration
│
├── assets/                 # 🖼️ Project Images & Results
│   └── benchmark_results.png  # <-- Benchmark chart image
│
├── requirements.txt        # 📦 Dependencies
└── README.md               # 📄 Documentation
```

## 🚀 Quick Start

### 1. Run the Client (Local)
To interact with the deployed model on AWS from your local machine:

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the chat interface
python client/chat.py
```
*Note: Ensure the AWS server IP in `client/chat.py` is updated to your instance's public IP.*

### 2. Deploy Server (AWS EC2)
If you want to reproduce the deployment on your own cloud instance:

1.  Launch an **Ubuntu 24.04** instance (Recommended: `m7i-flex.large`).
2.  Open **Port 8000** in the Security Group (Inbound Rules).
3.  Run the setup script:
    ```bash
    cd server
    bash setup_aws.sh
    ```

## 🛠️ Tech Stack & Tools

* **Training**: PyTorch, Transformers, PEFT (LoRA), Accelerate, Datasets.
* **Inference**: llama-cpp-python (GGUF Format), OpenAI Compatible API.
* **Infrastructure**: AWS EC2, Hugging Face Hub.
* **Evaluation**: MBPP Dataset, Pytest sandbox.

## 📝 Citation & Acknowledgements
Based on the Qwen2.5-Coder series. Training conducted on [RWTH Aachen HPC].