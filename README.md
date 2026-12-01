# AuxCA: Auxiliary Context Alignment for Geometry Problems

This repository contains the implementation for AuxCA, a method for training Vision Language Models (VLMs) to better solve geometry problems by leveraging auxiliary lines. It includes scripts for Supervised Fine-Tuning (SFT), Group Relative Policy Optimization (GRPO), and the custom AuxCA training loop.

## Overview

The project focuses on improving the visual reasoning capabilities of VLMs in the domain of geometry. The core idea is to utilize auxiliary lines as a form of visual scaffolding. The custom trainer (`AuxiliaryTrainer`) implements a visual grounding objective that compares the probability of tokens generated with the auxiliary-line image versus the raw image.

The codebase is built on top of [Hugging Face TRL](https://github.com/huggingface/trl) and [Transformers](https://github.com/huggingface/transformers).

## Repository Structure

- `auxca_train.py`: Main training script for the AuxCA method.
- `grpo_train.py`: Training script using standard GRPO.
- `sft_train.py`: Script for Supervised Fine-Tuning.
- `evaluate_vllm.py`: Evaluation script using vLLM.
- `grpo_auxca/`: Contains the custom trainer implementations.
    - `auxca_trainer.py`: Implements `AuxiliaryTrainer`.
    - `grpo_trainer2.py`: Implements a modified `GRPOTrainer`.
- `train_scripts/`: Shell scripts and DeepSpeed configurations for launching training.
- `utils/`: Data loading, processing, and reward calculation utilities.

## Installation

1. Clone the repository.
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

The `train_scripts/` directory contains sample shell scripts to launch training. You will need to configure the paths to your datasets and models.

### Supervised Fine-Tuning (SFT)

```bash
bash train_scripts/sft_train.sh
```

### GRPO Training

```bash
bash train_scripts/grpo_train.sh
```

### AuxCA Training

```bash
bash train_scripts/auxca_train.sh
```

Ensure you set the `CUDA_VISIBLE_DEVICES` and other environment variables as needed in the scripts.

## License

This project is licensed under the Apache License 2.0.