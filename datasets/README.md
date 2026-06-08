# Downloaded Datasets

This directory contains samples of datasets used for comparing base and instruct models.

## Alpaca Sample
- **Source**: `tatsu-lab/alpaca`
- **File**: `alpaca_sample.json`
- **Description**: 100 samples from the Alpaca instruction-following dataset. Used for testing general instruction following divergence.

## GSM8K Sample
- **Source**: `openai/gsm8k`
- **File**: `gsm8k_sample.json`
- **Description**: 100 samples from the GSM8K test set. Used for testing divergence on mathematical reasoning tasks.

## Models to Compare (Recommended)
The following model pairs are recommended for divergence analysis:
1. **Llama 3**: `meta-llama/Meta-Llama-3-8B` vs `meta-llama/Meta-Llama-3-8B-Instruct`
2. **Mistral**: `mistralai/Mistral-7B-v0.1` vs `mistralai/Mistral-7B-Instruct-v0.1`
3. **Llama 2**: `meta-llama/Llama-2-7b-hf` vs `meta-llama/Llama-2-7b-chat-hf`
