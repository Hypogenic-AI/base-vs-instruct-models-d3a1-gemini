# Base vs. Instruct Model Divergence Research

This project explores the token-level divergence between base and instruct LLMs by training a "Divergence Predictor" to identify "surprising" shifts in probability distributions.

## Key Findings
- **Predictability**: Approximately 41.5% of the KL divergence between Qwen2.5-1.5B and its Instruct version can be predicted from the base model's intermediate hidden states.
- **Task Sensitivity**: Mathematical reasoning tasks (GSM8K) show much more "surprising" (unpredictable) divergence compared to stylistic instruction following (Alpaca).
- **Critical Tokens**: Surprising tokens often mark problem constraints, transitions in reasoning, or structural template markers.

## Project Structure
- `collect_divergence.py`: Script to extract KL divergence and hidden states from model pairs.
- `train_predictor.py`: Trains an MLP to predict KL divergence.
- `analyze_surprises.py`: Identifies and contextually analyzes high-residual tokens.
- `visualize_results.py`: Generates performance and analysis plots.
- `results/`: Directory containing data, residuals, and visualizations.
- `REPORT.md`: Detailed research report with full findings and analysis.

## How to Reproduce
1. Install dependencies:
   ```bash
   uv pip install torch transformers datasets numpy scikit-learn matplotlib pandas tqdm accelerate
   ```
2. Run data collection:
   ```bash
   python collect_divergence.py --samples_per_dataset 15
   ```
3. Train the predictor:
   ```bash
   python train_predictor.py
   ```
4. Analyze and visualize:
   ```bash
   python analyze_surprises.py
   python visualize_results.py
   ```

## Requirements
- Python 3.10+
- CUDA-capable GPU (RTX A6000 used for this research)
- ~50GB disk space for model weights and data
