# Resources Catalog

## Summary
This catalog contains papers, datasets, and code repositories gathered for researching the divergence between base and instruct models.

## Papers
| Title | Authors | Year | File | Key Info |
|-------|---------|------|------|----------|
| The Unlocking Spell on Base LLMs | Lin et al. | 2024 | papers/lin_2024_unlocking_spell.pdf | Alignment is stylistic; knowledge in base. |
| What makes Reasoning Models Different? | Liu et al. | 2025 | papers/liu_2025_reasoning_models.pdf | Compares base/instruct/reasoning models. |
| A Tale of Trust and Accuracy | Cuconasu et al. | 2024 | papers/cuconasu_2024_trust_accuracy.pdf | Base vs Instruct in RAG. |
| The False Promise of Imitating Proprietary LLMs | Gudibande et al. | 2023 | papers/gudibande_2023_false_promise.pdf | Imitation captures style, not capability. |
| LIMA: Less Is More for Alignment | Zhou et al. | 2023 | papers/zhou_2023_lima.pdf | 1k examples sufficient for alignment. |
| Divergent Token Metrics | Deiseroth et al. | 2024 | papers/deiseroth_2024_divergent_token_metrics.pdf | Metrics for token-level divergence. |

## Datasets
| Name | Source | Samples | Task | Location |
|------|--------|---------|------|----------|
| Alpaca Sample | tatsu-lab/alpaca | 100 | Instructions | datasets/alpaca_sample.json |
| GSM8K Sample | openai/gsm8k | 100 | Reasoning | datasets/gsm8k_sample.json |

## Code Repositories
| Name | URL | Purpose | Location |
|------|-----|---------|----------|
| URIAL | https://github.com/Re-Align/URIAL | Tuning-free alignment | code/URIAL |
| Divergent_Tokens | https://github.com/Aleph-Alpha-Research/Divergent_Tokens | Divergence metrics implementation | code/Divergent_Tokens |

## Recommendations for Experiment Design
1. **Models**: Use Llama-3-8B (Base) and Llama-3-8B-Instruct.
2. **Task**: Run models on Alpaca (Style) and GSM8K (Reasoning) samples.
3. **Metric**: Compute token-level KL divergence between model logits.
4. **Predictor**: Train a simple MLP on hidden states of the base model to predict KL divergence.
5. **Analysis**: Look for tokens where $| \text{observed KL} - \text{predicted KL} |$ is maximized.
