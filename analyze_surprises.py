import json
import numpy as np
from collections import defaultdict

def main():
    with open("results/divergence_data_with_residuals.json", "r") as f:
        data = json.load(f)
    
    # Sort by residual descending
    surprises = sorted(data, key=lambda x: x["residual"], reverse=True)
    
    print("=== Top 20 Most Surprising Tokens (Overall) ===")
    for i in range(20):
        s = surprises[i]
        print(f"{i+1}. Token: '{s['token']}' | Dataset: {s['dataset']} | True KL: {s['kl']:.4f} | Pred KL: {s['predicted_kl']:.4f} | Residual: {s['residual']:.4f}")
    
    # Analyze by dataset
    ds_surprises = defaultdict(list)
    for s in data:
        ds_surprises[s["dataset"]].append(s)
    
    for ds, items in ds_surprises.items():
        print(f"\n=== Top 10 Surprising Tokens in {ds} ===")
        sorted_items = sorted(items, key=lambda x: x["residual"], reverse=True)
        for i in range(10):
            s = sorted_items[i]
            # Try to get some context
            # We need to find other tokens from the same sample and token_idx
            sample_idx = s["sample_idx"]
            token_idx = s["token_idx"]
            
            # Reconstruct context from the same sample
            context_tokens = [x["token"] for x in items if x["sample_idx"] == sample_idx]
            start = max(0, token_idx - 5)
            end = min(len(context_tokens), token_idx + 5)
            context_str = "".join(context_tokens[start:end]).replace(" ", " ")
            
            print(f"{i+1}. '{s['token']}' in context: '...{context_str}...' | Res: {s['residual']:.4f}")

    # Token type analysis
    token_residuals = defaultdict(list)
    for s in data:
        token_residuals[s["token"]].append(s["residual"])
    
    avg_token_residual = {t: np.mean(res) for t, res in token_residuals.items() if len(res) > 5}
    sorted_avg = sorted(avg_token_residual.items(), key=lambda x: x[1], reverse=True)
    
    print("\n=== Tokens with Highest Average Surprise (min 5 occurrences) ===")
    for i in range(10):
        t, res = sorted_avg[i]
        print(f"{i+1}. Token: '{t}' | Avg Residual: {res:.4f}")

if __name__ == "__main__":
    main()
