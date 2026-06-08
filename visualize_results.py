import json
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

def main():
    with open("results/divergence_data_with_residuals.json", "r") as f:
        data = json.load(f)
    
    df = pd.DataFrame(data)
    
    # 1. Histogram of residuals
    plt.figure(figsize=(10, 6))
    plt.hist(df['residual'], bins=50, alpha=0.7, color='blue', edgecolor='black')
    plt.title("Distribution of KL Prediction Residuals")
    plt.xlabel("Residual (Absolute Error)")
    plt.ylabel("Frequency")
    plt.savefig("results/residual_hist.png")
    
    # 2. Average residual by dataset
    plt.figure(figsize=(8, 6))
    ds_means = df.groupby('dataset')['residual'].mean()
    ds_means.plot(kind='bar', color=['orange', 'green'])
    plt.title("Average KL Prediction Surprise by Dataset")
    plt.ylabel("Mean Residual")
    plt.xticks(rotation=0)
    plt.savefig("results/residual_by_ds.png")
    
    # 3. KL vs Predicted KL by dataset
    plt.figure(figsize=(10, 6))
    for ds in df['dataset'].unique():
        subset = df[df['dataset'] == ds]
        plt.scatter(subset['kl'], subset['predicted_kl'], label=ds, alpha=0.3)
    
    all_min = min(df['kl'].min(), df['predicted_kl'].min())
    all_max = max(df['kl'].max(), df['predicted_kl'].max())
    plt.plot([all_min, all_max], [all_min, all_max], 'r--')
    plt.xlabel("True KL")
    plt.ylabel("Predicted KL")
    plt.title("True vs Predicted KL by Dataset")
    plt.legend()
    plt.savefig("results/kl_scatter_by_ds.png")

    print("Visualizations saved to results/")

if __name__ == "__main__":
    main()
