import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import json
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import os

class KLPredictor(nn.Module):
    def __init__(self, input_dim, hidden_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, x):
        return self.net(x).squeeze(-1)

def main():
    print("Loading data...")
    with open("results/divergence_data.json", "r") as f:
        data = json.load(f)
    
    X = np.array([item["hidden_state"] for item in data])
    y = np.array([item["kl"] for item in data])
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # To torch
    X_train = torch.FloatTensor(X_train)
    y_train = torch.FloatTensor(y_train)
    X_test = torch.FloatTensor(X_test)
    y_test = torch.FloatTensor(y_test)
    
    train_ds = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = KLPredictor(X.shape[1]).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    
    print(f"Training on {device}...")
    epochs = 50
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            pred = model(batch_X)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss/len(train_loader):.6f}")
    
    # Evaluate
    model.eval()
    with torch.no_grad():
        preds = model(X_test.to(device)).cpu().numpy()
        y_true = y_test.numpy()
        
        mse = mean_squared_error(y_true, preds)
        r2 = r2_score(y_true, preds)
        print(f"Test MSE: {mse:.6f}")
        print(f"Test R2: {r2:.6f}")
        
        # Calculate residuals on the whole dataset to find "surprises"
        all_preds = []
        # Process in batches to avoid OOM
        for i in range(0, len(X), 128):
            batch_X = torch.FloatTensor(X[i:i+128]).to(device)
            batch_preds = model(batch_X).cpu().numpy()
            all_preds.extend(batch_preds.tolist())
        
        all_preds = np.array(all_preds)
        residuals = np.abs(all_preds - y)
        
    # Store residuals back in the data
    # Remove hidden states to save space in the residuals file
    for i in range(len(data)):
        data[i]["predicted_kl"] = float(all_preds[i])
        data[i]["residual"] = float(residuals[i])
        del data[i]["hidden_state"]
    
    os.makedirs("results", exist_ok=True)
    with open("results/divergence_data_with_residuals.json", "w") as f:
        json.dump(data, f)
    
    # Plotting
    plt.figure(figsize=(10, 6))
    plt.scatter(y_true, preds, alpha=0.3)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--')
    plt.xlabel("True KL")
    plt.ylabel("Predicted KL")
    plt.title(f"KL Predictor Performance (R2={r2:.3f})")
    plt.savefig("results/predictor_performance.png")
    print("Results and plot saved to results/")

if __name__ == "__main__":
    main()
