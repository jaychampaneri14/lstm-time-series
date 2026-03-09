"""
LSTM Time Series Predictor
Stacked LSTM with attention for multivariate time series forecasting.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')


def generate_multivariate_ts(n=2000, seed=42):
    """Generate multivariate energy consumption time series."""
    np.random.seed(seed)
    t = np.arange(n)

    # Temperature (seasonal + trend + noise)
    temperature = 15 + 10 * np.sin(2 * np.pi * t / 365) + np.random.normal(0, 2, n)

    # Humidity (correlated with temperature)
    humidity = 60 - 0.5 * temperature + np.random.normal(0, 5, n)

    # Hour of day pattern
    hour_pattern = np.sin(2 * np.pi * (t % 24) / 24)

    # Energy consumption (depends on all above)
    energy = (
        100
        + 5  * np.abs(temperature - 20)   # high/low temp increases energy
        + 20 * (hour_pattern > 0.5)         # daytime peak
        - 0.2 * humidity
        + 0.5 * t / n * 20                  # slow upward trend
        + np.random.normal(0, 8, n)
    )

    dates = pd.date_range(start='2021-01-01', periods=n, freq='H')
    return pd.DataFrame({
        'datetime':   dates,
        'temperature': temperature,
        'humidity':    humidity,
        'hour_sin':    np.sin(2 * np.pi * (t % 24) / 24),
        'hour_cos':    np.cos(2 * np.pi * (t % 24) / 24),
        'day_sin':     np.sin(2 * np.pi * (t // 24 % 7) / 7),
        'day_cos':     np.cos(2 * np.pi * (t // 24 % 7) / 7),
        'energy':      energy
    })


class StackedLSTMAttention(nn.Module):
    """Stacked LSTM with self-attention for sequence-to-one forecasting."""
    def __init__(self, input_size, hidden_size=128, num_layers=3, dropout=0.2, output_size=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                             batch_first=True, dropout=dropout if num_layers > 1 else 0)
        # Attention
        self.attn_w = nn.Linear(hidden_size, 1)
        # Output head
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, output_size)
        )

    def forward(self, x):
        out, (hn, _) = self.lstm(x)
        # Attention over time steps
        attn_scores = torch.softmax(self.attn_w(out), dim=1)
        context = (out * attn_scores).sum(dim=1)
        return self.head(context)


def prepare_data(df, feature_cols, target_col, seq_len=48, horizon=1):
    """Prepare input/output pairs."""
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    X_scaled = scaler_X.fit_transform(df[feature_cols])
    y_scaled = scaler_y.fit_transform(df[[target_col]])

    X_seqs, y_seqs = [], []
    for i in range(len(X_scaled) - seq_len - horizon + 1):
        X_seqs.append(X_scaled[i:i + seq_len])
        y_seqs.append(y_scaled[i + seq_len:i + seq_len + horizon])

    X_arr = np.array(X_seqs, dtype=np.float32)
    y_arr = np.array(y_seqs, dtype=np.float32).reshape(-1, horizon)
    return X_arr, y_arr, scaler_X, scaler_y


def train_model(model, train_loader, val_loader, optimizer, criterion, scheduler, epochs, device):
    history = {'tr_loss': [], 'va_loss': []}
    best_val_loss = float('inf')
    patience = 10
    p_cnt = 0

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(Xb)
            loss = criterion(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += loss.item()
        tr_loss /= len(train_loader)

        model.eval()
        va_loss = 0
        with torch.no_grad():
            for Xb, yb in val_loader:
                Xb, yb = Xb.to(device), yb.to(device)
                va_loss += criterion(model(Xb), yb).item()
        va_loss /= len(val_loader)
        scheduler.step(va_loss)

        history['tr_loss'].append(tr_loss)
        history['va_loss'].append(va_loss)

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            p_cnt = 0
        else:
            p_cnt += 1
        if p_cnt >= patience:
            print(f"  Early stopping at epoch {epoch}")
            break
        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}: Train={tr_loss:.6f}, Val={va_loss:.6f}")

    model.load_state_dict(best_state)
    return history


@torch.no_grad()
def predict_all(model, loader, scaler_y, device):
    model.eval()
    preds, actuals = [], []
    for Xb, yb in loader:
        pred = model(Xb.to(device)).cpu().numpy()
        preds.append(pred)
        actuals.append(yb.numpy())
    preds   = scaler_y.inverse_transform(np.vstack(preds))
    actuals = scaler_y.inverse_transform(np.vstack(actuals))
    return preds.ravel(), actuals.ravel()


def plot_predictions(actual, predicted, save_path='predictions.png'):
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    n = min(500, len(actual))
    axes[0].plot(actual[:n], 'b-', lw=1, alpha=0.8, label='Actual')
    axes[0].plot(predicted[:n], 'r-', lw=1, alpha=0.8, label='Predicted')
    axes[0].set_title('Energy Consumption Forecast (LSTM with Attention)')
    axes[0].set_ylabel('Energy (kWh)'); axes[0].legend(); axes[0].grid(True, alpha=0.3)

    residuals = actual[:n] - predicted[:n]
    axes[1].fill_between(range(n), residuals, 0, alpha=0.4, color='orange')
    axes[1].axhline(0, color='black', lw=1)
    axes[1].set_ylabel('Residual'); axes[1].set_xlabel('Time Step')
    axes[1].set_title('Prediction Residuals'); axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Predictions plot saved to {save_path}")


def main():
    print("=" * 60)
    print("LSTM TIME SERIES FORECASTING")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    df = generate_multivariate_ts(2000)
    print(f"Time series: {len(df)} hourly samples")

    FEAT_COLS  = ['temperature', 'humidity', 'hour_sin', 'hour_cos', 'day_sin', 'day_cos']
    TARGET_COL = 'energy'
    SEQ_LEN    = 48   # 2 days lookback
    HORIZON    = 1

    X, y, sc_X, sc_y = prepare_data(df, FEAT_COLS, TARGET_COL, SEQ_LEN, HORIZON)
    print(f"Sequences: {len(X)}")

    n1 = int(len(X) * 0.7)
    n2 = int(len(X) * 0.85)
    X_tr, y_tr = torch.FloatTensor(X[:n1]),  torch.FloatTensor(y[:n1])
    X_va, y_va = torch.FloatTensor(X[n1:n2]),torch.FloatTensor(y[n1:n2])
    X_te, y_te = torch.FloatTensor(X[n2:]),  torch.FloatTensor(y[n2:])

    tr_ld = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)
    va_ld = DataLoader(TensorDataset(X_va, y_va), batch_size=64)
    te_ld = DataLoader(TensorDataset(X_te, y_te), batch_size=64)

    model     = StackedLSTMAttention(len(FEAT_COLS), hidden_size=128, num_layers=3).to(device)
    params    = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {params:,}")

    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.HuberLoss()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    print("\n--- Training ---")
    history = train_model(model, tr_ld, va_ld, optimizer, criterion, scheduler, epochs=80, device=device)

    # Evaluate
    predicted, actual = predict_all(model, te_ld, sc_y, device)
    mae  = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2   = r2_score(actual, predicted)
    mape = np.mean(np.abs((actual - predicted) / (actual + 1e-9))) * 100
    print(f"\nTest Set: MAE={mae:.2f}, RMSE={rmse:.2f}, R²={r2:.4f}, MAPE={mape:.2f}%")

    plot_predictions(actual, predicted)

    plt.figure(figsize=(8, 5))
    plt.plot(history['tr_loss'], label='Train'); plt.plot(history['va_loss'], label='Val')
    plt.title('Training Loss'); plt.xlabel('Epoch'); plt.legend(); plt.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig('loss.png', dpi=150); plt.close()

    torch.save(model.state_dict(), 'lstm_model.pth')
    print("Model saved to lstm_model.pth")
    print("\n✓ LSTM Time Series complete!")


if __name__ == '__main__':
    main()
