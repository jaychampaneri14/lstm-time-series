# LSTM Time Series Forecasting

Stacked LSTM with self-attention for multivariate energy consumption forecasting.

## Features
- Synthetic hourly energy dataset with temperature, humidity, time features
- 3-layer stacked LSTM with attention over time steps
- Cyclical encoding for hour/day features (sin/cos)
- Early stopping + ReduceLROnPlateau
- MAE, RMSE, R², MAPE evaluation metrics

## Setup

```bash
pip install -r requirements.txt
python main.py
```

## Output
- `predictions.png` — actual vs predicted + residuals
- `loss.png` — training/validation loss
- `lstm_model.pth` — saved model weights
