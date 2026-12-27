# RNN, LSTM and GRU Sequence Forecasting

Compare SimpleRNN, LSTM and GRU models on a reproducible synthetic time-series forecasting task.

## Run

```bash
pip install -r requirements.txt
python train.py --epochs 15
```

The script generates a noisy sine-wave series, creates sliding windows, trains all three models, prints test MAE, and saves prediction plots and models to `outputs/`.

This makes the project runnable immediately without a separate dataset download.
