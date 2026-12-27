import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error
from tensorflow.keras import layers, models

def make_windows(series, window=30):
    X, y = [], []
    for i in range(len(series) - window):
        X.append(series[i:i+window])
        y.append(series[i+window])
    return np.array(X)[..., None], np.array(y)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=15)
    args = p.parse_args()
    if args.epochs <= 0:
        raise SystemExit("--epochs must be a positive integer.")
    tf.keras.utils.set_random_seed(42)
    t = np.linspace(0, 100, 3000)
    series = np.sin(t) + 0.25*np.sin(3*t) + np.random.normal(0, 0.08, len(t))
    X, y = make_windows(series)
    split = int(len(X)*0.8)
    X_train, X_test, y_train, y_test = X[:split], X[split:], y[:split], y[split:]
    out = Path("outputs"); out.mkdir(exist_ok=True)

    builders = {
        "SimpleRNN": layers.SimpleRNN,
        "LSTM": layers.LSTM,
        "GRU": layers.GRU,
    }
    scores = {}
    for name, recurrent_layer in builders.items():
        model = models.Sequential([layers.Input((30, 1)), recurrent_layer(48), layers.Dense(1)])
        model.compile(optimizer="adam", loss="mse")
        model.fit(X_train, y_train, validation_split=0.1, epochs=args.epochs,
                  batch_size=32, verbose=1,
                  callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])
        pred = model.predict(X_test, verbose=0).ravel()
        mae = mean_absolute_error(y_test, pred)
        scores[name] = mae
        model.save(out / f"{name.lower()}_forecast.keras")
        plt.figure(figsize=(10, 4))
        plt.plot(y_test[:250], label="Actual")
        plt.plot(pred[:250], label="Predicted")
        plt.title(f"{name} Forecast (MAE={mae:.4f})")
        plt.legend(); plt.tight_layout()
        plt.savefig(out / f"{name.lower()}_forecast.png"); plt.close()
        print(f"{name} test MAE: {mae:.5f}")
    (out / "comparison.txt").write_text("\n".join(f"{k}: MAE={v:.5f}" for k,v in scores.items()))
    print("Saved models, plots and comparison in outputs/")

if __name__ == "__main__":
    main()
