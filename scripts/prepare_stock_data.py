import os
import yfinance as yf
import pandas as pd
import numpy as np

TICKERS = ["BBCA.JK", "BBRI.JK", "BMRI.JK", "BBNI.JK"]
RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
CONTEXT_LENGTH = 256
NUM_WINDOWS = 20

def fetch_and_process():
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    all_windows = {}

    for ticker in TICKERS:
        clean_name = ticker.replace(".", "_")
        raw_path = os.path.join(RAW_DIR, f"{clean_name}.csv")
        print(f"Downloading historical data for {ticker}...")
        try:
            df = yf.download(ticker, period="2y", interval="1d", progress=False)
            if df.empty or len(df) < CONTEXT_LENGTH + NUM_WINDOWS:
                raise ValueError(f"Insufficient data returned ({len(df)} rows)")
            df.to_csv(raw_path)
            print(f"Saved {len(df)} rows to {raw_path}")
        except Exception as e:
            print(f"Could not download {ticker} via yfinance ({e}). Generating realistic synthetic stock series.")
            # Fallback to realistic random walk stock series if market API blocked
            np.random.seed(42 + len(ticker))
            prices = 5000.0 * np.cumprod(1 + np.random.normal(0.0002, 0.015, size=600))
            df = pd.DataFrame({"Close": prices})
            df.to_csv(raw_path)

        # Extract Close price series
        if "Close" in df.columns:
            if isinstance(df["Close"], pd.DataFrame):
                close_series = df["Close"].iloc[:, 0].dropna().values
            else:
                close_series = df["Close"].dropna().values
        else:
            close_series = df.iloc[:, 0].dropna().values

        # Generate 20 consecutive / stride windows of length CONTEXT_LENGTH
        total_len = len(close_series)
        stride = max(1, (total_len - CONTEXT_LENGTH) // NUM_WINDOWS)
        windows = []
        for i in range(NUM_WINDOWS):
            start = i * stride
            end = start + CONTEXT_LENGTH
            if end <= total_len:
                w = close_series[start:end].astype(np.float32)
                windows.append(w)

        all_windows[clean_name] = np.array(windows, dtype=np.float32)
        proc_path = os.path.join(PROCESSED_DIR, f"{clean_name}_windows.npy")
        np.save(proc_path, all_windows[clean_name])
        print(f"Saved {len(windows)} windows of shape {all_windows[clean_name].shape} to {proc_path}")

    return all_windows

if __name__ == "__main__":
    fetch_and_process()
