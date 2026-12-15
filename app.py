import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import yfinance as yf

st.set_page_config(
    page_title="LSTM Stock Return Predictor", page_icon="📈", layout="wide"
)


class LSTM_Model(nn.Module):

  def __init__(self):
    super().__init__()
    self.lstm = nn.LSTM(
        input_size=7,
        hidden_size=8,
        num_layers=2,
        dropout=0.5,
        batch_first=True,
    )
    self.fc = nn.Linear(8, 1)

  def forward(self, x):
    output, _ = self.lstm(x)
    output = output[:, -1, :]
    output = self.fc(output)
    return output


@st.cache_resource
def load_artifacts():
  model = LSTM_Model()
  model.load_state_dict(
      torch.load("lstm_weights.pt", map_location=torch.device("cpu"))
  )
  model.eval()
  x_scaler = joblib.load("x_scaler.pkl")
  y_scaler = joblib.load("y_scaler.pkl")
  return model, x_scaler, y_scaler


def build_features(df):
  df = df.copy()
  if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

  df["MA_20"] = df["Close"].rolling(20).mean()
  df["MA_20_ratio"] = (df["Close"] / df["MA_20"]) - 1

  delta = df["Close"].diff()
  gains = delta.clip(lower=0)
  losses = -delta.clip(upper=0)
  avg_gains = gains.rolling(14).mean()
  avg_losses = losses.rolling(14).mean()
  rs = avg_gains / avg_losses
  df["RSI_14"] = 100 - (100 / (1 + rs))

  ema_12 = df["Close"].ewm(span=12, adjust=False).mean()
  ema_26 = df["Close"].ewm(span=26, adjust=False).mean()
  df["MACD"] = ema_12 - ema_26
  df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
  df["MACD_Histogram"] = df["MACD_Signal"] - df["MACD"]

  df.ffill(inplace=True)
  df["Return"] = df["Close"].pct_change() * 100
  df["Return_t-1"] = df["Return"].shift(1)
  df["Volume_Ratio"] = df["Volume"] / df["Volume"].rolling(20).mean()
  df["Volatility_20"] = df["Return"].rolling(20).std()

  df.dropna(inplace=True)
  return df


st.title("📈 PyTorch LSTM 5-Day Stock Return Predictor")
st.write(
    "Predicts the **next 5-day cumulative percentage return** using a 2-layer"
    " PyTorch LSTM trained on normalized technical indicators."
)

with st.sidebar:
  st.header("Settings")
  ticker = (
      st.text_input("Stock Ticker Symbol", value="NVDA").strip().upper()
  )
  run_btn = st.button("Run Forecast", type="primary")
  st.divider()
  st.subheader("Model Validation Summary")
  st.write("• **Architecture:** 2-Layer LSTM (hidden=8, dropout=0.5)")
  st.write("• **Lookback Window:** 60 trading days")
  st.write("• **LSTM Test L1 Loss:** `0.5626`")
  st.write("• **Zero-Return Baseline Loss:** `0.5682`")

try:
  model, x_scaler, y_scaler = load_artifacts()
except Exception as e:
  st.error(f"Could not load model or scalers: {e}")
  st.info(
      "Make sure 'lstm_weights.pt', 'x_scaler.pkl', and 'y_scaler.pkl' are in"
      " the same folder as app.py."
  )
  st.stop()

if ticker:
  with st.spinner(f"Fetching market data for {ticker}..."):
    raw_df = yf.download(ticker, period="1y", progress=False)

  if raw_df.empty:
    st.error(
        f"No data found for ticker '{ticker}'. Please check the symbol and try"
        " again."
    )
    st.stop()

  processed_df = build_features(raw_df)
  features = [
      "MA_20_ratio",
      "RSI_14",
      "Return",
      "MACD_Histogram",
      "Return_t-1",
      "Volume_Ratio",
      "Volatility_20",
  ]

  if len(processed_df) < 60:
    st.error("Not enough historical trading days to build a 60-day sequence.")
    st.stop()

  latest_window = processed_df[features].tail(60).values
  latest_scaled = x_scaler.transform(latest_window)
  live_tensor = torch.tensor(latest_scaled).float().unsqueeze(0)

  with torch.inference_mode():
    raw_pred = model(live_tensor).numpy()

  predicted_return = float(y_scaler.inverse_transform(raw_pred)[0][0])
  latest_close = float(processed_df["Close"].iloc[-1])
  implied_price = latest_close * (1 + predicted_return / 100.0)

  col1, col2, col3 = st.columns(3)
  col1.metric("Latest Closing Price", f"${latest_close:,.2f}")
  col2.metric(
      "Predicted 5-Day Return",
      f"{predicted_return:+.2f}%",
      delta=f"{predicted_return:+.2f}%",
  )
  col3.metric("Implied 5-Day Target Price", f"${implied_price:,.2f}")

  st.subheader(f"{ticker} Closing Price (Past Year)")
  st.line_chart(processed_df["Close"])

  chart_col1, chart_col2 = st.columns(2)
  with chart_col1:
    st.subheader("RSI (14-Day)")
    st.line_chart(processed_df["RSI_14"].tail(90))
  with chart_col2:
    st.subheader("20-Day Rolling Volatility (%)")
    st.line_chart(processed_df["Volatility_20"].tail(90))

  with st.expander("Methodology & Limitations (Click to Expand)"):
    st.write(
        """
            - **Stationary Target:** Rather than predicting raw dollar prices (which causes naive lag-copying), this model predicts 5-day cumulative percentage returns.
            - **Leakage Prevention:** Trained using chronological 60/20/20 splits with a 5-day purge gap and scalers fit strictly on training data.
            - **Disclaimer:** Financial time-series data has a low signal-to-noise ratio. This project is built for educational and research demonstration purposes only, not financial advice.
            """
    )
