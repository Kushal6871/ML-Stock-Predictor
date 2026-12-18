import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import yfinance as yf

class LSTM_Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=7,
            hidden_size=8,
            num_layers=2,
            dropout=0.5,
            batch_first=True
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
        torch.load("lstm_weights.pt", map_location=torch.device("cpu"), weights_only=True)
    )
    model.eval()
    x_scaler = joblib.load("x_scaler.pkl")
    y_scaler = joblib.load("y_scaler.pkl")
    return model, x_scaler, y_scaler

model, x_scaler, y_scaler = load_artifacts()

st.title("Welcome to my LSTM Stock Return Predictor")
ticker = st.text_input("Enter a stock ticker:", "NVDA").strip().upper()

if ticker:
    Stock_Data = yf.download(ticker, period="5y", progress=False)
   
    if Stock_Data.empty:
        st.error(f"No data found for ticker '{ticker}'. Please check the symbol.")
        st.stop()

    if isinstance(Stock_Data.columns, pd.MultiIndex):
        Stock_Data.columns = Stock_Data.columns.get_level_values(0)

    Stock_Data.ffill(inplace=True)

    Stock_Data['MA_5'] = Stock_Data['Close'].rolling(5).mean()
    Stock_Data['MA_10'] = Stock_Data['Close'].rolling(10).mean()
    Stock_Data['MA_20'] = Stock_Data['Close'].rolling(20).mean()
    Stock_Data['MA_20_ratio'] = (Stock_Data['Close'] / Stock_Data['MA_20']) - 1

    for i in range(1, 6):
        Stock_Data[f'Close_t-{i}'] = Stock_Data['Close'].shift(i)

    delta = Stock_Data['Close'].diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    RS = gains.rolling(14).mean() / losses.rolling(14).mean()
    Stock_Data["RSI_14"] = 100 - (100 / (1 + RS))

    EMA_12 = Stock_Data['Close'].ewm(span=12, adjust=False).mean()
    EMA_26 = Stock_Data['Close'].ewm(span=26, adjust=False).mean()
    Stock_Data['MACD'] = EMA_12 - EMA_26
    Stock_Data['MACD_Signal'] = Stock_Data['MACD'].ewm(span=9, adjust=False).mean()
    Stock_Data['MACD_Histogram'] = Stock_Data['MACD_Signal'] - Stock_Data['MACD']

    Stock_Data['Return'] = Stock_Data['Close'].pct_change() * 100
    Stock_Data['Return_t-1'] = Stock_Data['Return'].shift(1)
    Stock_Data['Volume_Ratio'] = Stock_Data['Volume'] / Stock_Data['Volume'].rolling(20).mean()
    Stock_Data['Volatility_20'] = Stock_Data['Return'].rolling(20).std()

    Stock_Data.dropna(inplace=True)

    features = ['MA_20_ratio','RSI_14','Return','MACD_Histogram','Return_t-1','Volume_Ratio','Volatility_20']

    if len(Stock_Data) < 60:
        st.warning("Not enough historical data (need at least 60 valid trading days) to make a prediction.")
        st.stop()

    latest_data = Stock_Data[features].tail(60).values
    latest_scaled = x_scaler.transform(latest_data)
    live_tensor = torch.tensor(latest_scaled, dtype=torch.float32).unsqueeze(0)

    with torch.inference_mode():
        raw_pred = model(live_tensor).numpy()

    final_prediction = y_scaler.inverse_transform(raw_pred)[0][0]

    current_price = float(Stock_Data["Close"].iloc[-1])
    pct_return = float(final_prediction)
    predicted_price = current_price * (1 + pct_return/100)
    col1,col2 = st.columns(2)
    with col1:
        st.metric(label=f"{ticker} Current Close",value = f"${current_price:,.2f}")

    with col2:
        st.metric(label=f"{ticker} Predicted 5-Day Price", value= f"${predicted_price:,.2f}", delta=f"{pct_return:+.2f}%")
    st.write("Debug - Raw scaled prediction:", float(raw_pred[0][0]))
    st.write("Debug - Feature means:", latest_scaled.mean(axis=0).round(2))
    st.write("Training feature means (`x_scaler.mean_`):", np.round(x_scaler.mean_, 3))
st.write("Training feature stds (`x_scaler.scale_`):", np.round(x_scaler.scale_, 3))
if hasattr(x_scaler, "feature_names_in_"):
    st.write("Exact training feature names:", list(x_scaler.feature_names_in_))

    st.subheader(f"{ticker} — Last 60 Trading Days")
    st.line_chart(Stock_Data["Close"].tail(60))
    with st.expander("⚠️ Important Disclaimer"):
        st.markdown(
            """
            * **Not Financial Advice:** This tool is a personal machine learning project built for educational purposes only.
            * **Model Limitations:** LSTM predictions rely solely on historical price and volume indicators and cannot account for news, earnings, or macroeconomic events.   Past performance does not guarantee future results.
        """
    )
