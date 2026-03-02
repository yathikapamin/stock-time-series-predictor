import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import datetime
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trainer import StockPredictionTrainer

# Set page config
st.set_page_config(
    page_title="Stock Price Predictor",
    page_icon="📈",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .prediction-positive {
        color: #00cc00;
        font-weight: bold;
    }
    .prediction-negative {
        color: #ff4444;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">📈 Stock Price Predictor</h1>', unsafe_allow_html=True)

# Sidebar
st.sidebar.title("Settings")
st.sidebar.markdown("Enter a stock symbol to predict its price for the next 7 days using LSTM neural network.")

# Input section
col1, col2 = st.columns([2, 1])

with col1:
    symbol = st.text_input(
        "Stock Symbol",
        placeholder="e.g., MSFT, AAPL, GOOGL, TSLA",
        value="MSFT",
        help="Enter the stock ticker symbol"
    )

with col2:
    predict_button = st.button(
        "Predict Stock Price",
        type="primary",
        use_container_width=True
    )

# Initialize trainer
@st.cache_resource
def get_trainer():
    return StockPredictionTrainer()

trainer = get_trainer()

# Main content
if predict_button and symbol:
    if not symbol:
        st.error("Please enter a stock symbol")
    else:
        symbol = symbol.upper().strip()
        
        # Show loading spinner
        with st.spinner(f"Training model and predicting prices for {symbol}..."):
            # Get stock info
            stock_info = trainer.get_stock_info(symbol)
            
            if stock_info.get("status") == "error":
                st.error(f"Error: {stock_info['message']}")
            else:
                # Display stock info
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric(
                        "Current Price",
                        f"${stock_info['latest_price']:.2f}"
                    )
                
                with col2:
                    change_color = "normal" if stock_info['change'] >= 0 else "inverse"
                    st.metric(
                        "Daily Change",
                        f"${stock_info['change']:.2f}",
                        f"{stock_info['change_percent']:.2f}%",
                        delta_color=change_color
                    )
                
                with col3:
                    st.metric(
                        "Symbol",
                        stock_info['symbol']
                    )
                
                with col4:
                    st.metric(
                        "Data Points",
                        stock_info['data_points']
                    )
                
                # Train model and get predictions
                train_result = trainer.train_stock_model(symbol)
                
                if train_result.get("status") == "error":
                    st.error(f"Training error: {train_result['message']}")
                else:
                    # Get predictions
                    predictions_result = trainer.predict_stock_prices(symbol, days=7)
                    
                    if predictions_result.get("status") == "error":
                        st.error(f"Prediction error: {predictions_result['message']}")
                    else:
                        predictions = predictions_result['predictions']
                        
                        # Create future dates
                        last_date = pd.Timestamp.now().normalize()
                        future_dates = [last_date + datetime.timedelta(days=i+1) for i in range(7)]
                        
                        # Get historical data for chart
                        try:
                            historical_data = trainer.data_fetcher.fetch_stock_data(symbol, period="30d")
                            
                            # Create prediction chart
                            fig = make_subplots(
                                rows=1, cols=1,
                                subplot_titles=[f"{symbol} Stock Price Prediction"],
                                vertical_spacing=0.1
                            )
                            
                            # Add historical data
                            fig.add_trace(
                                go.Scatter(
                                    x=historical_data.index,
                                    y=historical_data['Close'],
                                    mode='lines',
                                    name='Historical Price',
                                    line=dict(color='blue', width=2)
                                ),
                                row=1, col=1
                            )
                            
                            # Add predictions
                            fig.add_trace(
                                go.Scatter(
                                    x=future_dates,
                                    y=predictions,
                                    mode='lines+markers',
                                    name='Predicted Price',
                                    line=dict(color='red', width=2, dash='dash'),
                                    marker=dict(size=8)
                                ),
                                row=1, col=1
                            )
                            
                            # Add last historical point to connect with predictions
                            last_historical_date = historical_data.index[-1]
                            last_historical_price = historical_data['Close'].iloc[-1]
                            
                            fig.add_trace(
                                go.Scatter(
                                    x=[last_historical_date, future_dates[0]],
                                    y=[last_historical_price, predictions[0]],
                                    mode='lines',
                                    name='Connection',
                                    line=dict(color='red', width=1, dash='dot'),
                                    showlegend=False
                                ),
                                row=1, col=1
                            )
                            
                            fig.update_layout(
                                title=f"{symbol} Stock Price Prediction - Next 7 Days",
                                xaxis_title="Date",
                                yaxis_title="Price ($)",
                                hovermode='x unified',
                                height=500,
                                showlegend=True
                            )
                            
                            st.plotly_chart(fig, use_container_width=True)
                            
                            # Display predictions table
                            st.subheader("📊 7-Day Price Predictions")
                            
                            prediction_data = []
                            for i, (date, price) in enumerate(zip(future_dates, predictions)):
                                change = price - last_historical_price if i == 0 else price - predictions[i-1]
                                change_percent = (change / (last_historical_price if i == 0 else predictions[i-1])) * 100
                                
                                prediction_data.append({
                                    'Date': date.strftime('%Y-%m-%d'),
                                    'Predicted Price': f"${price:.2f}",
                                    'Daily Change': f"${change:.2f}",
                                    'Change %': f"{change_percent:.2f}%"
                                })
                            
                            df_predictions = pd.DataFrame(prediction_data)
                            st.dataframe(df_predictions, use_container_width=True)
                            
                            # Summary statistics
                            st.subheader("📈 Prediction Summary")
                            
                            col1, col2, col3 = st.columns(3)
                            
                            with col1:
                                avg_price = np.mean(predictions)
                                st.metric(
                                    "Average Predicted Price",
                                    f"${avg_price:.2f}"
                                )
                            
                            with col2:
                                min_price = np.min(predictions)
                                st.metric(
                                    "Minimum Predicted Price",
                                    f"${min_price:.2f}"
                                )
                            
                            with col3:
                                max_price = np.max(predictions)
                                st.metric(
                                    "Maximum Predicted Price",
                                    f"${max_price:.2f}"
                                )
                            
                            # Overall trend
                            overall_change = predictions[-1] - last_historical_price
                            overall_change_percent = (overall_change / last_historical_price) * 100
                            
                            trend_emoji = "📈" if overall_change > 0 else "📉" if overall_change < 0 else "➡️"
                            trend_class = "prediction-positive" if overall_change > 0 else "prediction-negative"
                            
                            st.markdown(f"""
                            <div class="metric-card">
                                <h3>{trend_emoji} Overall 7-Day Trend</h3>
                                <p class="{trend_class}">
                                    ${overall_change:.2f} ({overall_change_percent:.2f}%)
                                </p>
                                <p>From ${last_historical_price:.2f} to ${predictions[-1]:.2f}</p>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            # Model information
                            with st.expander("🤖 Model Information"):
                                st.write("""
                                **Model Architecture:**
                                - LSTM Neural Network with 3 layers
                                - 50 neurons per LSTM layer
                                - Dropout layers for regularization
                                - Adam optimizer with MSE loss function
                                
                                **Training Details:**
                                - Uses 2 years of historical data
                                - 60-day lookback period for predictions
                                - Early stopping to prevent overfitting
                                - MinMax scaling for data normalization
                                
                                **Note:** This is for educational purposes only. Stock market predictions are inherently uncertain and should not be used for actual trading decisions.
                                """)
                        
                        except Exception as e:
                            st.error(f"Error creating chart: {str(e)}")

# Instructions
st.sidebar.markdown("---")
st.sidebar.markdown("### Instructions:")
st.sidebar.markdown("""
1. Enter a stock symbol (e.g., MSFT)
2. Click 'Predict Stock Price'
3. View the 7-day forecast
4. Analyze the trend and predictions

**Note:** First-time predictions may take longer as the model needs to be trained.
""")

# Disclaimer
st.sidebar.markdown("### ⚠️ Disclaimer:")
st.sidebar.markdown("""
This tool is for educational purposes only. Stock predictions are not financial advice. Always consult with financial professionals before making investment decisions.
""")
