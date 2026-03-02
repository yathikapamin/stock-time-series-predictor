# Stock Price Predictor

A time series forecasting application that uses LSTM neural networks to predict stock prices for the next 7 days.

## Features

- **Custom LSTM Model**: Trained from scratch using historical stock data
- **Real-time Data**: Fetches live stock data using Yahoo Finance API
- **Interactive UI**: Built with Streamlit for easy stock symbol input and visualization
- **7-Day Forecast**: Predicts stock prices for the next week
- **Visual Analytics**: Charts showing historical data and predictions
- **Model Persistence**: Saves trained models for faster subsequent predictions

## Project Structure

```
stock prediction/
├── data/                   # Historical stock data CSV files
├── models/                 # Trained LSTM models and scalers
├── ui/                     # Streamlit UI application
│   └── app.py             # Main UI application
├── data_fetcher.py        # Data fetching and preprocessing
├── lstm_model.py          # LSTM model architecture
├── trainer.py             # Training and prediction pipeline
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Installation

1. Clone or download this project
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Running the Application

Start the Streamlit application:

```bash
streamlit run ui/app.py
```

The application will open in your web browser at `http://localhost:8501`

### How to Use

1. Enter a stock symbol (e.g., MSFT, AAPL, GOOGL, TSLA)
2. Click "Predict Stock Price"
3. Wait for the model to train (first time takes longer)
4. View the 7-day price prediction chart and detailed results

## Model Details

### Architecture
- **Type**: LSTM (Long Short-Term Memory) Neural Network
- **Layers**: 3 LSTM layers with 50 neurons each
- **Dropout**: 20% dropout for regularization
- **Optimizer**: Adam with learning rate 0.001
- **Loss Function**: Mean Squared Error (MSE)

### Training
- **Data**: 2 years of historical stock data
- **Lookback Period**: 60 days for each prediction
- **Validation**: 20% split for validation
- **Early Stopping**: Prevents overfitting
- **Scaling**: MinMax normalization (0-1 range)

### Features
- **Input**: Previous 60 days of closing prices
- **Output**: Next day's closing price
- **Prediction**: Iterative 7-day forecast
- **Persistence**: Models saved for reuse

## Technical Components

### Data Fetcher (`data_fetcher.py`)
- Fetches historical stock data using Yahoo Finance API
- Handles data preprocessing and normalization
- Saves/loads data from CSV files
- Prepares data for LSTM training

### LSTM Model (`lstm_model.py`)
- Custom LSTM architecture for time series forecasting
- Training, prediction, and evaluation methods
- Model saving and loading functionality
- Inverse transformation of predictions

### Trainer (`trainer.py`)
- Orchestrates the training and prediction pipeline
- Handles model training for different stock symbols
- Provides unified interface for predictions
- Includes stock information and metrics

### UI Application (`ui/app.py`)
- Streamlit-based web interface
- Interactive stock symbol input
- Real-time prediction visualization
- Detailed results and statistics

## Dependencies

- `yfinance`: Stock data fetching
- `pandas`: Data manipulation
- `numpy`: Numerical operations
- `tensorflow`: Deep learning framework
- `scikit-learn`: Data preprocessing
- `streamlit`: Web UI framework
- `plotly`: Interactive charts
- `matplotlib`: Plotting support
- `joblib`: Model serialization

## Example Usage

```python
from trainer import StockPredictionTrainer

# Initialize trainer
trainer = StockPredictionTrainer()

# Train model for Microsoft
result = trainer.train_stock_model("MSFT")
print(result)

# Make 7-day prediction
predictions = trainer.predict_stock_prices("MSFT", days=7)
print(predictions)
```

## Performance Notes

- **First Prediction**: Takes 2-5 minutes (model training)
- **Subsequent Predictions**: Takes 10-30 seconds (model loading)
- **Memory Usage**: ~100-200MB during training
- **Data Requirements**: Minimum 100 data points for training

## Limitations

1. **Educational Purpose**: This is for learning and demonstration only
2. **Market Volatility**: Stock markets are inherently unpredictable
3. **External Factors**: Model doesn't account for news, events, or market sentiment
4. **No Financial Advice**: Predictions should not be used for actual trading

## Contributing

Feel free to:
- Add new features (technical indicators, sentiment analysis)
- Improve model architecture
- Enhance the UI/UX
- Add more evaluation metrics

## License

This project is for educational purposes. Use responsibly and at your own risk.

## Disclaimer

**⚠️ IMPORTANT**: This application is for educational purposes only. Stock market predictions are inherently uncertain and should not be used for making actual investment decisions. Always consult with qualified financial professionals before making any investment choices. The developers are not responsible for any financial losses incurred from using this application.
