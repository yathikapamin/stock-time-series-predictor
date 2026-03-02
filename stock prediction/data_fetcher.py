import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

class StockDataFetcher:
    def __init__(self):
        self.data_dir = "data"
        
    def fetch_stock_data(self, symbol, period="2y"):
        """
        Fetch historical stock data for given symbol
        
        Args:
            symbol (str): Stock symbol (e.g., 'MSFT')
            period (str): Period to fetch data ('1d', '5d', '1mo', '3mo', '6mo', '1y', '2y', '5y', '10y', 'ytd', 'max')
        
        Returns:
            pd.DataFrame: Historical stock data
        """
        try:
            stock = yf.Ticker(symbol)
            data = stock.history(period=period)
            
            if data.empty:
                raise ValueError(f"No data found for symbol {symbol}")
                
            # Save data to CSV
            filename = f"{self.data_dir}/{symbol}_data.csv"
            os.makedirs(self.data_dir, exist_ok=True)
            data.to_csv(filename)
            
            return data
            
        except Exception as e:
            raise Exception(f"Error fetching data for {symbol}: {str(e)}")
    
    def load_stock_data(self, symbol):
        """
        Load existing stock data from CSV
        
        Args:
            symbol (str): Stock symbol
        
        Returns:
            pd.DataFrame: Historical stock data
        """
        filename = f"{self.data_dir}/{symbol}_data.csv"
        
        if not os.path.exists(filename):
            raise FileNotFoundError(f"No data file found for {symbol}")
            
        data = pd.read_csv(filename, index_col=0, parse_dates=True)
        return data
    
    def prepare_data_for_lstm(self, data, lookback=60):
        """
        Prepare data for LSTM training
        
        Args:
            data (pd.DataFrame): Stock data
            lookback (int): Number of previous days to use for prediction
        
        Returns:
            tuple: (X, y) arrays for LSTM training
        """
        # Use 'Close' price for prediction
        close_prices = data['Close'].values.reshape(-1, 1)
        
        # Normalize data
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(close_prices)
        
        X, y = [], []
        for i in range(lookback, len(scaled_data)):
            X.append(scaled_data[i-lookback:i, 0])
            y.append(scaled_data[i, 0])
            
        return np.array(X), np.array(y), scaler
    
    def get_latest_data(self, symbol, days=60):
        """
        Get latest data for prediction
        
        Args:
            symbol (str): Stock symbol
            days (int): Number of recent days to fetch
        
        Returns:
            np.array: Latest data for prediction
        """
        data = self.fetch_stock_data(symbol, period=f"{days}d")
        close_prices = data['Close'].values.reshape(-1, 1)
        
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(close_prices)
        
        return scaled_data[-60:].reshape(1, -1, 1), scaler
