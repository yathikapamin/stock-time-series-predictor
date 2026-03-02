import numpy as np
import pandas as pd
from data_fetcher import StockDataFetcher
from lstm_model import LSTMStockPredictor
from sklearn.model_selection import train_test_split
import os

class StockPredictionTrainer:
    def __init__(self, lookback=60):
        self.data_fetcher = StockDataFetcher()
        self.predictor = LSTMStockPredictor(lookback=lookback)
        self.lookback = lookback
        
    def train_stock_model(self, symbol, retrain=False):
        """
        Train a model for a specific stock symbol
        
        Args:
            symbol (str): Stock symbol (e.g., 'MSFT')
            retrain (bool): Whether to retrain even if model exists
        
        Returns:
            dict: Training results and metrics
        """
        # Check if model already exists
        model_path = f"models/{symbol}_lstm_model.h5"
        if os.path.exists(model_path) and not retrain:
            print(f"Model for {symbol} already exists. Loading existing model.")
            self.predictor.load_model(symbol)
            return {"status": "loaded", "symbol": symbol}
        
        print(f"Training model for {symbol}...")
        
        # Fetch historical data
        try:
            data = self.data_fetcher.fetch_stock_data(symbol, period="2y")
            print(f"Fetched {len(data)} days of data for {symbol}")
        except Exception as e:
            return {"status": "error", "message": f"Failed to fetch data: {str(e)}"}
        
        # Prepare data for LSTM
        try:
            X, y, scaler = self.data_fetcher.prepare_data_for_lstm(data, self.lookback)
            self.predictor.scaler = scaler
            print(f"Prepared training data: X shape {X.shape}, y shape {y.shape}")
        except Exception as e:
            return {"status": "error", "message": f"Failed to prepare data: {str(e)}"}
        
        # Split data
        if len(X) < 100:
            return {"status": "error", "message": "Insufficient data for training (need at least 100 data points)"}
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train model
        try:
            history = self.predictor.train(X_train, y_train, epochs=50, batch_size=32)
            print("Model training completed")
        except Exception as e:
            return {"status": "error", "message": f"Training failed: {str(e)}"}
        
        # Evaluate model
        try:
            metrics = self.predictor.evaluate_model(X_test, y_test)
            print(f"Model evaluation: {metrics}")
        except Exception as e:
            print(f"Evaluation failed: {str(e)}")
            metrics = {}
        
        # Save model
        try:
            self.predictor.save_model(symbol)
            print(f"Model saved for {symbol}")
        except Exception as e:
            print(f"Failed to save model: {str(e)}")
        
        return {
            "status": "trained",
            "symbol": symbol,
            "metrics": metrics,
            "training_samples": len(X_train),
            "test_samples": len(X_test)
        }
    
    def predict_stock_prices(self, symbol, days=7):
        """
        Predict stock prices for next N days
        
        Args:
            symbol (str): Stock symbol
            days (int): Number of days to predict
        
        Returns:
            dict: Prediction results
        """
        # Load model if not already loaded
        if self.predictor.model is None or self.predictor.scaler is None:
            try:
                self.predictor.load_model(symbol)
            except FileNotFoundError:
                # Train model if not found
                train_result = self.train_stock_model(symbol)
                if train_result["status"] == "error":
                    return train_result
        
        # Get latest data for prediction
        try:
            last_data, scaler = self.data_fetcher.get_latest_data(symbol, days=60)
            self.predictor.scaler = scaler
        except Exception as e:
            return {"status": "error", "message": f"Failed to get latest data: {str(e)}"}
        
        # Make predictions
        try:
            predictions_scaled = self.predictor.predict_next_days(last_data, days)
            predictions = self.predictor.inverse_transform_predictions(predictions_scaled)
            
            return {
                "status": "success",
                "symbol": symbol,
                "predictions": predictions.tolist(),
                "days_predicted": days
            }
        except Exception as e:
            return {"status": "error", "message": f"Prediction failed: {str(e)}"}
    
    def get_stock_info(self, symbol):
        """
        Get basic stock information
        
        Args:
            symbol (str): Stock symbol
        
        Returns:
            dict: Stock information
        """
        try:
            data = self.data_fetcher.fetch_stock_data(symbol, period="5d")
            latest_price = data['Close'].iloc[-1]
            previous_price = data['Close'].iloc[-2]
            change = latest_price - previous_price
            change_percent = (change / previous_price) * 100
            
            return {
                "symbol": symbol,
                "latest_price": latest_price,
                "change": change,
                "change_percent": change_percent,
                "data_points": len(data)
            }
        except Exception as e:
            return {"status": "error", "message": f"Failed to get stock info: {str(e)}"}

if __name__ == "__main__":
    # Example usage
    trainer = StockPredictionTrainer()
    
    # Train model for MSFT
    result = trainer.train_stock_model("MSFT")
    print("Training result:", result)
    
    # Make predictions
    predictions = trainer.predict_stock_prices("MSFT", days=7)
    print("Predictions:", predictions)
