import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import os
import joblib

class LSTMStockPredictor:
    def __init__(self, lookback=60):
        self.lookback = lookback
        self.model = None
        self.scaler = None
        self.models_dir = "models"
        
    def build_model(self, input_shape):
        """
        Build LSTM model architecture
        
        Args:
            input_shape (tuple): Shape of input data (lookback, 1)
        
        Returns:
            tensorflow.keras.Model: Compiled LSTM model
        """
        model = Sequential([
            LSTM(50, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            LSTM(50, return_sequences=True),
            Dropout(0.2),
            LSTM(50),
            Dropout(0.2),
            Dense(25),
            Dense(1)
        ])
        
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
        return model
    
    def train(self, X, y, validation_split=0.2, epochs=50, batch_size=32):
        """
        Train the LSTM model
        
        Args:
            X (np.array): Training features
            y (np.array): Training targets
            validation_split (float): Fraction of data for validation
            epochs (int): Number of training epochs
            batch_size (int): Batch size for training
        
        Returns:
            tensorflow.keras.callbacks.History: Training history
        """
        # Reshape data for LSTM
        X = X.reshape(X.shape[0], X.shape[1], 1)
        
        # Build model
        self.model = self.build_model((self.lookback, 1))
        
        # Early stopping
        early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        
        # Train model
        history = self.model.fit(
            X, y,
            validation_split=validation_split,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping],
            verbose=1
        )
        
        return history
    
    def predict_next_days(self, last_data, days=7):
        """
        Predict stock prices for next N days
        
        Args:
            last_data (np.array): Last known data points (shape: 1, lookback, 1)
            days (int): Number of days to predict
        
        Returns:
            np.array: Predicted prices for next N days
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
            
        predictions = []
        current_data = last_data.copy()
        
        for _ in range(days):
            # Predict next day
            pred = self.model.predict(current_data, verbose=0)
            predictions.append(pred[0, 0])
            
            # Update current_data for next prediction
            current_data = np.roll(current_data, -1, axis=1)
            current_data[0, -1, 0] = pred[0, 0]
        
        return np.array(predictions)
    
    def save_model(self, symbol):
        """
        Save trained model and scaler
        
        Args:
            symbol (str): Stock symbol
        """
        if self.model is None:
            raise ValueError("No model to save")
            
        os.makedirs(self.models_dir, exist_ok=True)
        
        # Save model in new Keras format
        model_path = f"{self.models_dir}/{symbol}_lstm_model.keras"
        self.model.save(model_path)
        
        # Save scaler
        if self.scaler is not None:
            scaler_path = f"{self.models_dir}/{symbol}_scaler.pkl"
            joblib.dump(self.scaler, scaler_path)
    
    def load_model(self, symbol):
        """
        Load trained model and scaler
        
        Args:
            symbol (str): Stock symbol
        """
        model_path = f"{self.models_dir}/{symbol}_lstm_model.keras"
        scaler_path = f"{self.models_dir}/{symbol}_scaler.pkl"
        
        if not os.path.exists(model_path):
            # Try old H5 format as fallback
            old_model_path = f"{self.models_dir}/{symbol}_lstm_model.h5"
            if os.path.exists(old_model_path):
                model_path = old_model_path
            else:
                raise FileNotFoundError(f"No trained model found for {symbol}")
            
        # Load model
        self.model = tf.keras.models.load_model(model_path)
        
        # Load scaler
        if os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
    
    def inverse_transform_predictions(self, predictions):
        """
        Transform predictions back to original scale
        
        Args:
            predictions (np.array): Scaled predictions
        
        Returns:
            np.array: Predictions in original scale
        """
        if self.scaler is None:
            raise ValueError("Scaler not available")
            
        return self.scaler.inverse_transform(predictions.reshape(-1, 1)).flatten()
    
    def evaluate_model(self, X_test, y_test):
        """
        Evaluate model performance
        
        Args:
            X_test (np.array): Test features
            y_test (np.array): Test targets
        
        Returns:
            dict: Evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model not trained")
            
        # Reshape test data
        X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)
        
        # Make predictions
        predictions = self.model.predict(X_test, verbose=0)
        
        # Calculate metrics
        mse = np.mean((predictions.flatten() - y_test) ** 2)
        mae = np.mean(np.abs(predictions.flatten() - y_test))
        rmse = np.sqrt(mse)
        
        return {
            'mse': mse,
            'mae': mae,
            'rmse': rmse
        }
