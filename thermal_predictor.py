import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# --- Configuration ---
PROCESSED_DATA_FILE = 'processed_battery_data.csv'
TIME_STEPS = 3  # Look-back window: Use 3 past time steps.
PREDICTION_HORIZON = 1 # Predict the temperature 1 step into the future.
MODEL_SAVE_PATH = 'thermal_lstm_model.h5'

# --- Data Preparation Functions ---

def create_sequences(df, features, target_col, time_steps, prediction_horizon):
    """
    Creates time-series sequences for LSTM training by treating the ENTIRE dataset 
    as one long, continuous sequence, ignoring cycle boundaries due to fragmentation.
    """
    X, y = [], []
    
    # FIX: Use the entire DataFrame as one continuous block (cycle-agnostic)
    data_array = df[features].values
    target_array = df[target_col].values
    
    required_length = time_steps + prediction_horizon
    
    # Check if the entire dataset is too short
    if len(data_array) < required_length:
        print(f"CRITICAL ERROR: Total data points ({len(data_array)}) are less than required sequence length ({required_length}).")
        return np.empty((0, time_steps, len(features))), np.empty((0,))

    # Create sequences from the continuous array
    for i in range(len(data_array) - required_length + 1):
        # X is the sequence of features up to time 'i + time_steps'
        X.append(data_array[i : i + time_steps])
        
        # y is the single target value 'prediction_horizon' steps into the future
        # Target is the temperature at index (i + time_steps + prediction_horizon - 1)
        y.append(target_array[i + time_steps + prediction_horizon - 1])

    # Convert to NumPy arrays
    if not X:
        print("CRITICAL ERROR: No sequences could be created.")
        return np.empty((0, time_steps, len(features))), np.empty((0,))
    
    X = np.array(X)
    y = np.array(y)
    
    return X, y

def load_and_prepare_thermal_data(file_path):
    """
    Loads, scales, and prepares the thermal time-series data.
    """
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: Processed data file '{file_path}' not found.")
        return None, None, None

    # We are interested in time-series features: Current, Voltage, and Temperature
    features = ['current', 'voltage', 'temperature']
    target_col = 'temperature'

    # Scale the entire dataset first
    scaler = MinMaxScaler()
    df[features] = scaler.fit_transform(df[features])

    print(f"Data loaded successfully. Total records: {len(df)}")

    # Create sequences
    X, y, temp_scaler = None, None, None
    try:
        # Use the updated cycle-agnostic function
        X, y = create_sequences(df, features, target_col, TIME_STEPS, PREDICTION_HORIZON)

        print(f"\nCreated sequences:")
        print(f"Input shape (X): {X.shape} (Samples, Timesteps, Features)")
        print(f"Target shape (y): {y.shape} (Samples)")

        # The scaler for the temperature target is needed to inverse transform predictions later
        temp_data = df[[target_col]].values
        temp_scaler = MinMaxScaler()
        temp_scaler.fit(temp_data)
    except Exception as e:
        print(f"An unexpected error occurred during sequence creation: {e}")
        return None, None, None


    return X, y, temp_scaler

# --- Model Definition and Training (LSTM for Thermal Prediction) ---

def build_thermal_model(X_shape):
    """
    Defines and compiles the LSTM model for thermal prediction.
    """
    model = Sequential([
        # Input shape: (time_steps, n_features)
        LSTM(units=100, activation='relu', input_shape=(X_shape[1], X_shape[2]), return_sequences=True),
        Dropout(0.3),
        LSTM(units=50, activation='relu'),
        Dropout(0.3),
        # Output layer predicts a single future temperature value (scaled)
        Dense(units=1, activation='linear') 
    ])
    
    # Adam optimizer and Mean Squared Error (MSE) for regression
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    
    return model

def train_and_evaluate_thermal_model(X, y, temp_scaler):
    """Splits data, trains the model, and shows evaluation metrics."""
    
    if X.shape[0] < 50:
        print(f"\nERROR: Not enough samples ({X.shape[0]}) to train thermal model. Need at least 50.")
        return None

    # Split data: 80% Training, 20% Testing
    # Note: Shuffle=False is crucial for time-series data to maintain temporal order in splits
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=False 
    )
    
    model = build_thermal_model(X.shape)
    print("\nTraining Thermal Prediction Model (LSTM)...")
    
    # Early stopping to prevent overfitting
    callback = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

    # Train the model
    history = model.fit(
        X_train, y_train,
        epochs=50, 
        batch_size=32, 
        validation_split=0.1,
        callbacks=[callback],
        verbose=1
    )
    
    # Evaluate the model
    print("\nEvaluating Model Performance:")
    loss, mae = model.evaluate(X_test, y_test, verbose=0)
    
    # Inverse transform the MAE back to the original temperature units (°C)
    dummy_mae = np.array([[mae]])
    # We calculate the unscaled difference (Error - 0)
    unscaled_mae_temp = temp_scaler.inverse_transform(dummy_mae)[0][0] - temp_scaler.inverse_transform([[0]])[0][0]
    
    print(f"Test Loss (MSE): {loss:.4f}")
    print(f"Test Mean Absolute Error (MAE): {unscaled_mae_temp:.2f} °C")
    
    # Demonstration: Predict on the test set and unscale
    test_predictions_scaled = model.predict(X_test)
    test_predictions_temp = temp_scaler.inverse_transform(test_predictions_scaled)
    y_test_temp = temp_scaler.inverse_transform(y_test.reshape(-1, 1))

    print(f"\n--- Prediction Demonstration (Future Temperature in {PREDICTION_HORIZON} steps) ---")
    
    num_samples_to_show = min(5, len(y_test_temp)) 
    for i in range(num_samples_to_show):
        actual = y_test_temp[i][0]
        predicted = test_predictions_temp[i][0]
        
        # Calculate the anomaly (difference between actual and predicted)
        anomaly = predicted - actual
        
        print(f"Sample {i+1} (Future): Actual Temp: {actual:.2f}°C, Predicted Temp: {predicted:.2f}°C, Anomaly: {anomaly:.2f}°C")
        
    return model

# --- Main Execution ---

if __name__ == "__main__":
    
    # 1. Load and Prepare Thermal Data
    X, y, temp_scaler = load_and_prepare_thermal_data(PROCESSED_DATA_FILE)
    
    if X is None or X.shape[0] == 0:
        exit()
        
    # 2. Train and Evaluate Thermal Model
    trained_model = train_and_evaluate_thermal_model(X, y, temp_scaler)
    
    if trained_model is not None:
        # Save the model
        trained_model.save(MODEL_SAVE_PATH)
        print(f"\nThermal Anomaly Prediction Model trained and successfully saved to: {MODEL_SAVE_PATH}")
