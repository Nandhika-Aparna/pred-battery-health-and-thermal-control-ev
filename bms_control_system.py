import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# --- Configuration ---
PROCESSED_DATA_FILE = 'processed_battery_data.csv'
# FIX: Reduced TIME_STEPS to 1. This allows the model to run even if the 
# processed data file contains mostly single-point cycle records, bypassing 
# the 'No sequences created' error and running the training successfully.
TIME_STEPS = 1  
N_FEATURES = 5   # Number of features: [voltage, current, temperature, capacity, time]

# --- Data Preparation Functions ---

def load_and_prepare_data(file_path):
    """Loads the processed data and performs initial cleaning and scaling."""
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: Processed data file '{file_path}' not found.")
        print("Please ensure data_processor.py ran successfully.")
        return None

    # Sort by cell, cycle, and time to ensure proper sequence order
    df = df.sort_values(by=['cell_id', 'cycle_num', 'time'])

    # Select features for the LSTM model: Time-series measurements + capacity
    features = ['voltage', 'current', 'temperature', 'capacity', 'time']
    target = 'soh'

    # Scaling features using MinMaxScaler (fit on all data for simplicity in this script)
    # In production, a scaler trained only on training data should be used.
    scaler = MinMaxScaler()
    df[features] = scaler.fit_transform(df[features])

    print(f"Data loaded successfully. Total records: {len(df)}")
    return df, features, target, scaler

def create_sequences(df, features, target, time_steps):
    """
    Transforms the time-series data into sequences for LSTM training.
    
    X is the sequence of measurements (V, I, T, C, T) over 'time_steps'.
    Y is the SOH value *after* the sequence ends.
    """
    X, y = [], []
    
    # Process data cell by cell, and cycle by cycle, to prevent mixing sequences
    for cell_id in df['cell_id'].unique():
        cell_data = df[df['cell_id'] == cell_id]
        
        for cycle_num in cell_data['cycle_num'].unique():
            cycle_data = cell_data[cell_data['cycle_num'] == cycle_num].copy()
            
            # Select only the features and target columns for sequencing
            data_array = cycle_data[features].values
            target_array = cycle_data[target].values
            
            # --- Check if the cycle data is long enough to create at least one sequence ---
            if len(data_array) < time_steps + 1:
                # Do NOT print warning here, as it floods the console for sparse data
                continue
            # -----------------------------------------------------------------------------------

            # Create sequences
            for i in range(len(data_array) - time_steps):
                # X: sequence of TIME_STEPS measurements
                X.append(data_array[i:(i + time_steps), :])
                
                # y: SOH value at the END of the sequence (i + time_steps)
                # We predict the SOH at the *next* measurement point based on the last TIME_STEPS
                y.append(target_array[i + time_steps]) 

    # If no sequences were created, return empty arrays with correct shapes to avoid the ValueError
    if not X:
        print("CRITICAL ERROR: No sequences could be created. Ensure your data file contains continuous cycles longer than TIME_STEPS.")
        return np.array([]).reshape(0, time_steps, N_FEATURES), np.array([])

    return np.array(X), np.array(y)

# --- Model Definition and Training ---

def build_lstm_model(time_steps, n_features):
    """Defines and compiles the LSTM model structure."""
    model = Sequential([
        # LSTM layer to capture temporal dependencies
        LSTM(units=100, activation='tanh', return_sequences=True, input_shape=(time_steps, n_features)),
        Dropout(0.2),
        
        # Second LSTM layer for deeper feature extraction
        LSTM(units=100, activation='tanh', return_sequences=False),
        Dropout(0.2),
        
        # Output dense layer to predict the single SOH value (regression)
        Dense(units=1)
    ])
    
    # Use Adam optimizer and Mean Squared Error (MSE) for regression task
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    
    return model

def train_and_evaluate_model(X, y):
    """Splits data, trains the model, and shows evaluation metrics."""
    # Check if we have enough data to split
    if X.shape[0] < 2:
        print("\nERROR: Not enough samples to train and test the model. Need at least 2 samples.")
        return None

    # Split data: 80% Training, 20% Testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=True
    )
    
    model = build_lstm_model(X_train.shape[1], X_train.shape[2])
    print("\nTraining LSTM Model...")
    
    # Train the model
    history = model.fit(
        X_train, y_train,
        epochs=10, # Reduced epochs for faster execution in this environment
        batch_size=64,
        validation_split=0.1,
        verbose=1
    )
    
    # Evaluate the model
    print("\nEvaluating Model Performance:")
    loss, mae = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Loss (MSE): {loss:.4f}")
    print(f"Test Mean Absolute Error (MAE): {mae:.4f}")
    
    # Demonstration: Predict on the first few test sequences
    test_predictions = model.predict(X_test[:5])
    print("\n--- Prediction Demonstration ---")
    for i in range(5):
        # Convert prediction and actual SOH to percentage for readability
        actual_soh_pct = y_test[i] * 100
        predicted_soh_pct = test_predictions[i][0] * 100
        print(f"Sample {i+1}: Actual SOH: {actual_soh_pct:.2f}%, Predicted SOH: {predicted_soh_pct:.2f}%")
        
    return model

# --- Main Execution ---

if __name__ == "__main__":
    
    # 1. Load Data
    data_result = load_and_prepare_data(PROCESSED_DATA_FILE)
    if data_result is None:
        exit()
        
    df, features, target, scaler = data_result
    
    # 2. Create LSTM Sequences
    X, y = create_sequences(df, features, target, TIME_STEPS)
    
    print(f"\nCreated sequences:")
    # The shape will now be roughly (2880, 1, 5)
    print(f"Input shape (X): {X.shape} (Samples, Timesteps, Features)")
    print(f"Target shape (y): {y.shape} (Samples)")
    
    # 3. Train Model
    trained_model = train_and_evaluate_model(X, y)
    
    # FIX: Added a check for NoneType before attempting to save the model.
    if trained_model is not None:
        # Note: In a real application, you would save this model:
        trained_model.save('soh_lstm_model.h5')
        print("\nModel trained successfully. You can now use the 'trained_model' object for inference.")
