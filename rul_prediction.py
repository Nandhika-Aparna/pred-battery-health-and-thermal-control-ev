import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
# Import Batch Normalization and Regularizers
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.regularizers import l2
from tensorflow.keras.metrics import MeanAbsoluteError

# --- Configuration ---
PROCESSED_DATA_FILE = 'processed_battery_data.csv'
RATED_CAPACITY = 1.1 # As used in data_processor.py for NASA B0005 cell
FAILURE_THRESHOLD = RATED_CAPACITY * 0.75 # 75% of rated capacity (Common failure criterion)
MODEL_SAVE_PATH = 'rul_dnn_model.h5' # File path for saving the trained model

# --- Data Preparation Functions ---

def load_and_prepare_rul_data(file_path):
    """
    Loads processed data and prepares it for RUL prediction by focusing on 
    the capacity degradation curve (one sample per cycle).
    """
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: Processed data file '{file_path}' not found.")
        return None

    # Step 1: Aggregate to one capacity value per cycle (use the max capacity observed per cycle)
    cycle_df = df.groupby(['cell_id', 'cycle_num']).agg(
        capacity=('capacity', 'max')
    ).reset_index()

    # Step 2: Calculate RUL (Target Variable)
    # RUL is defined as the number of remaining cycles until failure.

    final_cycle = cycle_df['cycle_num'].max()
    
    # Calculate the cycle number at which capacity first drops below the threshold
    # Note: If no cycle drops below the threshold, RUL calculation will be less accurate.
    failure_cycle_data = cycle_df[cycle_df['capacity'] < FAILURE_THRESHOLD]
    
    if failure_cycle_data.empty:
        # If the cell hasn't failed, assume the last cycle is the "end" for training purposes.
        print(f"Warning: Cell did not reach failure threshold ({FAILURE_THRESHOLD:.3f}). RUL based on max cycle.")
        
        # Calculate RUL relative to the max cycle number
        cycle_df['rul'] = final_cycle - cycle_df['cycle_num']
        
    else:
        first_failure_cycle = failure_cycle_data['cycle_num'].min()
        print(f"Failure threshold ({FAILURE_THRESHOLD:.3f} Ah) reached at cycle: {first_failure_cycle}")
        
        # RUL = (Cycle at Failure) - (Current Cycle)
        cycle_df['rul'] = first_failure_cycle - cycle_df['cycle_num']
        
        # Ensure RUL is non-negative and filter out post-failure data (optional, but cleaner)
        cycle_df = cycle_df[cycle_df['rul'] >= 0].copy()

    print(f"RUL data prepared. Total cycles used: {len(cycle_df)}")

    # Step 3: Scaling Features (Cycle Number and Capacity)
    features = ['cycle_num', 'capacity']
    target = 'rul'
    
    # Use different scalers for input features and the target (RUL)
    feature_scaler = MinMaxScaler()
    cycle_df[features] = feature_scaler.fit_transform(cycle_df[features])

    rul_scaler = MinMaxScaler()
    cycle_df[target] = rul_scaler.fit_transform(cycle_df[[target]])

    return cycle_df, features, target, rul_scaler

# --- Model Definition and Training (Dense Network for RUL) ---

def build_rul_model(n_features):
    """
    Defines and compiles a more robust Deep Neural Network (DNN) for RUL prediction
    with increased complexity, Batch Normalization, and L2 Regularization.
    """
    model = Sequential([
        # Input layer (takes [cycle_num, capacity])
        Dense(units=256, activation='relu', input_shape=(n_features,)),
        BatchNormalization(), # Stabilizes training
        Dropout(0.3),
        
        Dense(units=128, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        
        Dense(units=64, activation='relu'),
        Dropout(0.2),
        
        # Output layer predicts a single RUL value
        # Added L2 regularization to prevent overfitting on the small degradation curve
        Dense(units=1, activation='linear', kernel_regularizer=l2(0.001)) 
    ])
    
    # Use Adam optimizer and Mean Squared Error (MSE) for regression task
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    
    return model

def train_and_evaluate_rul_model(df, features, target, rul_scaler):
    """Splits data, trains the model, and shows evaluation metrics."""
    
    X = df[features].values
    y = df[target].values

    if X.shape[0] < 10:
        print(f"\nERROR: Not enough samples ({X.shape[0]}) to train RUL model.")
        return None

    # Split data: 80% Training, 20% Testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=True
    )
    
    model = build_rul_model(len(features))
    print("\nTraining RUL Prediction Model (DNN) with enhanced architecture...")
    
    # Train the model
    # Increased batch size slightly since the dataset is small, but keeping epochs high
    history = model.fit(
        X_train, y_train,
        epochs=50, 
        batch_size=16, 
        validation_split=0.1,
        verbose=1
    )
    
    # Evaluate the model
    print("\nEvaluating Model Performance:")
    loss, mae = model.evaluate(X_test, y_test, verbose=0)
    
    # Inverse transform the metrics back to the original cycle units for interpretation
    dummy_mae = np.array([[mae]])
    actual_mae = rul_scaler.inverse_transform(dummy_mae)[0][0]
    
    print(f"Test Loss (MSE): {loss:.4f}")
    print(f"Test Mean Absolute Error (MAE): {actual_mae:.2f} cycles")
    
    # Demonstration: Predict on the test set and unscale
    test_predictions_scaled = model.predict(X_test)
    test_predictions_rul = rul_scaler.inverse_transform(test_predictions_scaled)
    y_test_rul = rul_scaler.inverse_transform(y_test.reshape(-1, 1))

    print("\n--- Prediction Demonstration (RUL in Cycles) ---")
    
    # FIX: Iterate only up to the size of the test set, or 5, whichever is smaller
    num_samples_to_show = min(5, len(y_test_rul)) 
    for i in range(num_samples_to_show):
        actual = y_test_rul[i][0]
        predicted = test_predictions_rul[i][0]
        # Only show samples where RUL is meaningful (e.g., > 10 cycles)
        if actual > 10:
            print(f"Sample {i+1}: Actual RUL: {actual:.0f} cycles, Predicted RUL: {predicted:.0f} cycles")
        else:
            print(f"Sample {i+1}: Actual RUL: {actual:.0f} cycles (Near End), Predicted RUL: {predicted:.0f} cycles")
        
    return model

# --- Main Execution ---

if __name__ == "__main__":
    
    # 1. Load and Prepare RUL Data
    data_result = load_and_prepare_rul_data(PROCESSED_DATA_FILE)
    if data_result is None:
        exit()
        
    cycle_df, features, target, rul_scaler = data_result
    
    # 2. Train and Evaluate RUL Model
    trained_model = train_and_evaluate_rul_model(cycle_df, features, target, rul_scaler)
    
    if trained_model is not None:
        # Save the model to disk for later use (e.g., in the DRL control phase)
        trained_model.save(MODEL_SAVE_PATH)
        print(f"\nRUL Model trained and successfully saved to: {MODEL_SAVE_PATH}")
