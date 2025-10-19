import numpy as np
import pandas as pd
import random
import tensorflow as tf
from tensorflow.keras.models import load_model
# FIX 1: Import Keras metrics/losses as PascalCase classes from the 'losses' path.
from tensorflow.keras.losses import MeanAbsoluteError, MeanSquaredError 
from sklearn.preprocessing import MinMaxScaler

# --- Configuration & Global Variables ---
RUL_MODEL_PATH = 'rul_dnn_model.h5'
THERMAL_MODEL_PATH = 'thermal_lstm_model.h5'
DATA_FILE = 'processed_battery_data.csv'
TIME_STEPS = 3 # Must match thermal_predictor.py
N_FEATURES = 3 # current, voltage, temperature

# Battery degradation parameters (based on typical Li-ion behavior)
MAX_CAPACITY = 1.1 # Full capacity 
END_OF_LIFE_CAPACITY = 0.8 # Capacity threshold for RUL=0

# Critical constant: Max capacity value expected by the RUL model's input scaler.
RUL_MODEL_CAPACITY_MAX_INPUT = 1.05 

# Control system parameters
MAX_COOLING_ENERGY_COST = 0.05 # Penalty cost per unit of maximum cooling action

# --- Helper Functions for Data/Model Loading ---

def load_and_initialize_models():
    """Loads the trained ML models and the base data."""
    # FIX 2: Define custom objects dictionary using the imported PascalCase classes.
    custom_objects = {
        'mae': MeanAbsoluteError,
        'mean_absolute_error': MeanAbsoluteError,
        'MeanAbsoluteError': MeanAbsoluteError,
        'mse': MeanSquaredError,
        'mean_squared_error': MeanSquaredError,
        'MeanSquaredError': MeanSquaredError
    }
    
    try:
        # Load the RUL Model
        rul_model = load_model(RUL_MODEL_PATH, custom_objects=custom_objects)
        print(f"RUL Model loaded from: {RUL_MODEL_PATH}")

        # Load the Thermal Model
        thermal_model = load_model(THERMAL_MODEL_PATH, custom_objects=custom_objects)
        print(f"Thermal Model loaded from: {THERMAL_MODEL_PATH}")

        # Load data to initialize the environment and scalers
        df = pd.read_csv(DATA_FILE)
        
        # Initialize Scalers:
        
        # 1. RUL Output Scaler: Used for RUL inverse transform (output is single value: RUL in cycles)
        max_rul = df['cycle_num'].max()
        rul_output_scaler = MinMaxScaler()
        rul_output_scaler.fit(np.array([0, max_rul]).reshape(-1, 1))

        # 2. RUL Input Scaler: Used for the 2-feature input: [capacity, cycle_num]
        rul_input_scaler = MinMaxScaler()
        rul_input_features = df[['capacity', 'cycle_num']].values
        rul_input_scaler.fit(rul_input_features)

        # 3. Thermal Scaler: Used for [current, voltage, temperature] normalization
        thermal_features = ['current', 'voltage', 'temperature']
        thermal_scaler = MinMaxScaler()
        thermal_scaler.fit(df[thermal_features].values)

        # Return all necessary objects
        return rul_model, thermal_model, df, rul_output_scaler, rul_input_scaler, thermal_scaler
    except Exception as e:
        print(f"ERROR loading models or data: {e}")
        return None, None, None, None, None, None

# --- DRL Environment Class (BMS Digital Twin) ---

class BMS_Env:
    """
    A simplified Gym-like environment for Active Thermal Control.
    The goal is to learn an optimal policy (action) based on the state (SOH, Temp, RUL).
    """
    def __init__(self, rul_model, thermal_model, df, rul_output_scaler, rul_input_scaler, thermal_scaler):
        self.rul_model = rul_model
        self.thermal_model = thermal_model
        self.data = df
        self.rul_output_scaler = rul_output_scaler
        self.rul_input_scaler = rul_input_scaler
        self.thermal_scaler = thermal_scaler
        
        # --- Environment Definitions ---
        self.action_space = {'shape': (1,), 'low': 0.0, 'high': 1.0}
        self.observation_space = {'shape': (4,), 'low': 0.0, 'high': 100.0}

        # 3. Environment State Variables
        self.max_cycles = self.data['cycle_num'].max()
        self.current_step = 0
        
        self.initial_capacity = MAX_CAPACITY 
        self.current_capacity = self.initial_capacity
        self.current_cell_id = self.data['cell_id'].iloc[0]
        self.temperature_history = [] 
        self.done = False
        self.data_index = 0 
        
        # NEW STATE VARIABLE: Unscaled current temperature (in Celsius)
        self.current_temp_C = 25.0 

    def reset(self):
        """Resets the environment to an initial state (start of operation)."""
        print("\n--- Environment Reset: Starting New Battery Life Cycle ---")
        self.current_step = 0
        self.current_capacity = self.initial_capacity # Start at maximum health
        self.current_cell_id = self.data['cell_id'].iloc[0]
        self.done = False
        
        # Set up sequential reading with a random, safe start index.
        required_data_length = 500 + TIME_STEPS 
        
        if len(self.data) < required_data_length:
            start_history_index = 0
        else:
            max_start_index_for_random = len(self.data) - required_data_length
            start_history_index = random.randint(0, max_start_index_for_random)

        # Initial history (TIME_STEPS points) for the LSTM model
        initial_history_data = self.data.iloc[start_history_index : start_history_index + TIME_STEPS]
        
        # Set the current data index to the point *after* the initial history
        self.data_index = start_history_index + TIME_STEPS

        # Crucial: History *must* be initialized with SCALED data for the LSTM model.
        initial_features = initial_history_data[['current', 'voltage', 'temperature']].values
        scaled_initial_data = self.thermal_scaler.transform(initial_features)
        
        # Correctly initialize history as a list of time-steps (list of lists of floats).
        self.temperature_history = scaled_initial_data.tolist()
        
        # Set initial current temperature (unscaled)
        last_temp_scaled = self.temperature_history[-1][-1] 
        temp_min = self.thermal_scaler.data_min_[2]
        temp_range = self.thermal_scaler.data_range_[2]
        self.current_temp_C = (last_temp_scaled * temp_range) + temp_min
        
        # Get the first state observation
        obs = self._get_observation(is_reset=True) 
        return obs

    def _predict_rul_and_soh(self, is_reset=False):
        """Predicts RUL and SOH based on current capacity and step count."""
        
        # 1. Calculate SOH (normalized between 0 and 100)
        soh_normalized = (self.current_capacity - END_OF_LIFE_CAPACITY) / (MAX_CAPACITY - END_OF_LIFE_CAPACITY) * 100
        soh = np.clip(soh_normalized, 0.0, 100.0)
        
        # FIX: Force RUL to max cycles if the capacity is still near-perfect
        if is_reset or self.current_capacity >= 1.0:
            rul_cycles = self.max_cycles
        else:
            # CRITICAL FIX 16: Clip capacity input for RUL model stability
            rul_capacity_input = min(RUL_MODEL_CAPACITY_MAX_INPUT, self.current_capacity) 
            
            # Prepare RUL input: [Capacity, Effective Cycle Number (0 to rely solely on capacity)] 
            rul_features = np.array([[rul_capacity_input, 0]], dtype=np.float32)
            
            rul_input_scaled = self.rul_input_scaler.transform(rul_features)
            
            # Predict RUL (scaled 0 to 1)
            rul_scaled = self.rul_model.predict(rul_input_scaled, verbose=0)[0][0]
            
            # Clip the predicted scaled RUL to be non-negative before inverse transformation.
            rul_scaled = max(0.0, rul_scaled)
            
            # Inverse transform RUL to cycles
            rul_cycles = self.rul_output_scaler.inverse_transform(np.array([[rul_scaled]]))[0][0]
            
            # Clip the final RUL value to ensure it's non-negative.
            rul_cycles = max(0.0, rul_cycles)
        
        return soh, rul_cycles

    def _predict_thermal_anomaly(self, action=0.0):
        """
        Uses the LSTM to predict the next temperature, adjusts it by the action (cooling),
        and calculates the Delta-T anomaly.
        
        The predicted temperature is CLIPPED here to prevent NaN propagation.
        """
        
        if len(self.temperature_history) < TIME_STEPS:
            return self.current_temp_C, 0.0 
        
        # 1. Prepare LSTM input (shape: (1, TIME_STEPS, N_FEATURES))
        input_sequence = np.array(self.temperature_history[-TIME_STEPS:], dtype=np.float32).reshape(1, TIME_STEPS, N_FEATURES)
        
        # 2. Predict the next temperature (scaled)
        predicted_temp_scaled = self.thermal_model.predict(input_sequence, verbose=0)[0][0]
        
        # 3. Use manual inverse scaling for temperature (feature index 2)
        temp_min = self.thermal_scaler.data_min_[2]
        temp_range = self.thermal_scaler.data_range_[2]
        
        # Unscale the predicted temperature from the model
        predicted_temp_C = (predicted_temp_scaled * temp_range) + temp_min
        
        # --- FIX 3: Apply the agent's cooling action to the predicted temperature ---
        # Action is 0 to 1. Max cooling (action=1.0) provides a maximum of 2.0C reduction.
        cooling_effect = 2.0 * action
        new_temp_C = predicted_temp_C - cooling_effect
        
        # --- FIX 4: CRITICAL CLIPPING TO PREVENT NaN ---
        # Clip the resulting temperature to a safe and physical range. 
        # This is the defense against model instability leading to NaN.
        SAFE_MIN_TEMP = 15.0
        SAFE_MAX_TEMP = 50.0 # Adjusted down from 70C for better stability/safety
        
        new_temp_C = np.clip(new_temp_C, SAFE_MIN_TEMP, SAFE_MAX_TEMP)
        
        # 4. Calculate Delta-T Anomaly (risk indicator)
        delta_t_anomaly = abs(new_temp_C - self.current_temp_C)
        
        return new_temp_C, delta_t_anomaly

    def _get_observation(self, next_data_point=None, is_reset=False):
        """Generates the observation array [SOH, RUL, Temp_C, Delta_T_Anomaly]."""
        
        # 1. Update current capacity (simplified simulation of degradation)
        if not is_reset:
            # Use a tiny, incremental drop per step based on total life
            total_capacity_drop = self.initial_capacity - END_OF_LIFE_CAPACITY
            degradation_per_step = total_capacity_drop / (self.max_cycles * 500) 
            self.current_capacity = max(END_OF_LIFE_CAPACITY, self.current_capacity - degradation_per_step)

        # 2. Predict SOH and RUL
        soh, rul_cycles = self._predict_rul_and_soh(is_reset)
        
        # 3. Predict Thermal State and Anomaly
        # NOTE: We get the latest thermal state from self.current_temp_C, 
        # and delta_t will be based on the model's prediction vs. this current state.
        # This call is just for prediction display in the current step, NOT for state update.
        # The true state update happens in self.step()
        
        # Get the previous step's anomaly for observation display
        _ , delta_t_anomaly = self._predict_thermal_anomaly(action=0.0) 
        
        # Observation State Vector: [SOH (0-100), RUL (Cycles), Actual Temp (°C), Delta-T Anomaly (°C)]
        observation = np.array([soh, rul_cycles, self.current_temp_C, delta_t_anomaly])
        return observation

    def step(self, action):
        """
        Takes one simulation step given a continuous action (cooling pump speed).
        Returns: observation, reward, done, info
        """
        if self.done:
            raise Exception("Episode is done. Please call reset().")

        self.current_step += 1
        
        # --- 1. Advance Simulation and Get Next Data Point (for non-temp features) ---
        if self.data_index >= len(self.data):
             self.done = True
             observation = self._get_observation()
             reward = 0.0 
             return observation, reward, self.done, {}

        # Get data point for C/V features, but IGNORE its temperature
        next_data_point = self.data.iloc[self.data_index]
        self.data_index += 1
        
        # --- 2. Determine NEW Thermal State (Action-Adjusted and Stabilized) ---
        new_temp_C, delta_t_anomaly = self._predict_thermal_anomaly(action[0])

        # --- 3. Update Environment State ---
        self.current_temp_C = new_temp_C # Update the state temperature
        
        # Scale the new temperature back for the LSTM history
        temp_min = self.thermal_scaler.data_min_[2]
        temp_range = self.thermal_scaler.data_range_[2]
        new_temp_scaled = (new_temp_C - temp_min) / temp_range
        
        # Construct the new scaled feature vector using C/V from CSV and the new (controlled) Temp
        scaled_next_point = self.thermal_scaler.transform(next_data_point[['current', 'voltage', 'temperature']].values.reshape(1, -1))[0]
        
        # CRITICAL: Replace the temperature feature (index 2) from CSV with the new, controlled, scaled temperature
        scaled_next_point[2] = new_temp_scaled 
        
        # Append the new state to history
        self.temperature_history.append(scaled_next_point.tolist()) 
        if len(self.temperature_history) > TIME_STEPS:
            self.temperature_history.pop(0) 

        # --- 4. Get New Observation State ---
        observation = self._get_observation()
        soh, rul_cycles, current_temp_C, delta_t_anomaly_obs = observation

        # --- 5. Calculate Reward ---
        
        # A. RUL/Health Maximization (Primary Goal)
        health_reward = (rul_cycles / self.max_cycles) * 0.5 + (soh / 100.0) * 0.5

        # B. Thermal Risk Penalty (Safety Constraint)
        THERMAL_RISK_THRESHOLD = 40.0 
        ANOMALY_RISK_THRESHOLD = 0.5 

        temp_penalty = max(0, current_temp_C - THERMAL_RISK_THRESHOLD) * 1.0 
        anomaly_penalty = max(0, delta_t_anomaly_obs - ANOMALY_RISK_THRESHOLD) * 2.0 

        thermal_penalty = -(temp_penalty + anomaly_penalty)

        # C. Cooling Energy Cost (Efficiency Constraint)
        cooling_cost = -(action[0] * MAX_COOLING_ENERGY_COST)

        reward = health_reward + thermal_penalty + cooling_cost

        # --- 6. Termination Condition ---
        if soh <= 5.0 or self.current_step >= 500: 
            self.done = True
        
        info = {
            'action_cooling_speed': action[0],
            'predicted_temp_C': self.current_temp_C, # Now reflects the controlled and clipped temp
            'current_capacity': self.current_capacity,
        }

        return observation, reward, self.done, info

# --- Main Execution (Demonstration) ---

if __name__ == "__main__":
    
    # 1. Load Models and Scalers
    RUL_M, THERMAL_M, DF, RUL_OUT_SCALER, RUL_IN_SCALER, THERMAL_SCALER = load_and_initialize_models()

    if RUL_M is None:
        print("\nFATAL: Cannot run DRL environment without both high-accuracy RUL and Thermal models.")
        exit()

    # 2. Initialize the Environment (Digital Twin)
    env = BMS_Env(RUL_M, THERMAL_M, DF, RUL_OUT_SCALER, RUL_IN_SCALER, THERMAL_SCALER)
    
    # 3. Simulate a short interaction (Demonstrate functionality)
    
    # Reset environment to start the mission
    obs = env.reset()
    print(f"Initial State: SOH={obs[0]:.2f}%, RUL={obs[1]:.2f} cycles, Temp={obs[2]:.2f}°C, Delta-T Anomaly={obs[3]:.2f}°C")
    
    total_reward = 0
    
    print("\n--- Simulating 50 Steps of Rule-Based Control (RBC) ---")
    
    for step in range(50):
        # Rule-Based Control (RBC) Strategy:
        current_temp_C = obs[2]
        
        # Conservative control: Turn on cooling if it exceeds a safe threshold
        # Now, this action *actually* affects the next temperature.
        cooling_action = [1.0] if current_temp_C > 35.0 else [0.0]
        
        # Take the step
        obs, reward, done, info = env.step(cooling_action)
        total_reward += reward

        if step % 10 == 0:
            print(f"Step {step}: Action={cooling_action[0]:.2f} | RUL={obs[1]:.0f} cycles | Temp={obs[2]:.2f}°C | Anomaly={obs[3]:.2f}°C | Reward={reward:.4f}")
        
        if done:
            break
            
    print(f"\nSimulation Complete. Total Steps: {env.current_step}. Total Reward (RBC Strategy): {total_reward:.2f}")
    
    print("\nDRL Environment setup complete. The next step is to train the DDPG or SAC agent using this environment.")
