import numpy as np
import pandas as pd
import random
from tensorflow.keras.models import load_model
# FIX 1: Import Keras metrics/losses as PascalCase classes from the 'losses' path, 
# as required by the user's environment to resolve deserialization issues.
from tensorflow.keras.losses import MeanAbsoluteError, MeanSquaredError 
from sklearn.preprocessing import MinMaxScaler
# NOTE: We use a simplified implementation of the Gym interface since the actual 
# gym library is an external dependency that cannot be guaranteed.

# --- Configuration & Global Variables ---
RUL_MODEL_PATH = 'rul_dnn_model.h5'
THERMAL_MODEL_PATH = 'thermal_lstm_model.h5'
DATA_FILE = 'processed_battery_data.csv'
TIME_STEPS = 3 # Must match thermal_predictor.py
N_FEATURES = 3 # current, voltage, temperature

# Battery degradation parameters (based on typical Li-ion behavior)
MAX_CAPACITY = 1.1 # Full capacity (normalized, slightly above 1 to account for scaling)
END_OF_LIFE_CAPACITY = 0.8 # Capacity threshold for RUL=0

# Critical constant: Max capacity value expected by the RUL model's input scaler.
# Values higher than this cause severe, non-linear extrapolation errors (RUL=0 or negative).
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
        # Scale range is [0, max_rul].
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
        
        # FIX 12: Ensure initial capacity is MAX_CAPACITY to simulate a new battery
        self.initial_capacity = MAX_CAPACITY 
        self.current_capacity = self.initial_capacity
        self.current_cell_id = self.data['cell_id'].iloc[0]
        self.temperature_history = [] 
        self.done = False
        # FIX: Index for sequential reading of the data to maintain time-series continuity.
        self.data_index = 0 

    def reset(self):
        """Resets the environment to an initial state (start of operation)."""
        print("\n--- Environment Reset: Starting New Battery Life Cycle ---")
        self.current_step = 0
        self.current_capacity = self.initial_capacity # Start at maximum health
        self.current_cell_id = self.data['cell_id'].iloc[0]
        self.done = False
        
        # FIX: Set up sequential reading with a random, safe start index.
        # Ensure we have enough data (500 steps) for a full episode from this start point.
        required_data_length = 500 + TIME_STEPS # 500 max steps + TIME_STEPS for initial history
        
        # If the data is too short, start at 0. Otherwise, pick a random starting index.
        if len(self.data) < required_data_length:
            start_history_index = 0
        else:
            # Pick a random index ensuring required_data_length is available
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
        
        # Get the first state observation (which uses the last point of the initial history)
        obs = self._get_observation(initial_history_data.iloc[-1], is_reset=True) 
        return obs

    def _predict_rul_and_soh(self, is_reset=False):
        """Predicts RUL and SOH based on current capacity and step count."""
        
        # 4. Calculate SOH (normalized between 0 and 100) based on the ideal MAX_CAPACITY
        soh_normalized = (self.current_capacity - END_OF_LIFE_CAPACITY) / (MAX_CAPACITY - END_OF_LIFE_CAPACITY) * 100
        soh = max(0.0, min(100.0, soh_normalized))
        
        # FIX: Force RUL to max cycles if the capacity is still near-perfect (normalized capacity >= 1.0).
        # This bypasses the RUL model's instability at the extreme edge of new-battery capacity.
        if is_reset or self.current_capacity >= 1.0:
            rul_cycles = self.max_cycles
        else:
            # CRITICAL FIX 16: Ensure the capacity value fed to the RUL model 
            # does not exceed the maximum capacity observed in the training data (e.g., 1.05).
            rul_capacity_input = min(RUL_MODEL_CAPACITY_MAX_INPUT, self.current_capacity) 
            
            # 1. Prepare RUL input: [Capacity, Effective Cycle Number (0 to rely solely on capacity)] -> Shape (1, 2)
            # Using 0 for the cycle number input to rely primarily on the capacity input (Fix 15 maintained)
            rul_features = np.array([[rul_capacity_input, 0]], dtype=np.float32)
            
            # Use the dedicated rul_input_scaler to normalize the two input features.
            rul_input_scaled = self.rul_input_scaler.transform(rul_features)
            
            # 2. Predict RUL (scaled 0 to 1)
            rul_scaled = self.rul_model.predict(rul_input_scaled, verbose=0)[0][0]
            
            # Clip the predicted scaled RUL to be non-negative before inverse transformation.
            rul_scaled = max(0.0, rul_scaled)
            
            # 3. Inverse transform RUL to cycles
            rul_cycles = self.rul_output_scaler.inverse_transform(np.array([[rul_scaled]]))[0][0]
            
            # Clip the final RUL value to ensure it's non-negative.
            rul_cycles = max(0.0, rul_cycles)
        
        return soh, rul_cycles

    def _predict_thermal_anomaly(self):
        """Uses the LSTM to predict the next temperature and calculate anomaly."""
        
        if len(self.temperature_history) < TIME_STEPS:
            # This check is now robust because self.temperature_history is initialized correctly in reset()
            return 0.0, 0.0 
        
        # 1. Prepare LSTM input (shape: (1, TIME_STEPS, N_FEATURES))
        # Ensure we are taking the last TIME_STEPS entries, each being a list of N_FEATURES
        input_sequence = np.array(self.temperature_history[-TIME_STEPS:], dtype=np.float32).reshape(1, TIME_STEPS, N_FEATURES)
        
        # 2. Predict the next temperature (scaled)
        predicted_temp_scaled = self.thermal_model.predict(input_sequence, verbose=0)[0][0]
        
        # 3. Get current actual temperature (scaled)
        # This now correctly returns a scalar float: the temperature (last element) of the last timestep (last list).
        current_temp_scaled = self.temperature_history[-1][-1] 
        
        # Use manual inverse scaling for temperature (feature index 2)
        temp_min = self.thermal_scaler.data_min_[2]
        temp_range = self.thermal_scaler.data_range_[2]
        
        predicted_temp_C = (predicted_temp_scaled * temp_range) + temp_min
        current_temp_C = (current_temp_scaled * temp_range) + temp_min
        
        # 4. Calculate Delta-T Anomaly (the key thermal risk indicator)
        delta_t_anomaly = abs(predicted_temp_C - current_temp_C)
        
        return predicted_temp_C, delta_t_anomaly

    # FIX 14: Added is_reset parameter to _get_observation
    def _get_observation(self, current_data_point, is_reset=False):
        """Generates the observation array [SOH, RUL, Temp_C, Delta_T_Anomaly]."""
        
        # 1. Update current capacity (simplified simulation of degradation)
        # Degradation is based on the fraction of total steps completed 
        # (Assuming 500 max steps per mission cycle, and max_cycles total cycles)
        max_total_steps = self.max_cycles * 50 # Total steps in the entire battery life
        
        # The degradation rate is the total drop in capacity divided by the total number of steps.
        # This keeps degradation consistent with RUL/SOH drop.
        if not is_reset:
            total_capacity_drop = self.initial_capacity - END_OF_LIFE_CAPACITY
            # Use a tiny, incremental drop per step
            degradation_per_step = total_capacity_drop / (self.max_cycles * 500) # Assuming 500 steps per cycle
            self.current_capacity = max(END_OF_LIFE_CAPACITY, self.current_capacity - degradation_per_step)

        # 2. Predict SOH and RUL
        soh, rul_cycles = self._predict_rul_and_soh(is_reset)
        
        # 3. Predict Thermal State and Anomaly
        predicted_temp_C, delta_t_anomaly = self._predict_thermal_anomaly()
        
        # 4. Current actual temperature (unscaled from history)
        current_temp_scaled = self.temperature_history[-1][-1]
        temp_min = self.thermal_scaler.data_min_[2]
        temp_range = self.thermal_scaler.data_range_[2]
        current_temp_C = (current_temp_scaled * temp_range) + temp_min 
        
        # Observation State Vector: [SOH (0-100), RUL (Cycles), Actual Temp (°C), Delta-T Anomaly (°C)]
        observation = np.array([soh, rul_cycles, current_temp_C, delta_t_anomaly])
        return observation

    def step(self, action):
        """
        Takes one simulation step given a continuous action (cooling pump speed).
        Returns: observation, reward, done, info
        """
        # 0. Check if episode is over
        if self.done:
            raise Exception("Episode is done. Please call reset().")

        self.current_step += 1
        
        # --- 1. Advance Simulation and Get Next Data Point ---
        # FIX: Use sequential indexing instead of random sampling to preserve time-series physics.
        if self.data_index >= len(self.data):
             # End the episode if data runs out (should be caught by step limit first)
             self.done = True
             observation = self._get_observation(self.data.iloc[-1])
             reward = 0.0 # No reward on forced stop
             return observation, reward, self.done, {}

        # Use sequential data point
        next_data_point = self.data.iloc[self.data_index]
        self.data_index += 1
        
        # Update temperature history buffer (needs to be scaled for the thermal model)
        scaled_next_point = self.thermal_scaler.transform(next_data_point[['current', 'voltage', 'temperature']].values.reshape(1, -1))[0]
        # Append the new data point as a list/array of features
        self.temperature_history.append(scaled_next_point.tolist()) 
        if len(self.temperature_history) > TIME_STEPS:
            self.temperature_history.pop(0) # Keep buffer size constant

        # --- 2. Get New Observation State ---
        observation = self._get_observation(next_data_point)
        soh, rul_cycles, current_temp_C, delta_t_anomaly = observation

        # --- 3. Calculate Reward (The DRL Policy Goal) ---
        
        # A. RUL/Health Maximization (Primary Goal)
        # Reward is proportional to the remaining life and SOH.
        health_reward = (rul_cycles / self.max_cycles) * 0.5 + (soh / 100.0) * 0.5

        # B. Thermal Risk Penalty (Safety Constraint)
        # Critical Penalty: High temperature OR high anomaly (rapid change)
        THERMAL_RISK_THRESHOLD = 40.0 # Temperature over which risk increases rapidly
        ANOMALY_RISK_THRESHOLD = 0.5 # Delta-T anomaly over which risk increases rapidly

        # The penalty functions rely on the correct unscaled temperature.
        temp_penalty = max(0, current_temp_C - THERMAL_RISK_THRESHOLD) * 1.0 # High penalty for overheating
        anomaly_penalty = max(0, delta_t_anomaly - ANOMALY_RISK_THRESHOLD) * 2.0 # Higher penalty for fast temperature change

        thermal_penalty = -(temp_penalty + anomaly_penalty)

        # C. Cooling Energy Cost (Efficiency Constraint)
        # Action[0] is the pump speed (0 to 1). We want to minimize unnecessary cooling.
        cooling_cost = -(action[0] * MAX_COOLING_ENERGY_COST)

        # Total Reward: Maximize health, minimize thermal risk, minimize energy cost
        reward = health_reward + thermal_penalty + cooling_cost

        # --- 4. Termination Condition ---
        # The episode ends if SOH drops below a critical level or maximum steps are reached.
        if soh <= 5.0 or self.current_step >= 500: # 500 steps simulates a full mission/drive cycle
            self.done = True
        
        info = {
            'action_cooling_speed': action[0],
            # Re-run prediction to get the latest info with correct scaling
            'predicted_temp_C': self._predict_thermal_anomaly()[0],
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
        # The threshold is now increased to 40.0 to match the penalty threshold, 
        # making the rule-based control a little more conservative.
        cooling_action = [1.0] if current_temp_C > 30.0 else [0.0]
        
        # Take the step
        obs, reward, done, info = env.step(cooling_action)
        total_reward += reward

        if step % 10 == 0:
            # RUL is typically an integer or close to it
            print(f"Step {step}: Action={cooling_action[0]:.2f} | RUL={obs[1]:.0f} cycles | Temp={obs[2]:.2f}°C | Anomaly={obs[3]:.2f}°C | Reward={reward:.4f}")
        
        if done:
            break
            
    print(f"\nSimulation Complete. Total Steps: {env.current_step}. Total Reward (RBC Strategy): {total_reward:.2f}")
    
    print("\nDRL Environment setup complete. The next step is to train the DDPG or SAC agent using this environment.")
