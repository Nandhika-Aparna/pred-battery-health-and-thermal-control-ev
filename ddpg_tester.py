import numpy as np
import tensorflow as tf
import os
import sys
import pandas as pd 

# --- Configuration ---
DRL_ANALYSIS_LOG_FILE = 'drl_analysis_log.csv'

# Ensure ddpg_agent.py and drl_bms_environment.py are present
try:
    from ddpg_agent import DDPG_Agent, ACTOR_WEIGHTS_PATH, CRITIC_WEIGHTS_PATH
    from drl_bms_environment import BMS_Env, load_and_initialize_models
except ImportError as e:
    print(f"Error importing modules: {e}")
    print("Please ensure ddpg_agent.py and drl_bms_environment.py are present.")
    sys.exit(1)


# --- Constants for Rule-Based Controller (RBC) ---
T_MAX_THRESHOLD = 30.0  # Normalized temperature threshold for maximum cooling (e.g., 30C)
T_MIN_THRESHOLD = 25.0  # Normalized temperature threshold to turn cooling off


# --- FIX V3: Definitive State Extraction Logic ---

def _deep_flatten_to_float(data):
    """
    STUB: This function remains as a stub, as its complex recursion was the 
    source of the initial NaN errors. The direct extraction below is used instead.
    """
    try:
        if isinstance(data, tf.Tensor):
            data = data.numpy()
        
        if isinstance(data, np.ndarray):
            return data.flatten().tolist()
        
        return list(data) if isinstance(data, (list, tuple)) else [float(data)]
    except:
        return []


def _extract_max_temp_from_state(state):
    """
    FIXED V3: Definitive extraction of the maximum cell temperature.
    Handles three cases:
    1. State is a dictionary with a 'vector' key (standard step() return).
    2. State is the raw vector (NumPy/Tensor) itself (common reset() return).
    3. Errors during conversion or empty data.
    """
    
    # 1. Determine the source of the data (Vector vs. Dictionary)
    if isinstance(state, dict):
        if 'vector' not in state:
            # This is the error the user was seeing. Log it, but return nan.
            print("Extraction Error: 'vector' key missing from state dictionary.")
            return np.nan
        data = state['vector']
    else:
        # Assume the state IS the vector itself (e.g., from env.reset())
        data = state
    
    # 2. Process the data (Conversion, Flattening, Indexing)
    try:
        # Convert to NumPy array if it's a TensorFlow Tensor
        if isinstance(data, tf.Tensor):
            data = data.numpy()

        # Ensure it's a NumPy array for flattening
        if not isinstance(data, np.ndarray):
            # Attempt a conversion to array, which covers lists/tuples of numbers
            data = np.array(data)

        # Flatten the array (safe for 0-D or n-D)
        flat_data = data.flatten()

        # Check if the array is empty before indexing
        if flat_data.size == 0:
            print("Extraction Error: State vector is empty after flattening.")
            return np.nan

        # Extract the last element (which is guaranteed to be max_temp)
        max_temp = flat_data[-1]
        return float(max_temp)
        
    except Exception as e:
        # Catch any remaining conversion or indexing errors
        print(f"Extraction Error during data processing: {e}")
        return np.nan


def rule_based_controller(state):
    """
    Implements a simple ON/OFF Rule-Based Control (RBC) strategy.
    
    The action space is continuous [0.0, 1.0], where 1.0 is max cooling.
    """
    
    # Default to max cooling if state extraction fails
    max_temp = T_MAX_THRESHOLD + 1.0
    
    try:
        max_temp = _extract_max_temp_from_state(state)
        
        # Simple check to ensure the value is plausible
        if not isinstance(max_temp, float) or np.isnan(max_temp):
             # Force logging of the underlying extraction error for RBC context
             # Note: _extract_max_temp_from_state already logs specific errors now.
             raise ValueError(f"Extracted max_temp is invalid or NaN: {max_temp}")

    except Exception as e:
        # If this robust extraction fails, we print the error and use the default max cooling action.
        print(f"--- RBC STATE EXTRACTION FAILED (FINAL ROBUST CATCH): {e}")

    
    # --- Action Logic ---
    if max_temp > T_MAX_THRESHOLD:
        # Apply maximum cooling action (1.0)
        action = np.array([1.0], dtype=np.float32)
    elif max_temp < T_MIN_THRESHOLD:
        # Apply minimum cooling action (0.0)
        action = np.array([0.0], dtype=np.float32)
    else:
        # Maintain a minimal cooling (0.2) within the deadband
        action = np.array([0.2], dtype=np.float32)
        
    return action

def validate_agent(env, agent, num_episodes=5, run_rbc=True):
    """
    Validates the DDPG agent's performance in exploitation mode (no noise)
    and optionally benchmarks it against a Rule-Based Controller (RBC).
    Includes logging for the first DRL test episode.
    """
    print("\n" + "="*50)
    print("--- Starting DRL Agent Validation (Exploitation Mode) ---")
    print("="*50)
    
    # --- 1. DRL Agent Testing ---
    drl_rewards = []
    # History logs for analysis of the first DRL episode (ep=0)
    drl_temp_history = []
    drl_action_history = []
    
    for ep in range(num_episodes):
        print(f"--- DRL Environment Reset: Starting New Battery Life Cycle ---")
        state = env.reset()
        episodic_reward = 0
        step_count = 0
        
        while True:
            # DRL Policy: NO NOISE (add_noise=False) for pure exploitation
            action = agent.policy(state, add_noise=False)
            
            # --- LOGGING MAX TEMPERATURE AND ACTION FOR ANALYSIS (EPISODE 0) ---
            if ep == 0:
                # Robustly extract max temp for logging
                max_temp = _extract_max_temp_from_state(state)

                drl_temp_history.append(max_temp)
                # Action is a single-element array, log the float value
                drl_action_history.append(action[0]) 
            # --- END LOGGING ---
            
            next_state, reward, done, _ = env.step(action)
            episodic_reward += reward
            state = next_state
            step_count += 1
            
            if done:
                drl_rewards.append(episodic_reward)
                print(f"[DRL] Test Episode {ep+1}/{num_episodes}: Reward={episodic_reward:.2f}, Steps={step_count}")
                break

    avg_drl_reward = np.mean(drl_rewards)
    print(f"\n[DRL] Final Average Test Reward over {num_episodes} episodes: {avg_drl_reward:.2f}")

    # --- ANALYSIS LOG GENERATION ---
    if drl_temp_history:
        analysis_df = pd.DataFrame({
            'step': range(len(drl_temp_history)),
            'max_temp_normalized': drl_temp_history,
            'cooling_action': drl_action_history
        })
        analysis_df.to_csv(DRL_ANALYSIS_LOG_FILE, index=False)
        print(f"\n[DRL Analysis] Log of Max Temp and Actions for Episode 1 saved to: {DRL_ANALYSIS_LOG_FILE}")
    # --- END LOG GENERATION ---

    # --- 2. RBC Benchmarking (Optional) ---
    if run_rbc:
        print("\n" + "-"*50)
        print("--- Starting Rule-Based Controller (RBC) Benchmark ---")
        print("-"*50)
        
        rbc_rewards = []
        for ep in range(num_episodes):
            print(f"--- RBC Environment Reset: Starting New Battery Life Cycle ---")
            state = env.reset()
            episodic_reward = 0
            step_count = 0
            
            while True:
                # RBC Policy: Simple threshold control
                action = rule_based_controller(state)
                
                next_state, reward, done, _ = env.step(action)
                episodic_reward += reward
                state = next_state
                step_count += 1
                
                if done:
                    rbc_rewards.append(episodic_reward)
                    print(f"[RBC] Test Episode {ep+1}/{num_episodes}: Reward={episodic_reward:.2f}, Steps={step_count}")
                    break
        
        avg_rbc_reward = np.mean(rbc_rewards)
        print(f"\n[RBC] Final Average Test Reward over {num_episodes} episodes: {avg_rbc_reward:.2f}")
        
        # --- 3. Final Comparison ---
        print("\n" + "="*50)
        print("--- Validation Summary ---")
        print(f"DRL Agent Avg Reward: {avg_drl_reward:.2f}")
        print(f"RBC Benchmark Avg Reward: {avg_rbc_reward:.2f}")
        
        if avg_drl_reward > avg_rbc_reward:
            print(f"CONCLUSION: DRL agent is superior to RBC by {(avg_drl_reward - avg_rbc_reward):.2f} reward units.")
        else:
            print("CONCLUSION: DRL agent did not outperform the simple RBC. Further training/tuning is required.")
        print("="*50)


# --- Main Execution ---

if __name__ == "__main__":
    
    # 1. Load Models and Environment
    RUL_M, THERMAL_M, DF, RUL_OUT_SCALER, RUL_IN_SCALER, THERMAL_SCALER = load_and_initialize_models()

    if RUL_M is None:
        print("\nFATAL: Cannot initialize BMS environment. Check model loading errors.")
        sys.exit(1)

    env = BMS_Env(RUL_M, THERMAL_M, DF, RUL_OUT_SCALER, RUL_IN_SCALER, THERMAL_SCALER)
    
    # 2. Initialize Agent and Load Trained Weights
    print("Initializing DDPG Agent...")
    test_agent = DDPG_Agent(env)
    
    # Check if weights exist before loading
    if os.path.exists(ACTOR_WEIGHTS_PATH) and os.path.exists(CRITIC_WEIGHTS_PATH):
        try:
            print(f"Loading weights from {ACTOR_WEIGHTS_PATH} and {CRITIC_WEIGHTS_PATH}...")
            test_agent.actor.load_weights(ACTOR_WEIGHTS_PATH)
            test_agent.critic.load_weights(CRITIC_WEIGHTS_PATH)
            print("Weights loaded successfully.")
            
            # 3. Run Validation
            # Running with 5 episodes to get a stable average
            validate_agent(env, test_agent, num_episodes=10, run_rbc=True) 
            
        except Exception as e:
            print(f"\nERROR: Failed to load weights. Training step must be completed successfully first. Error: {e}")
    else:
        print(f"\nERROR: DDPG weights not found at {ACTOR_WEIGHTS_PATH}. Please run ddpg_agent.py first to train and save the model.")
