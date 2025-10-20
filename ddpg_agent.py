import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
import random
from collections import deque
import os
import sys

# NOTE: This script assumes 'drl_bms_environment.py' containing
# BMS_Env and load_and_initialize_models is available in the environment.
try:
    from drl_bms_environment import BMS_Env, load_and_initialize_models
except ImportError:
    print("FATAL ERROR: Could not import BMS_Env or load_and_initialize_models.")
    print("Please ensure 'drl_bms_environment.py' is in the execution path.")
    sys.exit(1)


# --- Hyperparameters (TUNED FOR DEEPER EXPLORATION) ---
BUFFER_SIZE = 100000 	# Replay buffer size
BATCH_SIZE = 64 	 	# Batch size for training
GAMMA = 0.999 	 	 	# Discount factor (CRITICAL: Increased to strongly prioritize long-term RUL)
TAU = 0.005 	 	 	# Target Network soft update rate (for polyak averaging)
ACTOR_LR = 0.001 	 	# Actor learning rate
CRITIC_LR = 0.001 	 	# Critic learning rate
OU_THETA = 0.15 	 	# OU Noise: Rate of mean reversion
OU_SIGMA = 0.2 	 	 	# OU Noise: Volatility (Initial sigma)
NOISE_DECAY_RATE = 0.9998 # CRITICAL TUNING: Much slower decay rate to ensure exploration lasts longer
MIN_STD_DEV = 0.005     # Minimum noise level

# --- File Paths ---
WEIGHTS_DIR = 'ddpg_weights'
ACTOR_WEIGHTS_PATH = os.path.join(WEIGHTS_DIR, 'actor.weights.h5')
CRITIC_WEIGHTS_PATH = os.path.join(WEIGHTS_DIR, 'critic.weights.h5')


# --- State Vector Extraction Helper ---
def _extract_state_vector(state):
    """Safely extracts the state vector from the environment output (which might be a dict)."""
    # Check if the state is a dictionary and contains the 'vector' key
    if isinstance(state, dict) and 'vector' in state:
        return state['vector']
    # Otherwise, assume the state is already the vector array
    return state


# --- Ornstein-Uhlenbeck (OU) Noise Implementation ---
class OUActionNoise:
    """OU Noise is used to encourage exploration in continuous action spaces."""
    def __init__(self, mean, std_deviation, theta=OU_THETA, dt=1e-2, x_initial=None):
        self.theta = theta
        self.mean = mean
        # std_dev is stored as a mutable NumPy array for external decay
        self.std_dev = np.ones_like(mean) * std_deviation
        self.dt = dt
        self.x_initial = x_initial
        self.reset()

    def __call__(self):
        # Formula: dx = theta * (mean - x) * dt + sigma * dW
        x = (
            self.x_prev
            + self.theta * (self.mean - self.x_prev) * self.dt
            # Use the current (potentially decayed) self.std_dev value
            + self.std_dev * np.sqrt(self.dt) * np.random.normal(size=self.mean.shape)
        )
        self.x_prev = x
        return x

    def reset(self):
        if self.x_initial is not None:
            self.x_prev = self.x_initial
        else:
            self.x_prev = np.zeros_like(self.mean)

# --- Replay Buffer ---
class ReplayBuffer:
    """Standard DDPG Replay Buffer to store (s, a, r, s', done) transitions."""
    def __init__(self, buffer_size, batch_size):
        self.buffer = deque(maxlen=buffer_size)
        self.batch_size = batch_size

    def record(self, obs_tuple):
        """
        Adds a transition to the buffer.
        Note: The state vectors are extracted BEFORE being stored to prevent dict storage.
        """
        state, action, reward, next_state, done = obs_tuple
        
        # Ensure the state vector is extracted from the dictionary format if necessary
        state_vec = _extract_state_vector(state)
        next_state_vec = _extract_state_vector(next_state)
        
        self.buffer.append((state_vec, action, reward, next_state_vec, done))

    def sample(self):
        """Samples a batch of transitions from the buffer."""
        if len(self.buffer) < self.batch_size:
            # Should not happen in training loop after pre-population
            raise ValueError("Buffer size is less than batch size.")
            
        batch = random.sample(self.buffer, self.batch_size)
            
        # Explicitly cast NumPy arrays to float32 to prevent dtype mismatch with TensorFlow
        state_batch = np.array([item[0] for item in batch], dtype=np.float32)
        action_batch = np.array([item[1] for item in batch], dtype=np.float32)
        reward_batch = np.array([item[2] for item in batch], dtype=np.float32)
        next_state_batch = np.array([item[3] for item in batch], dtype=np.float32)
        done_batch = np.array([item[4] for item in batch], dtype=np.float32)
            
        return state_batch, action_batch, reward_batch, next_state_batch, done_batch

    def __len__(self):
        return len(self.buffer)

# --- DDPG Network Definitions ---
def get_actor_model(state_dim, action_dim, action_max):
    """Defines the Actor Network (Policy) which maps State -> Action."""
    last_init = tf.initializers.RandomUniform(minval=-0.003, maxval=0.003)
    
    inputs = layers.Input(shape=(state_dim,))
    
    # Layer 1
    x = layers.Dense(256, activation="relu", kernel_initializer='he_uniform')(inputs)
    x = layers.BatchNormalization()(x)
    
    # Layer 2
    x = layers.Dense(256, activation="relu", kernel_initializer='he_uniform')(x)
    x = layers.BatchNormalization()(x)
    
    # Output layer: uses tanh, maps [-1, 1] to the action range [0, action_max]
    outputs = layers.Dense(action_dim, activation="tanh", kernel_initializer=last_init)(x)
    outputs = outputs * 0.5 + 0.5 # Maps [-1, 1] to [0, 1]
    outputs = outputs * action_max # Scale to the full range
    
    model = models.Model(inputs, outputs, name="Actor")
    print("Actor Model Summary:")
    model.summary()
    return model

def get_critic_model(state_dim, action_dim):
    """Defines the Critic Network (Q-Function) which maps State + Action -> Q-Value."""
    # State path
    state_input = layers.Input(shape=(state_dim,))
    state_out = layers.Dense(16, activation="relu", kernel_initializer='he_uniform')(state_input)
    state_out = layers.Dense(32, activation="relu", kernel_initializer='he_uniform')(state_out)

    # Action path
    action_input = layers.Input(shape=(action_dim,))
    action_out = layers.Dense(32, activation="relu", kernel_initializer='he_uniform')(action_input)
    
    # Combined path: Merges the two paths (state_out + action_input)
    concat = layers.Concatenate()([state_out, action_input])
    
    # Layer 1
    x = layers.Dense(256, activation="relu", kernel_initializer='he_uniform')(concat)
    x = layers.BatchNormalization()(x)
    
    # Layer 2
    x = layers.Dense(256, activation="relu", kernel_initializer='he_uniform')(x)
    x = layers.BatchNormalization()(x)
    
    # Output layer: Q-value (single linear output)
    outputs = layers.Dense(1, kernel_initializer='he_uniform')(x)
    
    model = models.Model([state_input, action_input], outputs, name="Critic")
    print("\nCritic Model Summary:")
    model.summary()
    return model

# --- DDPG Agent Class ---
class DDPG_Agent:
    def __init__(self, env):
        self.env = env
        
        # --- Robustly determine dimensions, falling back to known BMS dimensions ---
        try:
            self.state_dim = env.observation_space['shape'][0]
        except (TypeError, KeyError):
            self.state_dim = 18 # Known dimension for BMS State Vector

        try:
            self.action_dim = env.action_space['shape'][0]
            self.action_max = env.action_space['high']
            self.action_min = env.action_space['low']
        except (TypeError, KeyError):
            self.action_dim = 1
            self.action_max = 1.0
            self.action_min = 0.0
        
        print(f"Agent Initialized: State Dim={self.state_dim}, Action Dim={self.action_dim}, Action Max={self.action_max}")
        
        # Initialize Replay Buffer
        self.buffer = ReplayBuffer(BUFFER_SIZE, BATCH_SIZE)
        
        # Initialize Networks
        self.actor = get_actor_model(self.state_dim, self.action_dim, self.action_max)
        self.critic = get_critic_model(self.state_dim, self.action_dim)
        
        # Initialize Target Networks (Copies of primary networks)
        self.target_actor = get_actor_model(self.state_dim, self.action_dim, self.action_max)
        self.target_critic = get_critic_model(self.state_dim, self.action_dim)
        
        # Copy initial weights
        self.target_actor.set_weights(self.actor.get_weights())
        self.target_critic.set_weights(self.critic.get_weights())
        
        # Optimizers
        self.actor_optimizer = optimizers.Adam(ACTOR_LR)
        self.critic_optimizer = optimizers.Adam(CRITIC_LR)
        
        # Noise
        self.noise = OUActionNoise(mean=np.zeros(self.action_dim), std_deviation=OU_SIGMA)
        
    def decay_noise(self):
        """Decays the standard deviation of the OU noise."""
        # Note: self.noise.std_dev is a numpy array.
        self.noise.std_dev = np.maximum(self.noise.std_dev * NOISE_DECAY_RATE, MIN_STD_DEV)

    def policy(self, state_vector, add_noise=True):
        """
        Selects an action based on the current state vector and adds exploration noise.
        state_vector is expected to be the raw vector (18-element array).
        """
        # Convert state vector to tensor shape (1, state_dim)
        state_tensor = tf.expand_dims(tf.convert_to_tensor(state_vector, dtype=tf.float32), 0)
        
        # Get action from the actor network
        action = self.actor(state_tensor)[0].numpy()

        if add_noise:
            # Add OU Noise for exploration
            noise = self.noise()
            action = action + noise
            
        # Clip action to ensure it stays within the valid bounds [0, action_max]
        action = np.clip(action, self.action_min, self.action_max)
        return action

    # TensorFlow decorator for faster execution
    @tf.function
    def learn(self, state_batch, action_batch, reward_batch, next_state_batch, done_batch):
        """Performs one step of DDPG learning."""
        # Convert to Tensors (already float32 from ReplayBuffer)
        state_batch = tf.convert_to_tensor(state_batch, dtype=tf.float32)
        action_batch = tf.convert_to_tensor(action_batch, dtype=tf.float32)
        reward_batch = tf.convert_to_tensor(reward_batch, dtype=tf.float32)
        next_state_batch = tf.convert_to_tensor(next_state_batch, dtype=tf.float32)
        done_batch = tf.convert_to_tensor(done_batch, dtype=tf.float32)
        
        # Reshape rewards and dones
        reward_batch = tf.expand_dims(reward_batch, 1)
        done_batch = tf.expand_dims(done_batch, 1)

        # --- Update Critic ---
        with tf.GradientTape() as tape:
            # Calculate TD Target: r + gamma * Q'(s', a') * (1 - done)
            target_actions = self.target_actor(next_state_batch)
            y = self.target_critic([next_state_batch, target_actions])
            y = reward_batch + GAMMA * y * (1 - done_batch)
            
            # Get Q-value from primary critic for current state and action (Q(s, a))
            critic_value = self.critic([state_batch, action_batch])
            
            # Critic Loss: Minimize L2 loss: (Q_target - Q_predicted)^2
            critic_loss = tf.math.reduce_mean(tf.math.square(y - critic_value))

        # Apply gradients
        critic_grad = tape.gradient(critic_loss, self.critic.trainable_variables)
        self.critic_optimizer.apply_gradients(zip(critic_grad, self.critic.trainable_variables))

        # --- Update Actor ---
        with tf.GradientTape() as tape:
            # Get action from primary actor (a)
            actions = self.actor(state_batch)
            # Get Q-value from primary critic for (s, a)
            critic_value = self.critic([state_batch, actions])
            # Actor loss: negative mean of Q-values (for gradient ascent/minimizing loss)
            actor_loss = -tf.math.reduce_mean(critic_value)

        # Apply gradients
        actor_grad = tape.gradient(actor_loss, self.actor.trainable_variables)
        self.actor_optimizer.apply_gradients(zip(actor_grad, self.actor.trainable_variables))

    def update_targets(self):
        """Soft update for target networks (Polyak Averaging)."""
        # Actor Target Update
        actor_weights = self.actor.get_weights()
        target_actor_weights = self.target_actor.get_weights()
        for i in range(len(actor_weights)):
            target_actor_weights[i] = TAU * actor_weights[i] + (1 - TAU) * target_actor_weights[i]
        self.target_actor.set_weights(target_actor_weights)

        # Critic Target Update
        critic_weights = self.critic.get_weights()
        target_critic_weights = self.target_critic.get_weights()
        for i in range(len(critic_weights)):
            target_critic_weights[i] = TAU * critic_weights[i] + (1 - TAU) * target_critic_weights[i]
        self.target_critic.set_weights(target_critic_weights)

    def save_agent_weights(self):
        """Saves the weights of the primary Actor and Critic models."""
        os.makedirs(WEIGHTS_DIR, exist_ok=True)
        self.actor.save_weights(ACTOR_WEIGHTS_PATH)
        self.critic.save_weights(CRITIC_WEIGHTS_PATH)
        print(f"\nSuccessfully saved Actor weights to: {ACTOR_WEIGHTS_PATH}")
        print(f"Successfully saved Critic weights to: {CRITIC_WEIGHTS_PATH}")


# --- Training Loop Setup ---
def train(agent, env, num_episodes=1000):
    """Main function to run the DDPG training simulation."""
    print("\n--- Starting DDPG Training ---")
    
    ep_reward_list = []
    
    # Critical: Pre-populate replay buffer with random exploration
    print("Pre-populating Replay Buffer...")
    state = env.reset()
    current_state_vector = _extract_state_vector(state)
    
    while len(agent.buffer) < BATCH_SIZE * 5: # Fill 5 batches worth of data
        action = np.random.uniform(agent.action_min, agent.action_max, size=agent.action_dim)
        
        # Step environment
        next_state_dict, reward, done, info = env.step(action)
        next_state_vector = _extract_state_vector(next_state_dict)

        # Record the transition using the extracted vectors
        done_int = 1 if done else 0
        agent.buffer.record((current_state_vector, action, reward, next_state_vector, done_int))
        
        current_state_vector = next_state_vector
        if done:
            state = env.reset()
            current_state_vector = _extract_state_vector(state)
            
    print(f"Replay Buffer populated with {len(agent.buffer)} samples.")


    # Main Training Loop
    for ep in range(num_episodes):
        agent.noise.reset()
        state = env.reset()
        current_state_vector = _extract_state_vector(state)
        episodic_reward = 0
        step_count = 0

        while True:
            # Select action with noise (policy expects the vector)
            action = agent.policy(current_state_vector, add_noise=True)
            
            # Step environment
            next_state_dict, reward, done, info = env.step(action)
            next_state_vector = _extract_state_vector(next_state_dict)
            
            # Store transition in buffer
            done_int = 1 if done else 0
            agent.buffer.record((current_state_vector, action, reward, next_state_vector, done_int))
            
            # Update learning (only if buffer is full enough)
            if len(agent.buffer) >= BATCH_SIZE:
                # Sample batch
                state_batch, action_batch, reward_batch, next_state_batch, done_batch = agent.buffer.sample()
                
                # Perform DDPG learning step
                agent.learn(state_batch, action_batch, reward_batch, next_state_batch, done_batch)
                
                # Soft update target networks
                agent.update_targets()

            episodic_reward += reward
            current_state_vector = next_state_vector # Advance state
            step_count += 1
            
            if done:
                # Apply noise decay at the end of each episode
                agent.decay_noise()
                break

        ep_reward_list.append(episodic_reward)
        
        # Calculate Progress and Metrics for logging
        progress = (ep + 1) / num_episodes * 100
        current_noise = agent.noise.std_dev[0].item() if agent.action_dim == 1 else np.mean(agent.noise.std_dev).item()

        # Print progress
        if (ep + 1) % 50 == 0:
            avg_reward = np.mean(ep_reward_list[-50:]).item()
            print(f"Episode {ep + 1}/{num_episodes} ({progress:.1f}% Complete): Reward={episodic_reward:.2f} | Avg 50 Ep Reward={avg_reward:.2f} | Noise={current_noise:.4f} | Steps={step_count}")
        elif (ep + 1) % 10 == 0:
            avg_reward = np.mean(ep_reward_list[-10:]).item()
            print(f"Episode {ep + 1}/{num_episodes} ({progress:.1f}% Complete): Reward={episodic_reward:.2f} | Avg 10 Ep Reward={avg_reward:.2f} | Noise={current_noise:.4f} | Steps={step_count}")
        elif (ep + 1) % 1 == 0 and ep < 200: # Print every episode for better real-time monitoring early on
            print(f"Episode {ep + 1}/{num_episodes}: Reward={episodic_reward:.2f} | Noise={current_noise:.4f} | Steps={step_count}")
            
    # --- SAVE WEIGHTS AFTER TRAINING ---
    agent.save_agent_weights()

    print("\nDRL Training Complete.")
    return agent, ep_reward_list


# --- Main Execution ---
if __name__ == "__main__":
    
    # 1. Load Models and Environment Dependencies
    print("Loading RUL and Thermal models...")
    RUL_M, THERMAL_M, DF, RUL_OUT_SCALER, RUL_IN_SCALER, THERMAL_SCALER = load_and_initialize_models()

    if RUL_M is None:
        print("\nFATAL: Cannot initialize DDPG agent. Check model loading in drl_bms_environment.py.")
        sys.exit(1)

    # 2. Initialize Environment and Agent
    env = BMS_Env(RUL_M, THERMAL_M, DF, RUL_OUT_SCALER, RUL_IN_SCALER, THERMAL_SCALER)
    ddpg_agent = DDPG_Agent(env)
    
    # 3. Train Agent
    # Running for 1000 episodes to give the agent sufficient time to learn the high-penalty risks.
    trained_agent, rewards_history = train(ddpg_agent, env, num_episodes=1000) 
    
    print("\nAgent training flow successfully demonstrated. The trained weights are saved locally. The next step is validation.")
