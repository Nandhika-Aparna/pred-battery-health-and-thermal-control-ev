import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
import random
from collections import deque
import os # Import os for directory handling

# We need to import the BMS_Env and its dependencies to initialize it.
# Assuming the drl_bms_environment.py script is available in the current context
# for model loading and environment initialization.
from drl_bms_environment import BMS_Env, load_and_initialize_models 

# --- Hyperparameters ---
BUFFER_SIZE = 100000    # Replay buffer size
BATCH_SIZE = 64         # Batch size for training
GAMMA = 0.99            # Discount factor
TAU = 0.005             # Target Network soft update rate (for polyak averaging)
ACTOR_LR = 0.001        # Actor learning rate
# FIX: Reduced Critic LR to stabilize Q-value estimation and prevent volatility
CRITIC_LR = 0.001       # Critic learning rate (was 0.002)
OU_THETA = 0.15         # OU Noise: Rate of mean reversion
OU_SIGMA = 0.2          # OU Noise: Volatility (Initial sigma)
# NEW: Hyperparameter for decaying noise
NOISE_DECAY_RATE = 0.9995 # Multiplier applied to noise standard deviation each step

# --- File Paths ---
WEIGHTS_DIR = 'ddpg_weights'
# FIX: Adjusted file path suffix to comply with Keras 3/HDF5 saving convention (.weights.h5)
ACTOR_WEIGHTS_PATH = os.path.join(WEIGHTS_DIR, 'actor.weights.h5')
CRITIC_WEIGHTS_PATH = os.path.join(WEIGHTS_DIR, 'critic.weights.h5')


# --- Ornstein-Uhlenbeck (OU) Noise Implementation ---
# OU Noise is used to encourage exploration in continuous action spaces.

class OUActionNoise:
    def __init__(self, mean, std_deviation, theta=OU_THETA, dt=1e-2, x_initial=None):
        self.theta = theta
        self.mean = mean
        # CHANGE: std_dev is now stored as a signal/variable that can be decayed externally
        self.std_dev = std_deviation 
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
        """Adds a transition (state, action, reward, next_state, done) to the buffer."""
        self.buffer.append(obs_tuple)

    def sample(self):
        """Samples a batch of transitions from the buffer."""
        batch = random.sample(self.buffer, self.batch_size)
        
        # FIX: Explicitly cast NumPy arrays to float32 to prevent dtype mismatch with TensorFlow
        state_batch = np.array([item[0] for item in batch], dtype=np.float32)
        action_batch = np.array([item[1] for item in batch], dtype=np.float32)
        reward_batch = np.array([item[2] for item in batch], dtype=np.float32)
        next_state_batch = np.array([item[3] for item in batch], dtype=np.float32)
        # Done batch is 0/1, casting to float32 is necessary for the loss calculation later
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
    
    # Output layer: uses tanh and scales output to the action space [0, action_max]
    # The cooling action space is [0.0, 1.0]. tanh maps to [-1, 1].
    # We map it using: (tanh(x) + 1) * 0.5 * action_max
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
    
    # Combined path: Merges the two paths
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
        self.state_dim = env.observation_space['shape'][0]
        self.action_dim = env.action_space['shape'][0]
        self.action_max = env.action_space['high']
        
        # Initialize Replay Buffer
        self.buffer = ReplayBuffer(BUFFER_SIZE, BATCH_SIZE)
        
        # Initialize Actor and Critic Networks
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
        # Use the reduced CRITIC_LR here
        self.critic_optimizer = optimizers.Adam(CRITIC_LR) 
        
        # Noise
        # Noise: Store OU noise object
        self.noise = OUActionNoise(mean=np.zeros(self.action_dim), std_deviation=np.ones(self.action_dim) * OU_SIGMA)
        
    def decay_noise(self):
        """Decays the standard deviation of the OU noise."""
        # Ensure we don't decay to zero, maintaining a minimum level of exploration
        min_std_dev = 0.01 
        self.noise.std_dev = max(self.noise.std_dev * NOISE_DECAY_RATE, min_std_dev)
        # print(f"Noise decayed to: {self.noise.std_dev:.4f}") # Optional debug line

    def policy(self, state, add_noise=True):
        """Selects an action based on the current state and adds exploration noise."""
        # state must be shape (1, state_dim)
        state = tf.expand_dims(tf.convert_to_tensor(state, dtype=tf.float32), 0)
        
        # Get action from the actor network
        action = self.actor(state)[0].numpy()

        if add_noise:
            # Add OU Noise for exploration
            noise = self.noise()
            action = action + noise
            
        # Clip action to ensure it stays within the valid bounds [0, 1.0]
        action = np.clip(action, self.env.action_space['low'], self.env.action_space['high'])
        return action

    # TensorFlow decorator for faster execution
    @tf.function
    def learn(self, state_batch, action_batch, reward_batch, next_state_batch, done_batch):
        """Performs one step of DDPG learning."""
        # Convert to Tensors
        # NOTE: Batches are already np.float32 from the ReplayBuffer, so this conversion is safe.
        state_batch = tf.convert_to_tensor(state_batch, dtype=tf.float32)
        action_batch = tf.convert_to_tensor(action_batch, dtype=tf.float32)
        reward_batch = tf.convert_to_tensor(reward_batch, dtype=tf.float32)
        next_state_batch = tf.convert_to_tensor(next_state_batch, dtype=tf.float32)
        done_batch = tf.convert_to_tensor(done_batch, dtype=tf.float32)
        
        # Reshape rewards and dones for element-wise multiplication
        reward_batch = tf.expand_dims(reward_batch, 1)
        done_batch = tf.expand_dims(done_batch, 1)

        # --- Update Critic (Minimize L2 loss: (Q_target - Q_predicted)^2) ---
        with tf.GradientTape() as tape:
            # 1. Calculate target Q-value
            # a. Get action from target actor for next state (a')
            target_actions = self.target_actor(next_state_batch)
            # b. Get Q-value from target critic (Q'(s', a'))
            y = self.target_critic([next_state_batch, target_actions])
            # c. Calculate TD Target: r + gamma * Q'(s', a') * (1 - done)
            y = reward_batch + GAMMA * y * (1 - done_batch)
            
            # 2. Get Q-value from primary critic for current state and action (Q(s, a))
            critic_value = self.critic([state_batch, action_batch])
            
            # 3. Calculate Loss
            critic_loss = tf.math.reduce_mean(tf.math.square(y - critic_value))

        # Apply gradients
        critic_grad = tape.gradient(critic_loss, self.critic.trainable_variables)
        self.critic_optimizer.apply_gradients(zip(critic_grad, self.critic.trainable_variables))

        # --- Update Actor (Maximize Q-value from the critic) ---
        with tf.GradientTape() as tape:
            # Get action from primary actor (a)
            actions = self.actor(state_batch)
            # Get Q-value from primary critic for (s, a)
            critic_value = self.critic([state_batch, actions])
            # Actor loss: negative mean of Q-values (since we minimize loss)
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
        # Use the updated path which includes the required Keras suffix
        self.actor.save_weights(ACTOR_WEIGHTS_PATH)
        self.critic.save_weights(CRITIC_WEIGHTS_PATH)
        print(f"\nSuccessfully saved Actor weights to: {ACTOR_WEIGHTS_PATH}")
        print(f"Successfully saved Critic weights to: {CRITIC_WEIGHTS_PATH}")


# --- Training Loop Setup ---

def train(agent, env, num_episodes=500): # Changed from 50 to 500
    """Main function to run the DDPG training simulation."""
    print("\n--- Starting DDPG Training ---")
    
    # Store history for plotting/analysis
    ep_reward_list = []
    
    # Pre-populate replay buffer with random exploration (critical for stable DDPG start)
    print("Pre-populating Replay Buffer...")
    state = env.reset()
    while len(agent.buffer) < BATCH_SIZE * 5: # Fill 5 batches worth of data
        # Action is random for initial exploration
        action = np.random.uniform(env.action_space['low'], env.action_space['high'], size=agent.action_dim)
        
        # Step environment
        next_state, reward, done, _ = env.step(action)
        agent.buffer.record((state, action, reward, next_state, done))
        state = next_state
        if done:
            state = env.reset()
    print(f"Replay Buffer populated with {len(agent.buffer)} samples.")


    # Main Training Loop
    for ep in range(num_episodes):
        agent.noise.reset()
        current_state = env.reset()
        episodic_reward = 0
        step_count = 0

        while True:
            # Select action with noise
            action = agent.policy(current_state, add_noise=True)
            
            # Step environment
            next_state, reward, done, info = env.step(action)
            
            # Store transition in buffer
            # Note: done flag must be converted to int (0 or 1) for learning
            done_int = 1 if done else 0
            agent.buffer.record((current_state, action, reward, next_state, done_int))
            
            # Update learning (only if buffer is full enough)
            if len(agent.buffer) > BATCH_SIZE:
                # Sample batch
                state_batch, action_batch, reward_batch, next_state_batch, done_batch = agent.buffer.sample()
                
                # Perform DDPG learning step
                agent.learn(state_batch, action_batch, reward_batch, next_state_batch, done_batch)
                
                # Soft update target networks
                agent.update_targets()

            episodic_reward += reward
            current_state = next_state
            step_count += 1
            
            if done:
                # Apply noise decay at the end of each episode
                agent.decay_noise()
                break

        ep_reward_list.append(episodic_reward)
        
        # Calculate Percentage Completion
        progress = (ep + 1) / num_episodes * 100

        # Print progress every 50 episodes to reduce log spam
        if (ep + 1) % 50 == 0:
            # FIX: Use .item() to explicitly extract native Python float from NumPy result
            avg_reward = np.mean(ep_reward_list[-50:]).item()
            print(f"Episode {ep + 1}/{num_episodes} ({progress:.1f}% Complete): Reward={episodic_reward:.2f} | Avg 50 Ep Reward={avg_reward:.2f} | Steps={step_count}")
        elif (ep + 1) % 10 == 0:
            # FIX: Use .item() to explicitly extract native Python float from NumPy result
            avg_reward = np.mean(ep_reward_list[-10:]).item()
            # Also print the current noise level for monitoring
            print(f"Episode {ep + 1}/{num_episodes} ({progress:.1f}% Complete): Reward={episodic_reward:.2f} | Avg 10 Ep Reward={avg_reward:.2f} | Noise={agent.noise.std_dev.item():.4f} | Steps={step_count}")
        
    # --- SAVE WEIGHTS AFTER TRAINING ---
    agent.save_agent_weights()

    print("\nDRL Training Complete.")
    return agent, ep_reward_list


# --- Main Execution ---

if __name__ == "__main__":
    
    # 1. Load Models and Environment
    RUL_M, THERMAL_M, DF, RUL_OUT_SCALER, RUL_IN_SCALER, THERMAL_SCALER = load_and_initialize_models()

    if RUL_M is None:
        print("\nFATAL: Cannot initialize DDPG agent. Check model loading errors above.")
        exit()

    env = BMS_Env(RUL_M, THERMAL_M, DF, RUL_OUT_SCALER, RUL_IN_SCALER, THERMAL_SCALER)
    
    # 2. Initialize and Train Agent
    ddpg_agent = DDPG_Agent(env)
    # INCREASED NUM_EPISODES FOR BETTER CONVERGENCE
    trained_agent, rewards_history = train(ddpg_agent, env, num_episodes=500) 
    
    print("\nAgent training flow successfully demonstrated. The trained weights are saved locally. The next step is validation.")
