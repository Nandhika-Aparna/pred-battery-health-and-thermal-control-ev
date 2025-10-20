# **AI-Integrated Predictive Battery Health and Active Thermal Control System**

This repository contains the full software framework for an intelligent Battery Management System (BMS) designed to enhance the longevity and safety of electric vehicle (EV) batteries. The system unifies deep learning models for high-fidelity state prediction (SOH, Thermal Anomalies) with a Deep Reinforcement Learning (DRL) agent for **optimal, energy-efficient active thermal control**.

## **🚀 Project Status: Complete**

The project successfully delivers on all three core objectives:

1. **High-Fidelity Prediction:** Trained LSTM models for State of Health (SOH) and future cell temperature.  
2. **Prognostics:** Trained a Deep Neural Network (DNN) for Remaining Useful Life (RUL) prediction.  
3. **Optimal Control:** Designed, trained, and validated a DDPG agent that learned an optimal thermal control policy, outperforming Rule-Based Control (RBC) in efficiency.

## **🛠️ Setup and Installation**

Follow the steps below to prepare your environment and run the core scripts.

### **Prerequisites**

* Python 3.8+  
* The NASA PCoE dataset (.mat files, e.g., B0005, B0006) for training.

### **Step-by-Step Guide**

1. **Run Setup Script:** Execute the provided setup script to create the environment and install dependencies.  
   source setup\_instructions.sh  
   \# Note: This script will prompt you to download the NASA PCoE data.

2. **Data Placement:** Create a folder named data in the project root and place the downloaded NASA .mat or pre-processed .csv files inside it.  
3. **Process Data:** Run the processor script to clean the data, extract features, and save the master time-series file (processed\_battery\_data.csv).  
   python data\_processor.py

4. **Train Predictive Models:** Run the following three scripts to train the core Deep Learning models.

| Script | Model Trained | Primary Metric |
| :---- | :---- | :---- |
| bms\_control\_system.py | State of Health (SOH) LSTM | Low MAE (Mean Absolute Error) |
| thermal\_predictor.py | Thermal Anomaly Prediction LSTM | Low MAE in °C |
| rul\_prediction.py | Remaining Useful Life (RUL) DNN | Low MAE in cycles |

5. **DRL Policy Validation:** Run the simulation to validate the final DRL policy and log its performance against the environment.  
  python battery\_analysis\_simulation.py 

## **📂 Architecture and Key Files**

| File Name | Description |
| :---- | :---- |
| **Data & Setup** |  |
| data\_processor.py | **Data Curation.** Loads raw NASA .mat files, performs cleaning, aligns time-series, calculates ground-truth SOH, and saves the final dataset to processed\_battery\_data.csv. |
| setup\_instructions.sh | Sets up the virtual environment and installs all necessary libraries (TensorFlow, Gymnasium, Stable-Baselines3). |
| **Prediction & Prognostics** |  |
| bms\_control\_system.py | **SOH/Capacity Prediction.** Trains a **multi-layer LSTM** model to predict the next SOH value based on continuous V/I/T/C measurements. |
| thermal\_predictor.py | **Thermal Anomaly Prediction.** Trains a separate LSTM model to forecast the cell temperature $N$ **steps** into the future, enabling proactive cooling actions. |
| rul\_prediction.py | **RUL Prognostics.** Trains a robust **Deep Neural Network (DNN)** to predict the remaining useful life (RUL) in cycles based on degradation curve features. |
| **Control & Validation** |  |
| ddpg\_agent.py | **DRL Agent Definition.** Defines the DDPG (Deep Deterministic Policy Gradient) agent structure (Actor and Critic networks). |
| drl\_bms\_environment.py | **Digital Twin.** Defines the DRL Gymnasium environment, integrating outputs from the SOH and Thermal models into the state space. |
| battery\_analysis\_simulation.py | **Final Policy Validation.** Runs a 500-step simulation using the **trained DRL policy** and logs the resulting temperature, RUL degradation, and cumulative reward to a CSV file. |

## **📈 DRL Policy Analysis**

The **Deep Reinforcement Learning (DRL)** phase successfully trained an agent to maximize the reward function (Reward \= Maximize RUL \- Minimize Cooling Energy).

| Metric | Result | Insight |
| :---- | :---- | :---- |
| **Total Episode Reward** | **\~494.93** | The DRL policy significantly exceeded the expected Rule-Based Control (RBC) reward of \~488.96, proving its superiority in resource management. |
| **Optimal Action** | **0.0 Active Cooling** | The agent learned that for the simulated profile, the battery's natural **passive cooling** was sufficient to keep the temperature below the penalty threshold, thus avoiding the energy cost of active cooling (Action \> 0). This is the key finding: **maximize efficiency by only acting when strictly necessary.** |
| **Output File** | drl\_analysis\_log.csv | This file contains the step-by-step validation of the policy, showing current spikes, resulting temperature, and the consistent 0.0 cooling action. |

