Deep Reinforcement Learning (DRL) for Predictive Battery Management System (BMS)
Project Overview
This project implements a predictive Battery Management System that uses Deep Reinforcement Learning (DRL) to optimize the thermal management of a lithium-ion battery cell, extending its Remaining Useful Life (RUL) and preventing thermal runaway.

The system relies on two trained Machine Learning models—one for RUL Prediction and one for Thermal Anomaly Prediction—to provide a rich state space for the DRL agent. The DRL agent (implemented using DDPG) learns the optimal cooling action to minimize temperature-related degradation and power consumption.

Key Goals
Model Degradation: Predict the State-of-Health (SOH) and RUL using degradation models.

Predict Thermal State: Forecast future cell temperatures to anticipate thermal anomalies.

Optimal Control: Train a DRL agent to perform proactive thermal management by balancing cooling cost vs. degradation penalty.

🚀 Setup and Installation
This project requires a Python environment with specific dependencies, including TensorFlow/Keras for the predictive models and Gymnasium/Stable-Baselines for the DRL framework.

1. Execute Setup Script
Run the provided setup script to create a virtual environment and install all necessary packages:

# This script creates a 'bms_env' virtual environment and installs dependencies.
bash setup_instructions.sh


2. Activate the Environment
After running the setup, activate the new environment:

source bms_env/bin/activate


💾 Data Acquisition
This project is designed to work with data from the NASA Prognostics Center of Excellence (PCoE) battery datasets (e.g., B0005, B0006, B0007).

Download Data: Obtain the required battery degradation data (.mat or .csv files) from the NASA PCoE website or a related public repository (like Kaggle).

Create Data Folder: Create a directory named data/ in the root of this project.

Place Files: Place the downloaded files directly inside the data/ folder.
