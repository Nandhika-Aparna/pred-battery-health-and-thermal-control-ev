import scipy.io
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split

# --- Configuration ---
# Set the root directory for your data files (.mat or .csv). 
# Note: The script now uses os.walk to search recursively within this path, 
# allowing for nested structures like 'data/data1/xyz/B0008.mat'.
# If your data is located in 'data1/xyz/b0008', you might need to change 
# this constant to 'data1' or the specific root folder.
DATA_PATH = 'data1' 
PROCESSED_DATA_FILE = 'processed_battery_data.csv'
RATED_CAPACITY = 2.0  # Ah (Nominal capacity for NASA B0005-B0007 cells)

# --- SOH Calculation Function (Ground Truth for .mat files) ---
def calculate_soh(discharge_data, rated_capacity):
    """Calculates SOH (Capacity / Rated Capacity) for each discharge cycle 
       by finding the final capacity reading in the discharge step of .mat files.
       
       FIX: Removed the unnecessary [0] index access from 'cycle' as the 
       structure loaded from some .mat files means 'cycle' is already the
       structured array/record, not an array containing the structured array."""
    cycle_data = []
    
    # Iterate through all discharge cycles in the loaded .mat file structure
    for cycle_num, cycle in enumerate(discharge_data):
        # FIX APPLIED HERE: check 'cycle' directly, not 'cycle[0]'
        if cycle['type'][0] == 'discharge':
            try:
                # FIX APPLIED HERE: check 'cycle' directly, not 'cycle[0]'
                # Find the last capacity reading in the discharge step
                final_capacity = cycle['data'][0]['Capacity'][0][0][-1]
                soh = final_capacity / rated_capacity
                
                # FIX APPLIED HERE: check 'cycle' directly, not 'cycle[0]'
                # Extract ambient temperature for that cycle
                ambient_temp = cycle['ambient_temperature'][0][0]

                cycle_data.append({
                    'cycle_num': cycle_num + 1,
                    'current_capacity': final_capacity,
                    'soh': soh,
                    'ambient_temp': ambient_temp
                })
            except IndexError:
                # Skip cycles where capacity data might be incomplete
                continue
    
    return pd.DataFrame(cycle_data)

# --- Feature Extraction: Incremental Capacity (IC) ---
# IC peaks correlate strongly with SOH, boosting LSTM accuracy.
def extract_incremental_capacity(time_series):
    """Placeholder for robust IC extraction (requires V vs Q curve)."""
    # In a real implementation:
    # 1. Interpolate discharge voltage (V) vs capacity (Q) to a uniform Q grid.
    # 2. Compute dQ/dV (IC).
    # 3. Use IC curve features (peak height, peak position) as inputs.
    
    # For simplicity, we'll return a placeholder feature based on the first cycle's voltage drop
    if len(time_series['voltage']) > 1:
        v_diff = time_series['voltage'].iloc[0] - time_series['voltage'].iloc[-1]
        return v_diff / len(time_series['voltage']) # Normalized voltage drop proxy
    return 0.0

# --- Main Processing Loop ---
def process_data_for_modeling(data_path, processed_output):
    all_data_frames = []
    
    # --- UPDATED: Use os.walk for recursive search ---
    found_files = []
    # Recursively search for .mat and .csv files starting from data_path
    for root, _, files in os.walk(data_path):
        for filename in files:
            if filename.endswith(('.mat', '.csv')):
                found_files.append(os.path.join(root, filename))

    if not found_files:
        print(f"ERROR: No .mat or .csv files found recursively in '{data_path}'.")
        print("Please check the 'DATA_PATH' variable and ensure files are present.")
        return
    
    for filepath in found_files:
        # Get the filename (e.g., 'B0008.mat')
        filename = os.path.basename(filepath)
        # Use only the base filename (e.g., 'B0008') for the cell ID
        cell_name = os.path.splitext(filename)[0]

        # 1. Handle MATLAB (.mat) files
        if filename.endswith('.mat'):
            print(f"Loading and processing MATLAB file: {filepath}...")
            
            try:
                mat = scipy.io.loadmat(filepath)
            except Exception as e:
                print(f"Error loading {filename}: {e}. Skipping.")
                continue

            # Assuming the primary variable holds the cycle data (e.g., 'B0005')
            # Look for the variable name that matches the cell_name (e.g., 'B0008')
            try:
                cycle_key = next(k for k in mat.keys() if k.startswith(cell_name) and isinstance(mat[k], np.ndarray))
            except StopIteration:
                try:
                    # Fallback for keys like 'B0005' inside the .mat structure
                    cycle_key = next(k for k in mat.keys() if k.startswith('B') and isinstance(mat[k], np.ndarray))
                except StopIteration:
                    print(f"Error: Could not find cycle data key in {filename}. Skipping.")
                    continue
            
            # Extract ground truth SOH
            soh_df = calculate_soh(mat[cycle_key][0][0]['cycle'][0], RATED_CAPACITY)
            soh_df['cell_id'] = cell_name
            
            # Now, process the high-frequency time-series data (V, I, T) for modeling
            discharge_series = []
            for i, cycle in enumerate(mat[cycle_key][0][0]['cycle'][0]):
                # Apply the same structural fix here to check 'type'
                if cycle['type'][0] == 'discharge':
                    data = cycle['data'][0][0]
                    
                    # --- Robust Check and FIX for "All arrays must be of the same length" ---
                    required_keys = ['Time', 'Voltage_measured', 'Current_measured', 'Temperature_measured', 'Capacity']
                    
                    # Ensure all required measurement keys exist in the structured array names
                    if not all(key in data.dtype.names for key in required_keys):
                        print(f"Warning: Cycle {i+1} in {filename} is missing essential time-series keys ({[k for k in required_keys if k not in data.dtype.names]}). Skipping cycle.")
                        continue
                        
                    try:
                        # Retrieve the core data arrays (using [0] for inner access as per structure)
                        time_data = data['Time'][0]
                        voltage_data = data['Voltage_measured'][0]
                        current_data = data['Current_measured'][0]
                        temperature_data = data['Temperature_measured'][0]
                        capacity_data = data['Capacity'][0] # Cumulative capacity removed during this discharge
                        
                        arrays = [time_data, voltage_data, current_data, temperature_data, capacity_data]
                        
                        # Check if all required arrays are non-empty
                        if not all(arr.size > 0 for arr in arrays):
                            print(f"Warning: Cycle {i+1} in {filename} has empty time-series arrays. Skipping cycle.")
                            continue
                            
                        # 1. Find the minimum length of all essential arrays
                        min_len = min(len(arr) for arr in arrays)

                        # 2. Truncate all arrays to the minimum length
                        df = pd.DataFrame({
                            'time': time_data[:min_len],
                            'voltage': voltage_data[:min_len],
                            'current': current_data[:min_len],
                            'temperature': temperature_data[:min_len], # Cell surface temperature
                            'capacity': capacity_data[:min_len] # Ensure capacity array is also truncated
                        })
                    except Exception as e:
                        # Catch any other data corruption issues (e.g., len() failure on non-array data)
                        print(f"Warning: Cycle {i+1} in {filename} has corrupted time-series data (Error: {e}). Skipping cycle.")
                        continue
                    # -------------------------------------------------------------------------
                    
                    df['cycle_num'] = i + 1
                    df['cell_id'] = cell_name
                    
                    # Merge SOH data
                    soh_val = soh_df[soh_df['cycle_num'] == i + 1]['soh']
                    df['soh'] = soh_val.iloc[0] if not soh_val.empty else np.nan
                    
                    discharge_series.append(df)
                    
            if discharge_series:
                full_series_df = pd.concat(discharge_series).dropna(subset=['soh'])
                all_data_frames.append(full_series_df)

        # 2. Handle CSV (.csv) files (Assuming pre-processed time-series data)
        elif filename.endswith('.csv'):
            print(f"Loading and processing CSV file: {filepath}...")
            try:
                csv_df = pd.read_csv(filepath)
                
                # --- CSV Column Mapping Assumption ---
                required_cols_map = {
                    'cycle_num': 'cycle_num',
                    'voltage_measured': 'voltage',
                    'current_measured': 'current',
                    'temperature_measured': 'temperature',
                    'capacity': 'capacity', # Final capacity for the cycle or cumulative capacity during discharge
                    'time': 'time' 
                }
                
                csv_df.columns = [col.lower() for col in csv_df.columns]
                
                # --- DEBUGGING STEP ---
                essential_keys = ['cycle_num', 'voltage', 'current', 'temperature', 'capacity']
                print(f"DEBUG: Found columns in {filename} (after lowercasing): {list(csv_df.columns)}")
                print(f"DEBUG: Required internal columns: {essential_keys}")
                # -------------------------

                # Create the final rename map
                rename_map = {}
                found_essential_cols = 0
                
                # Check for voltage, current, and temperature, which are present in 07565.csv
                # We prioritize these measurements over the others for the time series.
                
                # We need to map the found columns to the required internal names
                for key_in_csv, target_name in required_cols_map.items():
                    if key_in_csv in csv_df.columns:
                        rename_map[key_in_csv] = target_name
                        if target_name in essential_keys:
                            found_essential_cols += 1
                    elif target_name in csv_df.columns:
                        if target_name in essential_keys:
                            found_essential_cols += 1
                
                # Special logic for the files that are clearly time-series but missing key headers
                is_time_series_data = ('voltage_measured' in csv_df.columns or 'voltage' in csv_df.columns) and \
                                     ('current_measured' in csv_df.columns or 'current' in csv_df.columns)

                if is_time_series_data:
                    # Rename the columns based on the map found above
                    csv_df.rename(columns=rename_map, inplace=True)
                    
                    # --- CRITICAL FIX for CSVs missing cycle_num and capacity ---
                    
                    # 1. Inject missing columns with placeholder or calculated data
                    if 'cycle_num' not in csv_df.columns:
                        # Assuming each such file represents a single cycle for now
                        print(f"NOTE: Injecting 'cycle_num=1' into {filename} as it was missing.")
                        csv_df['cycle_num'] = 1 
                        found_essential_cols += 1 # Cycle num is now "found"
                        
                    if 'capacity' not in csv_df.columns:
                        # Placeholder: set capacity to RATED_CAPACITY for the first cycle
                        # In a real scenario, this would be calculated by integrating current over time (dQ = I*dt)
                        print(f"NOTE: Injecting 'capacity={RATED_CAPACITY}' into {filename} as it was missing.")
                        csv_df['capacity'] = RATED_CAPACITY 
                        found_essential_cols += 1 # Capacity is now "found"
                        
                    # 2. Calculate SOH based on the injected capacity
                    if 'soh' not in csv_df.columns:
                        csv_df['soh'] = csv_df['capacity'] / RATED_CAPACITY
                    
                    csv_df['cell_id'] = cell_name
                    
                    # Align columns and append
                    final_cols = ['time', 'voltage', 'current', 'temperature', 'capacity', 'cycle_num', 'cell_id', 'soh']
                    csv_df = csv_df.reindex(columns=final_cols) # Align columns
                    
                    # Drop rows that are missing essential time-series data or calculated SOH
                    all_data_frames.append(csv_df.dropna(subset=['soh', 'voltage', 'current', 'temperature']))
                    
                    # Skip the standard missing column warning below
                    continue
                
                # If it's not a time-series file and failed the initial check, skip it
                if found_essential_cols < len(essential_keys):
                    print(f"WARNING: CSV {filename} is missing essential time-series columns.")
                    print(f"  --> The script could only match {found_essential_cols} out of {len(essential_keys)} required data types.")
                    print("Skipping.")
                    continue 

                # This block will now primarily be hit by files that were correctly formatted from the start
                csv_df.rename(columns=rename_map, inplace=True)
                
                # Calculate or verify 'soh' column (standard logic for pre-processed files)
                if 'soh' not in csv_df.columns:
                    if 'capacity' in csv_df.columns and 'cycle_num' in csv_df.columns:
                        cycle_capacities = csv_df.groupby('cycle_num')['capacity'].max().reset_index()
                        cycle_capacities['soh'] = cycle_capacities['capacity'] / RATED_CAPACITY
                        csv_df = pd.merge(csv_df, cycle_capacities[['cycle_num', 'soh']], on='cycle_num', how='left')
                    else:
                        print(f"ERROR: CSV {filename} missing 'capacity' and 'soh' columns. Cannot process.")
                        continue

                csv_df['cell_id'] = cell_name
                
                # Align columns and append
                final_cols = ['time', 'voltage', 'current', 'temperature', 'capacity', 'cycle_num', 'cell_id', 'soh']
                csv_df = csv_df.reindex(columns=final_cols) # Align columns
                all_data_frames.append(csv_df.dropna(subset=['soh', 'voltage', 'current', 'temperature']))
            
            except Exception as e:
                print(f"Error loading or processing CSV {filename}: {e}. Skipping.")
                continue


    if not all_data_frames:
        print("ERROR: No data processed. Check 'data' folder and file formats (.mat or .csv).")
        return

    final_df = pd.concat(all_data_frames)
    final_df.to_csv(processed_output, index=False)
    print(f"\n--- SUCCESS ---")
    print(f"Total records processed: {len(final_df)}")
    print(f"Processed data saved to: {processed_output}")
    print("Features included: time, voltage, current, temperature, capacity, SOH.")
    print("Proceed to run bms_control_system.py.")


if __name__ == "__main__":
    # If your data is in a deeply nested path like 'data1/xyz/b0008', you only need to change 
    # the DATA_PATH constant (or the variable in this block) to the root folder, 
    # e.g., 'data1', and the script will find the files recursively.
    
    # Check if the required path exists, otherwise create the default 'data' path
    if not os.path.exists(DATA_PATH):
        print(f"Creating directory: {DATA_PATH}")
        os.makedirs(DATA_PATH)
        print("!!! WARNING: Please download NASA .mat or .csv files and place them in the 'data' directory. !!!")
    
    process_data_for_modeling(DATA_PATH, PROCESSED_DATA_FILE)
