import h5py
import numpy as np
import os
import random
from tqdm import tqdm
import pandas as pd
import torch
import yaml

# --- 1. Configuration ---
feat_file = './model_feature_matrix_full.h5'
csv_file = './encoder_metadata.csv'
yaml_file = './models_config.yaml'
output_csv = './nearest_neighbors_l1.csv'
random_seed = 42

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Running on device: {device}")

# --- 2. Data Loading---

print(f"Loading Metadata from {csv_file}...")
if not os.path.exists(csv_file):
    print(f"Error: {csv_file} not found.")
    exit()

df = pd.read_csv(csv_file)

print(f"Loading YAML config from {yaml_file}...")
if not os.path.exists(yaml_file):
    print(f"Error: {yaml_file} not found.")
    exit()

with open(yaml_file, 'r') as f:
    config = yaml.safe_load(f)
    allowed_models = set(config.get('models', []))

df = df[df['Model ID'].isin(allowed_models)]
id_to_type = pd.Series(df['Model Type'].values, index=df['Model ID']).to_dict()

top_20_models = df.sort_values(by='Downloads', ascending=False).head(20)['Model ID'].tolist()
remaining_df = df[~df['Model ID'].isin(top_20_models)]
remaining_models = remaining_df['Model ID'].tolist()

random.seed(random_seed)
sample_size = min(10, len(remaining_models))
random_10_models = random.sample(remaining_models, sample_size)

target_base_models = list(set(top_20_models + random_10_models))
print(f"Base Models Selected: {len(target_base_models)}")

# --- 3. Load Feature Matrix ---

print(f"Loading Feature Matrix from {feat_file}...")
if not os.path.exists(feat_file):
    print(f"Error: {feat_file} not found.")
    exit()

with h5py.File(feat_file, 'r') as f:

    full_matrix = f['feat_mat'][:]
    raw_labels = f['labels'][:]
    
    all_h5_ids = [l.decode('utf-8') if isinstance(l, bytes) else str(l) for l in raw_labels]

id_to_idx = {name: i for i, name in enumerate(all_h5_ids)}

valid_candidates = [m for m in df['Model ID'] if m in id_to_idx]
valid_indices = [id_to_idx[m] for m in valid_candidates]

if not valid_indices:
    print("Error: No matching models found between Config and H5 Matrix.")
    exit()

X_candidates_np = full_matrix[valid_indices]
candidate_ids = valid_candidates

# Move to GPU
X_candidates = torch.tensor(X_candidates_np, device=device, dtype=torch.float32)

print(f"Active Candidate Pool: {X_candidates.shape[0]} models, {X_candidates.shape[1]} features.")

# --- 4. Main Execution Loop ---

csv_data = []

valid_base_models = [m for m in target_base_models if m in id_to_idx]

print(f"Computing L1 Nearest Neighbors for {len(valid_base_models)} Base Models...")

for base_name in tqdm(valid_base_models, desc="Processing"):
    
    # Get Base Vector
    base_idx_global = id_to_idx[base_name]
    base_vec_np = full_matrix[base_idx_global]
    base_vec = torch.tensor(base_vec_np, device=device, dtype=torch.float32)
    
    # --- Compute L1 Distance ---
    diff = torch.abs(X_candidates - base_vec)
    l1_distances = torch.sum(diff, dim=1) 

    # --- Retrieve Top Neighbors ---
    # We want smallest L1 (nearest). 
    k = min(21, len(l1_distances))
    values, indices = torch.topk(l1_distances, k, largest=False)
    
    values = values.cpu().numpy()
    indices = indices.cpu().numpy()
    
    base_type = id_to_type.get(base_name, "Unknown")
    
    rank_counter = 0
    for dist, idx in zip(values, indices):
        neighbor_name = candidate_ids[idx]
        
        # Skip self
        if neighbor_name == base_name:
            continue
            
        rank_counter += 1
        if rank_counter > 20: break
        
        csv_data.append({
            'Base Model': base_name,
            'Base Type': base_type,
            'Rank': rank_counter,
            'Neighbor Model': neighbor_name,
            'Neighbor Type': id_to_type.get(neighbor_name, "Unknown"),
            'L1 Distance': dist
        })

# --- 5. Save Results ---
print("\n" + "="*80)
print(f"Saving results to {output_csv}...")
df_results = pd.DataFrame(csv_data)

column_order = [
    'Base Model', 'Base Type', 'Rank', 
    'Neighbor Model', 'Neighbor Type', 
    'L1 Distance'
]
df_results = df_results[column_order]
df_results.to_csv(output_csv, index=False, float_format='%.12f')
print("Done.")