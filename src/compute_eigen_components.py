import numpy as np
import h5py
import os
from tqdm import tqdm
from scipy.linalg import svd as scipy_svd
import pandas as pd
from sklearn.preprocessing import normalize

# --- 1. Compute Full Spectral Components ---
def compute_full_spectral_components(A, epsilon=1e-12, sv_threshold=1e-6):
    """
    Performs Full SVD to get density components.
    Includes a check to filter out singular values that are essentially noise.
    
    Args:
        A: Input matrix (N, D)
        epsilon: Small constant for log stability
        sv_threshold: Threshold below which singular values are considered noise.
    
    Returns:
        U_clean: (N, k) Filtered basis vectors
        p: (k,) Probabilities
        log_p: (k,) Log probabilities
        n_original: Integer, original dimension
        n_kept: Integer, dimension after noise truncation
    """
    A_high_precision = A.astype(np.float64)

    if not np.isfinite(A_high_precision).all():
        A_high_precision = np.nan_to_num(A_high_precision, nan=0.0, posinf=0.0, neginf=0.0)

    # Full SVD
    try:
        # full_matrices=False ensures we get shape (N, min(N, D))
        U, s, Vt = np.linalg.svd(A_high_precision, full_matrices=False)
    except np.linalg.LinAlgError:
        U, s, Vt = scipy_svd(A_high_precision, full_matrices=False, lapack_driver='gesvd')

    n_original = len(s) 

    # Calculate effective threshold
    # Use the max of the hard threshold (sv_threshold) and a relative machine epsilon check
    max_sv = s[0] if len(s) > 0 else 1.0
    relative_threshold = max_sv * np.finfo(A_high_precision.dtype).eps * 10 
    effective_cutoff = max(sv_threshold, relative_threshold)
    
    # Identify valid indices
    valid_mask = s > effective_cutoff
    n_kept = np.sum(valid_mask)

    # Filter U and s
    U_clean = U[:, valid_mask]
    s_clean = s[valid_mask]
    
    # Eigenvalues of Density Matrix (s^2 / sum(s^2))
    eig_vals = s_clean**2
    trace_B = np.sum(eig_vals)
    
    if trace_B == 0:
        p = np.ones(1)
    else:
        p = eig_vals / trace_B
    
    # Log Probability
    log_p = np.log(p)
    
    return U_clean, p, log_p, n_original, n_kept

# --- Main Logic ---
def process_embeddings_only():
    """
    Generates the Embedding Components using Full Rank SVD.
    """
    # Paths
    load_hd5_path = './model_embeddings_collection.h5'
    comp_file_path = './model_components_full.h5'
    stats_csv_path = './model_dimension_stats.csv'
    
    # Random selection configuration
    rng = np.random.default_rng(42)
    subset_indices = rng.choice(10000, 2500, replace=False)
    subset_indices.sort()

    # --- PHASE 1: Compute Full Components (Streaming) ---
    if os.path.exists(comp_file_path):
        print(f"Found existing components file: {comp_file_path}")
        print("Skipping computation as file already exists.")
        return
    
    print(f"Computing FULL components from {load_hd5_path}...")
    
    if not os.path.exists(load_hd5_path):
            print(f"Error: {load_hd5_path} not found.")
            return

    # List to store dimension statistics
    dim_stats_list = []

    output_dir = os.path.dirname(comp_file_path)
    if output_dir and not os.path.exists(output_dir):
        print(f"Creating directory: {output_dir}")
        os.makedirs(output_dir, exist_ok=True)

    with h5py.File(load_hd5_path, 'r') as f_in, h5py.File(comp_file_path, 'w') as f_out:    
        all_keys = [k for k in f_in.keys() if k != 'sentences']
        labels = []
        
        pbar = tqdm(all_keys, desc="Full SVD Processing")
        for key in pbar:
            # 1. Load Matrix
            matrix_data = f_in[key][subset_indices,:]
            matrix_data = normalize(matrix_data, axis=1)  # Normalise embeddings
            
            # 2. Compute Components 
            U, p, log_p, n_orig, n_kept = compute_full_spectral_components(matrix_data, sv_threshold=1e-6)
            
            # 3. Record Stats
            original_name = key.replace("__", "/")
            labels.append(original_name)
            
            dim_stats_list.append({
                'Model Name': original_name,
                'Original Dim': n_orig,
                'Truncated Dim': n_kept,
                'Removed Dim': n_orig - n_kept,
                'Retention Rate': round(n_kept / n_orig, 5) if n_orig > 0 else 0
            })

            # 4. Save Components
            grp = f_out.create_group(key)
            grp.create_dataset('U', data=U, compression="gzip") 
            grp.create_dataset('p', data=p)
            
            # Cleanup
            del matrix_data, U, p, log_p
        
        # Save labels
        dt = h5py.special_dtype(vlen=str)
        ds = f_out.create_dataset('labels', (len(labels),), dtype=dt)
        ds[:] = labels
        
    # --- SAVE STATS CSV ---
    print(f"Saving dimension statistics to {stats_csv_path}...")
    df_stats = pd.DataFrame(dim_stats_list)
    df_stats.to_csv(stats_csv_path, index=False)
    print("Process Complete. Components and Stats saved.")

if __name__ == "__main__":
    process_embeddings_only()