import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1 import make_axes_locatable
from sklearn.manifold import TSNE
from tqdm import tqdm

# --- 1. Global Configuration ---
N = 10000               
ALPHA = 0.5             
N_SAMPLES_PER_GROUP = 10
SEED = 42

# --- 2. QRE Calculation ---
def calculate_mass_tracked_divergence(base_comps, target_comps, epsilon=1e-12):
    U_base, p_base, _ = base_comps       
    U_target, p_target, _ = target_comps 
    
    # Interaction Matrix
    M = U_target.T @ U_base
    M_sq = M**2 

    # Cross Term (Visible)
    log_p_target = np.log(p_target) 
    cross_term_visible = M_sq.T @ log_p_target

    # Cross Term (Missing)
    captured_mass = np.sum(M_sq, axis=0) 
    residual_mass = 1.0 - captured_mass
    residual_mass = np.maximum(residual_mass, 0.0) 
    cross_term_missing = residual_mass * np.log(epsilon)
    
    term_cross = cross_term_visible + cross_term_missing

    # Self Term & Result
    log_p_base = np.log(p_base)
    term_self = p_base * log_p_base
    
    feature_vector = term_self - (p_base * term_cross)
    return feature_vector

# --- 3. Data Generation Logic  ---
def generate_data():
    rng = np.random.default_rng(SEED)
    
    # A. Define Base
    print(f"Initializing Base: Identity Matrix (N={N})...")
    U_base = np.eye(N, dtype=np.float32)
    p_base = np.full(N, 1/N, dtype=np.float32)
    base_comps = (U_base, p_base, None)
    
    # B. Define Groups
    groups = [
        ('Low Noise',  [0.0, 1.0]),  
        ('High Noise', [3.0, 4.0])   
    ]

    feature_list = []
    qre_values = []
    
    for group_name, (low_bound, high_bound) in groups:
        # Randomly generate Sigma^2
        sigmas_sq = rng.uniform(low_bound, high_bound, size=N_SAMPLES_PER_GROUP)
        print(f"Generating {group_name} samples...")
        
        for sigma_sq in tqdm(sigmas_sq):
            # 1. Base X
            X = np.eye(N, dtype=np.float32)
            
            # 2. Generate pure random direction (Unit Direction)
            noise_raw = rng.normal(loc=0.0, scale=1.0, size=(N, N)).astype(np.float32)
            noise_norms = np.linalg.norm(noise_raw, axis=1, keepdims=True)
            n_direction = noise_raw / noise_norms # Keep direction only
            
            # 3. Apply perturbation (Scaled by Sigma)
            current_sigma = np.sqrt(sigma_sq)
            # Perturbation strength = ALPHA * Sigma * Direction
            X_hat = X + (ALPHA * current_sigma * n_direction)
            
            # 4. Re-normalise row vectors (Standard Embedding operation)
            X_hat_norms = np.linalg.norm(X_hat, axis=1, keepdims=True)
            X_hat = X_hat / X_hat_norms
            
            # 5. SVD decomposition to extract features
            _, S, Vt = np.linalg.svd(X_hat, full_matrices=False)
            U_target = Vt.T 
            eig_vals = S**2
            p_target = eig_vals / np.sum(eig_vals)
            
            # 6. Calculate QRE
            target_comps = (U_target, p_target, None)
            feat_vec = calculate_mass_tracked_divergence(base_comps, target_comps)
            
            feature_list.append(feat_vec)
            qre_values.append(np.sum(feat_vec))

    return np.array(feature_list), np.array(qre_values)

# --- 4. Plotting ---
if __name__ == "__main__":
    
    # 1. Get Data
    features, qre_distances = generate_data()
    
    # 2. Run t-SNE
    print("\nRunning t-SNE...")
    tsne = TSNE(n_components=2, metric='manhattan', init='pca', 
                random_state=42, perplexity=5, learning_rate=100, n_iter=1000)
    embeddings_2d = tsne.fit_transform(features)

    # 3. Plotting
    print("Plotting...")
    
    # --- Set grid parameters ---
    grid_params = dict(color='#E0E0E0', linestyle='-', linewidth=0.7, zorder=0)

    # --- Create canvas ---
    fig, ax = plt.subplots(figsize=(8, 5)) 

    # Define index ranges
    low_noise_idx = range(0, 10)
    high_noise_idx = range(10, 20)
    
    # Unify color range (vmin/vmax) to ensure consistent color scale across scatters
    v_min = min(qre_distances)
    v_max = max(qre_distances)

    # Plot Low Noise (Circle 'o')
    scatter_low = ax.scatter(
        embeddings_2d[low_noise_idx, 0], 
        embeddings_2d[low_noise_idx, 1], 
        c=qre_distances[low_noise_idx], 
        cmap='viridis', 
        marker='o',    
        s=140, 
        alpha=0.8, 
        edgecolors='white', 
        linewidth=0.8, 
        zorder=3,
        vmin=v_min, 
        vmax=v_max
    )

    # Plot High Noise (Square 's')
    scatter_high = ax.scatter(
        embeddings_2d[high_noise_idx, 0], 
        embeddings_2d[high_noise_idx, 1], 
        c=qre_distances[high_noise_idx], 
        cmap='viridis', 
        marker='s',    
        s=140, 
        alpha=0.8, 
        edgecolors='white', 
        linewidth=0.8, 
        zorder=3,
        vmin=v_min,
        vmax=v_max
    )

    # --- Format Axes ---
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.grid(True, **grid_params)
    ax.set_axisbelow(True)

    # --- Add Colorbar ---
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.1)
    cbar = plt.colorbar(scatter_high, cax=cax)
    cbar.set_label('QRE Value', fontsize=14)
    cbar.ax.tick_params(labelsize=10)

    # --- Add Shape Legend ---
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#555555', 
               markersize=12, label='Low Noise (Low $\sigma$)'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='#555555', 
               markersize=12, label='High Noise (High $\sigma$)')
    ]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=12, framealpha=0.9)
    
    plt.tight_layout()

    # --- Save ---
    plt.savefig('tsne_combined.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\nStats check:")
    print(f"Mean QRE (Low):  {np.mean(qre_distances[low_noise_idx]):.4f}")
    print(f"Mean QRE (High): {np.mean(qre_distances[high_noise_idx]):.4f}")