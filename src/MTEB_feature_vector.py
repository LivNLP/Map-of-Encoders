import h5py
import pandas as pd
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from scipy.stats import pearsonr, spearmanr  
from tqdm.auto import tqdm 
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNetCV


# --- 1. Load Feature Matrix ---
def load_feature_matrix(filename):
    print(f"Loading feature matrix from {filename}...")
    with h5py.File(filename, 'r') as f:
        feat_mat = f['feat_mat'][:]
        labels_raw = f['labels'][:]
        labels = [l.decode('utf-8') if isinstance(l, bytes) else l for l in labels_raw]
    return feat_mat, labels

# --- 2. Align Data (Features <-> Tasks) ---
def align_data(feat_mat, labels, df_tasks, model_col_name):
    model_to_idx = {name.strip(): i for i, name in enumerate(labels)}
    aligned_data = []
    
    task_cols = [
        c for c in df_tasks.columns 
        if c != model_col_name and pd.api.types.is_numeric_dtype(df_tasks[c])
    ]
    
    print(f"Aligning data for {len(df_tasks)} CSV entries...")
    for idx, row in df_tasks.iterrows():
        csv_model_name = str(row[model_col_name]).strip()
        feat_idx = -1
        
        if csv_model_name in model_to_idx:
            feat_idx = model_to_idx[csv_model_name]
        elif csv_model_name.replace("/", "__") in model_to_idx:
            feat_idx = model_to_idx[csv_model_name.replace("/", "__")]
        elif csv_model_name.replace("__", "/") in model_to_idx:
            feat_idx = model_to_idx[csv_model_name.replace("__", "/")]

        if feat_idx != -1:
            aligned_data.append({
                'model_name': csv_model_name,
                'features': feat_mat[feat_idx],
                'scores': {t: row[t] for t in task_cols}
            })
            
    return aligned_data, task_cols

# --- 3. Main Experiment with K-Fold ---
def run_kfold_prediction(k_folds=5):
    feat_file = './model_feature_matrix_full.h5'
    csv_file = 'mteb_official_results.csv'
    
    try:
        feat_mat, labels = load_feature_matrix(feat_file)
        df = pd.read_csv(csv_file)
        df.columns = df.columns.str.strip()
    except Exception as e:
        print(f"Data loading error: {e}")
        return

    possible_cols = [c for c in df.columns if 'model' in c.lower() or 'name' in c.lower()]
    model_col = possible_cols[0] if possible_cols else df.columns[0]
    
    # Align features with task scores
    data_list, task_columns = align_data(feat_mat, labels, df, model_col)
    
    if not data_list:
        print("Error: No models matched. Check your naming convention.")
        return

    # Prepare Full Feature Matrix
    X_all = np.array([d['features'] for d in data_list])
    
    print(f"\nInitialized {k_folds}-Fold Cross-Validation on {len(data_list)} models.")
    print(f"Total Tasks to predict: {len(task_columns)}")
    print("-" * 80)

    results = []
    
    pbar = tqdm(task_columns, desc="Running Regression", ncols=100, unit="task", colour='green')
    
    for task in pbar:
        pbar.set_postfix_str(f"Current: {task[:15]}...", refresh=False)
        
        # Extract target values for this task
        y_all = np.array([d['scores'][task] for d in data_list])
        
        mask = np.isfinite(y_all)
        if mask.sum() < k_folds:
            continue 
            
        X_task = X_all[mask]
        y_task = y_all[mask]
        
        # Adjust k-folds if data points < k
        effective_k = min(k_folds, len(y_task))
        cv = KFold(n_splits=effective_k, shuffle=True, random_state=42)
        

        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('pca', PCA(n_components=50)), 
            ('model', ElasticNetCV(cv=5))
        ])

        # predict
        y_pred = cross_val_predict(pipeline, X_task, y_task, cv=cv, n_jobs=-1)

        # calculate correlations
        pearson_val, pearson_p = pearsonr(y_task, y_pred)
        spearman_val, spearman_p = spearmanr(y_task, y_pred)
        
        results.append({
            'Task': task,
            'Spearman_Corr': spearman_val,
            'Spearman_P_Value': spearman_p,
            'Pearson_Corr': pearson_val,
            'Pearson_P_Value': pearson_p,
            'Num_Models': len(y_task),
            'CV_Type': f"{effective_k}-Fold"
        })

    if results:
        # Sort by Spearman Correlation
        results_df = pd.DataFrame(results).sort_values(by='Spearman_Corr', ascending=False)
        
        print("\n" + "="*80)
        print(f"PREDICTION RESULTS ({k_folds}-Fold CV) - Sorted by Spearman")
        print("="*80)
        
        # Display top 20 results with P-values formatted
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', 1000)
        
        # Reordered columns: Spearman first
        display_cols = ['Task', 'Spearman_Corr', 'Spearman_P_Value', 'Pearson_Corr', 'Pearson_P_Value']
        
        print_df = results_df[display_cols].head(20).copy()
        for col in ['Pearson_P_Value', 'Spearman_P_Value']:
             print_df[col] = print_df[col].apply(lambda x: f"{x:.2e}" if x < 0.001 else f"{x:.4f}")

        print(print_df.to_string(index=False))
        
        # Save to CSV
        out_name = f"prediction_results_spearman_sorted.csv"
        results_df.to_csv(out_name, index=False)
        print(f"\nSaved full results to {out_name}")
    else:
        print("No results generated.")

if __name__ == "__main__":
    run_kfold_prediction(k_folds=5)