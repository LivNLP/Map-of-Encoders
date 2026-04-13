import os
import json
import yaml
import pandas as pd
import time
from huggingface_hub import snapshot_download

def load_target_models(yaml_path):
    """Reads the list of models to process from the YAML file."""
    if not os.path.exists(yaml_path):
        print(f"Error: {yaml_path} not found. Please run compare_models.py first.")
        return []
        
    with open(yaml_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
        return data.get('models', [])

def main():
    # 1. Load the models we found in the previous step
    yaml_file = "data/models_with_mteb_results.yaml"
    print(f"Reading target models from {yaml_file}...")
    target_models = load_target_models(yaml_file)
    
    if not target_models:
        print("No models found to download. Exiting.")
        return

    print(f"Found {len(target_models)} models to download.")

    # 2. Construct 'allow_patterns' to filter the download
    # The MTEB results repo typically uses the format: results/Org__Model/revision/task.json
    # We need to convert "Org/Model" back to "Org__Model" for the folder matching.
    allow_patterns = []
    for model_name in target_models:
        # Revert the slash to double underscore for folder matching
        folder_name = model_name.replace("/", "__")
        
        # We add wildcards to catch all files within that model's folder
        # Pattern: results/Org__Model/**/*.json
        # We also check for the standard path just in case
        allow_patterns.append(f"**/{folder_name}/**/*.json")
        allow_patterns.append(f"**/{model_name}/**/*.json") 

    print("Downloading filtered dataset... (this will be much faster than the full download)")
    
    # Retry mechanism for Rate Limits (429) and Connection Errors
    max_retries = 10
    data_path = None
    
    for attempt in range(max_retries):
        try:
            data_path = snapshot_download(
                repo_id="mteb/results",
                repo_type="dataset",
                allow_patterns=allow_patterns,
                local_dir="mteb_targeted_dump"
            )
            # If successful, break out of the retry loop
            break
        except Exception as e:
            error_str = str(e)
            
            # Check for Rate Limit (429)
            if "429" in error_str or "Too Many Requests" in error_str:
                wait_seconds = 300 + 15  # 5 minutes + 15 seconds buffer
                print(f"\n⚠️ Rate limit hit (429).")
                print(f"   Waiting {wait_seconds} seconds before retrying (Attempt {attempt + 1}/{max_retries})...")
                time.sleep(wait_seconds)
                print("   Retrying now...")
                
            # Check for Connection/Lookup errors
            elif "locate the file" in error_str or "connection" in error_str.lower():
                wait_seconds = 30
                print(f"\n⚠️ Connection or file lookup error: {e}")
                print(f"   Waiting {wait_seconds} seconds before retrying (Attempt {attempt + 1}/{max_retries})...")
                time.sleep(wait_seconds)
                print("   Retrying now...")
                
            else:
                # If it's a different error, stop immediately
                print(f"❌ Download failed with unexpected error: {e}")
                return

    if not data_path:
        print("Failed to download data after multiple retries.")
        return
    
    print(f"Data downloaded to: {data_path}")
    
    # 3. Parse the specific files we just downloaded
    all_results = []
    print("Parsing result files...")
    
    for root, dirs, files in os.walk(data_path):
        for file in files:
            if file.endswith(".json") and file != "paths.json":
                file_path = os.path.join(root, file)
                
                try:
                    with open(file_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    
                    # Basic extraction logic
                    task_name = file.replace(".json", "")
                    
                    # Extract metadata from path or JSON structure
                    # Path: .../Org__Model/revision/task.json
                    rel_path = os.path.relpath(file_path, data_path)
                    path_parts = rel_path.split(os.sep)
                    
                    # Fallback for model name if folder structure is complex
                    # We can try to clean the folder name back to a readable model ID
                    folder_name = path_parts[-3] if len(path_parts) >= 3 else "Unknown"
                    model_name = folder_name.replace("__", "/") 
                    if model_name.startswith("results/"):
                        model_name = model_name.replace("results/", "")

                    revision = path_parts[-2] if len(path_parts) >= 2 else "unknown"

                    if "scores" in data:
                        scores_block = data["scores"]
                        
                        # Prioritize 'test' split
                        target_split = "test"
                        if target_split not in scores_block:
                            available_splits = list(scores_block.keys())
                            if available_splits:
                                target_split = available_splits[0]
                            else:
                                continue
                        
                        split_data = scores_block[target_split]
                        
                        # Handle list vs dict formats
                        if isinstance(split_data, list):
                            for item in split_data:
                                row = {
                                    "Model": model_name,
                                    "Task": task_name,
                                    "Main_Score": item.get("main_score", None),
                                    "Languages": ", ".join(item.get("languages", [])),
                                    "Split": target_split,
                                    "Revision": revision
                                }
                                all_results.append(row)
                        elif isinstance(split_data, dict):
                            row = {
                                "Model": model_name,
                                "Task": task_name,
                                "Main_Score": split_data.get("main_score", None),
                                "Languages": "unknown",
                                "Split": target_split,
                                "Revision": revision
                            }
                            all_results.append(row)

                except Exception as e:
                    print(f"Skipping {file}: {e}")

    # 4. Save to CSV
    if all_results:
        df = pd.DataFrame(all_results)
        df = df.dropna(subset=["Main_Score"])
        
        output_csv = "mteb_targeted_results.csv"
        df.to_csv(output_csv, index=False)
        print(f"Success! Saved {len(df)} rows to {output_csv}")
        
        # Optional: Matrix view
        try:
            pivot_df = df.pivot_table(
                index="Model", 
                columns="Task", 
                values="Main_Score", 
                aggfunc="mean"
            )
            pivot_df.to_csv("mteb_targeted_matrix.csv")
            print("Created matrix view: mteb_targeted_matrix.csv")
        except:
            pass
    else:
        print("No results parsed. The downloaded folders might be empty or structure mismatched.")

if __name__ == "__main__":
    main()