import csv
import requests
from huggingface_hub import HfApi, hf_hub_url, get_safetensors_metadata
from tqdm import tqdm

# 1. Setup
api = HfApi()
filename = "encoder_metadata.csv"

# 2. Fetch Models
print("Step 1: Fetching top len(models)} models list...")
models = list(api.list_models(
    filter="sentence-transformers",
    sort="downloads",
    direction=-1,
    limit=2000
))

# 3. Helper Functions
def format_params(num):
    if num >= 1_000_000_000:
        return f"{num / 1_000_000_000:.2f}B"
    elif num >= 1_000_000:
        return f"{num / 1_000_000:.1f}M"
    else:
        return f"{num / 1_000:.1f}K"

def get_deep_metadata(model_id):
    """
    Fetches: Model Type, Params, Size, Created Date, PLUS Training Datasets (List) & Tasks
    """
    # Defaults
    model_type = "Unknown"
    param_count = "N/A"
    size_mb = 0
    datasets_list = []
    pipeline_tag = "Unknown"
    created_date = "N/A"  
    
    try:
        # --- A. Fetch Model Info with Card Data ---
        # cardData=True fetches the YAML header from the README
        model_info = api.model_info(model_id, files_metadata=True)
        
        # 1. Extract Training Datasets
        if model_info.cardData and 'datasets' in model_info.cardData:
            datasets = model_info.cardData['datasets']
            # Handle both list and string cases
            if isinstance(datasets, list):
                datasets_list = datasets
            elif isinstance(datasets, str):
                datasets_list = [datasets]
                
        # 2. Extract Primary Task
        pipeline_tag = model_info.pipeline_tag if model_info.pipeline_tag else "N/A"
        
        # 3. Size Calculation 
        siblings = model_info.siblings
        safetensors = [f for f in siblings if f.rfilename.endswith('.safetensors')]
        bins = [f for f in siblings if f.rfilename.endswith('.bin')]
        size_bytes = 0
        
        if safetensors:
            size_bytes = sum(f.size for f in safetensors)
        elif bins:
            size_bytes = sum(f.size for f in bins)
            
        size_mb = round(size_bytes / (1024 * 1024), 2)
        
        # 4. Params 
        try:
            meta = get_safetensors_metadata(model_id)
            if meta and meta.parameter_count:
                param_count = format_params(sum(meta.parameter_count.values()))
        except:
            if size_bytes > 0:
                param_count = format_params(size_bytes / 4) + " (Est)"

        # 5. Creation Date 
        # model_info.created_at is a datetime object
        if hasattr(model_info, 'created_at') and model_info.created_at:
            created_date = model_info.created_at.strftime("%Y-%m-%d")
                
        # 6. Model Type (Config)
        config_url = hf_hub_url(model_id, filename="config.json")
        resp = requests.get(config_url)
        if resp.status_code == 200:
            config = resp.json()
            model_type = config.get("model_type", "Unknown")
            
    except Exception:
        pass

    return model_type, param_count, size_mb, pipeline_tag, datasets_list, created_date

# 4. Process and Write
print(f"Step 2: Inspecting {len(models)} models and writing to {filename}...")

with open(filename, mode='w', newline='', encoding='utf-8') as file:
    writer = csv.writer(file)
    header = ["Model ID", "Model Type", "Task (Pipeline)", "Training Datasets", "Params", "Size (MB)", "Creation Date", "Downloads"]
    writer.writerow(header)
    
    for model in tqdm(models, desc="Analyzing"):
        m_type, params, size, task, datasets, created_date = get_deep_metadata(model.modelId)
        writer.writerow([
            model.modelId,
            m_type,
            task,
            datasets,  
            params,
            size,
            created_date,
            model.downloads
        ])

print("\nDone! Analysis complete.")