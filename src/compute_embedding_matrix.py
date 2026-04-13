import os
import csv
import torch
import gc
import h5py
import yaml
import numpy as np
from tqdm import tqdm
from datetime import datetime
from sentence_transformers import SentenceTransformer
from transformers import BitsAndBytesConfig

# --- HELPER: Real-time Logging ---
def log_status(model_name, status, message=""):
    """
    Appends the processing status to a CSV file immediately.
    Status options: "GPU_FP16", "GPU_4BIT", "CPU_FALLBACK", "FAILED", "SAVE_ERROR"
    """
    log_file = "model_processing_log.csv"
    
    # Check if file exists to write header
    file_exists = os.path.isfile(log_file)
    
    with open(log_file, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Timestamp", "Model Name", "Status", "Details"])
        
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        writer.writerow([timestamp, model_name, status, message])
        
    print(f"[{status}] Logged for {model_name}")

# --- Load Data & Configs ---
def load_sentences():
    sentences = []
    with open('data/10k_sentences.txt', encoding='utf-8') as sentence_file:
        for line in sentence_file:
            sentences.append(line.strip())

    print("Total number of sentences =", len(sentences))
    return sentences

def load_model_configs(config_path):
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config.get('models', [])

# --- CORE: CPU Fallback Logic ---
def run_cpu_fallback(model_name, sentences):
    print(f"--- CPU FALLBACK for {model_name} ---")
    gc.collect()
    torch.cuda.empty_cache()
    
    try:
        model = SentenceTransformer(model_name, trust_remote_code=True, device="cpu")
        embedding_matrix = model.encode(
            sentences,
            convert_to_numpy=True,
            show_progress_bar=True,
            batch_size=32
        )
        
        # LOG SUCCESS (CPU)
        log_status(model_name, "CPU_FALLBACK", "Success (Slow)")
        
        del model
        return embedding_matrix
        
    except Exception as e:
        print(f"FATAL: Could not encode {model_name} even on CPU. Reason: {e}")
        
        log_status(model_name, "FAILED", str(e).replace("\n", " "))
        return None

# --- Model Loading & Encoding ---
def get_embd_matrix(model_name):
    print(f"--- Processing: {model_name} ---")
    sentences = load_sentences()
    
    model = None
    embedding_matrix = None

    try:
        print(f"Attempting load in FP16 (No Quantization)...")
        model = SentenceTransformer(
            model_name, 
            trust_remote_code=True,
            device="cuda",
            model_kwargs={"torch_dtype": torch.float16} 
        )
        
        # Warmup to check for OOM immediately
        model.encode("warmup", device="cuda")
        
        # Perform encoding
        embedding_matrix = model.encode(
            sentences,
            convert_to_numpy=True,
            show_progress_bar=True,
            batch_size=128
        )
        
        # LOG SUCCESS
        log_status(model_name, "GPU_FP16", "Success")
        
    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        error_str = str(e).lower()
        if "out of memory" in error_str or isinstance(e, torch.cuda.OutOfMemoryError):
            print(f"OOM detected for {model_name} in FP16. Retrying with 4-bit...")
        else:
            print(f"Error detected: {e}. Retrying on CPU...")
            # If it's a non-OOM error (like device-side assert), skip 4-bit and go straight to CPU
            return run_cpu_fallback(model_name, sentences)

        # CLEANUP
        if model: del model
        gc.collect()
        torch.cuda.empty_cache()

        try:
            print(f"Attempting load in 4-bit (Quantized)...")
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4"
            )
            
            model = SentenceTransformer(
                model_name, 
                trust_remote_code=True,
                model_kwargs={
                    "device_map": "cuda:0", 
                    "quantization_config": quantization_config
                }
            )
            
            embedding_matrix = model.encode(
                sentences,
                convert_to_numpy=True,
                show_progress_bar=True,
                batch_size=32
            )
            
            log_status(model_name, "GPU_4BIT", "Recovered via Quantization")

        except Exception as e2:
            print(f"4-bit loading failed: {e2}")
            return run_cpu_fallback(model_name, sentences)

    except Exception as e:
        # Catch-all for other initial loading errors
        print(f"Unexpected error: {e}")
        return run_cpu_fallback(model_name, sentences)

    # Final Cleanup
    if model: del model
    gc.collect()
    torch.cuda.empty_cache()
    
    return embedding_matrix

# --- MAIN EXECUTION ---
def create_embedding_matrices():
    save_path = 'model_embeddings_collection.h5'
    model_names = load_model_configs('data/models_config.yaml')
    
    # Initialize Log File with Header
    with open("model_processing_log.csv", "w", newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Timestamp", "Model Name", "Status", "Details"])

    with h5py.File(save_path, 'w') as f:
        sentences = load_sentences()
        dt = h5py.special_dtype(vlen=str)
        ds = f.create_dataset('sentences', (len(sentences),), dtype=dt)
        ds[:] = sentences

        print(f"Created HDF5 file at {save_path}")

        for model_name in tqdm(model_names, desc="Encoding and Saving"):
            # 1. Generate Embedding
            embedding_matrix = get_embd_matrix(model_name)

            # 2. Save if successful
            if embedding_matrix is not None:
                try:
                    safe_name = model_name.replace("/", "__")
                    f.create_dataset(safe_name, data=embedding_matrix, compression="gzip")
                    
                    # Clear memory explicitly
                    del embedding_matrix
                    gc.collect()
                except Exception as save_err:
                    print(f"Failed to save {model_name} to H5: {save_err}")
                    log_status(model_name, "SAVE_ERROR", str(save_err))
            else:
                print(f"Skipping save for {model_name} due to processing failure.")

    print("All models processed. Check 'model_processing_log.csv' for details.")

if __name__ == "__main__":
    create_embedding_matrices()