import random
from datasets import load_dataset

def extract_and_save_sentences():
    # 1. Load the dataset
    # We use 'split="train"' to get the training set immediately
    print("Loading dataset 'agentlans/high-quality-english-sentences'...")
    try:
        dataset = load_dataset("agentlans/high-quality-english-sentences", split="train")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    total_rows = len(dataset)
    print(f"Dataset loaded. Total sentences available: {total_rows}")

    # 2. Select 10,000 random indices
    sample_size = 10000
    if total_rows < sample_size:
        print(f"Warning: Dataset only has {total_rows} rows. Extracting all of them.")
        sample_size = total_rows

    print(f"Selecting {sample_size} random sentences...")
    random_indices = random.sample(range(total_rows), sample_size)
    
    # datasets.select() creates a filtered subset based on the indices
    sampled_dataset = dataset.select(random_indices)

    output_filename = "10k_sentences.txt"
    print(f"Writing to {output_filename}...")

    with open(output_filename, 'w', encoding='utf-8') as f:
        for item in sampled_dataset:
            sentence = item['text']
            
            clean_sentence = sentence.replace('\n', ' ').strip()
            
            if clean_sentence:
                f.write(clean_sentence + '\n')

    print("Success! Extraction complete.")

if __name__ == "__main__":
    extract_and_save_sentences()