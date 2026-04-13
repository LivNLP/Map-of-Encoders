# Map-of-Encoders
This repository contains code and data used in our ACL 2026 paper titled [Map of Encoders – Mapping Sentence Encoders using Quantum Relative Entropy](https://arxiv.org/abs/2602.08740)

## Citation

If you find our work or the maps in this repository useful, please cite our paper:

```bibtex
@inproceedings{Zhang:2026,
  title         = "Map of encoders -- mapping sentence encoders using Quantum Relative Entropy",
  author        = "Zhang, Gaifan and Bollegala, Danushka",
  booktitle = " Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)",
  publisher = "Association for Computational Linguistics",
  address   = "Stroudsburg, PA, USA",
  year      =  2026,       = "arXiv [cs.CL]",
  url           = "[http://arxiv.org/abs/2602.08740](http://arxiv.org/abs/2602.08740)",
}
```


We create a map of 1100+ sentence encoder models where we measure the distance between two encoders using l1 distance measured in a feature space computed using Quantum Relative Entropy.
![We create a map of 1100+ sentence encoder models where we measure the distance between two encoders using l1 distance measured in a feature space computed using Quantum Relative Entropy.](maps/intro.png)


## Environment
Please install dependencies using:
```bash
pip install -r requirements.txt
```

## Data Preparation
Pre-computed versions of these files are provided in the `data/` folder.

* extract_10k_sentences.py 
Extracts the sentence set described (Sec 4).
Output: data/10k_sentences.txt

* select_models.ipynb 
Filters and selects the encoder list for evaluation (Sec 4).
Output: data/models_config.yaml

* extract_metadata.py 
Extracts encoder metadata with attributes (Sec 5.2).
Output: data/encoder_metadata.csv

* mteb_export.py 
Fetches official MTEB results (Sec 5.3).
Output: data/mteb_official_results.csv

## Compute Feature Vectors
These scripts must be run in order to generate the feature matrices as described in Sec 3 of the paper.

1. Compute Embeddings
Run compute_embedding_matrix.py to generate embeddings for the models listed in models_config.yaml.
Output: model_embeddings_collection.h5

2. Compute Eigen Components
Run compute_eigen_components.py using the embeddings from Step 1. This calculates the eigen pairs required for QRE.
Output: model_components_full.h5

3. Compute Feature Matrix
Run compute_featmat.ipynb using the eigen pairs from Step 2 to generate the feature vectors.
Output: model_feature_matrix_full.h5

* synthetic_example.py 
Runs the demonstration of the method using synthetic matrices (Sec 3.4).

## Analysis & Visualization
To reproduce our experimental results described in Section 5.1 and 5.2 in the paper do the following.

* find_NNs_10k.py 
Calculates nearest neighbors for the encoders (Sec 5.1).

* dendogram.ipynb 
Generates dendrograms for nearest neighbors and the top 100 most-downloaded encoders (Sec 5.1, 5.2).

* map.ipynb 
Creates visualization maps based on encoder attributes (Sec 5.2).

## MTEB
Comparison with official MTEB results in Sec 5.3.

* MTEB_feature_vector.py 
Computes feature vectors for downstream task prediction and calculates Spearman correlation with true performance.

* MTEB_visualise.ipynb 
Scatterplot of Predicted vs. Actual performance for 112 encoders.

* submap.ipynb 
Generates submaps for the 112 encoders correlated with MTEB predictions.