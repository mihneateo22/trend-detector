"""Compute sentence embeddings for every clean post and save them to disk.

Run from the project folder (with the venv active):
    python src/embed.py

Input:  data/processed/posts_clean.parquet
Output: data/processed/embeddings.npy      (one 384-number row per post, same order as the parquet)
        data/processed/embeddings_ids.npy  (the post ids, to check the order later)

Embeddings are computed once and cached, because they are the slow part of
BERTopic. 03_bertopic.ipynb only loads them.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"  # small, fast English model; 384-dimensional vectors

root = Path(__file__).resolve().parent.parent
processed = root / "data" / "processed"

posts = pd.read_parquet(processed / "posts_clean.parquet")
texts = posts["text"].tolist()
print(f"{len(texts):,} posts to embed")

# Apple Silicon GPU if available, otherwise CPU
device = "mps" if torch.backends.mps.is_available() else "cpu"
print("device:", device)

model = SentenceTransformer(MODEL_NAME, device=device)

start = time.time()
embeddings = model.encode(texts, batch_size=64, show_progress_bar=True, convert_to_numpy=True)
print(f"done in {time.time() - start:.0f} s, shape {embeddings.shape}, dtype {embeddings.dtype}")

np.save(processed / "embeddings.npy", embeddings.astype(np.float32))
np.save(processed / "embeddings_ids.npy", posts["id"].to_numpy(dtype=str))
print("saved to", processed)
