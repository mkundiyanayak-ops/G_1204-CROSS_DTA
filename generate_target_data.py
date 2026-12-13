import os
import torch
import esm
import numpy as np
import pandas as pd
import logging

# =========================
# Setup
# =========================
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# CONFIG
# =========================
MAX_LEN = 400
THRESHOLD = 0.5
SUBSET_LIMITS = {
    "train": 15000,
    "valid": 3000,
    "test": 5000,
}

CONTACT_DIR = "DTAdata/contact_maps_target"
EMB_DIR = "DTAdata/embeddings_target"

os.makedirs(CONTACT_DIR, exist_ok=True)
os.makedirs(EMB_DIR, exist_ok=True)

# =========================
# Load SMALL model
# =========================
model, alphabet = esm.pretrained.esm2_t12_35M_UR50D()
model = model.to(device)
model.eval()

batch_converter = alphabet.get_batch_converter()

# =========================
# Process one protein
# =========================
def process_sequence(seq, tid):
    seq = seq[:MAX_LEN]

    data = [(str(tid), seq)]
    _, _, tokens = batch_converter(data)
    tokens = tokens.to(device)

    try:
        with torch.no_grad():
            results = model(tokens, repr_layers=[12], return_contacts=True)

        contact_map = results["contacts"][0].cpu().numpy()
        embedding = results["representations"][12][0].cpu().numpy()

        # Save
        np.savetxt(f"{CONTACT_DIR}/{tid}.txt", (contact_map > THRESHOLD).astype(int), fmt="%d")
        np.save(f"{EMB_DIR}/{tid}.npy", embedding)

        del tokens, results, contact_map, embedding
        torch.cuda.empty_cache()

    except RuntimeError as e:
        if "out of memory" in str(e):
            logger.error(f"OOM for {tid}, skipping")
            torch.cuda.empty_cache()
        else:
            raise e


def load_subset_rows():
    sampled_frames = []
    for split, limit in SUBSET_LIMITS.items():
        split_path = os.path.join("kiba_dataset", f"{split}.csv")
        df = pd.read_csv(split_path)
        df = df.sample(n=min(limit, len(df)), random_state=42).reset_index(drop=True)
        sampled_frames.append(df)
        logger.info(f"Using {len(df)} rows from {split}.csv")
    return pd.concat(sampled_frames, ignore_index=True)

# =========================
# Main
# =========================
def main():
    df = load_subset_rows()

    if "Target_ID" not in df.columns:
        df["Target_ID"] = df["Target"].factorize()[0]

    unique = df[["Target_ID", "Target"]].drop_duplicates()

    logger.info(f"Total proteins: {len(unique)}")

    for i, row in unique.iterrows():
        tid = row["Target_ID"]
        seq = row["Target"]

        if os.path.exists(f"{CONTACT_DIR}/{tid}.txt"):
            continue

        process_sequence(seq, tid)

        if i % 10 == 0:
            logger.info(f"Processed {i}")

if __name__ == "__main__":
    main()




# generate_target_data.py — Detailed Explanation

# ============================================================
# PURPOSE OF THIS FILE
# ============================================================

# This script generates protein representations for the
# Drug-Target Affinity (DTA) model.

# It performs:

# 1. Protein sequence processing
# 2. ESM-2 embedding extraction
# 3. Protein contact map prediction
# 4. Saving embeddings/contact maps

# Final outputs:
# - Protein embeddings (.npy)
# - Protein contact maps (.txt)


# ============================================================
# COMPLETE PIPELINE
# ============================================================

# Protein Sequence
#         |
#         v
# ESM-2 Model
#         |
#         +----------------------+
#         |                      |
#         v                      v
# Residue Embeddings       Contact Prediction
#         |                      |
#         v                      v
# Save .npy                Save Contact Map
#         |
#         v
# Used Later For Graph Construction


# ============================================================
# IMPORTS
# ============================================================

# import os
# import torch
# import esm
# import numpy as np
# import pandas as pd
# import logging


# ------------------------------------------------------------
# WHY THESE LIBRARIES?
# ------------------------------------------------------------

# os
# - file operations

# torch
# - deep learning framework

# esm
# - Facebook FAIR protein language models

# numpy
# - numerical processing

# pandas
# - csv handling

# logging
# - runtime logging/debugging


# ============================================================
# CUDA MEMORY CONFIGURATION
# ============================================================

# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Improves CUDA memory allocation behavior.

# Helps reduce:
# - memory fragmentation
# - GPU allocation failures

# Useful for large protein models.


# ============================================================
# LOGGING SETUP
# ============================================================

# logging.basicConfig(level=logging.INFO)
# logger = logging.getLogger(__name__)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Used for:
# - progress tracking
# - debugging
# - OOM warnings


# ============================================================
# DEVICE SELECTION
# ============================================================

# device = torch.device(
#     "cuda" if torch.cuda.is_available()
#     else "cpu"
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Chooses:
# - GPU if available
# - otherwise CPU


# ============================================================
# CONFIGURATION
# ============================================================

# MAX_LEN = 400

# THRESHOLD = 0.5

# SUBSET_LIMITS = {
#     "train": 15000,
#     "valid": 3000,
#     "test": 5000,
# }


# ------------------------------------------------------------
# EXPLANATION
# ------------------------------------------------------------

# MAX_LEN
# - truncates long proteins
# - prevents GPU memory explosion

# THRESHOLD
# - converts contact probabilities
#   into binary contacts

# SUBSET_LIMITS
# - limits dataset size
# - speeds experimentation


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

# CONTACT_DIR = "DTAdata/contact_maps_target"

# EMB_DIR = "DTAdata/embeddings_target"

# os.makedirs(CONTACT_DIR, exist_ok=True)
# os.makedirs(EMB_DIR, exist_ok=True)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Creates folders for:

# 1. Contact maps
# 2. Protein embeddings


# ============================================================
# LOAD ESM-2 MODEL
# ============================================================

# model, alphabet = esm.pretrained.esm2_t12_35M_UR50D()


# ------------------------------------------------------------
# MODEL DETAILS
# ------------------------------------------------------------

# This is a small ESM-2 model.

# Architecture:
# - 12 transformer layers
# - 35 million parameters

# Advantages:
# - fast
# - lightweight
# - lower VRAM usage

# Disadvantages:
# - weaker than larger ESM models


# ============================================================
# MOVE MODEL TO DEVICE
# ============================================================

# model = model.to(device)

# model.eval()


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# to(device)
# - moves model to GPU/CPU

# eval()
# - disables dropout
# - inference mode


# ============================================================
# TOKENIZER
# ============================================================

# batch_converter = alphabet.get_batch_converter()


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Converts protein sequences into tokens
# understandable by ESM.


# ============================================================
# CORE FUNCTION
# ============================================================

# def process_sequence(seq, tid):


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Processes ONE protein sequence.

# Outputs:
# - embedding file
# - contact map file


# ============================================================
# SEQUENCE TRUNCATION
# ============================================================

# seq = seq[:MAX_LEN]


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Limits sequence length.

# Without this:
# - GPU memory can explode
# - transformer attention becomes expensive


# ------------------------------------------------------------
# IMPORTANT ISSUE
# ------------------------------------------------------------

# Truncation may remove:
# - active binding sites
# - biologically important residues

# This can hurt DTA performance.


# ============================================================
# TOKENIZATION
# ============================================================

# data = [(str(tid), seq)]

# _, _, tokens = batch_converter(data)

# tokens = tokens.to(device)


# ------------------------------------------------------------
# EXPLANATION
# ------------------------------------------------------------

# Protein sequence:
# "MKTLLIL..."

# becomes:
# integer token IDs.

# ESM processes tokens,
# not raw strings.


# ============================================================
# MODEL INFERENCE
# ============================================================

# with torch.no_grad():

#     results = model(
#         tokens,
#         repr_layers=[12],
#         return_contacts=True
#     )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# repr_layers=[12]
# - extracts embeddings from final transformer layer

# return_contacts=True
# - predicts residue-residue contacts


# ============================================================
# CONTACT MAP EXTRACTION
# ============================================================

# contact_map = (
#     results["contacts"][0]
#     .cpu()
#     .numpy()
# )


# ------------------------------------------------------------
# EXPLANATION
# ------------------------------------------------------------

# Contact map shape:

# [L x L]

# where:
# L = protein length

# Each value:
# probability two residues interact.


# ============================================================
# EMBEDDING EXTRACTION
# ============================================================

# embedding = (
#     results["representations"][12][0]
#     .cpu()
#     .numpy()
# )


# ------------------------------------------------------------
# EXPLANATION
# ------------------------------------------------------------

# Extracts residue embeddings.

# Each residue gets:
# a high-dimensional vector representation.


# ------------------------------------------------------------
# IMPORTANT ISSUE
# ------------------------------------------------------------

# This extraction includes:
# - CLS token
# - special tokens

# Potential alignment mismatch exists.

# Better version:

# embedding = results["representations"][12][0][1:len(seq)+1]


# This properly removes special tokens.


# ============================================================
# SAVE CONTACT MAP
# ============================================================

# np.savetxt(
#     f"{CONTACT_DIR}/{tid}.txt",
#     (contact_map > THRESHOLD).astype(int),
#     fmt="%d"
# )


# ------------------------------------------------------------
# EXPLANATION
# ------------------------------------------------------------

# Converts probabilities into binary graph.

# Example:

# 0.8 -> 1
# 0.2 -> 0


# ------------------------------------------------------------
# IMPORTANT ISSUE
# ------------------------------------------------------------

# This discards:
# - contact strength
# - confidence information

# Weighted edges would be better.


# ============================================================
# SAVE EMBEDDINGS
# ============================================================

# np.save(
#     f"{EMB_DIR}/{tid}.npy",
#     embedding
# )


# ------------------------------------------------------------
# OUTPUT
# ------------------------------------------------------------

# Saves protein embeddings.


# ============================================================
# GPU MEMORY CLEANUP
# ============================================================

# del tokens, results, contact_map, embedding

# torch.cuda.empty_cache()


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Prevents:
# - GPU memory accumulation
# - CUDA OOM errors


# ============================================================
# OOM HANDLING
# ============================================================

# except RuntimeError as e:

#     if "out of memory" in str(e):


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Skips proteins causing:
# - CUDA out-of-memory

# Prevents complete pipeline crash.


# ============================================================
# LOAD DATASET SUBSETS
# ============================================================

# def load_subset_rows():


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Loads sampled rows from:
# - train.csv
# - valid.csv
# - test.csv


# ============================================================
# RANDOM SAMPLING
# ============================================================

# df = df.sample(
#     n=min(limit, len(df)),
#     random_state=42
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Limits dataset size for:
# - faster experiments
# - lower preprocessing time


# ============================================================
# MAIN FUNCTION
# ============================================================

# def main():


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Controls entire preprocessing pipeline.


# ============================================================
# TARGET ID CREATION
# ============================================================

# if "Target_ID" not in df.columns:

#     df["Target_ID"] = (
#         df["Target"].factorize()[0]
#     )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Creates numeric IDs for proteins.


# ============================================================
# REMOVE DUPLICATES
# ============================================================

# unique = df[
#     ["Target_ID", "Target"]
# ].drop_duplicates()


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Ensures:
# each protein processed only once.


# ============================================================
# SKIP ALREADY PROCESSED FILES
# ============================================================

# if os.path.exists(
#     f"{CONTACT_DIR}/{tid}.txt"
# ):
#     continue


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Avoids recomputing proteins.


# ============================================================
# PROGRESS LOGGING
# ============================================================

# if i % 10 == 0:

#     logger.info(f"Processed {i}")


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Tracks pipeline progress.


# ============================================================
# MAIN EXECUTION
# ============================================================

# if __name__ == "__main__":

#     main()


# ------------------------------------------------------------
# EXECUTION FLOW
# ------------------------------------------------------------

# 1. Load datasets
# 2. Extract unique proteins
# 3. Run ESM model
# 4. Generate embeddings
# 5. Generate contact maps
# 6. Save outputs


# ============================================================
# FINAL OUTPUTS
# ============================================================

# 1. Contact Maps
#    DTAdata/contact_maps_target/*.txt

# 2. Protein Embeddings
#    DTAdata/embeddings_target/*.npy


# ============================================================
# MAJOR STRENGTHS
# ============================================================

# 1. Uses pretrained ESM-2
# 2. Uses protein structural information
# 3. GPU memory handling
# 4. Duplicate prevention
# 5. Automatic contact prediction
# 6. Lightweight processing pipeline


# ============================================================
# MAIN PROJECT ISSUES
# ============================================================

# 1. Sequence truncation may remove important residues

# 2. Binary thresholding loses contact strength

# 3. Embedding extraction may include CLS token

# 4. Small ESM model limits representation quality


# ============================================================
# HIGHEST IMPACT FUTURE IMPROVEMENT
# ============================================================

# Replace:

# (contact_map > 0.5).astype(int)

# with weighted edges.

# This preserves structural confidence
# and improves graph learning.


# ============================================================
# END OF DOCUMENT
# ============================================================