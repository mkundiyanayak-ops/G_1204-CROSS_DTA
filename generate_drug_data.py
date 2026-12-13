import pandas as pd
import numpy as np
import os
import logging
import torch
from transformers import AutoTokenizer, AutoModel
from rdkit import Chem
from rdkit.Chem import rdmolops

# =========================
# Setup
# =========================
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CONTACT_DIR = "DTAdata/contact_maps_drug"
EMB_DIR = "DTAdata/embeddings_drug"

os.makedirs(CONTACT_DIR, exist_ok=True)
os.makedirs(EMB_DIR, exist_ok=True)

# =========================
# CONFIG
# =========================
SUBSET_LIMITS = {
    "train": 15000,
    "valid": 3000,
    "test": 5000,
}

MAX_LEN = 256   # SMILES max length

# =========================
# Load ChemBERTa
# =========================
logger.info("Loading ChemBERTa model...")

tokenizer = AutoTokenizer.from_pretrained(
    "seyonec/ChemBERTa-zinc-base-v1",
    local_files_only=True
)

model = AutoModel.from_pretrained(
    "seyonec/ChemBERTa-zinc-base-v1",
    local_files_only=True
)
model = model.to(device)
model.eval()

# =========================
# Generate Contact Map (same as before)
# =========================
def generate_adjacency_matrix(smiles, drug_id):
    try:
        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            logger.error(f"Invalid SMILES for {drug_id}")
            return None

        adj = rdmolops.GetAdjacencyMatrix(mol)
        return np.array(adj, dtype=np.int8)

    except Exception as e:
        logger.error(f"Adjacency error for {drug_id}: {e}")
        return None


# =========================
# Generate Embedding (ChemBERTa)
# =========================
def generate_embedding(smiles, drug_id):
    try:
        inputs = tokenizer(
            smiles,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_LEN
        )

        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        # Mean pooling
        emb = outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()

        return emb.astype(np.float32)

    except Exception as e:
        logger.error(f"Embedding error for {drug_id}: {e}")
        return None


# =========================
# Save Functions
# =========================
def save_contact_map(contact_map, drug_id):
    path = os.path.join(CONTACT_DIR, f"{drug_id}.txt")
    np.savetxt(path, contact_map, fmt="%d")


def save_embedding(embedding, drug_id):
    path = os.path.join(EMB_DIR, f"{drug_id}.npy")
    np.save(path, embedding)


# =========================
# Load Dataset
# =========================
def load_subset_rows():
    sampled_frames = []

    for split, limit in SUBSET_LIMITS.items():
        split_path = os.path.join("kiba_dataset", f"{split}.csv")

        df = pd.read_csv(split_path)

        df = df.sample(n=min(limit, len(df)), random_state=42).reset_index(drop=True)

        if "Drug_ID" not in df.columns:
            df["Drug_ID"] = df["Drug"].factorize()[0]

        sampled_frames.append(df)

        logger.info(f"Using {len(df)} rows from {split}.csv")

    return pd.concat(sampled_frames, ignore_index=True)


# =========================
# Main
# =========================
def main():
    df = load_subset_rows()

    unique = df[['Drug_ID', 'Drug']].drop_duplicates()

    logger.info(f"Total unique drugs: {len(unique)}")

    skipped = []

    for i, row in unique.iterrows():
        drug_id = row['Drug_ID']
        smiles = row['Drug']

        contact_path = os.path.join(CONTACT_DIR, f"{drug_id}.txt")
        emb_path = os.path.join(EMB_DIR, f"{drug_id}.npy")

        if os.path.exists(contact_path) and os.path.exists(emb_path):
            continue

        if not isinstance(smiles, str) or smiles.strip() == "":
            logger.warning(f"Skipping invalid SMILES: {drug_id}")
            skipped.append(drug_id)
            continue

        logger.info(f"Processing Drug_ID: {drug_id}")

        contact_map = generate_adjacency_matrix(smiles, drug_id)
        embedding = generate_embedding(smiles, drug_id)

        if contact_map is not None:
            save_contact_map(contact_map, drug_id)

        if embedding is not None:
            save_embedding(embedding, drug_id)

        if contact_map is None or embedding is None:
            skipped.append(drug_id)

        if i % 20 == 0:
            logger.info(f"Processed {i}")

    logger.info(f"Done. Skipped: {len(skipped)} drugs")


if __name__ == "__main__":
    logger.info("Starting Drug Data Generation (ChemBERTa)")
    main()





# generate_drug_data.py — Detailed Explanation

# ============================================================
# PURPOSE OF THIS FILE
# ============================================================

# This script generates drug representations for the
# Drug-Target Affinity (DTA) model.

# It performs:

# 1. SMILES processing
# 2. Molecular graph generation
# 3. ChemBERTa embedding extraction
# 4. Saving graph/contact matrices
# 5. Saving embeddings

# Final outputs:
# - Drug contact maps (.txt)
# - Drug embeddings (.npy)


# ============================================================
# COMPLETE PIPELINE
# ============================================================

# SMILES String
#       |
#       v
# RDKit Molecule Parsing
#       |
#       +----------------------+
#       |                      |
#       v                      v
# Adjacency Matrix       ChemBERTa Encoder
#       |                      |
#       v                      v
# Contact Map           Molecular Embedding
#       |                      |
#       +----------+-----------+
#                  |
#                  v
#           Saved To Disk


# ============================================================
# IMPORTS
# ============================================================

# import pandas as pd
# import numpy as np
# import os
# import logging
# import torch
# from transformers import AutoTokenizer, AutoModel
# from rdkit import Chem
# from rdkit.Chem import rdmolops


# ------------------------------------------------------------
# WHY THESE LIBRARIES?
# ------------------------------------------------------------

# pandas
# - CSV handling

# numpy
# - matrix operations

# os
# - file management

# logging
# - progress/error reporting

# torch
# - deep learning framework

# transformers
# - ChemBERTa model loading

# rdkit
# - molecular graph processing


# ============================================================
# LOGGING SETUP
# ============================================================

# logging.basicConfig(
#     level=logging.INFO,
#     format='%(asctime)s - %(levelname)s - %(message)s'
# )

# logger = logging.getLogger(__name__)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Used for:
# - debugging
# - progress tracking
# - error reporting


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

# Uses:
# - GPU if available
# - otherwise CPU


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

# CONTACT_DIR = "DTAdata/contact_maps_drug"

# EMB_DIR = "DTAdata/embeddings_drug"

# os.makedirs(CONTACT_DIR, exist_ok=True)
# os.makedirs(EMB_DIR, exist_ok=True)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Creates directories for:

# 1. Drug contact maps
# 2. Drug embeddings


# ============================================================
# CONFIGURATION
# ============================================================

# SUBSET_LIMITS = {
#     "train": 15000,
#     "valid": 3000,
#     "test": 5000,
# }

# MAX_LEN = 256


# ------------------------------------------------------------
# EXPLANATION
# ------------------------------------------------------------

# SUBSET_LIMITS
# - limits dataset size
# - speeds experiments

# MAX_LEN
# - maximum token length for SMILES


# ============================================================
# LOAD CHEMBERTA
# ============================================================

# tokenizer = AutoTokenizer.from_pretrained(
#     "seyonec/ChemBERTa-zinc-base-v1",
#     local_files_only=True
# )

# model = AutoModel.from_pretrained(
#     "seyonec/ChemBERTa-zinc-base-v1",
#     local_files_only=True
# )


# ------------------------------------------------------------
# MODEL DETAILS
# ------------------------------------------------------------

# ChemBERTa:
# - transformer model for molecules
# - pretrained on SMILES strings

# Learns:
# - chemistry patterns
# - molecular semantics
# - functional relationships


# ------------------------------------------------------------
# IMPORTANT
# ------------------------------------------------------------

# local_files_only=True

# Means:
# model must already exist locally.

# No internet downloading occurs.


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
# GENERATE ADJACENCY MATRIX
# ============================================================

# def generate_adjacency_matrix(smiles, drug_id):


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Converts SMILES into molecular graph.


# ============================================================
# SMILES PARSING
# ============================================================

# mol = Chem.MolFromSmiles(smiles)


# ------------------------------------------------------------
# EXPLANATION
# ------------------------------------------------------------

# RDKit converts SMILES string into
# molecular object.

# Example:

# "CCO"

# becomes:
# ethanol molecular structure.


# ------------------------------------------------------------
# IMPORTANT
# ------------------------------------------------------------

# If RDKit fails:
# - invalid SMILES
# - malformed molecule

# then:
# mol = None


# ============================================================
# GRAPH CONSTRUCTION
# ============================================================

# adj = rdmolops.GetAdjacencyMatrix(mol)


# ------------------------------------------------------------
# EXPLANATION
# ------------------------------------------------------------

# Creates atom connectivity matrix.

# Example:

# Carbon connected to Oxygen:
# matrix[i][j] = 1


# ------------------------------------------------------------
# EXAMPLE MATRIX
# ------------------------------------------------------------

# 0 1 0
# 1 0 1
# 0 1 0

# Meaning:
# - atom 0 connected to atom 1
# - atom 1 connected to atom 2


# ============================================================
# RETURN MATRIX
# ============================================================

# return np.array(adj, dtype=np.int8)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Returns binary molecular graph.


# ============================================================
# GENERATE CHEMBERTA EMBEDDING
# ============================================================

# def generate_embedding(smiles, drug_id):


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Generates molecular embedding
# using ChemBERTa.


# ============================================================
# TOKENIZATION
# ============================================================

# inputs = tokenizer(
#     smiles,
#     return_tensors="pt",
#     padding=True,
#     truncation=True,
#     max_length=MAX_LEN
# )


# ------------------------------------------------------------
# EXPLANATION
# ------------------------------------------------------------

# Converts SMILES string into
# transformer tokens.

# Example:

# "CCO"

# becomes:
# token IDs.


# ============================================================
# MOVE TOKENS TO DEVICE
# ============================================================

# inputs = {
#     k: v.to(device)
#     for k, v in inputs.items()
# }


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Moves token tensors to GPU/CPU.


# ============================================================
# MODEL INFERENCE
# ============================================================

# with torch.no_grad():

#     outputs = model(**inputs)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Runs ChemBERTa forward pass.

# Outputs:
# hidden transformer representations.


# ============================================================
# MEAN POOLING
# ============================================================

# emb = (
#     outputs.last_hidden_state
#     .mean(dim=1)
#     .squeeze()
#     .cpu()
#     .numpy()
# )


# ------------------------------------------------------------
# EXPLANATION
# ------------------------------------------------------------

# Averages all token embeddings
# into one global vector.


# ------------------------------------------------------------
# IMPORTANT DESIGN LIMITATION
# ------------------------------------------------------------

# This creates ONLY ONE vector
# for entire molecule.

# Later in preprocessing:

# same embedding repeated across atoms.

# This weakens graph learning severely.


# ============================================================
# WHY THIS IS A BIG ISSUE
# ============================================================

# Current graph nodes:

# Atom 1 -> same embedding
# Atom 2 -> same embedding
# Atom 3 -> same embedding

# So GAT cannot distinguish:
# - atom types
# - chemistry
# - local structure
# - functional groups

# This is the BIGGEST bottleneck
# in your project.


# ============================================================
# BETTER APPROACH
# ============================================================

# Use REAL atom-level features.

# Example:

# [
#   atomic_number,
#   degree,
#   formal_charge,
#   aromaticity,
#   hybridization
# ]

# OR:
# use token-level ChemBERTa embeddings.


# ============================================================
# RETURN EMBEDDING
# ============================================================

# return emb.astype(np.float32)


# ============================================================
# SAVE CONTACT MAP
# ============================================================

# def save_contact_map(contact_map, drug_id):


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Saves adjacency matrix to text file.


# ============================================================
# SAVE EMBEDDING
# ============================================================

# def save_embedding(embedding, drug_id):


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Saves ChemBERTa embedding.


# ============================================================
# LOAD DATASET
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

# Reduces dataset size for:
# - faster experimentation
# - lower preprocessing time


# ============================================================
# CREATE DRUG IDs
# ============================================================

# if "Drug_ID" not in df.columns:

#     df["Drug_ID"] = (
#         df["Drug"].factorize()[0]
#     )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Assigns numeric IDs to molecules.


# ============================================================
# MAIN FUNCTION
# ============================================================

# def main():


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Controls full preprocessing pipeline.


# ============================================================
# REMOVE DUPLICATES
# ============================================================

# unique = df[
#     ['Drug_ID', 'Drug']
# ].drop_duplicates()


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Ensures:
# each drug processed only once.


# ============================================================
# SKIP EXISTING FILES
# ============================================================

# if os.path.exists(contact_path)
# and os.path.exists(emb_path):
#     continue


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Avoids recomputing processed drugs.


# ============================================================
# INVALID SMILES CHECK
# ============================================================

# if not isinstance(smiles, str)
# or smiles.strip() == "":


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Skips:
# - empty SMILES
# - malformed inputs


# ============================================================
# DRUG PROCESSING
# ============================================================

# contact_map = generate_adjacency_matrix(
#     smiles,
#     drug_id
# )

# embedding = generate_embedding(
#     smiles,
#     drug_id
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# For each molecule:
# 1. build graph
# 2. generate embedding


# ============================================================
# SAVE OUTPUTS
# ============================================================

# if contact_map is not None:
#     save_contact_map(contact_map, drug_id)

# if embedding is not None:
#     save_embedding(embedding, drug_id)


# ------------------------------------------------------------
# OUTPUT FILES
# ------------------------------------------------------------

# 1. Contact Maps
#    DTAdata/contact_maps_drug/*.txt

# 2. Embeddings
#    DTAdata/embeddings_drug/*.npy


# ============================================================
# PROGRESS LOGGING
# ============================================================

# if i % 20 == 0:

#     logger.info(f"Processed {i}")


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Tracks preprocessing progress.


# ============================================================
# MAIN EXECUTION
# ============================================================

# if __name__ == "__main__":

#     logger.info(
#         "Starting Drug Data Generation (ChemBERTa)"
#     )

#     main()


# ------------------------------------------------------------
# EXECUTION FLOW
# ------------------------------------------------------------

# 1. Load datasets
# 2. Extract unique drugs
# 3. Generate molecular graphs
# 4. Generate ChemBERTa embeddings
# 5. Save outputs


# ============================================================
# MAJOR STRENGTHS
# ============================================================

# 1. Uses pretrained ChemBERTa
# 2. Uses molecular graph structure
# 3. Efficient caching
# 4. Handles invalid SMILES
# 5. Lightweight preprocessing pipeline
# 6. Uses RDKit chemistry toolkit


# ============================================================
# MAIN PROJECT ISSUES
# ============================================================

# 1. Same embedding repeated across atoms

# 2. No atom-level node features

# 3. No edge features:
#    - bond type
#    - aromaticity
#    - stereochemistry

# 4. Mean pooling loses token-level information


# ============================================================
# BIGGEST BOTTLENECK
# ============================================================

# This line creates the largest
# performance limitation in the project:

# embedding.mean(dim=1)

# because later:

# same vector repeated across all atoms.

# This weakens:
# - graph learning
# - local chemistry understanding
# - affinity precision


# ============================================================
# HIGHEST IMPACT FUTURE IMPROVEMENT
# ============================================================

# Replace repeated molecule embedding
# with REAL atom-level node features.

# This alone could significantly improve:
# - PCC
# - SCC
# - RMSE


# ============================================================
# END OF DOCUMENT
# ============================================================