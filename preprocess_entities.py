# preprocess_entities.py

import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data


DATA_ROOT = "DTAdata"
SPLIT_ROOT = "kiba_dataset"

CACHE_ROOT = "cached_graphs"

DRUG_CACHE = Path(CACHE_ROOT) / "drugs"
TARGET_CACHE = Path(CACHE_ROOT) / "targets"

DRUG_CACHE.mkdir(parents=True, exist_ok=True)
TARGET_CACHE.mkdir(parents=True, exist_ok=True)


def build_graph(contact_file, embedding_file, entity_type):

    matrix = np.loadtxt(contact_file)

    edges = np.argwhere(matrix == 1)

    edge_index = (
        torch.tensor(edges.T, dtype=torch.long)
        if len(edges) > 0
        else torch.empty((2, 0), dtype=torch.long)
    )

    num_nodes = matrix.shape[0]

    embedding = np.load(embedding_file)

    if entity_type == "target":

        x = torch.tensor(
            embedding[:num_nodes],
            dtype=torch.float32
        )

    else:

        # TEMPORARY DESIGN
        # same embedding repeated across nodes

        embedding = embedding.reshape(1, -1)

        x = np.repeat(embedding, num_nodes, axis=0)

        x = torch.tensor(x, dtype=torch.float32)

    graph = Data(
        x=x,
        edge_index=edge_index
    )

    return graph


def preprocess_drugs():

    print("\nProcessing Drugs...\n")

    drug_dir = Path(DATA_ROOT) / "contact_maps_drug"

    files = list(drug_dir.glob("*.txt"))

    for idx, contact_file in enumerate(files):

        drug_id = contact_file.stem

        embedding_file = (
            Path(DATA_ROOT)
            / "embeddings_drug"
            / f"{drug_id}.npy"
        )

        if not embedding_file.exists():
            continue

        save_path = DRUG_CACHE / f"{drug_id}.pt"

        if save_path.exists():
            continue

        try:

            graph = build_graph(
                contact_file,
                embedding_file,
                "drug"
            )

            torch.save(graph, save_path)

            if idx % 100 == 0:
                print(f"processed drugs: {idx}")

        except Exception as e:
            print(f"drug failed: {drug_id} -> {e}")


def preprocess_targets():

    print("\nProcessing Targets...\n")

    target_dir = Path(DATA_ROOT) / "contact_maps_target"

    files = list(target_dir.glob("*.txt"))

    for idx, contact_file in enumerate(files):

        target_id = contact_file.stem

        embedding_file = (
            Path(DATA_ROOT)
            / "embeddings_target"
            / f"{target_id}.npy"
        )

        if not embedding_file.exists():
            continue

        save_path = TARGET_CACHE / f"{target_id}.pt"

        if save_path.exists():
            continue

        try:

            graph = build_graph(
                contact_file,
                embedding_file,
                "target"
            )

            torch.save(graph, save_path)

            if idx % 100 == 0:
                print(f"processed targets: {idx}")

        except Exception as e:
            print(f"target failed: {target_id} -> {e}")


def create_pair_csv():

    print("\nCreating pair metadata...\n")

    for split in ["train", "valid", "test"]:

        csv_path = Path(SPLIT_ROOT) / f"{split}.csv"

        df = pd.read_csv(csv_path)

        valid_rows = []

        for row in df.itertuples(index=False):

            drug_id = str(row.Drug_ID)
            target_id = str(row.Target_ID)

            label = float(row.Y)

            drug_path = DRUG_CACHE / f"{drug_id}.pt"
            target_path = TARGET_CACHE / f"{target_id}.pt"

            if not drug_path.exists():
                continue

            if not target_path.exists():
                continue

            valid_rows.append({
                "Drug_ID": drug_id,
                "Target_ID": target_id,
                "Y": label
            })

        save_df = pd.DataFrame(valid_rows)

        save_df.to_csv(
            Path(CACHE_ROOT) / f"{split}_pairs.csv",
            index=False
        )

        print(f"{split}: {len(valid_rows)} valid pairs")


if __name__ == "__main__":

    preprocess_drugs()

    preprocess_targets()

    create_pair_csv()
    
    
    
    
    # preprocess_entities.py — Detailed Explanation

# ============================================================
# PURPOSE OF THIS FILE
# ============================================================

# This script converts preprocessed drug/protein data into
# PyTorch Geometric graph objects for DTA training.

# It performs 3 major tasks:

# 1. Build Drug Graphs
# 2. Build Protein Graphs
# 3. Create Valid Drug-Target Pair CSVs

# The final outputs are cached graph files used during training.


# ============================================================
# COMPLETE PIPELINE
# ============================================================

# Drug / Protein Raw Data
#         |
#         v
# Contact Maps (.txt)
#         +
# Embeddings (.npy)
#         |
#         v
# Graph Construction
#         |
#         v
# PyTorch Geometric Data Objects
#         |
#         v
# Cached Graph Files (.pt)
#         |
#         v
# Pair CSV Creation
#         |
#         v
# Final Training Dataset


# ============================================================
# IMPORTS
# ============================================================

# import os
# from pathlib import Path

# import numpy as np
# import pandas as pd
# import torch
# from torch_geometric.data import Data


# ------------------------------------------------------------
# WHY THESE LIBRARIES?
# ------------------------------------------------------------

# os
# - File operations

# pathlib.Path
# - Modern path handling

# numpy
# - Matrix operations
# - Loading embeddings/contact maps

# pandas
# - CSV processing

# torch
# - Tensor creation

# torch_geometric.data.Data
# - Graph object representation


# ============================================================
# DIRECTORY CONFIGURATION
# ============================================================

# DATA_ROOT = "DTAdata"
# SPLIT_ROOT = "kiba_dataset"

# CACHE_ROOT = "cached_graphs"

# DRUG_CACHE = Path(CACHE_ROOT) / "drugs"
# TARGET_CACHE = Path(CACHE_ROOT) / "targets"

# DRUG_CACHE.mkdir(parents=True, exist_ok=True)
# TARGET_CACHE.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# DATA_ROOT
# - Contains embeddings and contact maps

# SPLIT_ROOT
# - Contains train/valid/test CSVs

# CACHE_ROOT
# - Stores generated graph files

# DRUG_CACHE
# - Stores drug graph .pt files

# TARGET_CACHE
# - Stores protein graph .pt files


# ============================================================
# CORE FUNCTION
# ============================================================

# def build_graph(contact_file, embedding_file, entity_type):


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Converts:
# - Contact matrix
# - Embedding vectors

# into:

# PyTorch Geometric graph object


# ============================================================
# LOAD CONTACT MATRIX
# ============================================================

# matrix = np.loadtxt(contact_file)


# ------------------------------------------------------------
# EXPLANATION
# ------------------------------------------------------------

# Example contact matrix:

#     0 1 0
#     1 0 1
#     0 1 0

# Meaning:
# - Node 0 connected to Node 1
# - Node 1 connected to Node 2


# ============================================================
# EDGE EXTRACTION
# ============================================================

# edges = np.argwhere(matrix == 1)


# ------------------------------------------------------------
# EXPLANATION
# ------------------------------------------------------------

# Finds positions where contact exists.

# Example:

# matrix[0][1] = 1

# becomes edge:
# (0,1)

# Output:
# [[0,1],
#  [1,0],
#  [1,2],
#  [2,1]]


# ============================================================
# CREATE edge_index
# ============================================================

# edge_index = (
#     torch.tensor(edges.T, dtype=torch.long)
#     if len(edges) > 0
#     else torch.empty((2, 0), dtype=torch.long)
# )


# ------------------------------------------------------------
# EXPLANATION
# ------------------------------------------------------------

# PyTorch Geometric requires graph edges in format:

# edge_index:

# [[source_nodes],
#  [target_nodes]]

# Example:

# [[0,1,1,2],
#  [1,0,2,1]]


# ============================================================
# NUMBER OF NODES
# ============================================================

# num_nodes = matrix.shape[0]


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Determines graph size.

# Example:
# 100x100 matrix
# -> 100 nodes


# ============================================================
# LOAD EMBEDDINGS
# ============================================================

# embedding = np.load(embedding_file)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Loads:
# - ChemBERTa embeddings (drug)
# - ESM embeddings (protein)


# ============================================================
# TARGET GRAPH FEATURES
# ============================================================

# if entity_type == "target":

#     x = torch.tensor(
#         embedding[:num_nodes],
#         dtype=torch.float32
#     )


# ------------------------------------------------------------
# EXPLANATION
# ------------------------------------------------------------

# Protein embeddings are residue-level.

# So:
# each residue/node gets its own embedding.

# This is GOOD graph design.


# ============================================================
# DRUG GRAPH FEATURES
# ============================================================

# else:

#     embedding = embedding.reshape(1, -1)

#     x = np.repeat(embedding, num_nodes, axis=0)

#     x = torch.tensor(x, dtype=torch.float32)


# ------------------------------------------------------------
# IMPORTANT DESIGN ISSUE
# ------------------------------------------------------------

# Current implementation repeats SAME embedding
# for every atom node.

# Meaning:
# every atom has identical features.

# Example:

# Atom 1 -> same vector
# Atom 2 -> same vector
# Atom 3 -> same vector

# This weakens graph learning.

# GAT cannot distinguish:
# - carbon
# - oxygen
# - aromatic atoms
# - functional groups

# This is the BIGGEST bottleneck in your project.


# ============================================================
# BETTER APPROACH
# ============================================================

# Use REAL atom-level features:

# Example:

# [
#   atomic_number,
#   degree,
#   formal_charge,
#   aromaticity,
#   hybridization
# ]

# This can significantly improve PCC.


# ============================================================
# CREATE GRAPH OBJECT
# ============================================================

# graph = Data(
#     x=x,
#     edge_index=edge_index
# )


# ------------------------------------------------------------
# EXPLANATION
# ------------------------------------------------------------

# PyTorch Geometric graph object contains:

# x
# -> node features

# edge_index
# -> graph connectivity


# ============================================================
# RETURN GRAPH
# ============================================================

# return graph


# ============================================================
# DRUG PREPROCESSING
# ============================================================

# def preprocess_drugs():


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Converts ALL drug molecules into graph objects.


# ============================================================
# DRUG DIRECTORY
# ============================================================

# drug_dir = Path(DATA_ROOT) / "contact_maps_drug"

# files = list(drug_dir.glob("*.txt"))


# ------------------------------------------------------------
# EXPLANATION
# ------------------------------------------------------------

# Loads all drug contact maps.


# ============================================================
# PROCESS EACH DRUG
# ============================================================

# for idx, contact_file in enumerate(files):


# ------------------------------------------------------------
# STEPS
# ------------------------------------------------------------

# 1. Get drug ID
# 2. Locate embedding file
# 3. Skip missing embeddings
# 4. Skip already processed graphs
# 5. Build graph
# 6. Save graph


# ============================================================
# SAVE GRAPH
# ============================================================

# torch.save(graph, save_path)


# ------------------------------------------------------------
# OUTPUT
# ------------------------------------------------------------

# Saves:

# cached_graphs/drugs/*.pt


# ============================================================
# TARGET PREPROCESSING
# ============================================================

# def preprocess_targets():


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Same logic as drugs,
# but for proteins.


# ============================================================
# OUTPUT
# ============================================================

# cached_graphs/targets/*.pt


# ============================================================
# CREATE TRAINING PAIRS
# ============================================================

# def create_pair_csv():


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Creates clean train/valid/test CSVs
# containing ONLY valid graph pairs.


# ============================================================
# PROCESS SPLITS
# ============================================================

# for split in ["train", "valid", "test"]:


# ------------------------------------------------------------
# INPUT FILES
# ------------------------------------------------------------

# kiba_dataset/train.csv
# kiba_dataset/valid.csv
# kiba_dataset/test.csv


# ============================================================
# VALIDATION CHECK
# ============================================================

# if not drug_path.exists():
#     continue

# if not target_path.exists():
#     continue


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Removes samples with:
# - missing drug graph
# - missing target graph

# Prevents training crashes.


# ============================================================
# SAVE CLEAN CSV
# ============================================================

# save_df.to_csv(
#     Path(CACHE_ROOT) / f"{split}_pairs.csv",
#     index=False
# )


# ------------------------------------------------------------
# OUTPUT
# ------------------------------------------------------------

# cached_graphs/train_pairs.csv
# cached_graphs/valid_pairs.csv
# cached_graphs/test_pairs.csv


# ============================================================
# MAIN EXECUTION
# ============================================================

# if __name__ == "__main__":

#     preprocess_drugs()

#     preprocess_targets()

#     create_pair_csv()


# ------------------------------------------------------------
# EXECUTION ORDER
# ------------------------------------------------------------

# Step 1:
# Build drug graphs

# Step 2:
# Build protein graphs

# Step 3:
# Create pair CSVs


# ============================================================
# FINAL OUTPUTS
# ============================================================

# 1. Drug graph cache
#    cached_graphs/drugs/*.pt

# 2. Protein graph cache
#    cached_graphs/targets/*.pt

# 3. Pair metadata
#    train_pairs.csv
#    valid_pairs.csv
#    test_pairs.csv


# ============================================================
# MOST IMPORTANT PROJECT ISSUE
# ============================================================

# Current drug graph node features are weak.

# Same ChemBERTa vector repeated across atoms.

# This limits:
# - graph learning
# - chemistry understanding
# - local interaction modeling

# Replacing with real atom features
# is the highest-impact future improvement.


# ============================================================
# END OF DOCUMENT
# ============================================================