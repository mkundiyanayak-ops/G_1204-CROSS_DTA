from pathlib import Path

import pandas as pd
import torch

from torch.utils.data import Dataset
from torch_geometric.data import Batch


class DTADataset(Dataset):

    def __init__(
        self,
        split,
        cache_root="cached_graphs",
        mean=None,
        std=None
    ):

        self.cache_root = Path(cache_root)

        csv_path = self.cache_root / f"{split}_pairs.csv"

        self.df = pd.read_csv(csv_path)

        if split == "train":

            self.df = self.df.sample(
                n=min(15000, len(self.df)),
                random_state=42
            )

            self.mean = self.df["Y"].mean()

            self.std = self.df["Y"].std()

        else:

            self.df = self.df.sample(
                n=min(
                    3000 if split == "valid" else 5000,
                    len(self.df)
                ),
                random_state=42
            )

            self.mean = mean

            self.std = std

        # LABEL NORMALIZATION

        self.df["Y"] = (
            self.df["Y"] - self.mean
        ) / self.std

        self.drug_cache = {}

        self.target_cache = {}

        print(f"{split}: loaded {len(self.df)} samples")

    def load_drug(self, drug_id):

        if drug_id not in self.drug_cache:

            path = (
                self.cache_root
                / "drugs"
                / f"{drug_id}.pt"
            )

            self.drug_cache[drug_id] = torch.load(
                path,
                weights_only=False
            )

        return self.drug_cache[drug_id]

    def load_target(self, target_id):

        if target_id not in self.target_cache:

            path = (
                self.cache_root
                / "targets"
                / f"{target_id}.pt"
            )

            self.target_cache[target_id] = torch.load(
                path,
                weights_only=False
            )

        return self.target_cache[target_id]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        drug_id = str(row["Drug_ID"])

        target_id = str(row["Target_ID"])

        label = torch.tensor(
            row["Y"],
            dtype=torch.float32
        )

        drug_graph = self.load_drug(drug_id)

        target_graph = self.load_target(target_id)

        return (
            drug_graph,
            target_graph,
            label
        )


def paired_collate(batch):

    drug_graphs, target_graphs, labels = zip(*batch)

    return (
        Batch.from_data_list(list(drug_graphs)),
        Batch.from_data_list(list(target_graphs)),
        torch.stack(labels)
    )
    
#     dataset.py — Detailed Explanation

# ============================================================
# PURPOSE OF THIS FILE
# ============================================================

# This file creates the dataset pipeline for training
# the Drug-Target Affinity (DTA) model.

# It performs:

# 1. Load pair metadata
# 2. Load cached graph objects
# 3. Normalize labels
# 4. Return graph pairs
# 5. Batch graphs using PyTorch Geometric

# Final Output:
# Ready-to-train graph batches for the model.


# ============================================================
# COMPLETE PIPELINE
# ============================================================

# train_pairs.csv
#         |
#         v
# Load Drug Graph
#         +
# Load Protein Graph
#         |
#         v
# Normalize Affinity Labels
#         |
#         v
# Return Graph Pair
#         |
#         v
# PyTorch Geometric Batch
#         |
#         v
# Model Training


# ============================================================
# IMPORTS
# ============================================================

# from pathlib import Path

# import pandas as pd
# import torch

# from torch.utils.data import Dataset
# from torch_geometric.data import Batch


# ------------------------------------------------------------
# WHY THESE LIBRARIES?
# ------------------------------------------------------------

# pathlib.Path
# - file path handling

# pandas
# - csv loading

# torch
# - tensor creation

# Dataset
# - PyTorch dataset API

# Batch
# - PyTorch Geometric graph batching


# ============================================================
# DATASET CLASS
# ============================================================

# class DTADataset(Dataset):


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Custom PyTorch dataset for:
# - drug graphs
# - target graphs
# - affinity labels


# ============================================================
# INITIALIZATION
# ============================================================

# def __init__(
#     self,
#     split,
#     cache_root="cached_graphs",
#     mean=None,
#     std=None
# ):


# ------------------------------------------------------------
# PARAMETERS
# ------------------------------------------------------------

# split
# - train / valid / test

# cache_root
# - location of cached graph files

# mean
# - label normalization mean

# std
# - label normalization std


# ============================================================
# CACHE ROOT
# ============================================================

# self.cache_root = Path(cache_root)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Stores root directory for:
# - graph files
# - pair CSV files


# ============================================================
# LOAD PAIR CSV
# ============================================================

# csv_path = self.cache_root / f"{split}_pairs.csv"

# self.df = pd.read_csv(csv_path)


# ------------------------------------------------------------
# EXPLANATION
# ------------------------------------------------------------

# Loads:

# train_pairs.csv
# valid_pairs.csv
# test_pairs.csv

# Each row contains:
# - Drug_ID
# - Target_ID
# - affinity label Y


# ============================================================
# TRAIN SPLIT HANDLING
# ============================================================

# if split == "train":

#     self.df = self.df.sample(
#         n=min(15000, len(self.df)),
#         random_state=42
#     )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Randomly samples training rows.

# Benefits:
# - faster experimentation
# - lower memory usage
# - quicker iterations


# ------------------------------------------------------------
# IMPORTANT
# ------------------------------------------------------------

# random_state=42

# ensures reproducibility.


# ============================================================
# LABEL NORMALIZATION
# ============================================================

# self.mean = self.df["Y"].mean()

# self.std = self.df["Y"].std()


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Computes label statistics
# ONLY on training set.


# ------------------------------------------------------------
# WHY IMPORTANT?
# ------------------------------------------------------------

# Validation/test data must NEVER
# influence normalization statistics.

# Otherwise:
# data leakage occurs.


# ============================================================
# VALIDATION / TEST HANDLING
# ============================================================

# else:

#     self.df = self.df.sample(
#         n=min(
#             3000 if split == "valid" else 5000,
#             len(self.df)
#         ),
#         random_state=42
#     )

#     self.mean = mean

#     self.std = std


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Validation/test sets:
# - use SAME normalization
#   as training set

# Prevents leakage.


# ============================================================
# LABEL NORMALIZATION
# ============================================================

# self.df["Y"] = (
#     self.df["Y"] - self.mean
# ) / self.std


# ------------------------------------------------------------
# EXPLANATION
# ------------------------------------------------------------

# Applies z-score normalization.

# Formula:

# z = (x - mean) / std


# ------------------------------------------------------------
# WHY THIS HELPS
# ------------------------------------------------------------

# Without normalization:
# - unstable gradients
# - harder optimization
# - large regression variance

# With normalization:
# - smoother training
# - better convergence
# - improved PCC stability


# ------------------------------------------------------------
# IMPORTANT
# ------------------------------------------------------------

# This was one of the highest-impact
# improvements in your project.


# ============================================================
# CACHE DICTIONARIES
# ============================================================

# self.drug_cache = {}

# self.target_cache = {}


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Stores already-loaded graphs in memory.


# ------------------------------------------------------------
# WHY IMPORTANT?
# ------------------------------------------------------------

# Without caching:
# every batch would repeatedly read
# files from disk.

# Caching greatly improves speed.


# ============================================================
# PROGRESS PRINTING
# ============================================================

# print(f"{split}: loaded {len(self.df)} samples")


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Shows dataset size.


# ============================================================
# LOAD DRUG GRAPH
# ============================================================

# def load_drug(self, drug_id):


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Loads cached drug graph.


# ============================================================
# CHECK CACHE
# ============================================================

# if drug_id not in self.drug_cache:


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Avoids duplicate disk loading.


# ============================================================
# GRAPH PATH
# ============================================================

# path = (
#     self.cache_root
#     / "drugs"
#     / f"{drug_id}.pt"
# )


# ------------------------------------------------------------
# EXPLANATION
# ------------------------------------------------------------

# Example:

# cached_graphs/drugs/123.pt


# ============================================================
# LOAD GRAPH
# ============================================================

# self.drug_cache[drug_id] = torch.load(
#     path,
#     weights_only=False
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Loads PyTorch Geometric graph object.


# ============================================================
# RETURN GRAPH
# ============================================================

# return self.drug_cache[drug_id]


# ============================================================
# LOAD TARGET GRAPH
# ============================================================

# def load_target(self, target_id):


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Loads cached protein graph.


# ============================================================
# TARGET GRAPH PATH
# ============================================================

# path = (
#     self.cache_root
#     / "targets"
#     / f"{target_id}.pt"
# )


# ------------------------------------------------------------
# EXAMPLE
# ------------------------------------------------------------

# cached_graphs/targets/456.pt


# ============================================================
# LOAD TARGET GRAPH
# ============================================================

# self.target_cache[target_id] = torch.load(
#     path,
#     weights_only=False
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Loads protein graph object.


# ============================================================
# DATASET LENGTH
# ============================================================

# def __len__(self):

#     return len(self.df)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Returns total number of samples.


# ============================================================
# GET ONE SAMPLE
# ============================================================

# def __getitem__(self, idx):


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Returns ONE training sample.


# ============================================================
# GET ROW
# ============================================================

# row = self.df.iloc[idx]


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Extracts one dataframe row.


# ============================================================
# GET IDs
# ============================================================

# drug_id = str(row["Drug_ID"])

# target_id = str(row["Target_ID"])


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Identifies:
# - drug graph
# - target graph


# ============================================================
# GET LABEL
# ============================================================

# label = torch.tensor(
#     row["Y"],
#     dtype=torch.float32
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Converts normalized affinity value
# into tensor.


# ============================================================
# LOAD GRAPH OBJECTS
# ============================================================

# drug_graph = self.load_drug(drug_id)

# target_graph = self.load_target(target_id)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Retrieves cached graph objects.


# ============================================================
# RETURN SAMPLE
# ============================================================

# return (
#     drug_graph,
#     target_graph,
#     label
# )


# ------------------------------------------------------------
# OUTPUT
# ------------------------------------------------------------

# Each sample contains:

# 1. Drug graph
# 2. Protein graph
# 3. Affinity label


# ============================================================
# CUSTOM COLLATE FUNCTION
# ============================================================

# def paired_collate(batch):


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Combines multiple graph samples
# into batch tensors.


# ============================================================
# UNPACK BATCH
# ============================================================

# drug_graphs, target_graphs, labels = zip(*batch)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Separates:
# - drug graphs
# - protein graphs
# - labels


# ============================================================
# GRAPH BATCHING
# ============================================================

# Batch.from_data_list(list(drug_graphs))


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# PyTorch Geometric batching.

# Combines many graphs into:
# ONE large disconnected graph.


# ------------------------------------------------------------
# WHY IMPORTANT?
# ------------------------------------------------------------

# GNNs require special batching.

# Standard tensor batching does not work.


# ============================================================
# LABEL BATCHING
# ============================================================

# torch.stack(labels)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Combines labels into batch tensor.


# ============================================================
# FINAL OUTPUT
# ============================================================

# return (
#     Batch.from_data_list(list(drug_graphs)),
#     Batch.from_data_list(list(target_graphs)),
#     torch.stack(labels)
# )


# ------------------------------------------------------------
# BATCH CONTENTS
# ------------------------------------------------------------

# 1. Batched drug graph
# 2. Batched protein graph
# 3. Batched labels


# ============================================================
# MAJOR STRENGTHS
# ============================================================

# 1. Efficient graph caching
# 2. Proper PyG batching
# 3. Label normalization
# 4. Dataset reproducibility
# 5. Clean modular design
# 6. Prevents data leakage


# ============================================================
# IMPORTANT PROJECT DESIGN CHOICE
# ============================================================

# Labels are normalized using:

# z = (x - mean) / std

# This significantly improves:
# - optimization stability
# - gradient flow
# - convergence speed


# ============================================================
# POTENTIAL FUTURE IMPROVEMENTS
# ============================================================

# 1. Use scaffold split
# 2. Use cold-drug split
# 3. Use cold-target split
# 4. Dynamic graph augmentation
# 5. Mixed precision loading


# ============================================================
# BIGGEST CURRENT LIMITATION
# ============================================================

# Dataset loading is strong.

# The main bottleneck is NOT here.

# The major bottleneck still comes from:
# weak graph node representations
# in preprocessing.


# ============================================================
# END OF DOCUMENT
# ============================================================