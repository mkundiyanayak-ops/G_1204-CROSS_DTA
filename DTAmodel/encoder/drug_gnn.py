from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import GATConv

from ..utils import PaddedBatch, masked_mean, to_dense_batch_from_graph
from .sequence_cnn import MultiKernelSequenceCNN


class DrugFeatureExtractor(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        gat_hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.graph_encoder = nn.ModuleList(
            [
                GATConv(input_dim, gat_hidden_dim, heads=4, dropout=dropout, concat=False),
                GATConv(gat_hidden_dim, gat_hidden_dim, heads=4, dropout=dropout, concat=False),
                GATConv(gat_hidden_dim, hidden_dim, heads=1, dropout=dropout, concat=False),
            ]
        )
        self.graph_norm = nn.LayerNorm(hidden_dim)
        self.sequence_projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.sequence_cnn = MultiKernelSequenceCNN(hidden_dim, hidden_dim, dropout)
        self.activation = nn.ReLU()

    def forward(self, data) -> tuple[PaddedBatch, PaddedBatch]:
        graph_nodes = data.x
        for layer in self.graph_encoder:
            graph_nodes = self.activation(layer(graph_nodes, data.edge_index))
        graph_nodes = self.graph_norm(graph_nodes)
        graph_dense, graph_mask = to_dense_batch_from_graph(graph_nodes, data.batch)
        graph_pooled = masked_mean(graph_dense, graph_mask)

        seq_nodes = self.sequence_projection(data.x)
        seq_dense, seq_mask = to_dense_batch_from_graph(seq_nodes, data.batch)
        seq_dense = self.sequence_cnn(seq_dense)
        seq_pooled = masked_mean(seq_dense, seq_mask)

        return (
            PaddedBatch(nodes=graph_dense, mask=graph_mask, pooled=graph_pooled),
            PaddedBatch(nodes=seq_dense, mask=seq_mask, pooled=seq_pooled),
        )


# encoder.py — DrugFeatureExtractor Detailed Explanation

# ============================================================
# PURPOSE OF THIS FILE
# ============================================================

# This file defines the DRUG ENCODER
# of the Drug-Target Affinity (DTA) model.

# It extracts TWO types of representations:

# 1. Graph-based drug features
# 2. Sequence-based drug features

# The architecture combines:
# - Graph Attention Networks (GAT)
# - CNN sequence learning

# This is a MULTIMODAL drug encoder.


# ============================================================
# COMPLETE PIPELINE
# ============================================================

# Drug Graph Nodes
#         |
#         +---------------------------+
#         |                           |
#         v                           v
#    Graph Encoder              Sequence Encoder
#         |                           |
#         v                           v
#      GAT Layers              Projection Layer
#         |                           |
#         v                           v
#   Graph Representations       CNN Processing
#         |                           |
#         v                           v
#   Dense Graph Batch          Dense Sequence Batch
#         |                           |
#         v                           v
#     Mean Pooling              Mean Pooling
#         |                           |
#         +------------+--------------+
#                      |
#                      v
#       Final Drug Representations


# ============================================================
# OVERALL DESIGN IDEA
# ============================================================

# This encoder learns BOTH:

# 1. Structural relationships
# 2. Sequential patterns

# from drug molecules.


# ------------------------------------------------------------
# WHY THIS IS GOOD
# ------------------------------------------------------------

# Graph branch:
# - local chemistry
# - connectivity

# Sequence branch:
# - global molecular patterns
# - ChemBERTa feature refinement

# This is stronger than:
# graph-only models.


# ============================================================
# IMPORTS
# ============================================================

# from torch_geometric.nn import GATConv

# from ..utils import (
#     PaddedBatch,
#     masked_mean,
#     to_dense_batch_from_graph
# )

# from .sequence_cnn import MultiKernelSequenceCNN


# ------------------------------------------------------------
# WHY THESE IMPORTS?
# ------------------------------------------------------------

# GATConv
# - graph attention learning

# PaddedBatch
# - structured batch storage

# masked_mean
# - masked pooling

# to_dense_batch_from_graph
# - convert sparse graph → dense tensors

# MultiKernelSequenceCNN
# - sequence pattern extraction


# ============================================================
# MODEL CLASS
# ============================================================

# class DrugFeatureExtractor(nn.Module)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Encodes drug information into:
# - graph features
# - sequence features


# ============================================================
# INITIALIZATION
# ============================================================

# def __init__(...)


# ------------------------------------------------------------
# PARAMETERS
# ------------------------------------------------------------

# input_dim
# - ChemBERTa embedding size

# hidden_dim
# - final representation size

# gat_hidden_dim
# - intermediate GAT size

# dropout
# - regularization


# ============================================================
# GRAPH ENCODER
# ============================================================

# self.graph_encoder = nn.ModuleList([...])



# ============================================================
# FIRST GAT LAYER
# ============================================================

# GATConv(
#     input_dim,
#     gat_hidden_dim,
#     heads=4,
#     dropout=dropout,
#     concat=False
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# First graph attention layer.


# ------------------------------------------------------------
# WHAT GAT DOES
# ------------------------------------------------------------

# Each atom attends to:
# neighbor atoms.


# ------------------------------------------------------------
# EXAMPLE
# ------------------------------------------------------------

# Carbon atom learns from:
# - oxygen neighbor
# - nitrogen neighbor
# - aromatic neighbor


# ============================================================
# MULTI-HEAD ATTENTION
# ============================================================

# heads=4


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Learns multiple interaction patterns.


# ------------------------------------------------------------
# EXAMPLE
# ------------------------------------------------------------

# Head 1:
# bond importance

# Head 2:
# local structure

# Head 3:
# functional groups

# Head 4:
# connectivity patterns


# ============================================================
# concat=False
# ============================================================

# concat=False


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Averages attention heads
# instead of concatenating.


# ------------------------------------------------------------
# WHY IMPORTANT?
# ------------------------------------------------------------

# Keeps feature dimension stable.


# ============================================================
# SECOND GAT LAYER
# ============================================================

# GATConv(
#     gat_hidden_dim,
#     gat_hidden_dim,
#     heads=4,
#     dropout=dropout,
#     concat=False
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Further graph interaction learning.


# ------------------------------------------------------------
# WHAT HAPPENS HERE?
# ------------------------------------------------------------

# Atoms now learn from:
# neighbors-of-neighbors.


# ============================================================
# THIRD GAT LAYER
# ============================================================

# GATConv(
#     gat_hidden_dim,
#     hidden_dim,
#     heads=1,
#     dropout=dropout,
#     concat=False
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Projects graph features into
# final hidden representation.


# ============================================================
# GRAPH NORMALIZATION
# ============================================================

# self.graph_norm = nn.LayerNorm(hidden_dim)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Stabilizes graph features.


# ------------------------------------------------------------
# VERY IMPORTANT
# ------------------------------------------------------------

# LayerNorm was one of your
# highest-impact improvements.


# ============================================================
# SEQUENCE PROJECTION
# ============================================================

# self.sequence_projection = nn.Sequential(

#     nn.Linear(input_dim, hidden_dim),

#     nn.LayerNorm(hidden_dim),
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Projects ChemBERTa embeddings
# into hidden dimension.


# ------------------------------------------------------------
# WHY IMPORTANT?
# ------------------------------------------------------------

# Aligns graph/sequence dimensions
# before fusion.


# ============================================================
# SEQUENCE CNN
# ============================================================

# self.sequence_cnn = MultiKernelSequenceCNN(
#     hidden_dim,
#     hidden_dim,
#     dropout
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Extracts local sequence patterns.


# ------------------------------------------------------------
# WHY CNN HERE?
# ------------------------------------------------------------

# CNN learns:
# - local motifs
# - substructure patterns
# - token interactions


# ------------------------------------------------------------
# THIS IS A SMART DESIGN
# ------------------------------------------------------------

# Combining:
# transformers + CNNs

# often improves sequence modeling.


# ============================================================
# ACTIVATION
# ============================================================

# self.activation = nn.ReLU()


# ------------------------------------------------------------
# IMPORTANT IMPROVEMENT
# ------------------------------------------------------------

# You should replace:

# nn.ReLU()

# with:

# nn.GELU()


# ------------------------------------------------------------
# WHY?
# ------------------------------------------------------------

# Your architecture is transformer-heavy.

# GELU works better with:
# - transformers
# - attention systems


# ------------------------------------------------------------
# THIS CAN IMPROVE PCC
# ------------------------------------------------------------

# Small but real improvement.


# ============================================================
# FORWARD FUNCTION
# ============================================================

# def forward(self, data)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Defines drug encoding pipeline.


# ============================================================
# GRAPH NODES
# ============================================================

# graph_nodes = data.x


# ------------------------------------------------------------
# IMPORTANT
# ------------------------------------------------------------

# This is where your BIGGEST problem exists.


# ============================================================
# MAIN PROJECT BOTTLENECK
# ============================================================

# Currently:

# ALL atom nodes receive
# the SAME ChemBERTa embedding.


# ------------------------------------------------------------
# THIS IS VERY BAD FOR GAT
# ------------------------------------------------------------

# Why?

# Because GAT expects:
# different node features.


# ------------------------------------------------------------
# CURRENT SITUATION
# ------------------------------------------------------------

# Atom 1 → same vector
# Atom 2 → same vector
# Atom 3 → same vector


# ------------------------------------------------------------
# RESULT
# ------------------------------------------------------------

# GAT cannot distinguish:
# - carbon
# - oxygen
# - aromatic atoms
# - functional groups


# ============================================================
# THIS IS THE BIGGEST LIMITATION
# ============================================================

# NOT architecture.

# NOT training.

# NOT fusion.

# Representation quality.


# ============================================================
# GRAPH PROCESSING LOOP
# ============================================================

# for layer in self.graph_encoder:

#     graph_nodes = self.activation(
#         layer(graph_nodes, data.edge_index)
#     )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Runs stacked GAT layers.


# ------------------------------------------------------------
# WHAT HAPPENS?
# ------------------------------------------------------------

# Each layer:
# aggregates neighbor information.


# ============================================================
# GRAPH NORMALIZATION
# ============================================================

# graph_nodes = self.graph_norm(graph_nodes)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Stabilizes graph features.


# ============================================================
# DENSE GRAPH CONVERSION
# ============================================================

# graph_dense, graph_mask =
# to_dense_batch_from_graph(
#     graph_nodes,
#     data.batch
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Converts sparse graph tensors
# into dense batched format.


# ============================================================
# GRAPH POOLING
# ============================================================

# graph_pooled =
# masked_mean(
#     graph_dense,
#     graph_mask
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Creates global graph representation.


# ------------------------------------------------------------
# IMPORTANT
# ------------------------------------------------------------

# Masked pooling ignores:
# padding nodes.


# ============================================================
# SEQUENCE BRANCH
# ============================================================

# seq_nodes =
# self.sequence_projection(data.x)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Projects input embeddings.


# ============================================================
# SEQUENCE DENSE BATCH
# ============================================================

# seq_dense, seq_mask =
# to_dense_batch_from_graph(
#     seq_nodes,
#     data.batch
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Creates dense sequence tensors.


# ============================================================
# CNN PROCESSING
# ============================================================

# seq_dense =
# self.sequence_cnn(seq_dense)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Extracts sequence motifs.


# ============================================================
# SEQUENCE POOLING
# ============================================================

# seq_pooled =
# masked_mean(
#     seq_dense,
#     seq_mask
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Creates fixed-size sequence representation.


# ============================================================
# FINAL OUTPUT
# ============================================================

# return (
#     PaddedBatch(...),
#     PaddedBatch(...)
# )


# ------------------------------------------------------------
# RETURNS
# ------------------------------------------------------------

# 1. Graph representation
# 2. Sequence representation


# ============================================================
# BIGGEST STRENGTHS OF THIS ENCODER
# ============================================================

# 1. Multimodal design
# 2. GAT graph learning
# 3. CNN sequence refinement
# 4. LayerNorm stabilization
# 5. Proper masking
# 6. Strong fusion preparation


# ============================================================
# WHY THIS ARCHITECTURE IS GOOD
# ============================================================

# Even with weak atom features,
# you achieved:

# PCC ≈ 0.72


# ------------------------------------------------------------
# THIS IS IMPORTANT
# ------------------------------------------------------------

# It proves:
# the encoder structure itself works.


# ============================================================
# CURRENT BIGGEST LIMITATION
# ============================================================

# Repeated ChemBERTa embeddings
# across all atom nodes.


# ------------------------------------------------------------
# THIS WEAKENS
# ------------------------------------------------------------

# 1. graph attention
# 2. chemistry understanding
# 3. atom differentiation
# 4. interaction learning


# ============================================================
# MOST IMPORTANT FUTURE IMPROVEMENT
# ============================================================

# Replace repeated embeddings with:

# REAL atom-level features.


# ------------------------------------------------------------
# EXAMPLE
# ------------------------------------------------------------

# [
#  atomic_number,
#  degree,
#  aromaticity,
#  hybridization,
#  formal_charge
# ]


# ============================================================
# EXPECTED IMPACT
# ============================================================

# This single improvement could
# significantly improve:

# - PCC
# - SCC
# - RMSE


# ============================================================
# OVERALL ASSESSMENT
# ============================================================

# Encoder Architecture:
# Strong

# Fusion Preparation:
# Very Good

# Graph Design:
# Good

# Main Weakness:
# Input node representations


# ============================================================
# END OF DOCUMENT
# ============================================================