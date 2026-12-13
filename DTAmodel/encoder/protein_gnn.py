from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import GATConv

from ..utils import PaddedBatch, masked_mean, to_dense_batch_from_graph
from .sequence_cnn import MultiKernelSequenceCNN


class ProteinFeatureExtractor(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        gat_hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.pretrained_projection = nn.Linear(input_dim, hidden_dim)
        self.sequence_projection = nn.Linear(input_dim, hidden_dim)
        self.sequence_cnn = MultiKernelSequenceCNN(hidden_dim, hidden_dim, dropout)
        self.graph_encoder = nn.ModuleList(
            [
                GATConv(input_dim, gat_hidden_dim, heads=4, dropout=dropout, concat=False),
                GATConv(gat_hidden_dim, gat_hidden_dim, heads=4, dropout=dropout, concat=False),
                GATConv(gat_hidden_dim, hidden_dim, heads=1, dropout=dropout, concat=False),
            ]
        )
        self.graph_projection = nn.Linear(hidden_dim, hidden_dim)
        self.graph_norm = nn.LayerNorm(hidden_dim)
        self.sequence_norm = nn.LayerNorm(hidden_dim)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, data) -> tuple[PaddedBatch, PaddedBatch]:
        graph_nodes = data.x
        for layer in self.graph_encoder:
            graph_nodes = self.activation(layer(graph_nodes, data.edge_index))
        graph_nodes = self.graph_norm(self.graph_projection(graph_nodes))
        graph_dense, graph_mask = to_dense_batch_from_graph(graph_nodes, data.batch)
        graph_pooled = masked_mean(graph_dense, graph_mask)

        pretrained_nodes = self.activation(self.pretrained_projection(data.x))
        sequence_seed = self.sequence_projection(data.x)
        seq_nodes = self.sequence_norm((pretrained_nodes + sequence_seed) / 2.0)
        seq_dense, seq_mask = to_dense_batch_from_graph(seq_nodes, data.batch)
        seq_dense = self.sequence_cnn(self.dropout(seq_dense))
        seq_pooled = masked_mean(seq_dense, seq_mask)

        return (
            PaddedBatch(nodes=graph_dense, mask=graph_mask, pooled=graph_pooled),
            PaddedBatch(nodes=seq_dense, mask=seq_mask, pooled=seq_pooled),
        )

# protein_encoder.py — ProteinFeatureExtractor Detailed Explanation

# ============================================================
# PURPOSE OF THIS FILE
# ============================================================

# This file defines the PROTEIN ENCODER
# for the Drug-Target Affinity (DTA) model.

# It extracts TWO protein representations:

# 1. Graph-based protein features
# 2. Sequence-based protein features

# The encoder combines:

# - Graph Attention Networks (GAT)
# - CNN sequence modeling
# - ESM protein embeddings

# This is a MULTIMODAL protein encoder.


# ============================================================
# COMPLETE PIPELINE
# ============================================================

# Protein Residue Embeddings
#             |
#             +-----------------------------+
#             |                             |
#             v                             v
#       Graph Branch                 Sequence Branch
#             |                             |
#             v                             v
#         GAT Layers              Projection Layers
#             |                             |
#             v                             v
#     Graph Representations         CNN Processing
#             |                             |
#             v                             v
#        Dense Graph Batch         Dense Sequence Batch
#             |                             |
#             v                             v
#         Mean Pooling               Mean Pooling
#             |                             |
#             +-------------+---------------+
#                           |
#                           v
#              Final Protein Representations


# ============================================================
# OVERALL DESIGN IDEA
# ============================================================

# This encoder learns BOTH:

# 1. Structural relationships
# 2. Sequential biological patterns

# from proteins.


# ------------------------------------------------------------
# WHY THIS IS GOOD
# ------------------------------------------------------------

# Graph branch:
# - residue contact structure
# - spatial relationships

# Sequence branch:
# - amino acid patterns
# - biological motifs

# This is stronger than:
# single-modality protein models.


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
# - structured batch container

# masked_mean
# - masked pooling

# to_dense_batch_from_graph
# - sparse → dense batching

# MultiKernelSequenceCNN
# - sequence motif extraction


# ============================================================
# MODEL CLASS
# ============================================================

# class ProteinFeatureExtractor(nn.Module)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Encodes proteins into:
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
# - ESM embedding size

# hidden_dim
# - final feature size

# gat_hidden_dim
# - GAT intermediate size

# dropout
# - regularization


# ============================================================
# PRETRAINED PROJECTION
# ============================================================

# self.pretrained_projection =
# nn.Linear(input_dim, hidden_dim)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Projects pretrained ESM embeddings
# into hidden dimension.


# ------------------------------------------------------------
# WHY IMPORTANT?
# ------------------------------------------------------------

# ESM embeddings are high-dimensional.

# Projection:
# - compresses features
# - aligns dimensions
# - improves fusion compatibility


# ============================================================
# SEQUENCE PROJECTION
# ============================================================

# self.sequence_projection =
# nn.Linear(input_dim, hidden_dim)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Creates additional learnable
# sequence representation.


# ------------------------------------------------------------
# IMPORTANT
# ------------------------------------------------------------

# This gives the model:
# more flexibility than using
# raw ESM features alone.


# ============================================================
# SEQUENCE CNN
# ============================================================

# self.sequence_cnn =
# MultiKernelSequenceCNN(
#     hidden_dim,
#     hidden_dim,
#     dropout
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Learns local biological motifs.


# ------------------------------------------------------------
# EXAMPLES
# ------------------------------------------------------------

# CNN can learn:
# - binding motifs
# - conserved regions
# - amino acid patterns


# ------------------------------------------------------------
# THIS IS A STRONG DESIGN
# ------------------------------------------------------------

# Transformers + CNNs
# often work well together.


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

# First protein graph attention layer.


# ------------------------------------------------------------
# WHAT DOES IT LEARN?
# ------------------------------------------------------------

# Residues attend to:
# neighbor residues.


# ------------------------------------------------------------
# EXAMPLE
# ------------------------------------------------------------

# Residue i learns from:
# - nearby contacting residues
# - structural neighborhood


# ============================================================
# MULTI-HEAD ATTENTION
# ============================================================

# heads=4


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Learns multiple structural patterns.


# ------------------------------------------------------------
# EXAMPLE
# ------------------------------------------------------------

# One head:
# secondary structure

# Another:
# long-range contacts

# Another:
# binding site importance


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

# Deeper structural interaction learning.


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
# final hidden dimension.


# ============================================================
# GRAPH PROJECTION
# ============================================================

# self.graph_projection =
# nn.Linear(hidden_dim, hidden_dim)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Refines graph representation.


# ------------------------------------------------------------
# IMPORTANT
# ------------------------------------------------------------

# Adds extra learnable transformation
# after GAT processing.


# ============================================================
# GRAPH NORMALIZATION
# ============================================================

# self.graph_norm =
# nn.LayerNorm(hidden_dim)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Stabilizes graph activations.


# ============================================================
# SEQUENCE NORMALIZATION
# ============================================================

# self.sequence_norm =
# nn.LayerNorm(hidden_dim)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Stabilizes sequence features.


# ------------------------------------------------------------
# VERY IMPORTANT
# ------------------------------------------------------------

# LayerNorm was one of your
# highest-impact improvements.


# ============================================================
# ACTIVATION
# ============================================================

# self.activation = nn.ReLU()


# ------------------------------------------------------------
# IMPORTANT IMPROVEMENT
# ------------------------------------------------------------

# Replace:

# nn.ReLU()

# with:

# nn.GELU()


# ------------------------------------------------------------
# WHY?
# ------------------------------------------------------------

# Your architecture is transformer-heavy.

# GELU usually works better with:
# - attention systems
# - transformers
# - pretrained embeddings


# ------------------------------------------------------------
# THIS CAN HELP PCC
# ------------------------------------------------------------

# Small but meaningful improvement.


# ============================================================
# DROPOUT
# ============================================================

# self.dropout = nn.Dropout(dropout)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Regularization.


# ============================================================
# FORWARD FUNCTION
# ============================================================

# def forward(self, data)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Defines protein encoding pipeline.


# ============================================================
# GRAPH INPUT
# ============================================================

# graph_nodes = data.x


# ------------------------------------------------------------
# IMPORTANT
# ------------------------------------------------------------

# Unlike drug graphs,
# THIS representation is GOOD.


# ------------------------------------------------------------
# WHY?
# ------------------------------------------------------------

# Each residue has:
# its OWN ESM embedding.


# ------------------------------------------------------------
# THIS IS A HUGE ADVANTAGE
# ------------------------------------------------------------

# Protein graph learning is much stronger
# than your current drug graph learning.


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

# Residues exchange structural information.


# ============================================================
# GRAPH NORMALIZATION + PROJECTION
# ============================================================

# graph_nodes = self.graph_norm(
#     self.graph_projection(graph_nodes)
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Refines and stabilizes graph features.


# ============================================================
# DENSE GRAPH BATCH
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
# into dense batch format.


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

# Creates global protein graph vector.


# ============================================================
# PRETRAINED FEATURES
# ============================================================

# pretrained_nodes =
# self.activation(
#     self.pretrained_projection(data.x)
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Transforms pretrained ESM embeddings.


# ============================================================
# LEARNABLE SEQUENCE FEATURES
# ============================================================

# sequence_seed =
# self.sequence_projection(data.x)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Creates trainable sequence representation.


# ============================================================
# FEATURE FUSION
# ============================================================

# seq_nodes = self.sequence_norm(
#     (pretrained_nodes + sequence_seed) / 2.0
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Combines:
# - pretrained information
# - learnable information


# ------------------------------------------------------------
# THIS IS A SMART DESIGN
# ------------------------------------------------------------

# You preserve:
# - pretrained biological knowledge

# while allowing:
# - task-specific adaptation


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
# self.sequence_cnn(
#     self.dropout(seq_dense)
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Extracts biological sequence motifs.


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

# Creates fixed-size sequence vector.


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

# 1. Strong residue embeddings
# 2. Multimodal design
# 3. Structural graph learning
# 4. CNN biological motif extraction
# 5. LayerNorm stabilization
# 6. Good fusion preparation


# ============================================================
# WHY THIS ENCODER IS STRONG
# ============================================================

# Unlike your drug encoder,
# protein node representations are GOOD.


# ------------------------------------------------------------
# WHY?
# ------------------------------------------------------------

# Each residue gets:
# its OWN ESM embedding.


# ------------------------------------------------------------
# RESULT
# ------------------------------------------------------------

# GAT can genuinely learn:
# - residue interactions
# - structural importance
# - biological patterns


# ============================================================
# CURRENT PROJECT BOTTLENECK
# ============================================================

# NOT this encoder.

# This encoder is already GOOD.


# ============================================================
# MAIN LIMITATION
# ============================================================

# The bottleneck is:
# drug graph representations.


# ------------------------------------------------------------
# SPECIFIC ISSUE
# ------------------------------------------------------------

# Same ChemBERTa embedding repeated
# across all drug atoms.


# ============================================================
# WHY THIS CREATES IMBALANCE
# ============================================================

# Protein branch:
# strong node diversity

# Drug branch:
# weak node diversity


# ------------------------------------------------------------
# RESULT
# ------------------------------------------------------------

# Protein learning becomes stronger
# than drug learning.


# ============================================================
# MOST IMPORTANT FUTURE IMPROVEMENT
# ============================================================

# Improve ONLY the drug graph features.

# Keep this protein encoder mostly SAME.


# ============================================================
# EXPECTED IMPACT
# ============================================================

# With stronger drug atom features,
# this protein encoder can support
# significantly better interaction learning.


# ============================================================
# OVERALL ASSESSMENT
# ============================================================

# Protein Encoder Quality:
# Strong

# Biological Representation:
# Very Good

# Structural Learning:
# Good

# Main Limitation:
# Drug-side representations


# ============================================================
# END OF DOCUMENT
# ============================================================