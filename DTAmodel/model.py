from __future__ import annotations

import torch
from torch import nn

from .encoder import DrugFeatureExtractor, ProteinFeatureExtractor
from .fusion import CrossAttentionFusion
from .predictor import AffinityPredictor
from .utils import masked_mean


class DTAModel(nn.Module):
    def __init__(
        self,
        drug_input_dim: int = 768,
        target_input_dim: int = 480,
        hidden_dim: int = 128,
        gat_hidden_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.drug_encoder = DrugFeatureExtractor(
            input_dim=drug_input_dim,
            hidden_dim=hidden_dim,
            gat_hidden_dim=gat_hidden_dim,
            dropout=dropout,
        )
        self.protein_encoder = ProteinFeatureExtractor(
            input_dim=target_input_dim,
            hidden_dim=hidden_dim,
            gat_hidden_dim=gat_hidden_dim,
            dropout=dropout,
        )
        self.cross_fusion = CrossAttentionFusion(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.predictor = AffinityPredictor(hidden_dim, dropout)

    def forward(self, drug_batch, target_batch):
        drug_graph, drug_seq = self.drug_encoder(drug_batch)
        protein_graph, protein_seq = self.protein_encoder(target_batch)

        encoded_layers, _, lengths = self.cross_fusion(
            hidden_states=[
                drug_seq.nodes,
                drug_graph.nodes,
                protein_seq.nodes,
                protein_graph.nodes,
            ],
            attention_mask=[
                drug_seq.mask,
                drug_graph.mask,
                protein_seq.mask,
                protein_graph.mask,
            ],
        )
        fused_drug, fused_protein = encoded_layers[-1]
        drug_seq_len, drug_graph_len, protein_seq_len, protein_graph_len = lengths

        fused_drug_seq = masked_mean(fused_drug[:, :drug_seq_len], drug_seq.mask)
        fused_drug_graph = masked_mean(
            fused_drug[:, drug_seq_len : drug_seq_len + drug_graph_len],
            drug_graph.mask,
        )
        fused_protein_seq = masked_mean(fused_protein[:, :protein_seq_len], protein_seq.mask)
        fused_protein_graph = masked_mean(
            fused_protein[:, protein_seq_len : protein_seq_len + protein_graph_len],
            protein_graph.mask,
        )

        return self.predictor(
            fused_drug_graph,
            fused_drug_seq,
            fused_protein_graph,
            fused_protein_seq,
        )



# dta_model.py — Detailed Explanation

# ============================================================
# PURPOSE OF THIS FILE
# ============================================================

# This file defines the COMPLETE
# Drug-Target Affinity (DTA) model.

# It combines:

# 1. Drug encoder
# 2. Protein encoder
# 3. Cross-attention fusion
# 4. Affinity prediction head

# This is the CORE architecture
# of the entire project.


# ============================================================
# COMPLETE MODEL PIPELINE
# ============================================================

# Drug Graph + Drug Sequence
#             |
#             v
#      Drug Encoder
#             |
#             v
#  Drug Graph Features
#  Drug Sequence Features
#             |
#             +-------------------+
#                                 |
#                                 v
# Protein Graph + Protein Sequence
#             |
#             v
#     Protein Encoder
#             |
#             v
# Protein Graph Features
# Protein Sequence Features
#             |
#             +-------------------+
#                                 |
#                                 v
#                      Cross Attention Fusion
#                                 |
#                                 v
#                   Fused Drug/Protein Features
#                                 |
#                                 v
#                      Global Mean Pooling
#                                 |
#                                 v
#                        Affinity Predictor
#                                 |
#                                 v
#                     Final Affinity Score


# ============================================================
# IMPORTS
# ============================================================

# from __future__ import annotations

# import torch
# from torch import nn

# from .encoder import DrugFeatureExtractor
# from .encoder import ProteinFeatureExtractor

# from .fusion import CrossAttentionFusion

# from .predictor import AffinityPredictor

# from .utils import masked_mean


# ------------------------------------------------------------
# WHY THESE MODULES?
# ------------------------------------------------------------

# torch
# - deep learning framework

# nn
# - neural network layers

# DrugFeatureExtractor
# - drug graph/sequence encoder

# ProteinFeatureExtractor
# - protein graph/sequence encoder

# CrossAttentionFusion
# - interaction learning

# AffinityPredictor
# - regression head

# masked_mean
# - masked pooling operation


# ============================================================
# MODEL CLASS
# ============================================================

# class DTAModel(nn.Module):


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Defines the complete DTA architecture.


# ============================================================
# MODEL INITIALIZATION
# ============================================================

# def __init__(...):


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Creates all major submodules.


# ============================================================
# INPUT DIMENSIONS
# ============================================================

# drug_input_dim: int = 768

# target_input_dim: int = 480


# ------------------------------------------------------------
# EXPLANATION
# ------------------------------------------------------------

# 768
# - ChemBERTa embedding dimension

# 480
# - ESM-2 embedding dimension


# ============================================================
# HIDDEN DIMENSIONS
# ============================================================

# hidden_dim: int = 128

# gat_hidden_dim: int = 256


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# hidden_dim
# - fusion representation size

# gat_hidden_dim
# - graph encoder size


# ------------------------------------------------------------
# IMPORTANT
# ------------------------------------------------------------

# These dimensions control:
# - model capacity
# - representation power
# - memory usage


# ============================================================
# TRANSFORMER SETTINGS
# ============================================================

# num_layers: int = 2

# num_heads: int = 4


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Controls:
# - cross attention depth
# - attention complexity


# ------------------------------------------------------------
# INTERPRETATION
# ------------------------------------------------------------

# num_layers
# - number of transformer blocks

# num_heads
# - parallel attention heads


# ============================================================
# DROPOUT
# ============================================================

# dropout: float = 0.1


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Regularization.

# Prevents:
# - overfitting
# - feature co-adaptation


# ============================================================
# DRUG ENCODER
# ============================================================

# self.drug_encoder = DrugFeatureExtractor(
#     input_dim=drug_input_dim,
#     hidden_dim=hidden_dim,
#     gat_hidden_dim=gat_hidden_dim,
#     dropout=dropout,
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Encodes drug information.


# ------------------------------------------------------------
# INPUTS
# ------------------------------------------------------------

# 1. Drug graph
# 2. Drug sequence features


# ------------------------------------------------------------
# OUTPUTS
# ------------------------------------------------------------

# 1. Drug graph representation
# 2. Drug sequence representation


# ============================================================
# PROTEIN ENCODER
# ============================================================

# self.protein_encoder = ProteinFeatureExtractor(
#     input_dim=target_input_dim,
#     hidden_dim=hidden_dim,
#     gat_hidden_dim=gat_hidden_dim,
#     dropout=dropout,
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Encodes protein information.


# ------------------------------------------------------------
# INPUTS
# ------------------------------------------------------------

# 1. Protein graph
# 2. Protein sequence features


# ------------------------------------------------------------
# OUTPUTS
# ------------------------------------------------------------

# 1. Protein graph representation
# 2. Protein sequence representation


# ============================================================
# CROSS ATTENTION FUSION
# ============================================================

# self.cross_fusion = CrossAttentionFusion(
#     hidden_dim=hidden_dim,
#     num_layers=num_layers,
#     num_heads=num_heads,
#     dropout=dropout,
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Learns interactions between:
# - drug
# - protein

# This is the CORE innovation
# of your architecture.


# ------------------------------------------------------------
# WHY IMPORTANT?
# ------------------------------------------------------------

# Drug-target affinity depends on:
# cross-molecular interactions.

# Cross attention helps learn:
# - binding relationships
# - interaction patterns
# - multimodal fusion


# ============================================================
# PREDICTION HEAD
# ============================================================

# self.predictor = AffinityPredictor(
#     hidden_dim,
#     dropout
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Converts fused representations
# into affinity score.


# ============================================================
# FORWARD PASS
# ============================================================

# def forward(self, drug_batch, target_batch):


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Defines complete data flow
# through model.


# ============================================================
# DRUG ENCODING
# ============================================================

# drug_graph, drug_seq = self.drug_encoder(
#     drug_batch
# )


# ------------------------------------------------------------
# OUTPUTS
# ------------------------------------------------------------

# drug_graph
# - graph representation

# drug_seq
# - sequence representation


# ============================================================
# PROTEIN ENCODING
# ============================================================

# protein_graph, protein_seq = (
#     self.protein_encoder(target_batch)
# )


# ------------------------------------------------------------
# OUTPUTS
# ------------------------------------------------------------

# protein_graph
# - graph representation

# protein_seq
# - sequence representation


# ============================================================
# CROSS ATTENTION INPUTS
# ============================================================

# encoded_layers, _, lengths = (
#     self.cross_fusion(
#         hidden_states=[
#             drug_seq.nodes,
#             drug_graph.nodes,
#             protein_seq.nodes,
#             protein_graph.nodes,
#         ],

#         attention_mask=[
#             drug_seq.mask,
#             drug_graph.mask,
#             protein_seq.mask,
#             protein_graph.mask,
#         ],
#     )
# )


# ------------------------------------------------------------
# IMPORTANT
# ------------------------------------------------------------

# This is the MOST important part
# of your architecture.


# ============================================================
# WHAT IS HAPPENING HERE?
# ============================================================

# Four modalities are fused:

# 1. Drug sequence
# 2. Drug graph
# 3. Protein sequence
# 4. Protein graph


# ------------------------------------------------------------
# WHY THIS IS POWERFUL
# ------------------------------------------------------------

# Most student DTA models use:
# - only graph
# OR
# - only sequence

# Your model uses BOTH.

# This is a strong multimodal design.


# ============================================================
# ATTENTION MASKS
# ============================================================

# attention_mask=[
#     drug_seq.mask,
#     drug_graph.mask,
#     protein_seq.mask,
#     protein_graph.mask,
# ]


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Prevents attention from:
# - padded nodes
# - invalid positions


# ============================================================
# ENCODED OUTPUT
# ============================================================

# fused_drug, fused_protein = (
#     encoded_layers[-1]
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Gets final transformer outputs.


# ============================================================
# SEQUENCE LENGTHS
# ============================================================

# drug_seq_len,
# drug_graph_len,
# protein_seq_len,
# protein_graph_len = lengths


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Tracks:
# how much of fused tensor belongs
# to each modality.


# ============================================================
# MASKED MEAN POOLING
# ============================================================

# fused_drug_seq = masked_mean(
#     fused_drug[:, :drug_seq_len],
#     drug_seq.mask
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Converts variable-length sequence
# into fixed-size vector.


# ------------------------------------------------------------
# WHY MASKING?
# ------------------------------------------------------------

# Prevents padded values from
# affecting averages.


# ============================================================
# GRAPH POOLING
# ============================================================

# fused_drug_graph = masked_mean(
#     fused_drug[
#         :,
#         drug_seq_len :
#         drug_seq_len + drug_graph_len
#     ],
#     drug_graph.mask,
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Aggregates graph node features.


# ============================================================
# PROTEIN POOLING
# ============================================================

# fused_protein_seq = masked_mean(
#     fused_protein[:, :protein_seq_len],
#     protein_seq.mask
# )

# fused_protein_graph = masked_mean(
#     fused_protein[
#         :,
#         protein_seq_len :
#         protein_seq_len + protein_graph_len
#     ],
#     protein_graph.mask,
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Creates final pooled protein
# representations.


# ============================================================
# FINAL PREDICTION
# ============================================================

# return self.predictor(
#     fused_drug_graph,
#     fused_drug_seq,
#     fused_protein_graph,
#     fused_protein_seq,
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Combines:
# - drug graph
# - drug sequence
# - protein graph
# - protein sequence

# into final affinity score.


# ============================================================
# BIGGEST STRENGTH OF THIS ARCHITECTURE
# ============================================================

# The strongest part is:

# CrossAttentionFusion


# Because:
# the model learns relationships between:

# drug representations
# AND
# protein representations.


# ------------------------------------------------------------
# THIS IS RESEARCH-LEVEL THINKING
# ------------------------------------------------------------

# Your architecture design is
# much stronger than typical
# student DTA systems.


# ============================================================
# MOST IMPORTANT PROJECT INSIGHT
# ============================================================

# You achieved:

# PCC ≈ 0.72

# despite:
# - weak atom features
# - repeated embeddings
# - binary contact maps

# This strongly suggests:

# your fusion architecture works well.


# ============================================================
# CURRENT BIGGEST BOTTLENECK
# ============================================================

# NOT the architecture.

# The bottleneck is:

# weak graph node representations.


# ------------------------------------------------------------
# SPECIFIC ISSUE
# ------------------------------------------------------------

# Same ChemBERTa embedding repeated
# for every atom node.

# This weakens:
# - graph attention
# - chemistry understanding
# - local interaction learning


# ============================================================
# HIGHEST IMPACT FUTURE IMPROVEMENT
# ============================================================

# Keep this architecture SAME.

# ONLY improve:
# - atom features
# - edge features
# - sequence representations

# This could significantly improve:
# - PCC
# - SCC
# - affinity precision


# ============================================================
# OVERALL ASSESSMENT
# ============================================================

# Architecture Quality:
# Very Strong

# Engineering Structure:
# Very Good

# Fusion Design:
# Excellent

# Main Weakness:
# Representation construction


# ============================================================
# END OF DOCUMENT
# ============================================================