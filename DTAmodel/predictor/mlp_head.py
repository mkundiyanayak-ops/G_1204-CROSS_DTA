from __future__ import annotations

import torch
from torch import nn


class AffinityPredictor(nn.Module):

    def __init__(self, hidden_dim: int, dropout: float):
        super().__init__()

        input_dim = hidden_dim * 4

        self.head = nn.Sequential(

            nn.LayerNorm(input_dim),

            nn.Linear(input_dim, hidden_dim * 2),

            nn.GELU(),

            nn.Dropout(dropout),

            nn.LayerNorm(hidden_dim * 2),

            nn.Linear(hidden_dim * 2, hidden_dim),

            nn.GELU(),

            nn.Dropout(dropout),

            nn.LayerNorm(hidden_dim),

            nn.Linear(hidden_dim, 1)
        )

    def forward(
        self,
        drug_graph: torch.Tensor,
        drug_seq: torch.Tensor,
        protein_graph: torch.Tensor,
        protein_seq: torch.Tensor,
    ) -> torch.Tensor:

        x = torch.cat([
            drug_graph,
            drug_seq,
            protein_graph,
            protein_seq
        ], dim=-1)

        return self.head(x).squeeze(-1)
    
    
    
#     predictor.py / mlp_head.py — Detailed Explanation

# ============================================================
# PURPOSE OF THIS FILE
# ============================================================

# This file defines the FINAL prediction head
# of the Drug-Target Affinity (DTA) model.

# Its job is to:

# 1. Combine fused representations
# 2. Learn nonlinear interactions
# 3. Predict affinity score

# This is the FINAL regression stage
# of the architecture.


# ============================================================
# COMPLETE PREDICTION PIPELINE
# ============================================================

# Drug Graph Representation
#             +
# Drug Sequence Representation
#             +
# Protein Graph Representation
#             +
# Protein Sequence Representation
#             |
#             v
#       Concatenation
#             |
#             v
#        LayerNorm
#             |
#             v
#         Linear Layer
#             |
#             v
#             GELU
#             |
#             v
#           Dropout
#             |
#             v
#        LayerNorm
#             |
#             v
#         Linear Layer
#             |
#             v
#             GELU
#             |
#             v
#           Dropout
#             |
#             v
#        LayerNorm
#             |
#             v
#         Output Layer
#             |
#             v
#       Affinity Score


# ============================================================
# IMPORTS
# ============================================================

# from __future__ import annotations

# import torch
# from torch import nn


# ------------------------------------------------------------
# WHY THESE IMPORTS?
# ------------------------------------------------------------

# torch
# - tensor operations

# nn
# - neural network layers

# annotations
# - cleaner type hint support


# ============================================================
# MODEL CLASS
# ============================================================

# class AffinityPredictor(nn.Module):


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Defines final regression network
# for affinity prediction.


# ============================================================
# INITIALIZATION
# ============================================================

# def __init__(
#     self,
#     hidden_dim: int,
#     dropout: float
# ):


# ------------------------------------------------------------
# PARAMETERS
# ------------------------------------------------------------

# hidden_dim
# - size of hidden feature vectors

# dropout
# - regularization probability


# ============================================================
# INPUT DIMENSION
# ============================================================

# input_dim = hidden_dim * 4


# ------------------------------------------------------------
# WHY MULTIPLY BY 4?
# ------------------------------------------------------------

# Because predictor receives:

# 1. drug_graph
# 2. drug_seq
# 3. protein_graph
# 4. protein_seq

# Each has:
# hidden_dim features.

# Total:

# hidden_dim × 4


# ------------------------------------------------------------
# EXAMPLE
# ------------------------------------------------------------

# If:

# hidden_dim = 128

# Then:

# input_dim = 512


# ============================================================
# PREDICTION HEAD
# ============================================================

# self.head = nn.Sequential(


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Defines multi-layer regression network.


# ============================================================
# FIRST LAYERNORM
# ============================================================

# nn.LayerNorm(input_dim)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Normalizes input features.


# ------------------------------------------------------------
# WHY IMPORTANT?
# ------------------------------------------------------------

# Helps:
# - stabilize activations
# - improve gradient flow
# - reduce feature explosion


# ------------------------------------------------------------
# THIS WAS A HIGH-IMPACT IMPROVEMENT
# ------------------------------------------------------------

# LayerNorm significantly improved:
# - training stability
# - PCC consistency


# ============================================================
# FIRST LINEAR LAYER
# ============================================================

# nn.Linear(
#     input_dim,
#     hidden_dim * 2
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Projects fused features into
# smaller hidden representation.


# ------------------------------------------------------------
# EXAMPLE
# ------------------------------------------------------------

# 512 → 256


# ============================================================
# GELU ACTIVATION
# ============================================================

# nn.GELU()


# ------------------------------------------------------------
# WHAT IS GELU?
# ------------------------------------------------------------

# Gaussian Error Linear Unit.


# ------------------------------------------------------------
# WHY BETTER THAN RELU?
# ------------------------------------------------------------

# Transformer systems generally
# perform better with GELU.

# Advantages:
# - smoother gradients
# - softer activations
# - better representation learning


# ------------------------------------------------------------
# VERY IMPORTANT
# ------------------------------------------------------------

# Switching from ReLU → GELU
# was one of your best upgrades.


# ============================================================
# DROPOUT
# ============================================================

# nn.Dropout(dropout)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Regularization.

# Prevents:
# - overfitting
# - memorization


# ------------------------------------------------------------
# HOW IT WORKS
# ------------------------------------------------------------

# Randomly disables neurons
# during training.


# ============================================================
# SECOND LAYERNORM
# ============================================================

# nn.LayerNorm(hidden_dim * 2)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Further stabilizes hidden features.


# ------------------------------------------------------------
# WHY MULTIPLE LAYERNORMS?
# ------------------------------------------------------------

# Deep regression heads can:
# - accumulate unstable activations

# LayerNorm keeps representations stable.


# ============================================================
# SECOND LINEAR LAYER
# ============================================================

# nn.Linear(
#     hidden_dim * 2,
#     hidden_dim
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Further compresses features.

# Example:

# 256 → 128


# ============================================================
# SECOND GELU
# ============================================================

# nn.GELU()


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Adds nonlinear learning capability.


# ============================================================
# SECOND DROPOUT
# ============================================================

# nn.Dropout(dropout)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Additional regularization.


# ============================================================
# FINAL LAYERNORM
# ============================================================

# nn.LayerNorm(hidden_dim)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Stabilizes final hidden representation
# before output prediction.


# ============================================================
# FINAL OUTPUT LAYER
# ============================================================

# nn.Linear(hidden_dim, 1)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Produces ONE scalar value:

# predicted affinity score.


# ------------------------------------------------------------
# OUTPUT
# ------------------------------------------------------------

# Example:

# 7.23

# Meaning:
# predicted binding affinity.


# ============================================================
# FORWARD FUNCTION
# ============================================================

# def forward(...):


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Defines prediction flow.


# ============================================================
# INPUTS
# ============================================================

# drug_graph: torch.Tensor

# drug_seq: torch.Tensor

# protein_graph: torch.Tensor

# protein_seq: torch.Tensor


# ------------------------------------------------------------
# EXPLANATION
# ------------------------------------------------------------

# These are pooled representations
# from the fusion module.


# ============================================================
# FEATURE CONCATENATION
# ============================================================

# x = torch.cat([
#     drug_graph,
#     drug_seq,
#     protein_graph,
#     protein_seq
# ], dim=-1)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Combines all modalities into
# single feature vector.


# ------------------------------------------------------------
# WHY THIS IS IMPORTANT?
# ------------------------------------------------------------

# This enables the model to learn:

# drug ↔ protein interactions

# using:
# - graph information
# - sequence information


# ------------------------------------------------------------
# THIS IS A STRONG DESIGN CHOICE
# ------------------------------------------------------------

# Many DTA models use only:
# - graph
# OR
# - sequence

# Your model uses BOTH.


# ============================================================
# FINAL PREDICTION
# ============================================================

# return self.head(x).squeeze(-1)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Runs regression head and returns:

# final affinity score.


# ------------------------------------------------------------
# WHY squeeze(-1)?
# ------------------------------------------------------------

# Removes unnecessary dimension.

# Example:

# [batch_size, 1]

# becomes:

# [batch_size]


# ============================================================
# MAJOR STRENGTHS OF THIS HEAD
# ============================================================

# 1. LayerNorm stabilization
# 2. GELU activations
# 3. Smooth regression flow
# 4. Good feature compression
# 5. Proper multimodal fusion
# 6. Transformer-friendly design


# ============================================================
# WHY THIS VERSION WORKED BETTER
# ============================================================

# Compared to older version:

# Old:
# - ReLU
# - weaker normalization
# - rougher optimization

# New:
# - GELU
# - LayerNorm
# - smoother gradients

# This improved:
# - stability
# - PCC
# - convergence quality


# ============================================================
# IMPORTANT PROJECT INSIGHT
# ============================================================

# This predictor head is now GOOD.

# It is NOT your main bottleneck anymore.


# ============================================================
# CURRENT BIGGEST BOTTLENECK
# ============================================================

# The main limitation still comes from:

# weak graph node representations.


# ------------------------------------------------------------
# SPECIFIC ISSUE
# ------------------------------------------------------------

# Same ChemBERTa embedding repeated
# across all atom nodes.

# This weakens:
# - graph attention
# - chemistry understanding
# - local interaction modeling


# ============================================================
# MOST IMPORTANT FUTURE IMPROVEMENT
# ============================================================

# Keep THIS predictor SAME.

# Instead improve:
# - atom node features
# - edge features
# - sequence embeddings


# ============================================================
# EXPECTED IMPACT
# ============================================================

# With better representations,
# this predictor architecture is strong enough
# to support significantly higher PCC.


# ============================================================
# OVERALL ASSESSMENT
# ============================================================

# Predictor Design:
# Strong

# Optimization Stability:
# Very Good

# Regression Head Quality:
# Research-Level Baseline

# Current Limitation:
# Input representations


# ============================================================
# END OF DOCUMENT
# ============================================================