from __future__ import annotations

from torch import nn

from .cross_attention import CrossAttentionFusion
from .transformer_block import FeedForwardBlock


class CrossTransformerBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.drug_norm1 = nn.LayerNorm(hidden_dim)
        self.drug_norm2 = nn.LayerNorm(hidden_dim)
        self.protein_norm1 = nn.LayerNorm(hidden_dim)
        self.protein_norm2 = nn.LayerNorm(hidden_dim)
        self.cross_attention = CrossAttentionFusion(hidden_dim, num_heads, dropout)
        self.drug_ffn = FeedForwardBlock(hidden_dim, dropout)
        self.protein_ffn = FeedForwardBlock(hidden_dim, dropout)

    def forward(self, drug_states, drug_mask, protein_states, protein_mask):
        drug_context, protein_context, attention = self.cross_attention(
            self.drug_norm1(drug_states),
            drug_mask,
            self.protein_norm1(protein_states),
            protein_mask,
        )
        drug_states = drug_states + drug_context
        protein_states = protein_states + protein_context
        drug_states = drug_states + self.drug_ffn(self.drug_norm2(drug_states))
        protein_states = protein_states + self.protein_ffn(self.protein_norm2(protein_states))
        return drug_states, protein_states, attention


# feedforward.py / FeedForwardBlock — Detailed Explanation

# ============================================================
# PURPOSE OF THIS FILE
# ============================================================

# This file defines the Feed Forward Network (FFN)
# used inside the transformer/cross-attention architecture.

# It performs:

# 1. Feature expansion
# 2. Nonlinear transformation
# 3. Feature compression
# 4. Regularization

# This block is a core component
# of transformer architectures.


# ============================================================
# COMPLETE PIPELINE
# ============================================================

# Input Features
#       |
#       v
# Linear Expansion
#       |
#       v
# GELU Activation
#       |
#       v
# Dropout
#       |
#       v
# Linear Compression
#       |
#       v
# Dropout
#       |
#       v
# Output Features


# ============================================================
# IMPORTS
# ============================================================

# from __future__ import annotations

# from torch import nn


# ------------------------------------------------------------
# WHY THESE IMPORTS?
# ------------------------------------------------------------

# nn
# - neural network layers

# annotations
# - cleaner type hints


# ============================================================
# MODEL CLASS
# ============================================================

# class FeedForwardBlock(nn.Module):


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Defines transformer feed-forward network.


# ------------------------------------------------------------
# IMPORTANT
# ------------------------------------------------------------

# This is the SAME concept used in:
# - Transformers
# - BERT
# - GPT
# - ViT
# - ESM
# - ChemBERTa


# ============================================================
# INITIALIZATION
# ============================================================

# def __init__(
#     self,
#     hidden_dim: int,
#     dropout: float
# ) -> None:


# ------------------------------------------------------------
# PARAMETERS
# ------------------------------------------------------------

# hidden_dim
# - transformer feature dimension

# dropout
# - regularization probability


# ============================================================
# SEQUENTIAL NETWORK
# ============================================================

# self.net = nn.Sequential(


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Defines stacked neural layers.


# ============================================================
# FIRST LINEAR LAYER
# ============================================================

# nn.Linear(
#     hidden_dim,
#     hidden_dim * 4
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Expands feature dimension.


# ------------------------------------------------------------
# EXAMPLE
# ------------------------------------------------------------

# If:

# hidden_dim = 128

# Then:

# 128 → 512


# ------------------------------------------------------------
# WHY EXPANSION?
# ------------------------------------------------------------

# Allows network to learn:
# - richer feature interactions
# - higher-capacity transformations


# ------------------------------------------------------------
# IMPORTANT
# ------------------------------------------------------------

# Transformer FFNs commonly use:
# 4× expansion ratio.

# Your implementation follows
# standard transformer design.


# ============================================================
# GELU ACTIVATION
# ============================================================

# nn.GELU()


# ------------------------------------------------------------
# WHAT IS GELU?
# ------------------------------------------------------------

# Gaussian Error Linear Unit.


# ------------------------------------------------------------
# WHY GELU?
# ------------------------------------------------------------

# Transformer architectures usually
# perform better with GELU than ReLU.


# ------------------------------------------------------------
# ADVANTAGES
# ------------------------------------------------------------

# 1. smoother gradients
# 2. softer activation transitions
# 3. better optimization
# 4. improved representation learning


# ------------------------------------------------------------
# VERY IMPORTANT
# ------------------------------------------------------------

# Using GELU was one of your
# best architecture improvements.


# ============================================================
# FIRST DROPOUT
# ============================================================

# nn.Dropout(dropout)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Regularization.

# Prevents:
# - overfitting
# - neuron co-adaptation


# ------------------------------------------------------------
# HOW IT WORKS
# ------------------------------------------------------------

# Randomly disables neurons
# during training.


# ============================================================
# SECOND LINEAR LAYER
# ============================================================

# nn.Linear(
#     hidden_dim * 4,
#     hidden_dim
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Compresses expanded representation
# back to original size.


# ------------------------------------------------------------
# EXAMPLE
# ------------------------------------------------------------

# 512 → 128


# ------------------------------------------------------------
# WHY COMPRESSION?
# ------------------------------------------------------------

# Keeps transformer dimensions consistent.


# ============================================================
# SECOND DROPOUT
# ============================================================

# nn.Dropout(dropout)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Additional regularization layer.


# ============================================================
# FORWARD FUNCTION
# ============================================================

# def forward(self, x):

#     return self.net(x)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Defines forward computation.


# ------------------------------------------------------------
# INPUT
# ------------------------------------------------------------

# x:
# Transformer hidden features.


# ------------------------------------------------------------
# OUTPUT
# ------------------------------------------------------------

# Transformed hidden features.


# ============================================================
# ROLE INSIDE TRANSFORMER
# ============================================================

# Transformer block usually contains:

# 1. Multi-head attention
# 2. FeedForwardBlock

# Your FeedForwardBlock is
# the second stage.


# ============================================================
# WHY FFN IS IMPORTANT
# ============================================================

# Attention learns:
# relationships between tokens.

# FeedForwardBlock learns:
# nonlinear feature transformations.


# ------------------------------------------------------------
# WITHOUT FFN
# ------------------------------------------------------------

# Transformer becomes much weaker.


# ============================================================
# YOUR IMPLEMENTATION QUALITY
# ============================================================

# Your FFN implementation is GOOD.


# ------------------------------------------------------------
# WHY?
# ------------------------------------------------------------

# Because it follows standard
# transformer design principles:

# 1. expansion layer
# 2. GELU activation
# 3. dropout
# 4. compression layer


# ============================================================
# COMPARISON TO STANDARD TRANSFORMERS
# ============================================================

# Your design is very similar to:

# BERT:
# Linear → GELU → Linear

# GPT:
# Linear → GELU → Linear

# ViT:
# Linear → GELU → Linear

# ESM:
# Linear → GELU → Linear


# ------------------------------------------------------------
# THIS IS A GOOD SIGN
# ------------------------------------------------------------

# Your transformer components are
# architecturally correct.


# ============================================================
# CURRENT BOTTLENECK?
# ============================================================

# NOT this block.

# This FeedForwardBlock is already solid.


# ============================================================
# MAIN PROJECT LIMITATION
# ============================================================

# The biggest limitation still comes from:

# weak graph node representations.


# ------------------------------------------------------------
# SPECIFIC ISSUE
# ------------------------------------------------------------

# Same ChemBERTa embedding repeated
# across all atom nodes.

# This weakens:
# - graph learning
# - chemistry understanding
# - attention quality


# ============================================================
# MOST IMPORTANT FUTURE IMPROVEMENT
# ============================================================

# Keep this FFN SAME.

# Instead improve:
# - atom node features
# - edge features
# - weighted contacts


# ============================================================
# EXPECTED IMPACT
# ============================================================

# With stronger representations,
# this FFN is capable of supporting
# much better fusion learning.


# ============================================================
# OVERALL ASSESSMENT
# ============================================================

# Transformer FFN Design:
# Strong

# Activation Choice:
# Very Good

# Architecture Correctness:
# Research-Level Standard

# Current Limitation:
# Input representations


# ============================================================
# END OF DOCUMENT
# ============================================================