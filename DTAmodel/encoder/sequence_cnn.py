from __future__ import annotations

import torch
from torch import nn


class MultiKernelSequenceCNN(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        kernels = (7, 11, 15)
        self.convs = nn.ModuleList(
            nn.Conv1d(
                in_channels=input_dim,
                out_channels=hidden_dim,
                kernel_size=kernel,
                padding=(kernel - 1) // 2,
            )
            for kernel in kernels
        )
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        sequence = sequence.transpose(1, 2)
        features = sum(conv(sequence) for conv in self.convs) / len(self.convs)
        features = features.transpose(1, 2)
        return self.proj(features)


# sequence_cnn.py — MultiKernelSequenceCNN Detailed Explanation

# ============================================================
# PURPOSE OF THIS FILE
# ============================================================

# This file defines the sequence-processing CNN
# used inside both:

# 1. Drug encoder
# 2. Protein encoder

# It extracts:
# - local sequence patterns
# - motif-level information
# - contextual neighborhood features

# using multiple convolution kernel sizes.

# This module acts as a:
# local pattern extractor
# on top of pretrained embeddings.


# ============================================================
# COMPLETE PIPELINE
# ============================================================

# Input Sequence Embeddings
#             |
#             v
# Transpose For Conv1D
#             |
#             v
# Multiple CNN Kernels
# (7, 11, 15)
#             |
#             v
# Feature Aggregation
#             |
#             v
# Transpose Back
#             |
#             v
# Projection Network
#             |
#             v
# Final Refined Features


# ============================================================
# OVERALL DESIGN IDEA
# ============================================================

# Different kernel sizes capture:
# different biological/chemical contexts.


# ------------------------------------------------------------
# EXAMPLE
# ------------------------------------------------------------

# Small kernels:
# - local motifs

# Large kernels:
# - broader sequence context


# ------------------------------------------------------------
# THIS IS A GOOD DESIGN
# ------------------------------------------------------------

# Using multiple kernels is stronger than:
# single-kernel CNNs.


# ============================================================
# IMPORTS
# ============================================================

# import torch

# from torch import nn


# ------------------------------------------------------------
# WHY THESE IMPORTS?
# ------------------------------------------------------------

# torch
# - tensor operations

# nn
# - neural network layers


# ============================================================
# MODEL CLASS
# ============================================================

# class MultiKernelSequenceCNN(nn.Module)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Processes sequence embeddings
# using multiple convolution kernels.


# ============================================================
# INITIALIZATION
# ============================================================

# def __init__(
#     self,
#     input_dim: int,
#     hidden_dim: int,
#     dropout: float
# )


# ------------------------------------------------------------
# PARAMETERS
# ------------------------------------------------------------

# input_dim
# - input feature size

# hidden_dim
# - output feature size

# dropout
# - regularization


# ============================================================
# KERNEL SIZES
# ============================================================

# kernels = (7, 11, 15)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Uses multiple receptive fields.


# ------------------------------------------------------------
# INTERPRETATION
# ------------------------------------------------------------

# Kernel 7
# - short local motifs

# Kernel 11
# - medium-range patterns

# Kernel 15
# - broader contextual patterns


# ------------------------------------------------------------
# WHY IMPORTANT?
# ------------------------------------------------------------

# Drug/protein sequences contain:
# patterns at different scales.


# ============================================================
# CONVOLUTION LAYERS
# ============================================================

# self.convs = nn.ModuleList(...)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Stores multiple Conv1D layers.


# ============================================================
# CONV1D LAYER
# ============================================================

# nn.Conv1d(
#     in_channels=input_dim,
#     out_channels=hidden_dim,
#     kernel_size=kernel,
#     padding=(kernel - 1) // 2,
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Learns local sequential patterns.


# ============================================================
# INPUT CHANNELS
# ============================================================

# in_channels=input_dim


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Each token/residue embedding
# acts as input channels.


# ============================================================
# OUTPUT CHANNELS
# ============================================================

# out_channels=hidden_dim


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Projects sequence into:
# hidden feature space.


# ============================================================
# PADDING
# ============================================================

# padding=(kernel - 1) // 2


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Maintains SAME sequence length.


# ------------------------------------------------------------
# EXAMPLE
# ------------------------------------------------------------

# Input length = 100

# Output length = 100


# ============================================================
# PROJECTION NETWORK
# ============================================================

# self.proj = nn.Sequential(...)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Further refines CNN features.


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

# Expands representation capacity.


# ------------------------------------------------------------
# EXAMPLE
# ------------------------------------------------------------

# 128 → 512


# ============================================================
# ACTIVATION
# ============================================================

# nn.ReLU()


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

# Your architecture is heavily transformer-based.

# GELU integrates better with:
# - transformers
# - pretrained embeddings
# - attention systems


# ------------------------------------------------------------
# THIS IS A REAL IMPROVEMENT
# ------------------------------------------------------------

# Can slightly improve:
# - stability
# - convergence
# - PCC


# ============================================================
# DROPOUT
# ============================================================

# nn.Dropout(dropout)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Regularization.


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

# Compresses features back into
# hidden dimension.


# ============================================================
# FORWARD FUNCTION
# ============================================================

# def forward(
#     self,
#     sequence: torch.Tensor
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Defines CNN processing flow.


# ============================================================
# INPUT SHAPE
# ============================================================

# sequence shape:

# [B, N, H]


# ------------------------------------------------------------
# MEANING
# ------------------------------------------------------------

# B
# - batch size

# N
# - sequence length

# H
# - hidden dimension


# ============================================================
# TRANSPOSE
# ============================================================

# sequence = sequence.transpose(1, 2)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Conv1D expects:

# [B, Channels, Length]


# ------------------------------------------------------------
# TRANSFORMATION
# ------------------------------------------------------------

# Before:
# [B, N, H]

# After:
# [B, H, N]


# ============================================================
# MULTI-KERNEL CONVOLUTIONS
# ============================================================

# features = sum(
#     conv(sequence)
#     for conv in self.convs
# ) / len(self.convs)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Applies all kernels
# and averages outputs.


# ------------------------------------------------------------
# WHY AVERAGING?
# ------------------------------------------------------------

# Combines:
# - short-range features
# - long-range features


# ------------------------------------------------------------
# THIS IS A SMART DESIGN
# ------------------------------------------------------------

# It creates:
# multi-scale sequence understanding.


# ============================================================
# TRANSPOSE BACK
# ============================================================

# features = features.transpose(1, 2)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Returns tensor to transformer-friendly shape.


# ------------------------------------------------------------
# TRANSFORMATION
# ------------------------------------------------------------

# [B, H, N]
# →
# [B, N, H]


# ============================================================
# PROJECTION STEP
# ============================================================

# return self.proj(features)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Refines sequence representations.


# ============================================================
# WHAT THIS MODULE LEARNS
# ============================================================

# For drugs:
# - substructure motifs
# - token patterns

# For proteins:
# - amino acid motifs
# - local biological regions


# ============================================================
# WHY THIS MODULE IS USEFUL
# ============================================================

# Transformers are good at:
# global context.

# CNNs are good at:
# local motifs.

# Combining both is powerful.


# ------------------------------------------------------------
# THIS IS A GOOD DESIGN CHOICE
# ------------------------------------------------------------

# Especially for:
# bioinformatics tasks.


# ============================================================
# CURRENT LIMITATION?
# ============================================================

# NOT this module.

# This CNN block is already GOOD.


# ============================================================
# MAIN PROJECT BOTTLENECK
# ============================================================

# The main bottleneck still comes from:

# weak atom node representations.


# ------------------------------------------------------------
# SPECIFIC ISSUE
# ------------------------------------------------------------

# Same ChemBERTa embedding repeated
# across all atom nodes.


# ------------------------------------------------------------
# RESULT
# ------------------------------------------------------------

# CNN learns reasonable sequence features,
# BUT graph branch becomes weak.


# ============================================================
# MOST IMPORTANT FUTURE IMPROVEMENT
# ============================================================

# Keep this CNN SAME.

# Improve:
# - atom features
# - graph representations
# - edge features


# ============================================================
# EXPECTED IMPACT
# ============================================================

# With stronger graph representations,
# this CNN module can support
# much better multimodal learning.


# ============================================================
# OVERALL ASSESSMENT
# ============================================================

# CNN Design:
# Strong

# Multi-Scale Feature Learning:
# Very Good

# Fusion Compatibility:
# Good

# Current Limitation:
# Graph input representations


# ============================================================
# END OF DOCUMENT
# ============================================================