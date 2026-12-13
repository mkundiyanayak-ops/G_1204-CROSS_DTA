from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F
from torch import nn


class LayerNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-12) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(hidden_size))
        self.beta = nn.Parameter(torch.zeros(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=-1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * x + self.beta


class CrossFusion(nn.Module):
    """Bidirectional cross-attention over concatenated drug and protein streams."""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")

        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.all_head_size = hidden_dim

        self.query_drug = nn.Linear(hidden_dim, hidden_dim)
        self.key_drug = nn.Linear(hidden_dim, hidden_dim)
        self.value_drug = nn.Linear(hidden_dim, hidden_dim)

        self.query_protein = nn.Linear(hidden_dim, hidden_dim)
        self.key_protein = nn.Linear(hidden_dim, hidden_dim)
        self.value_protein = nn.Linear(hidden_dim, hidden_dim)

        self.dropout = nn.Dropout(dropout)

    def _transpose_for_scores(self, x: torch.Tensor) -> torch.Tensor:
        new_shape = x.size()[:-1] + (self.num_heads, self.head_dim)
        x = x.view(*new_shape)
        return x.permute(0, 2, 1, 3)

    def _attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill((~key_mask).unsqueeze(1).unsqueeze(2), torch.finfo(scores.dtype).min)
        probs = self.dropout(torch.softmax(scores, dim=-1))
        context = torch.matmul(probs, value)
        context = context.permute(0, 2, 1, 3).contiguous()
        context = context.view(context.size(0), context.size(1), self.all_head_size)
        return context, probs

    def forward(
        self,
        hidden_states: list[torch.Tensor],
        attention_mask: list[torch.Tensor],
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        drug_hidden, protein_hidden = hidden_states
        drug_mask, protein_mask = attention_mask

        drug_query = self._transpose_for_scores(self.query_drug(drug_hidden))
        drug_key = self._transpose_for_scores(self.key_drug(drug_hidden))
        drug_value = self._transpose_for_scores(self.value_drug(drug_hidden))

        protein_query = self._transpose_for_scores(self.query_protein(protein_hidden))
        protein_key = self._transpose_for_scores(self.key_protein(protein_hidden))
        protein_value = self._transpose_for_scores(self.value_protein(protein_hidden))

        protein_context, protein_attn = self._attention(protein_query, drug_key, drug_value, drug_mask)
        drug_context, drug_attn = self._attention(drug_query, protein_key, protein_value, protein_mask)

        return [drug_context, protein_context], [drug_attn, protein_attn]


class SelfOutput(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.dense_drug = nn.Linear(hidden_dim, hidden_dim)
        self.dense_protein = nn.Linear(hidden_dim, hidden_dim)
        self.norm_drug = LayerNorm(hidden_dim)
        self.norm_protein = LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        hidden_states: list[torch.Tensor],
        residual_states: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        drug = self.norm_drug(self.dropout(self.dense_drug(hidden_states[0])) + residual_states[0])
        protein = self.norm_protein(self.dropout(self.dense_protein(hidden_states[1])) + residual_states[1])
        return [drug, protein]


class Attention(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, attn_dropout: float, hidden_dropout: float) -> None:
        super().__init__()
        self.cross_fusion = CrossFusion(hidden_dim, num_heads, attn_dropout)
        self.output = SelfOutput(hidden_dim, hidden_dropout)

    def forward(
        self,
        input_tensor: list[torch.Tensor],
        attention_mask: list[torch.Tensor],
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        context, scores = self.cross_fusion(input_tensor, attention_mask)
        output = self.output(context, input_tensor)
        return output, scores


class Intermediate(nn.Module):
    def __init__(self, hidden_dim: int, intermediate_dim: int) -> None:
        super().__init__()
        self.dense_drug = nn.Linear(hidden_dim, intermediate_dim)
        self.dense_protein = nn.Linear(hidden_dim, intermediate_dim)

    def forward(self, hidden_states: list[torch.Tensor]) -> list[torch.Tensor]:
        drug = F.relu(self.dense_drug(hidden_states[0]))
        protein = F.relu(self.dense_protein(hidden_states[1]))
        return [drug, protein]


class Output(nn.Module):
    def __init__(self, intermediate_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.dense_drug = nn.Linear(intermediate_dim, hidden_dim)
        self.dense_protein = nn.Linear(intermediate_dim, hidden_dim)
        self.norm_drug = LayerNorm(hidden_dim)
        self.norm_protein = LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        hidden_states: list[torch.Tensor],
        residual_states: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        drug = self.norm_drug(self.dropout(self.dense_drug(hidden_states[0])) + residual_states[0])
        protein = self.norm_protein(self.dropout(self.dense_protein(hidden_states[1])) + residual_states[1])
        return [drug, protein]


class EncoderLayer(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        num_heads: int,
        attn_dropout: float,
        hidden_dropout: float,
    ) -> None:
        super().__init__()
        self.attention = Attention(hidden_dim, num_heads, attn_dropout, hidden_dropout)
        self.intermediate = Intermediate(hidden_dim, intermediate_dim)
        self.output = Output(intermediate_dim, hidden_dim, hidden_dropout)

    def forward(
        self,
        hidden_states: list[torch.Tensor],
        attention_mask: list[torch.Tensor],
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        attention_output, attention_scores = self.attention(hidden_states, attention_mask)
        intermediate_output = self.intermediate(attention_output)
        layer_output = self.output(intermediate_output, attention_output)
        return layer_output, attention_scores


class CrossAttentionFusion(nn.Module):
    """
    Four-stream cross fusion matching the reference architecture:
    [drug_seq, drug_graph, protein_seq, protein_graph] -> concat by entity ->
    stacked bidirectional cross-attention encoder.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        layer = EncoderLayer(hidden_dim, hidden_dim, num_heads, dropout, dropout)
        self.layers = nn.ModuleList(copy.deepcopy(layer) for _ in range(num_layers))
        self.modality_embedding = nn.Embedding(2, hidden_dim)

    def _apply_modality(self, states: torch.Tensor, modality_id: int) -> torch.Tensor:
        token_ids = torch.full(
            states.shape[:2],
            modality_id,
            dtype=torch.long,
            device=states.device,
        )
        return states + self.modality_embedding(token_ids)

    def forward(
        self,
        hidden_states: list[torch.Tensor],
        attention_mask: list[torch.Tensor],
        output_all_encoded_layers: bool = True,
    ) -> tuple[list[list[torch.Tensor]], list[torch.Tensor], tuple[int, int, int, int]]:
        if len(hidden_states) != 4 or len(attention_mask) != 4:
            raise ValueError("Expected four streams: drug_seq, drug_graph, protein_seq, protein_graph")

        drug_seq, drug_graph, protein_seq, protein_graph = hidden_states
        mask_drug_seq, mask_drug_graph, mask_protein_seq, mask_protein_graph = attention_mask

        drug_seq = self._apply_modality(drug_seq, 0)
        protein_seq = self._apply_modality(protein_seq, 0)
        drug_graph = self._apply_modality(drug_graph, 1)
        protein_graph = self._apply_modality(protein_graph, 1)

        drug_hidden = torch.cat([drug_seq, drug_graph], dim=1)
        protein_hidden = torch.cat([protein_seq, protein_graph], dim=1)
        drug_mask = torch.cat([mask_drug_seq, mask_drug_graph], dim=1)
        protein_mask = torch.cat([mask_protein_seq, mask_protein_graph], dim=1)

        lengths = (
            drug_seq.size(1),
            drug_graph.size(1),
            protein_seq.size(1),
            protein_graph.size(1),
        )

        fused_states = [drug_hidden, protein_hidden]
        fused_masks = [drug_mask, protein_mask]
        all_layers: list[list[torch.Tensor]] = []
        attention_scores: list[torch.Tensor] = []

        for layer in self.layers:
            fused_states, attention_scores = layer(fused_states, fused_masks)
            if output_all_encoded_layers:
                all_layers.append([fused_states[0], fused_states[1]])

        if not output_all_encoded_layers:
            all_layers.append([fused_states[0], fused_states[1]])

        return all_layers, attention_scores, lengths


# cross_attention.py / fusion.py — Detailed Explanation

# ============================================================
# PURPOSE OF THIS FILE
# ============================================================

# This file defines the MOST IMPORTANT component
# of the Drug-Target Affinity (DTA) architecture.

# It implements:

# 1. Bidirectional cross attention
# 2. Drug-protein interaction learning
# 3. Transformer encoder layers
# 4. Multimodal fusion
# 5. Attention-based representation refinement

# This is the CORE intelligence
# of your entire project.


# ============================================================
# COMPLETE PIPELINE
# ============================================================

# Drug Sequence Features
# Drug Graph Features
# Protein Sequence Features
# Protein Graph Features
#             |
#             v
#     Add Modality Embeddings
#             |
#             v
#       Concatenate Streams
#             |
#             v
#    Bidirectional Cross Attention
#             |
#             v
#  Drug Learns From Protein
#  Protein Learns From Drug
#             |
#             v
#  Feed Forward Refinement
#             |
#             v
#  Residual Connections
#             |
#             v
#  Layer Normalization
#             |
#             v
#  Refined Multimodal Features


# ============================================================
# OVERALL ARCHITECTURE IDEA
# ============================================================

# The architecture learns:

# Drug ↔ Protein interactions

# using:
# - graph information
# - sequence information
# - cross attention

# This is a strong modern DTA strategy.


# ============================================================
# MAIN COMPONENTS
# ============================================================

# 1. LayerNorm
# 2. CrossFusion
# 3. SelfOutput
# 4. Attention
# 5. Intermediate
# 6. Output
# 7. EncoderLayer
# 8. CrossAttentionFusion


# ============================================================
# CUSTOM LAYERNORM
# ============================================================

# class LayerNorm(nn.Module)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Custom implementation of LayerNorm.


# ============================================================
# PARAMETERS
# ============================================================

# self.gamma
# self.beta


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Learnable scaling and shifting parameters.


# ============================================================
# NORMALIZATION
# ============================================================

# mean = x.mean(dim=-1, keepdim=True)

# var = (x - mean).pow(2).mean(dim=-1, keepdim=True)

# x = (x - mean) / torch.sqrt(var + self.eps)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Normalizes features to:
# - stable scale
# - stable variance


# ------------------------------------------------------------
# WHY IMPORTANT?
# ------------------------------------------------------------

# Transformers heavily depend on:
# stable activations.


# ============================================================
# IMPORTANT IMPROVEMENT
# ============================================================

# You should replace this custom LayerNorm
# with:

# nn.LayerNorm

# because:
# - PyTorch version is optimized
# - more numerically stable
# - faster
# - better precision


# ------------------------------------------------------------
# THIS IS A REAL IMPROVEMENT
# ------------------------------------------------------------

# Replacing custom LayerNorm
# can improve training stability.


# ============================================================
# CROSSFUSION CLASS
# ============================================================

# class CrossFusion(nn.Module)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Implements bidirectional
# cross attention.


# ============================================================
# KEY IDEA
# ============================================================

# Drug attends to protein.

# Protein attends to drug.


# ------------------------------------------------------------
# WHY IMPORTANT?
# ------------------------------------------------------------

# Drug-target affinity fundamentally depends on:
# molecular interactions.


# ============================================================
# ATTENTION HEADS
# ============================================================

# self.num_heads = num_heads

# self.head_dim = hidden_dim // num_heads


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Multi-head attention allows:
# different interaction subspaces.


# ------------------------------------------------------------
# EXAMPLE
# ------------------------------------------------------------

# One head may learn:
# hydrophobic interactions.

# Another:
# electrostatic interactions.


# ============================================================
# QUERY / KEY / VALUE
# ============================================================

# self.query_drug
# self.key_drug
# self.value_drug

# self.query_protein
# self.key_protein
# self.value_protein


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Standard transformer attention projections.


# ------------------------------------------------------------
# WHAT THEY DO
# ------------------------------------------------------------

# Query
# - what this token wants

# Key
# - what this token offers

# Value
# - information carried


# ============================================================
# TRANSPOSE FOR SCORES
# ============================================================

# def _transpose_for_scores(...)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Reshapes tensors into:
# multi-head attention format.


# ------------------------------------------------------------
# TRANSFORMATION
# ------------------------------------------------------------

# [B, N, H]

# becomes:

# [B, heads, N, head_dim]


# ============================================================
# ATTENTION COMPUTATION
# ============================================================

# scores = torch.matmul(
#     query,
#     key.transpose(-1, -2)
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Computes similarity between:
# query and key vectors.


# ------------------------------------------------------------
# THIS IS CORE ATTENTION
# ------------------------------------------------------------

# Higher score =
# stronger interaction importance.


# ============================================================
# SCALED ATTENTION
# ============================================================

# / math.sqrt(self.head_dim)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Prevents attention score explosion.


# ------------------------------------------------------------
# STANDARD TRANSFORMER TRICK
# ------------------------------------------------------------

# Used in:
# - BERT
# - GPT
# - ViT
# - ESM


# ============================================================
# MASKING
# ============================================================

# scores = scores.masked_fill(
#     (~key_mask).unsqueeze(1).unsqueeze(2),
#     torch.finfo(scores.dtype).min
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Prevents attention to:
# - padding
# - invalid positions


# ============================================================
# SOFTMAX
# ============================================================

# probs = torch.softmax(scores, dim=-1)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Converts scores into probabilities.


# ------------------------------------------------------------
# INTERPRETATION
# ------------------------------------------------------------

# Which residues/atoms are important?


# ============================================================
# DROPOUT
# ============================================================

# self.dropout(...)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Regularizes attention.


# ============================================================
# CONTEXT COMPUTATION
# ============================================================

# context = torch.matmul(probs, value)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Weighted combination of value vectors.


# ------------------------------------------------------------
# THIS CREATES INTERACTION FEATURES
# ------------------------------------------------------------

# This is where:
# drug/protein information mixes.


# ============================================================
# BIDIRECTIONAL ATTENTION
# ============================================================

# protein_context =
# protein_query attends to drug

# drug_context =
# drug_query attends to protein


# ------------------------------------------------------------
# VERY IMPORTANT
# ------------------------------------------------------------

# This is one of the strongest parts
# of your architecture.


# ============================================================
# SELFOUTPUT CLASS
# ============================================================

# class SelfOutput(nn.Module)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Post-attention processing.


# ============================================================
# RESIDUAL CONNECTIONS
# ============================================================

# output + residual


# ------------------------------------------------------------
# WHY IMPORTANT?
# ------------------------------------------------------------

# Residuals:
# - improve gradients
# - stabilize deep learning
# - preserve information


# ============================================================
# ATTENTION CLASS
# ============================================================

# class Attention(nn.Module)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Combines:
# 1. Cross attention
# 2. Output projection


# ============================================================
# INTERMEDIATE CLASS
# ============================================================

# class Intermediate(nn.Module)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Transformer feed-forward expansion layer.


# ============================================================
# CURRENT ACTIVATION
# ============================================================

# F.relu(...)


# ------------------------------------------------------------
# IMPORTANT IMPROVEMENT
# ------------------------------------------------------------

# You should replace:

# F.relu

# with:

# F.gelu


# ------------------------------------------------------------
# WHY?
# ------------------------------------------------------------

# Transformers perform better with GELU.


# ------------------------------------------------------------
# THIS IS A HIGH-VALUE CHANGE
# ------------------------------------------------------------

# This can genuinely improve:
# - stability
# - PCC
# - convergence smoothness


# ============================================================
# OUTPUT CLASS
# ============================================================

# class Output(nn.Module)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Projects feedforward features
# back to hidden dimension.


# ============================================================
# ENCODERLAYER CLASS
# ============================================================

# class EncoderLayer(nn.Module)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Defines ONE complete transformer block.


# ============================================================
# ENCODER LAYER FLOW
# ============================================================

# Attention
#     |
#     v
# FeedForward
#     |
#     v
# Residual Connections
#     |
#     v
# Normalized Output


# ============================================================
# CROSSATTENTIONFUSION CLASS
# ============================================================

# class CrossAttentionFusion(nn.Module)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Main multimodal fusion module.


# ============================================================
# FOUR STREAMS
# ============================================================

# 1. drug_seq
# 2. drug_graph
# 3. protein_seq
# 4. protein_graph


# ------------------------------------------------------------
# THIS IS VERY IMPORTANT
# ------------------------------------------------------------

# Your architecture is genuinely multimodal.


# ============================================================
# MODALITY EMBEDDINGS
# ============================================================

# self.modality_embedding


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Helps transformer distinguish:
# - sequence features
# - graph features


# ------------------------------------------------------------
# SIMILAR TO
# ------------------------------------------------------------

# BERT segment embeddings.


# ============================================================
# APPLY MODALITY
# ============================================================

# states + modality_embedding


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Injects modality identity.


# ============================================================
# CONCATENATION
# ============================================================

# drug_hidden =
# [drug_seq + drug_graph]

# protein_hidden =
# [protein_seq + protein_graph]


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Creates unified representations.


# ============================================================
# STACKED TRANSFORMER LAYERS
# ============================================================

# for layer in self.layers:


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Repeated interaction refinement.


# ============================================================
# OUTPUTS
# ============================================================

# all_layers
# attention_scores
# lengths


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Returns:
# - encoded representations
# - attention maps
# - modality lengths


# ============================================================
# BIGGEST STRENGTH OF YOUR PROJECT
# ============================================================

# THIS FILE.

# Your strongest component is:
# CrossAttentionFusion.


# ------------------------------------------------------------
# WHY?
# ------------------------------------------------------------

# Because:
# the architecture explicitly models
# drug-protein interactions.


# ============================================================
# WHY YOUR MODEL ACHIEVED PCC ≈ 0.72
# ============================================================

# Despite:
# - weak atom features
# - repeated embeddings
# - binary contacts

# this fusion module still extracted:
# meaningful interaction patterns.


# ------------------------------------------------------------
# THIS IS VERY IMPORTANT
# ------------------------------------------------------------

# It proves:
# your architecture is fundamentally strong.


# ============================================================
# CURRENT BIGGEST BOTTLENECK
# ============================================================

# NOT this module.

# This module is already GOOD.


# ------------------------------------------------------------
# MAIN LIMITATION
# ------------------------------------------------------------

# Weak graph node representations.


# ------------------------------------------------------------
# SPECIFIC ISSUE
# ------------------------------------------------------------

# Same ChemBERTa embedding repeated
# for every atom node.


# ============================================================
# WHY THIS LIMITS PERFORMANCE
# ============================================================

# Graph attention cannot distinguish:
# - atom types
# - chemistry
# - functional groups

# So interaction learning becomes coarse.


# ============================================================
# MOST IMPORTANT FUTURE IMPROVEMENT
# ============================================================

# Keep this fusion architecture SAME.

# ONLY improve:
# - atom node features
# - edge features
# - weighted contact maps


# ============================================================
# EXPECTED IMPACT
# ============================================================

# With stronger representations,
# this fusion architecture can likely support:

# PCC ≈ 0.78+


# ============================================================
# OVERALL ASSESSMENT
# ============================================================

# Fusion Architecture:
# Excellent

# Transformer Design:
# Strong

# Multimodal Design:
# Very Good

# Research Potential:
# High

# Current Limitation:
# Input representations


# ============================================================
# END OF DOCUMENT
# ============================================================