import random

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error



def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = True



def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    pcc = pearsonr(y_true, y_pred)[0]
    scc = spearmanr(y_true, y_pred)[0]

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)

    return {
        "pcc": pcc,
        "scc": scc,
        "rmse": rmse,
        "mae": mae
    }
    
    
    
#     utils.py — Detailed Explanation

# ============================================================
# PURPOSE OF THIS FILE
# ============================================================

# This file provides utility/helper functions
# used throughout the DTA project.

# It contains:

# 1. Random seed initialization
# 2. Evaluation metric computation

# These utilities improve:
# - reproducibility
# - experiment consistency
# - model evaluation


# ============================================================
# COMPLETE ROLE IN PIPELINE
# ============================================================

# Training Script
#       |
#       +-------------------+
#       |                   |
#       v                   v
# set_seed()         compute_metrics()
#       |                   |
#       v                   v
# Deterministic        PCC/SCC/RMSE/MAE
# Training             Evaluation
#       |
#       v
# Stable Experiments


# ============================================================
# IMPORTS
# ============================================================

# import random

# import numpy as np
# import torch

# from scipy.stats import pearsonr, spearmanr

# from sklearn.metrics import mean_absolute_error
# from sklearn.metrics import mean_squared_error


# ------------------------------------------------------------
# WHY THESE LIBRARIES?
# ------------------------------------------------------------

# random
# - Python random generator

# numpy
# - numerical operations

# torch
# - deep learning framework

# pearsonr
# - Pearson correlation

# spearmanr
# - Spearman correlation

# mean_absolute_error
# - MAE metric

# mean_squared_error
# - MSE metric


# ============================================================
# SEED FUNCTION
# ============================================================

# def set_seed(seed=42):


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Ensures reproducible experiments.

# Without fixed seeds:
# - results vary every run
# - hard to compare experiments


# ============================================================
# PYTHON RANDOM SEED
# ============================================================

# random.seed(seed)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Controls:
# Python built-in randomness.

# Examples:
# - random sampling
# - random shuffling


# ============================================================
# NUMPY RANDOM SEED
# ============================================================

# np.random.seed(seed)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Controls NumPy randomness.

# Examples:
# - matrix sampling
# - random initialization


# ============================================================
# PYTORCH CPU SEED
# ============================================================

# torch.manual_seed(seed)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Controls:
# PyTorch CPU randomness.

# Examples:
# - weight initialization
# - dropout randomness


# ============================================================
# PYTORCH GPU SEED
# ============================================================

# torch.cuda.manual_seed_all(seed)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Controls:
# CUDA random operations.


# ------------------------------------------------------------
# IMPORTANT
# ------------------------------------------------------------

# Necessary for reproducible GPU training.


# ============================================================
# CUDNN BENCHMARK
# ============================================================

# torch.backends.cudnn.benchmark = True


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Allows cuDNN to select
# fastest convolution algorithms.


# ------------------------------------------------------------
# ADVANTAGE
# ------------------------------------------------------------

# Improves training speed.


# ------------------------------------------------------------
# IMPORTANT TRADEOFF
# ------------------------------------------------------------

# benchmark=True improves speed,
# BUT may slightly reduce strict determinism.


# ------------------------------------------------------------
# STRICT DETERMINISTIC VERSION
# ------------------------------------------------------------

# For fully reproducible experiments:

# torch.backends.cudnn.deterministic = True
# torch.backends.cudnn.benchmark = False


# ------------------------------------------------------------
# CURRENT PROJECT CHOICE
# ------------------------------------------------------------

# You prioritized:
# speed over exact determinism.

# This is acceptable for research experiments.


# ============================================================
# METRIC FUNCTION
# ============================================================

# def compute_metrics(y_true, y_pred):


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Computes evaluation metrics
# for regression predictions.


# ============================================================
# CONVERT TO NUMPY
# ============================================================

# y_true = np.asarray(y_true)

# y_pred = np.asarray(y_pred)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Ensures:
# metrics receive NumPy arrays.


# ============================================================
# PEARSON CORRELATION
# ============================================================

# pcc = pearsonr(y_true, y_pred)[0]


# ------------------------------------------------------------
# WHAT IS PCC?
# ------------------------------------------------------------

# Pearson Correlation Coefficient.

# Measures:
# linear relationship between:
# - predictions
# - true labels


# ------------------------------------------------------------
# FORMULA
# ------------------------------------------------------------

# PCC ranges:

# -1 -> perfect negative correlation
#  0 -> no correlation
# +1 -> perfect positive correlation


# ------------------------------------------------------------
# WHY IMPORTANT IN DTA?
# ------------------------------------------------------------

# Measures:
# how well affinity trends
# are learned.


# ------------------------------------------------------------
# YOUR PROJECT RESULT
# ------------------------------------------------------------

# ~0.72 PCC

# This is already a strong result
# for your current representations.


# ============================================================
# SPEARMAN CORRELATION
# ============================================================

# scc = spearmanr(y_true, y_pred)[0]


# ------------------------------------------------------------
# WHAT IS SCC?
# ------------------------------------------------------------

# Spearman Rank Correlation.

# Measures:
# ranking consistency.


# ------------------------------------------------------------
# WHY IMPORTANT?
# ------------------------------------------------------------

# In drug discovery:
# correct ranking often matters more
# than exact values.


# ------------------------------------------------------------
# EXAMPLE
# ------------------------------------------------------------

# If:
# Drug A > Drug B > Drug C

# and model predicts same order,

# SCC becomes high
# even if exact numbers differ.


# ------------------------------------------------------------
# YOUR PROJECT RESULT
# ------------------------------------------------------------

# ~0.74 SCC

# This is VERY GOOD.


# ============================================================
# ROOT MEAN SQUARED ERROR
# ============================================================

# rmse = np.sqrt(
#     mean_squared_error(y_true, y_pred)
# )


# ------------------------------------------------------------
# WHAT IS RMSE?
# ------------------------------------------------------------

# Measures:
# average prediction error magnitude.


# ------------------------------------------------------------
# FORMULA
# ------------------------------------------------------------

# RMSE = sqrt(MSE)


# ------------------------------------------------------------
# INTERPRETATION
# ------------------------------------------------------------

# Lower RMSE is better.


# ------------------------------------------------------------
# IMPORTANT
# ------------------------------------------------------------

# RMSE is sensitive to outliers.

# This is why:
# SmoothL1Loss helped training.


# ============================================================
# MEAN ABSOLUTE ERROR
# ============================================================

# mae = mean_absolute_error(
#     y_true,
#     y_pred
# )


# ------------------------------------------------------------
# WHAT IS MAE?
# ------------------------------------------------------------

# Average absolute prediction error.


# ------------------------------------------------------------
# DIFFERENCE FROM RMSE
# ------------------------------------------------------------

# MAE:
# - linear penalty

# RMSE:
# - quadratic penalty


# ------------------------------------------------------------
# WHY MAE MATTERS
# ------------------------------------------------------------

# Less sensitive to extreme outliers.


# ============================================================
# RETURN METRICS
# ============================================================

# return {
#     "pcc": pcc,
#     "scc": scc,
#     "rmse": rmse,
#     "mae": mae
# }


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Returns metrics dictionary
# used during:
# - validation
# - testing
# - checkpoint selection


# ============================================================
# WHY THESE METRICS WERE CHOSEN
# ============================================================

# PCC
# - linear correlation quality

# SCC
# - ranking quality

# RMSE
# - regression precision

# MAE
# - robust prediction error


# ------------------------------------------------------------
# THIS IS A GOOD METRIC SET
# ------------------------------------------------------------

# Your evaluation setup is strong
# and standard for DTA research.


# ============================================================
# MOST IMPORTANT PROJECT INSIGHT
# ============================================================

# Your model achieved:

# PCC ≈ 0.72
# SCC ≈ 0.74

# despite:
# - weak atom features
# - repeated embeddings
# - binary contacts

# This strongly suggests:
# your fusion architecture works well.


# ============================================================
# CURRENT BOTTLENECK
# ============================================================

# The bottleneck is NOT metrics computation.

# The bottleneck is:
# representation quality
# inside graph preprocessing.


# ============================================================
# BEST FUTURE IMPROVEMENT
# ============================================================

# Replace repeated molecule embeddings
# with real atom-level node features.

# This is the highest-impact
# future upgrade.


# ============================================================
# END OF DOCUMENT
# ============================================================