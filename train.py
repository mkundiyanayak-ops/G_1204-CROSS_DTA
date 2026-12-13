import os
import time

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader

from dataset import DTADataset
from dataset import paired_collate

from dta_model import DTA_Model

from utils import set_seed
from utils import compute_metrics


# =========================================
# DEVICE
# =========================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"\nUsing device: {DEVICE}\n")


# =========================================
# TRAINING CONFIG
# =========================================

BATCH_SIZE = 64

EPOCHS = 62

LR = 3e-4

WEIGHT_DECAY = 1e-4

NUM_WORKERS = 0

EARLY_STOPPING = 15


# =========================================
# SEED
# =========================================

set_seed(42)


# =========================================
# DATASETS
# =========================================

train_dataset = DTADataset("train")

valid_dataset = DTADataset(
    "valid",
    mean=train_dataset.mean,
    std=train_dataset.std
)

test_dataset = DTADataset(
    "test",
    mean=train_dataset.mean,
    std=train_dataset.std
)


# =========================================
# DATALOADERS
# =========================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=paired_collate,
    num_workers=NUM_WORKERS,
    pin_memory=False
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=paired_collate,
    num_workers=NUM_WORKERS,
    pin_memory=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=paired_collate,
    num_workers=NUM_WORKERS,
    pin_memory=False
)


# =========================================
# MODEL
# =========================================

model = DTA_Model(
    drug_input_dim=768,
    target_input_dim=480,

    hidden_dim=64,
    gat_hidden_dim=64,

    num_layers=2,
    num_heads=2,

    dropout=0.1
).to(DEVICE)


# =========================================
# OPTIMIZER + LOSS
# =========================================

optimizer = optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=EPOCHS
)

criterion = nn.SmoothL1Loss(beta=0.5)


# =========================================
# CHECKPOINT
# =========================================

CHECKPOINT_PATH = "best_model.pth"

start_epoch = 1

best_pcc = -1

patience = 0


if os.path.exists(CHECKPOINT_PATH):

    print("\n===================================")
    print("FOUND EXISTING CHECKPOINT")
    print("Loading saved model...")
    print("===================================\n")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    start_epoch = checkpoint["epoch"] + 1

    best_pcc = checkpoint["best_pcc"]

    patience = checkpoint["patience"]
    print(
    f"Resuming Training From Epoch: {start_epoch}"
    )

    print(
        f"Previous Best PCC: {best_pcc:.4f}"
    )

  
    print("\n===================================\n")

else:

    print("\n===================================")
    print("NO CHECKPOINT FOUND")
    print("Starting Fresh Training")
    print("===================================\n")


# =========================================
# TRAIN FUNCTION
# =========================================

def train_one_epoch():

    model.train()

    total_loss = 0

    for drug_batch, target_batch, labels in train_loader:

        drug_batch = drug_batch.to(DEVICE)

        target_batch = target_batch.to(DEVICE)

        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        predictions = model(
            drug_batch,
            target_batch
        )

        loss = criterion(
            predictions,
            labels
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        total_loss += (
            loss.item() * labels.size(0)
        )

    return total_loss / len(train_loader.dataset)


# =========================================
# EVALUATION
# =========================================

@torch.no_grad()
def evaluate(loader):

    model.eval()

    total_loss = 0

    y_true = []

    y_pred = []

    for drug_batch, target_batch, labels in loader:

        drug_batch = drug_batch.to(DEVICE)

        target_batch = target_batch.to(DEVICE)

        labels = labels.to(DEVICE)

        predictions = model(
            drug_batch,
            target_batch
        )

        loss = criterion(
            predictions,
            labels
        )

        total_loss += (
            loss.item() * labels.size(0)
        )

        y_true.extend(
            labels.cpu().tolist()
        )

        y_pred.extend(
            predictions.cpu().tolist()
        )

    metrics = compute_metrics(
        y_true,
        y_pred
    )

    metrics["loss"] = (
        total_loss / len(loader.dataset)
    )

    return metrics


# =========================================
# TRAINING LOOP
# =========================================

for epoch in range(start_epoch, EPOCHS + 1):

    print(f"\nStarting Epoch {epoch}\n")

    start_time = time.time()

    train_loss = train_one_epoch()

    valid_metrics = evaluate(valid_loader)

    scheduler.step()

    elapsed = time.time() - start_time

    current_lr = scheduler.get_last_lr()[0]

    print(
        f"Epoch {epoch} | "
        f"lr={current_lr:.6f} | "
        f"train_loss={train_loss:.4f} | "
        f"valid_loss={valid_metrics['loss']:.4f} | "
        f"pcc={valid_metrics['pcc']:.4f} | "
        f"scc={valid_metrics['scc']:.4f} | "
        f"rmse={valid_metrics['rmse']:.4f} | "
        f"mae={valid_metrics['mae']:.4f} | "
        f"time={elapsed:.1f}s"
    )

    if valid_metrics["pcc"] > best_pcc:

        best_pcc = valid_metrics["pcc"]

        patience = 0

        torch.save({

            "epoch": epoch,

            "model_state_dict":
                model.state_dict(),

            "optimizer_state_dict":
                optimizer.state_dict(),

            "best_pcc":
                best_pcc,

            "patience":
                patience

        }, CHECKPOINT_PATH)

        print("\nSaved Best Model\n")

    else:

        patience += 1

        print(
            f"\nNo improvement. "
            f"Patience: {patience}/{EARLY_STOPPING}\n"
        )

    if patience >= EARLY_STOPPING:

        print("\nEarly stopping triggered\n")

        break


# =========================================
# LOAD BEST MODEL
# =========================================

print("\nLoading best checkpoint...\n")

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)


# =========================================
# FINAL TEST
# =========================================

print("\nRunning Final Test Evaluation...\n")

test_metrics = evaluate(test_loader)

print("\nFINAL TEST RESULTS\n")

print(test_metrics)


# train.py — Detailed Explanation

# ============================================================
# PURPOSE OF THIS FILE
# ============================================================

# This is the MAIN training script for the
# Drug-Target Affinity (DTA) prediction system.

# It performs:

# 1. Dataset loading
# 2. Data batching
# 3. Model initialization
# 4. Loss computation
# 5. Optimization
# 6. Validation
# 7. Checkpoint saving
# 8. Final testing

# This file controls the complete training pipeline.


# ============================================================
# COMPLETE TRAINING PIPELINE
# ============================================================

# Dataset CSVs
#       |
#       v
# Load Graph Objects
#       |
#       v
# Create Batches
#       |
#       v
# Forward Pass
#       |
#       v
# Prediction
#       |
#       v
# Loss Calculation
#       |
#       v
# Backpropagation
#       |
#       v
# Optimizer Update
#       |
#       v
# Validation Metrics
#       |
#       v
# Checkpoint Saving
#       |
#       v
# Final Test Evaluation


# ============================================================
# IMPORTS
# ============================================================

# import os
# import time

# import torch
# import torch.nn as nn
# import torch.optim as optim

# from torch.utils.data import DataLoader

# from dataset import DTADataset
# from dataset import paired_collate

# from dta_model import DTA_Model

# from utils import set_seed
# from utils import compute_metrics


# ------------------------------------------------------------
# WHY THESE LIBRARIES?
# ------------------------------------------------------------

# os
# - file checking

# time
# - epoch timing

# torch
# - deep learning framework

# torch.nn
# - neural network layers/losses

# torch.optim
# - optimizers

# DataLoader
# - batching data

# DTADataset
# - custom graph dataset

# paired_collate
# - graph batching function

# DTA_Model
# - complete DTA architecture

# compute_metrics
# - PCC/SCC/RMSE/MAE evaluation


# ============================================================
# DEVICE SELECTION
# ============================================================

# DEVICE = torch.device(
#     "cuda" if torch.cuda.is_available()
#     else "cpu"
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Uses:
# - GPU if available
# - otherwise CPU


# ============================================================
# DEVICE PRINTING
# ============================================================

# print(f"\nUsing device: {DEVICE}\n")


# ------------------------------------------------------------
# EXAMPLE OUTPUT
# ------------------------------------------------------------

# Using device: cuda

# or

# Using device: cpu


# ------------------------------------------------------------
# IMPORTANT
# ------------------------------------------------------------

# GPU training is MUCH faster.

# Your architecture:
# - GAT
# - attention
# - transformers

# benefits heavily from CUDA.


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

# BATCH_SIZE = 64

# EPOCHS = 100

# LR = 3e-4

# WEIGHT_DECAY = 1e-4

# NUM_WORKERS = 0

# EARLY_STOPPING = 15


# ------------------------------------------------------------
# EXPLANATION
# ------------------------------------------------------------

# BATCH_SIZE
# - samples processed together

# EPOCHS
# - maximum training iterations

# LR
# - learning rate

# WEIGHT_DECAY
# - L2 regularization

# NUM_WORKERS
# - dataloader subprocesses

# EARLY_STOPPING
# - stop if no improvement


# ============================================================
# SEED SETTING
# ============================================================

# set_seed(42)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Ensures reproducibility.

# Same:
# - random sampling
# - initialization
# - shuffling


# ============================================================
# DATASET CREATION
# ============================================================

# train_dataset = DTADataset("train")

# valid_dataset = DTADataset(
#     "valid",
#     mean=train_dataset.mean,
#     std=train_dataset.std
# )

# test_dataset = DTADataset(
#     "test",
#     mean=train_dataset.mean,
#     std=train_dataset.std
# )


# ------------------------------------------------------------
# IMPORTANT
# ------------------------------------------------------------

# Validation/test sets use:
# training normalization statistics.

# This prevents:
# DATA LEAKAGE.


# ============================================================
# DATALOADERS
# ============================================================

# train_loader = DataLoader(...)

# valid_loader = DataLoader(...)

# test_loader = DataLoader(...)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Creates iterable mini-batches.


# ============================================================
# SHUFFLING
# ============================================================

# shuffle=True


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Randomizes training order.

# Improves:
# - generalization
# - convergence


# ------------------------------------------------------------
# IMPORTANT
# ------------------------------------------------------------

# Validation/test are NOT shuffled.


# ============================================================
# CUSTOM COLLATE FUNCTION
# ============================================================

# collate_fn=paired_collate


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# PyTorch Geometric requires
# special graph batching.


# ============================================================
# MODEL CREATION
# ============================================================

# model = DTA_Model(
#     drug_input_dim=768,
#     target_input_dim=480,

#     hidden_dim=64,
#     gat_hidden_dim=64,

#     num_layers=2,
#     num_heads=2,

#     dropout=0.1
# ).to(DEVICE)


# ------------------------------------------------------------
# EXPLANATION
# ------------------------------------------------------------

# drug_input_dim=768
# - ChemBERTa embedding size

# target_input_dim=480
# - ESM embedding size

# hidden_dim
# - fusion representation size

# num_layers
# - transformer depth

# num_heads
# - attention heads

# dropout
# - regularization


# ============================================================
# MOVE MODEL TO DEVICE
# ============================================================

# .to(DEVICE)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Moves model to:
# - GPU
# - CPU


# ============================================================
# OPTIMIZER
# ============================================================

# optimizer = optim.AdamW(
#     model.parameters(),
#     lr=LR,
#     weight_decay=WEIGHT_DECAY
# )


# ------------------------------------------------------------
# WHY AdamW?
# ------------------------------------------------------------

# Better than Adam for:
# - transformers
# - attention systems
# - regularization

# Helps:
# - generalization
# - stable convergence


# ============================================================
# SCHEDULER
# ============================================================

# scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
#     optimizer,
#     T_max=EPOCHS
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Gradually decreases learning rate.


# ------------------------------------------------------------
# WHY IMPORTANT?
# ------------------------------------------------------------

# Helps:
# - smoother convergence
# - better minima
# - late-stage fine tuning


# ============================================================
# LOSS FUNCTION
# ============================================================

# criterion = nn.SmoothL1Loss(beta=0.5)


# ------------------------------------------------------------
# WHY SmoothL1Loss?
# ------------------------------------------------------------

# Better than MSE for noisy regression.

# Advantages:
# - robust to outliers
# - stable gradients
# - better bioinformatics performance


# ------------------------------------------------------------
# IMPORTANT
# ------------------------------------------------------------

# This was one of your important upgrades.


# ============================================================
# CHECKPOINT VARIABLES
# ============================================================

# CHECKPOINT_PATH = "best_model.pth"

# start_epoch = 1

# best_pcc = -1

# patience = 0


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Stores:
# - best model
# - training progress
# - patience counter


# ============================================================
# CHECKPOINT LOADING
# ============================================================

# if os.path.exists(CHECKPOINT_PATH):


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Resumes interrupted training.


# ============================================================
# LOAD CHECKPOINT
# ============================================================

# checkpoint = torch.load(
#     CHECKPOINT_PATH,
#     map_location=DEVICE,
#     weights_only=False
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Loads:
# - model weights
# - optimizer state
# - training metadata


# ============================================================
# LOAD MODEL WEIGHTS
# ============================================================

# model.load_state_dict(
#     checkpoint["model_state_dict"]
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Restores trained parameters.


# ============================================================
# LOAD OPTIMIZER STATE
# ============================================================

# optimizer.load_state_dict(
#     checkpoint["optimizer_state_dict"]
# )


# ------------------------------------------------------------
# IMPORTANT
# ------------------------------------------------------------

# Restores:
# - momentum
# - Adam moments
# - optimizer history


# ============================================================
# RESUME TRAINING INFO
# ============================================================

# start_epoch = checkpoint["epoch"] + 1

# best_pcc = checkpoint["best_pcc"]

# patience = checkpoint["patience"]


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Continues training exactly
# from previous state.


# ============================================================
# TRAIN FUNCTION
# ============================================================

# def train_one_epoch():


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Runs ONE full training epoch.


# ============================================================
# TRAIN MODE
# ============================================================

# model.train()


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Enables:
# - dropout
# - training behavior


# ============================================================
# FORWARD PASS
# ============================================================

# predictions = model(
#     drug_batch,
#     target_batch
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Generates affinity predictions.


# ============================================================
# LOSS COMPUTATION
# ============================================================

# loss = criterion(
#     predictions,
#     labels
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Computes prediction error.


# ============================================================
# BACKPROPAGATION
# ============================================================

# loss.backward()


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Computes gradients.


# ============================================================
# GRADIENT CLIPPING
# ============================================================

# torch.nn.utils.clip_grad_norm_(
#     model.parameters(),
#     max_norm=1.0
# )


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Prevents:
# - exploding gradients
# - unstable updates


# ============================================================
# OPTIMIZER STEP
# ============================================================

# optimizer.step()


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Updates model weights.


# ============================================================
# EVALUATION FUNCTION
# ============================================================

# @torch.no_grad()

# def evaluate(loader):


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Runs validation/testing.


# ------------------------------------------------------------
# IMPORTANT
# ------------------------------------------------------------

# @torch.no_grad()
# disables gradient computation.

# Saves:
# - memory
# - computation


# ============================================================
# EVALUATION METRICS
# ============================================================

# metrics = compute_metrics(
#     y_true,
#     y_pred
# )


# ------------------------------------------------------------
# METRICS
# ------------------------------------------------------------

# PCC
# - Pearson Correlation

# SCC
# - Spearman Correlation

# RMSE
# - Root Mean Squared Error

# MAE
# - Mean Absolute Error


# ============================================================
# TRAINING LOOP
# ============================================================

# for epoch in range(start_epoch, EPOCHS + 1):


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Runs complete training process.


# ============================================================
# TRAINING STEP
# ============================================================

# train_loss = train_one_epoch()


# ============================================================
# VALIDATION STEP
# ============================================================

# valid_metrics = evaluate(valid_loader)


# ============================================================
# SCHEDULER STEP
# ============================================================

# scheduler.step()


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Updates learning rate.


# ============================================================
# METRIC PRINTING
# ============================================================

# print(
#     f"Epoch {epoch} | "
#     ...
# )


# ------------------------------------------------------------
# OUTPUT EXAMPLE
# ------------------------------------------------------------

# Epoch 74 |
# lr=0.000047 |
# train_loss=0.0838 |
# valid_loss=0.2770 |
# pcc=0.7165 |
# scc=0.7208 |
# rmse=0.7253 |
# mae=0.4190


# ============================================================
# BEST MODEL CHECK
# ============================================================

# if valid_metrics["pcc"] > best_pcc:


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Saves ONLY best-performing model.


# ------------------------------------------------------------
# IMPORTANT
# ------------------------------------------------------------

# PCC is your primary selection metric.


# ============================================================
# SAVE CHECKPOINT
# ============================================================

# torch.save({

#     "epoch": epoch,

#     "model_state_dict":
#         model.state_dict(),

#     "optimizer_state_dict":
#         optimizer.state_dict(),

#     "best_pcc":
#         best_pcc,

#     "patience":
#         patience

# }, CHECKPOINT_PATH)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Stores:
# - best weights
# - optimizer state
# - training progress


# ============================================================
# PATIENCE UPDATE
# ============================================================

# else:

#     patience += 1


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Counts epochs without improvement.


# ============================================================
# EARLY STOPPING
# ============================================================

# if patience >= EARLY_STOPPING:

#     break


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Stops unnecessary training.


# ------------------------------------------------------------
# WHY IMPORTANT?
# ------------------------------------------------------------

# Prevents:
# - overfitting
# - wasted compute


# ============================================================
# FINAL CHECKPOINT LOADING
# ============================================================

# checkpoint = torch.load(...)

# model.load_state_dict(...)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Ensures final testing uses:
# BEST model,
# not last model.


# ============================================================
# FINAL TEST EVALUATION
# ============================================================

# test_metrics = evaluate(test_loader)


# ------------------------------------------------------------
# PURPOSE
# ------------------------------------------------------------

# Measures final model performance.


# ============================================================
# FINAL OUTPUT
# ============================================================

# print(test_metrics)


# ------------------------------------------------------------
# EXAMPLE
# ------------------------------------------------------------

# {
#  'pcc': 0.725,
#  'scc': 0.741,
#  'rmse': 0.704,
#  'mae': 0.403
# }


# ============================================================
# MAJOR STRENGTHS
# ============================================================

# 1. Proper validation pipeline
# 2. Label normalization
# 3. AdamW optimization
# 4. Cosine scheduler
# 5. Gradient clipping
# 6. Early stopping
# 7. Checkpoint recovery
# 8. Robust regression loss


# ============================================================
# MOST IMPORTANT TRAINING IMPROVEMENTS
# ============================================================

# Compared to earlier version:

# 1. SmoothL1Loss
# 2. AdamW
# 3. Label normalization
# 4. CosineAnnealingLR
# 5. Gradient clipping

# These significantly improved:
# - training stability
# - PCC
# - convergence quality


# ============================================================
# BIGGEST CURRENT LIMITATION
# ============================================================

# Training pipeline is now strong.

# Main remaining bottleneck is:
# weak graph representations
# from preprocessing stage.


# ============================================================
# MOST IMPORTANT LESSON
# ============================================================

# Your architecture is NOT the problem anymore.

# The main limitation is:

# same ChemBERTa embedding repeated
# across all atom nodes.


# This weakens chemistry understanding
# inside graph learning.


# ============================================================
# END OF DOCUMENT
# ============================================================