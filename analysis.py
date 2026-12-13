# prediction_statistics.py

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from torch.utils.data import DataLoader

from dataset import DTADataset, paired_collate
from dta_model import DTAModel


# ============================================================
# CONFIG
# ============================================================

CHECKPOINT_PATH = "best_model.pth"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

BATCH_SIZE = 64


# ============================================================
# LOAD TRAIN DATA FOR NORMALIZATION
# ============================================================

train_dataset = DTADataset("train")

test_dataset = DTADataset(
    "test",
    mean=train_dataset.mean,
    std=train_dataset.std
)

mean = train_dataset.mean
std = train_dataset.std


# ============================================================
# LOAD TEST DATA
# ============================================================

test_dataset = DTADataset(
    split="test",
    mean=mean,
    std=std
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=paired_collate
)


# ============================================================
# LOAD MODEL
# ============================================================

model = DTAModel(
    drug_input_dim=768,
    target_input_dim=480,
    hidden_dim=64,
    gat_hidden_dim=64,
    num_layers=2,
    num_heads=4,
    dropout=0.1,
).to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("\n===================================")
print("MODEL LOADED")
print("===================================\n")


# ============================================================
# RUN PREDICTIONS
# ============================================================

@torch.no_grad()
def predict():

    predictions = []
    targets = []

    for drug_batch, target_batch, labels in test_loader:

        drug_batch = drug_batch.to(DEVICE)
        target_batch = target_batch.to(DEVICE)

        outputs = model(
            drug_batch,
            target_batch
        )

        predictions.extend(
            outputs.cpu().numpy()
        )

        targets.extend(
            labels.numpy()
        )

    predictions = np.array(predictions)
    targets = np.array(targets)

    # ========================================================
    # DENORMALIZE
    # ========================================================

    predictions = (
        predictions * std
    ) + mean

    targets = (
        targets * std
    ) + mean

    return predictions, targets


# ============================================================
# METRICS
# ============================================================

def compute_statistics(y_true, y_pred):

    pcc = pearsonr(y_true, y_pred)[0]

    scc = spearmanr(y_true, y_pred)[0]

    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    mae = mean_absolute_error(
        y_true,
        y_pred
    )

    r2 = r2_score(
        y_true,
        y_pred
    )

    mse = mean_squared_error(
        y_true,
        y_pred
    )

    errors = np.abs(y_true - y_pred)

    stats = {

        "PCC": pcc,

        "SCC": scc,

        "RMSE": rmse,

        "MAE": mae,

        "MSE": mse,

        "R2_SCORE": r2,

        "MEAN_ERROR": np.mean(errors),

        "MEDIAN_ERROR": np.median(errors),

        "MAX_ERROR": np.max(errors),

        "MIN_ERROR": np.min(errors),

        "STD_ERROR": np.std(errors),

        "NUM_SAMPLES": len(y_true),
    }

    return stats


# ============================================================
# SAVE CSV
# ============================================================

def save_predictions(y_true, y_pred):

    errors = np.abs(y_true - y_pred)

    df = pd.DataFrame({

        "True_Affinity": y_true,

        "Predicted_Affinity": y_pred,

        "Absolute_Error": errors
    })

    df.to_csv(
        "prediction_results.csv",
        index=False
    )

    print("\nSaved:")
    print("prediction_results.csv")


# ============================================================
# PLOT SCATTER
# ============================================================

def plot_predictions(y_true, y_pred):

    plt.figure(figsize=(8, 8))

    plt.scatter(
        y_true,
        y_pred,
        alpha=0.5
    )

    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())

    plt.plot(
        [min_val, max_val],
        [min_val, max_val]
    )

    plt.xlabel("True Affinity")

    plt.ylabel("Predicted Affinity")

    plt.title("True vs Predicted Affinity")

    plt.grid(True)

    plt.savefig(
        "prediction_scatter.png",
        dpi=300
    )

    plt.close()

    print("Saved:")
    print("prediction_scatter.png")


# ============================================================
# PLOT ERROR DISTRIBUTION
# ============================================================

def plot_error_distribution(y_true, y_pred):

    errors = np.abs(y_true - y_pred)

    plt.figure(figsize=(8, 6))

    plt.hist(
        errors,
        bins=50
    )

    plt.xlabel("Absolute Error")

    plt.ylabel("Frequency")

    plt.title("Prediction Error Distribution")

    plt.grid(True)

    plt.savefig(
        "error_distribution.png",
        dpi=300
    )

    plt.close()

    print("Saved:")
    print("error_distribution.png")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("Running predictions...\n")

    y_pred, y_true = predict()

    print("Computing statistics...\n")

    stats = compute_statistics(
        y_true,
        y_pred
    )

    print("\n===================================")
    print("FINAL STATISTICS")
    print("===================================\n")

    for key, value in stats.items():

        if isinstance(value, float):

            print(f"{key}: {value:.6f}")

        else:

            print(f"{key}: {value}")

    save_predictions(
        y_true,
        y_pred
    )

    plot_predictions(
        y_true,
        y_pred
    )

    plot_error_distribution(
        y_true,
        y_pred
    )

    print("\n===================================")
    print("ANALYSIS COMPLETE")
    print("===================================\n")