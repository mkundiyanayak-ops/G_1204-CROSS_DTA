# evaluate_test.py

import torch
import numpy as np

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

mean = train_dataset.mean
std = train_dataset.std


# ============================================================
# LOAD TEST DATASET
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
print("MODEL LOADED SUCCESSFULLY")
print("===================================\n")


# ============================================================
# EVALUATION
# ============================================================

@torch.no_grad()
def evaluate():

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

def compute_metrics(y_true, y_pred):

    pcc = pearsonr(
        y_true,
        y_pred
    )[0]

    scc = spearmanr(
        y_true,
        y_pred
    )[0]

    mse = mean_squared_error(
        y_true,
        y_pred
    )

    rmse = np.sqrt(mse)

    mae = mean_absolute_error(
        y_true,
        y_pred
    )

    r2 = r2_score(
        y_true,
        y_pred
    )

    errors = np.abs(y_true - y_pred)

    return {

        "PCC": pcc,

        "SCC": scc,

        "MSE": mse,

        "RMSE": rmse,

        "MAE": mae,

        "R2_SCORE": r2,

        "MEAN_ERROR": np.mean(errors),

        "MEDIAN_ERROR": np.median(errors),

        "STD_ERROR": np.std(errors),

        "MAX_ERROR": np.max(errors),

        "MIN_ERROR": np.min(errors),

        "NUM_SAMPLES": len(y_true)
    }


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("Running evaluation...\n")

    y_pred, y_true = evaluate()

    metrics = compute_metrics(
        y_true,
        y_pred
    )

    print("\n===================================")
    print("FINAL TEST METRICS")
    print("===================================\n")

    for key, value in metrics.items():

        if isinstance(value, float):

            print(f"{key}: {value:.6f}")

        else:

            print(f"{key}: {value}")

    print("\n===================================")
    print("EVALUATION COMPLETE")
    print("===================================\n")