# single_predict.py

import os
import torch
import numpy as np

from rdkit import Chem
from rdkit.Chem import rdmolops

from transformers import AutoTokenizer, AutoModel
import esm

from torch_geometric.data import Data, Batch

from dta_model import DTAModel


# ============================================================
# CONFIG
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

CHECKPOINT_PATH = "best_model.pth"

MAX_PROTEIN_LEN = 400
MAX_SMILES_LEN = 256

THRESHOLD = 0.5


# ============================================================
# LOAD CHEMBERTA
# ============================================================

print("\nLoading ChemBERTa...")

chem_tokenizer = AutoTokenizer.from_pretrained(
    "seyonec/ChemBERTa-zinc-base-v1",
    local_files_only=True
)

chem_model = AutoModel.from_pretrained(
    "seyonec/ChemBERTa-zinc-base-v1",
    local_files_only=True
)

chem_model = chem_model.to(DEVICE)
chem_model.eval()


# ============================================================
# LOAD ESM
# ============================================================

print("Loading ESM2...")

esm_model, alphabet = esm.pretrained.esm2_t12_35M_UR50D()

esm_model = esm_model.to(DEVICE)
esm_model.eval()

batch_converter = alphabet.get_batch_converter()


# ============================================================
# LOAD TRAIN NORMALIZATION
# ============================================================

TRAIN_MEAN = 11.749991187289135
TRAIN_STD = 0.8026461696253904

# IMPORTANT:
# Replace with ACTUAL train mean/std
# from your train_dataset


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading DTA model...")

model = DTAModel(
    drug_input_dim=768,
    target_input_dim=480,
    hidden_dim=64,
    gat_hidden_dim=64,
    num_layers=2,
    num_heads=4,
    dropout=0.1,
).to(DEVICE)

import sys
sys.modules.setdefault("numpy._core", np.core)
sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)
sys.modules.setdefault("numpy._core._multiarray_umath", np.core._multiarray_umath)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Model loaded successfully.\n")


# ============================================================
# DRUG GRAPH
# ============================================================

def create_drug_graph(smiles):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError("Invalid SMILES string")

    adjacency = rdmolops.GetAdjacencyMatrix(mol)

    edge_index = np.argwhere(adjacency == 1)

    edge_index = torch.tensor(
        edge_index.T,
        dtype=torch.long
    )

    # ========================================================
    # CHEMBERTA EMBEDDING
    # ========================================================

    inputs = chem_tokenizer(
        smiles,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_SMILES_LEN
    )

    inputs = {
        k: v.to(DEVICE)
        for k, v in inputs.items()
    }

    with torch.no_grad():

        outputs = chem_model(**inputs)

    embedding = (
        outputs.last_hidden_state
        .mean(dim=1)
        .squeeze()
        .cpu()
        .numpy()
    )

    # ========================================================
    # REPEAT EMBEDDING ACROSS NODES
    # ========================================================

    num_nodes = adjacency.shape[0]

    x = np.repeat(
        embedding.reshape(1, -1),
        num_nodes,
        axis=0
    )

    x = torch.tensor(
        x,
        dtype=torch.float32
    )

    graph = Data(
        x=x,
        edge_index=edge_index
    )

    return graph


# ============================================================
# PROTEIN GRAPH
# ============================================================

def create_protein_graph(sequence):

    sequence = sequence[:MAX_PROTEIN_LEN]

    data = [("protein", sequence)]

    _, _, tokens = batch_converter(data)

    tokens = tokens.to(DEVICE)

    with torch.no_grad():

        results = esm_model(
            tokens,
            repr_layers=[12],
            return_contacts=True
        )

    contact_map = (
        results["contacts"][0]
        .cpu()
        .numpy()
    )

    adjacency = (
        contact_map > THRESHOLD
    ).astype(int)

    edge_index = np.argwhere(adjacency == 1)

    edge_index = torch.tensor(
        edge_index.T,
        dtype=torch.long
    )

    embedding = (
        results["representations"][12][0]
        .cpu()
        .numpy()
    )

    num_nodes = adjacency.shape[0]

    x = torch.tensor(
        embedding[:num_nodes],
        dtype=torch.float32
    )

    graph = Data(
        x=x,
        edge_index=edge_index
    )

    return graph


# ============================================================
# PREDICTION FUNCTION
# ============================================================

@torch.no_grad()
def predict_affinity(smiles, protein_sequence):

    print("\nGenerating drug graph...")
    drug_graph = create_drug_graph(smiles)

    print("Generating protein graph...")
    protein_graph = create_protein_graph(protein_sequence)

    drug_batch = Batch.from_data_list(
        [drug_graph]
    ).to(DEVICE)

    protein_batch = Batch.from_data_list(
        [protein_graph]
    ).to(DEVICE)

    print("Running inference...")

    prediction = model(
        drug_batch,
        protein_batch
    )

    prediction = prediction.item()

    # ========================================================
    # DENORMALIZE
    # ========================================================

    prediction = (
        prediction * TRAIN_STD
    ) + TRAIN_MEAN

    return prediction


# ============================================================
# USER INPUT
# ============================================================

if __name__ == "__main__":

    smiles = input("\nEnter SMILES:\n")

    protein = input("\nEnter Protein Sequence:\n")

    affinity = predict_affinity(
        smiles,
        protein
    )

    print("\n===================================")
    print(f"Predicted Affinity: {affinity:.4f}")
    print("===================================\n")