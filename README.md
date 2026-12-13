# CROSSDTA: Deep Learning Framework for Drug–Target Affinity Prediction

**CROSSDTA** is a multimodal deep learning framework for predicting Drug–Target Binding Affinity (**pK<sub>d</sub>**). It combines pretrained molecular and protein foundation models (**ChemBERTa** and **ESM-2**) with **Graph Attention Networks (GAT)**, **Multi-Kernel Sequence CNNs**, and a **Bidirectional Cross-Attention Transformer** to model both structural and sequential interactions between drugs and target proteins.

The project includes:
- A PyTorch + PyTorch Geometric training and evaluation pipeline trained on the **KIBA** dataset (`best_model.pth`).
- A **Flask** inference API (`app.py`, `predict_single.py`) with **RDKit** 2D molecular visualization and physicochemical descriptors.
- A **Vite + React** web frontend (`frontend/`) with live SMILES and FASTA/amino-acid validation, quick presets, prediction history, and an interactive architecture viewer.

---

## Model Architecture

```mermaid
flowchart LR
    subgraph Inputs
        S["Drug SMILES"] --> CB["ChemBERTa (768-dim) + RDKit Graph"]
        P["Protein Sequence (≤400 AA)"] --> ESM["ESM-2 35M (480-dim) + Contact Map (>0.5)"]
    end

    subgraph Encoders
        CB --> DFE["DrugFeatureExtractor<br/>3× GATConv + MultiKernelCNN (7,11,15)"]
        ESM --> PFE["ProteinFeatureExtractor<br/>3× GATConv + MultiKernelCNN (7,11,15)"]
    end

    subgraph Fusion & Head
        DFE --> CAF["CrossAttentionFusion<br/>Bidirectional Cross-Transformer (2 layers, 4 heads)"]
        PFE --> CAF
        CAF --> POOL["Masked Mean Pooling<br/>(drug_seq, drug_graph, protein_seq, protein_graph)"]
        POOL --> MLP["AffinityPredictor MLP<br/>LayerNorm → Linear → GELU → pKd"]
    end
```

### 1. Pretrained Feature Extraction (`predict_single.py` / preprocessing)
- **Drug Representation**:
  - **SMILES → Molecular Graph**: Built with RDKit (`rdmolops.GetAdjacencyMatrix`) where atoms are nodes and chemical bonds are edges.
  - **ChemBERTa Embeddings**: `seyonec/ChemBERTa-zinc-base-v1` (max length `256`) produces a `768`-dimensional embedding, repeated across molecular graph nodes.
- **Target Protein Representation**:
  - **ESM-2 Embeddings & Contact Map**: `esm2_t12_35M_UR50D` (max length `400` amino acids) extracts `480`-dimensional layer-12 residue representations and predicts residue–residue contact maps (edges added where contact probability `> 0.5`).

### 2. Dual-Branch Encoders (`DTAmodel/encoder/`)
- **`DrugFeatureExtractor`** (`DTAmodel/encoder/drug_gnn.py`):
  - **Graph Branch**: 3 `GATConv` layers (4 heads → 4 heads → 1 head, `ReLU`, `LayerNorm`).
  - **Sequence Branch**: Linear projection + `LayerNorm` followed by `MultiKernelSequenceCNN`.
- **`ProteinFeatureExtractor`** (`DTAmodel/encoder/protein_gnn.py`):
  - **Graph Branch**: 3 `GATConv` layers (4 heads → 4 heads → 1 head, `ReLU`), linear projection, and `LayerNorm`.
  - **Sequence Branch**: Dual linear projections combined with `LayerNorm` and passed through `MultiKernelSequenceCNN`.
- **`MultiKernelSequenceCNN`** (`DTAmodel/encoder/sequence_cnn.py`):
  - Parallel 1D convolutions with kernel sizes **7, 11, and 15** averaged together and projected via a 2-layer feed-forward network to capture local motifs.

### 3. Bidirectional Cross-Attention Fusion (`DTAmodel/fusion/`)
- **`CrossAttentionFusion` & `CrossTransformerBlock`** (`DTAmodel/fusion/cross_transformer.py`, `DTAmodel/fusion/cross_attention.py`):
  - Concatenates `[drug_seq, drug_graph]` and `[protein_seq, protein_graph]` into drug and protein token streams.
  - Applies `num_layers=2` bidirectional cross-attention blocks (`num_heads=4`, `hidden_dim=64` in `best_model.pth`) with residual connections, `LayerNorm`, and GELU `FeedForwardBlock`s so drug tokens attend to protein tokens and vice versa.

### 4. Affinity Prediction Head (`DTAmodel/predictor/mlp_head.py`)
- **`AffinityPredictor`**:
  - Pools the 4 fused streams (`fused_drug_graph`, `fused_drug_seq`, `fused_protein_graph`, `fused_protein_seq`) via `masked_mean` and concatenates them (`4 × hidden_dim`).
  - Passes the combined vector through a 3-layer MLP (`LayerNorm → Linear → GELU → Dropout`) to predict normalized affinity, then denormalizes using the KIBA training statistics (`TRAIN_MEAN = 11.749991187289135`, `TRAIN_STD = 0.8026461696253904`) to output **pK<sub>d</sub>**.

---

## Project Structure

```text
G_1204 CROSS_DTA/
├── app.py                     # Flask server (serves React build + /predict API)
├── predict_single.py          # Single-pair inference (ChemBERTa + ESM-2 + DTAModel)
├── dta_model.py               # Model export wrapper (DTAModel / DTA_Model)
├── best_model.pth             # Trained model checkpoint
├── train.py                   # Training loop (AdamW, early stopping)
├── evalute.py                 # Model evaluation script
├── analysis.py                # Error analysis & plotting
├── dataset.py                 # PyTorch Geometric dataset & paired_collate
├── utils.py                   # Seed & evaluation metrics helpers
├── preprocess_entities.py     # Dataset entity preprocessing
├── generate_drug_data.py      # ChemBERTa & drug graph generation
├── generate_target_data.py    # ESM-2 & protein contact map generation
├── DTAmodel/
│   ├── model.py               # Core DTAModel class
│   ├── utils.py               # PaddedBatch, masked_mean, to_dense_batch_from_graph
│   ├── encoder/               # DrugFeatureExtractor, ProteinFeatureExtractor, MultiKernelSequenceCNN
│   ├── fusion/                # CrossAttentionFusion, CrossTransformerBlock, FeedForwardBlock
│   └── predictor/             # AffinityPredictor MLP head
├── frontend/                  # Vite + React frontend application
│   ├── src/
│   │   ├── App.jsx            # Main state, API integration, prediction history
│   │   ├── components/        # Header, ArchitecturePanel, PredictionForm, LoaderCard, PredictionResult
│   │   └── data/presets.js    # Quick presets & pKd binding strength reference ranges
│   ├── package.json
│   └── vite.config.js
├── static/images/             # Architecture diagram & project images
├── templates/index.html       # Legacy Flask template (fallback if frontend/dist is absent)
├── kiba_dataset/              # KIBA train/valid splits
├── DTAdata/                   # Contact maps & target embeddings
└── cached_graphs/             # Pre-cached PyG graph files (.pt)
```

---

## How to Run

### Prerequisites
- **Python 3.10** (Conda environment `ppi`) with:
  - `torch`, `torch_geometric`
  - `rdkit`
  - `transformers`, `fair-esm`
  - `flask`, `numpy`, `pandas`
- **Node.js & npm** (only needed if modifying/rebuilding the React frontend)
- **Pretrained models** (downloaded automatically on first run if internet is available, or loaded from cache):
  - `seyonec/ChemBERTa-zinc-base-v1` (HuggingFace)
  - `esm2_t12_35M_UR50D` (PyTorch Hub / fair-esm)

### 1. Run the Web Application (Flask + React)

Start the Flask server using the `ppi` Conda environment:

```bash
/opt/anaconda3/envs/ppi/bin/python app.py
```

Then open **http://localhost:5001** in your browser.

> `app.py` automatically serves the production React build from `frontend/dist/`.

### 2. Frontend Development Mode (Optional)

If you want to edit the React UI with hot module replacement:

```bash
cd frontend
npm install
npm run dev
```

- Vite dev server runs at **http://localhost:5173** and proxies `/predict` and `/static` requests to Flask (`http://127.0.0.1:5001`).
- To update the production bundle served by Flask:

```bash
cd frontend
npm run build
```

### 3. Training & Evaluation (Optional)

To train or evaluate the model from the `ppi` environment:

```bash
# Train the model
/opt/anaconda3/envs/ppi/bin/python train.py

# Evaluate / analyze predictions
/opt/anaconda3/envs/ppi/bin/python evalute.py
/opt/anaconda3/envs/ppi/bin/python analysis.py
```

---

## API Reference

### `POST /predict`

**Request Body (`application/json`):**
```json
{
  "smiles": "CC(=O)OC1=CC=CC=C1C(=O)O",
  "protein_sequence": "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR"
}
```

**Response (`200 OK`):**
```json
{
  "success": true,
  "pkd": 11.4566,
  "smiles_img": "<base64-encoded PNG>",
  "formula": "C9H8O4",
  "mw": 180.16,
  "atoms": 13,
  "protein_len": 142
}
```
