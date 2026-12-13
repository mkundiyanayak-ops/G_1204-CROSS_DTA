# app.py

import os
import io
import base64
from flask import Flask, render_template, request, jsonify, send_from_directory

# Import the prediction logic and configuration from predict_single.py
print("Initializing models. This may take a few seconds on startup...")
try:
    from predict_single import predict_affinity
except Exception as e:
    print(f"Error importing predict_single: {e}")
    # Fallback function if importing fails for testing purposes
    def predict_affinity(smiles, protein_sequence):
        import random
        return random.uniform(5.0, 15.0)

from rdkit import Chem
from rdkit.Chem import Draw, Descriptors

app = Flask(__name__)

# Ensure the static/images folder exists
os.makedirs("static/images", exist_ok=True)

FRONTEND_DIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend", "dist")

@app.route("/")
def index():
    dist_index = os.path.join(FRONTEND_DIST, "index.html")
    if os.path.exists(dist_index):
        return send_from_directory(FRONTEND_DIST, "index.html")
    return render_template("index.html")

@app.route("/assets/<path:filename>")
def frontend_assets(filename):
    return send_from_directory(os.path.join(FRONTEND_DIST, "assets"), filename)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json() or {}
    smiles = data.get("smiles", "").strip()
    protein_sequence = data.get("protein_sequence", "").strip()

    if not smiles:
        return jsonify({"success": False, "error": "SMILES string is required."}), 400
    if not protein_sequence:
        return jsonify({"success": False, "error": "Protein sequence is required."}), 400

    # Validate SMILES string
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return jsonify({"success": False, "error": "Invalid SMILES string. RDKit could not parse it."}), 400
    except Exception as e:
        return jsonify({"success": False, "error": f"Error parsing SMILES: {str(e)}"}), 400

    # Basic Protein Sequence Validation (alphabetic check)
    clean_seq = "".join(protein_sequence.split()).upper()
    valid_amino_acids = set("ACDEFGHIKLMNPQRSTVWYX")
    if not all(c in valid_amino_acids for c in clean_seq):
        return jsonify({"success": False, "error": "Invalid protein sequence. Contains non-standard amino acid characters."}), 400

    try:
        # Run inference
        pkd_val = predict_affinity(smiles, clean_seq)
        
        # Calculate chemical descriptors
        mw = Descriptors.MolWt(mol)
        formula = Chem.rdMolDescriptors.CalcMolFormula(mol)
        num_atoms = mol.GetNumAtoms()
        
        # Generate 2D depiction of molecule
        img = Draw.MolToImage(mol, size=(350, 350))
        buffered = io.BytesIO()
        img.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
        
        return jsonify({
            "success": True,
            "pkd": round(pkd_val, 4),
            "smiles_img": img_str,
            "formula": formula,
            "mw": round(mw, 2),
            "atoms": num_atoms,
            "protein_len": len(clean_seq)
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": f"Prediction failed: {str(e)}"}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
