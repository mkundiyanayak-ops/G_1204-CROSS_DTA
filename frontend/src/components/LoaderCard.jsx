import { useEffect, useState } from 'react';

const LOADER_STEPS = [
  '1. Transforming SMILES to Molecular Graph (R-GCN)...',
  '2. Extracting features using ChemBERTa model...',
  '3. Running ESM-2 model and predicting protein contact map...',
  '4. Computing Cross-Attention (Cross-Fusion module)...',
  '5. Applying prediction MLP for Drug-Target affinity (pKd)...',
];

export default function LoaderCard() {
  const [stepIndex, setStepIndex] = useState(0);

  useEffect(() => {
    const id = setInterval(() => {
      setStepIndex((prev) => (prev + 1) % LOADER_STEPS.length);
    }, 2800);
    return () => clearInterval(id);
  }, []);

  return (
    <div className="card glass loader-card" role="status" aria-live="polite">
      <div className="loader-content">
        <div className="spinner-container">
          <div className="double-bounce1" />
          <div className="double-bounce2" />
        </div>
        <h3>Analyzing Affinity...</h3>
        <p className="loader-step">{LOADER_STEPS[stepIndex]}</p>
      </div>
    </div>
  );
}
