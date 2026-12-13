import {
  ArrowDownCircle,
  ArrowUpCircle,
  BarChart3,
  Calculator,
  Eye,
  Sigma,
  Zap,
} from 'lucide-react';
import { getBindingStrength, PKD_REFERENCE_RANGES } from '../data/presets';

export default function PredictionResult({ result }) {
  if (!result) return null;

  const strength = getBindingStrength(result.pkd);

  return (
    <div className="card glass output-card">
      <div className="card-header-row">
        <h2>
          <BarChart3 size={20} /> Prediction Output
        </h2>
        <span className="timestamp-badge">Calculated just now</span>
      </div>

      <div className="output-grid">
        <div className="score-container">
          <span className="pkd-label">Predicted Binding Affinity</span>
          <div className="pkd-value-display">
            <span className="pkd-number">{result.pkd.toFixed(2)}</span>
            <span className="pkd-unit">
              pK<sub>d</sub>
            </span>
          </div>
          <div className={`pkd-strength-badge ${strength.className}`}>
            <Zap size={14} /> {strength.label}
          </div>
        </div>

        <div className="molecule-visualizer">
          <div className="visualizer-header">
            <span>
              <Eye size={14} /> 2D Depiction (RDKit)
            </span>
          </div>
          <div className="molecule-img-wrapper">
            <img
              src={`data:image/png;base64,${result.smiles_img}`}
              alt="Molecular Structure Drawing"
            />
          </div>
        </div>
      </div>

      {/* Metadata Grid */}
      <div className="metadata-grid">
        <div className="metadata-item">
          <span className="meta-label">Formula</span>
          <span className="meta-value">{result.formula}</span>
        </div>
        <div className="metadata-item">
          <span className="meta-label">Mol. Weight</span>
          <span className="meta-value">{result.mw} g/mol</span>
        </div>
        <div className="metadata-item">
          <span className="meta-label">Heavy Atoms</span>
          <span className="meta-value">{result.atoms}</span>
        </div>
        <div className="metadata-item">
          <span className="meta-label">Protein Length</span>
          <span className="meta-value">{result.protein_len} AA</span>
        </div>
      </div>

      {/* Scientific Context & Reference Card */}
      <div className="science-info-card">
        <div className="science-info-header">
          <Calculator size={16} />
          <h3>
            pK<sub>d</sub> Binding Affinity Reference
          </h3>
        </div>

        <div className="reference-math-block">
          <div className="formula-container">
            <code>
              pK<sub>d</sub> = -log<sub>10</sub>(K<sub>d</sub>)
            </code>
          </div>
          <div className="variables-container">
            <div className="variable-item">
              <Sigma size={14} />
              <span>
                <strong>
                  K<sub>d</sub>
                </strong>{' '}
                = Dissociation Constant
              </span>
            </div>
            <div className="variable-item">
              <ArrowDownCircle size={14} />
              <span>
                <strong>
                  Lower K<sub>d</sub>
                </strong>{' '}
                = Stronger binding
              </span>
            </div>
            <div className="variable-item">
              <ArrowUpCircle size={14} />
              <span>
                <strong>
                  Higher pK<sub>d</sub>
                </strong>{' '}
                = Stronger binding
              </span>
            </div>
          </div>
        </div>

        <div className="reference-table-wrapper">
          <div className="ref-table-header">
            <span>
              pK<sub>d</sub> Value Range
            </span>
            <span>Binding Strength</span>
          </div>
          <div className="ref-table-body">
            {PKD_REFERENCE_RANGES.map((row) => (
              <div className="ref-row" key={row.range}>
                <span className="range-val">{row.range}</span>
                <span className={`strength-val ${row.badgeClass}`}>{row.label}</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
