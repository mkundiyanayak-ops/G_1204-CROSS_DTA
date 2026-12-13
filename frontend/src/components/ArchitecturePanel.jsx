import { useState } from 'react';
import { Maximize2, Network, X, ZoomIn } from 'lucide-react';

export default function ArchitecturePanel() {
  const [isZoomed, setIsZoomed] = useState(false);

  return (
    <>
      <section className="panel-left">
        <div className="card glass architecture-card">
          <div className="card-header-row">
            <h2>
              <Network size={20} /> Model Architecture
            </h2>
            <span className="zoom-hint">
              <ZoomIn size={14} /> Click to Zoom
            </span>
          </div>

          <button
            type="button"
            className="architecture-img-container"
            onClick={() => setIsZoomed(true)}
            aria-label="Zoom CROSSDTA Architecture Diagram"
          >
            <img
              src="/static/images/architecture.png"
              alt="CROSSDTA Architecture Diagram"
              className="architecture-img"
            />
            <div className="image-overlay">
              <Maximize2 className="expand-icon" size={28} />
            </div>
          </button>

          <div className="architecture-footer">
            <p>
              <strong>CROSSDTA pipeline</strong> maps drug SMILES via GCN/ChemBERTa &amp; target
              proteins via ESM2/GAT, fusing them through a Cross-Attention module for pK<sub>d</sub>{' '}
              prediction.
            </p>
          </div>
        </div>
      </section>

      {isZoomed && (
        <div
          className="modal"
          role="dialog"
          aria-modal="true"
          onClick={() => setIsZoomed(false)}
        >
          <button
            type="button"
            className="close-modal"
            onClick={() => setIsZoomed(false)}
            aria-label="Close modal"
          >
            <X size={28} />
          </button>
          <img
            className="modal-content"
            src="/static/images/architecture.png"
            alt="CROSSDTA Architecture Diagram Enlarged"
            onClick={(e) => e.stopPropagation()}
          />
          <div className="modal-caption">
            CROSSDTA Framework: Deep Learning Architecture for Drug-Target Affinity Prediction
          </div>
        </div>
      )}
    </>
  );
}
