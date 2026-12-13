import { useMemo, useState } from 'react';
import {
  Atom,
  Check,
  Copy,
  Dna,
  FlaskConical,
  History,
  PlayCircle,
  Sparkles,
  X,
} from 'lucide-react';
import { PRESETS } from '../data/presets';

const VALID_AA_REGEX = /^[ACDEFGHIKLMNPQRSTVWYX]+$/;

function cleanFastaOrWhitespace(raw) {
  const lines = raw.split(/\r?\n/);
  const seqLines = lines.filter((line) => !line.trim().startsWith('>'));
  return seqLines.join('').replace(/\s+/g, '').toUpperCase();
}

export default function PredictionForm({
  smiles,
  protein,
  activePresetId,
  isLoading,
  history,
  onSmilesChange,
  onProteinChange,
  onSelectPreset,
  onSelectHistory,
  onSubmit,
}) {
  const [copiedField, setCopiedField] = useState(null);

  const trimmedSmiles = smiles.trim();
  const hasFastaHeader = useMemo(
    () => protein.split(/\r?\n/).some((line) => line.trim().startsWith('>')),
    [protein]
  );

  const cleanedProtein = useMemo(() => cleanFastaOrWhitespace(protein), [protein]);

  const invalidProteinChars = useMemo(() => {
    if (!cleanedProtein) return [];
    const invalid = new Set();
    for (const ch of cleanedProtein) {
      if (!VALID_AA_REGEX.test(ch)) invalid.add(ch);
    }
    return Array.from(invalid);
  }, [cleanedProtein]);

  const smilesError = useMemo(() => {
    if (!smiles) return null;
    if (!trimmedSmiles) return 'SMILES string cannot be only whitespace.';
    if (/\s/.test(trimmedSmiles)) return 'SMILES string should not contain spaces.';
    return null;
  }, [smiles, trimmedSmiles]);

  const proteinError = useMemo(() => {
    if (!protein) return null;
    if (hasFastaHeader) {
      return 'FASTA header detected (>...). Click "Clean FASTA" to strip header lines.';
    }
    if (invalidProteinChars.length > 0) {
      return `Invalid amino acid character(s): ${invalidProteinChars.join(', ')}`;
    }
    return null;
  }, [protein, hasFastaHeader, invalidProteinChars]);

  const canSubmit =
    !isLoading &&
    trimmedSmiles.length > 0 &&
    cleanedProtein.length > 0 &&
    !smilesError &&
    invalidProteinChars.length === 0 &&
    !hasFastaHeader;

  const handleCopy = async (field, value) => {
    if (!value) return;
    try {
      await navigator.clipboard.writeText(value);
      setCopiedField(field);
      setTimeout(() => setCopiedField(null), 1500);
    } catch {
      // Clipboard API may be unavailable in some contexts
    }
  };

  const handleFormSubmit = (e) => {
    e.preventDefault();
    if (!canSubmit) return;
    onSubmit({
      smiles: trimmedSmiles,
      protein_sequence: cleanedProtein,
    });
  };

  return (
    <div className="card glass input-card">
      <div className="card-header">
        <h2>
          <FlaskConical size={20} /> Affinity Predictor
        </h2>
        <p className="subtitle">
          Enter a drug SMILES string and target protein sequence to compute binding affinity (pK
          <sub>d</sub>).
        </p>
      </div>

      {/* Quick Presets */}
      <div className="presets-section">
        <span className="presets-label">Quick Presets</span>
        <div className="preset-chips">
          {PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              className={`preset-chip ${activePresetId === preset.id ? 'active' : ''}`}
              onClick={() => onSelectPreset(preset)}
              disabled={isLoading}
            >
              <span className="preset-title">{preset.title}</span>
              <span className="preset-desc">{preset.desc}</span>
            </button>
          ))}
        </div>
      </div>

      {/* Controlled React Form */}
      <form className="prediction-form" onSubmit={handleFormSubmit} noValidate>
        {/* SMILES Input */}
        <div className="form-group">
          <div className="label-row">
            <label htmlFor="smiles">
              <Atom size={16} /> Drug SMILES String
            </label>
            <span className="input-counter">
              {trimmedSmiles.length} chars
            </span>
          </div>

          <div className={`input-with-actions ${smilesError ? 'has-error' : ''}`}>
            <input
              id="smiles"
              name="smiles"
              type="text"
              value={smiles}
              onChange={(e) => onSmilesChange(e.target.value)}
              placeholder="e.g. CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)..."
              spellCheck={false}
              autoComplete="off"
              disabled={isLoading}
              required
            />
            <div className="input-action-btns">
              {smiles && (
                <>
                  <button
                    type="button"
                    className="icon-btn"
                    onClick={() => handleCopy('smiles', trimmedSmiles)}
                    title="Copy SMILES"
                    aria-label="Copy SMILES"
                  >
                    {copiedField === 'smiles' ? <Check size={15} /> : <Copy size={15} />}
                  </button>
                  <button
                    type="button"
                    className="icon-btn clear"
                    onClick={() => onSmilesChange('')}
                    disabled={isLoading}
                    title="Clear SMILES"
                    aria-label="Clear SMILES"
                  >
                    <X size={15} />
                  </button>
                </>
              )}
            </div>
          </div>

          {smilesError && <p className="field-feedback error">{smilesError}</p>}
        </div>

        {/* Protein Sequence Input */}
        <div className="form-group">
          <div className="label-row">
            <label htmlFor="protein">
              <Dna size={16} /> Target Protein Sequence
            </label>
            <div className="label-tools">
              {hasFastaHeader && (
                <button
                  type="button"
                  className="mini-action-btn"
                  onClick={() => onProteinChange(cleanedProtein)}
                  disabled={isLoading}
                >
                  <Sparkles size={12} /> Clean FASTA
                </button>
              )}
              <span
                className={`input-counter ${cleanedProtein.length > 400 ? 'warn' : ''}`}
                title={
                  cleanedProtein.length > 400
                    ? 'Model truncates protein sequences to the first 400 amino acids.'
                    : undefined
                }
              >
                {cleanedProtein.length} AA{cleanedProtein.length > 400 ? ' (max 400 used)' : ''}
              </span>
            </div>
          </div>

          <div className={`input-with-actions textarea-wrap ${proteinError ? 'has-error' : ''}`}>
            <textarea
              id="protein"
              name="protein_sequence"
              rows={5}
              value={protein}
              onChange={(e) => onProteinChange(e.target.value)}
              placeholder="e.g. SPNYDKWEMERTDITMKHKLGGGQYGE... (or paste FASTA)"
              spellCheck={false}
              disabled={isLoading}
              required
            />
            <div className="input-action-btns textarea-btns">
              {protein && (
                <>
                  <button
                    type="button"
                    className="icon-btn"
                    onClick={() => handleCopy('protein', cleanedProtein)}
                    title="Copy Sequence"
                    aria-label="Copy Protein Sequence"
                  >
                    {copiedField === 'protein' ? <Check size={15} /> : <Copy size={15} />}
                  </button>
                  <button
                    type="button"
                    className="icon-btn clear"
                    onClick={() => onProteinChange('')}
                    disabled={isLoading}
                    title="Clear Protein Sequence"
                    aria-label="Clear Protein Sequence"
                  >
                    <X size={15} />
                  </button>
                </>
              )}
            </div>
          </div>

          {proteinError && <p className="field-feedback error">{proteinError}</p>}
        </div>

        {/* Submit */}
        <button type="submit" className="btn-predict" disabled={!canSubmit}>
          <span>{isLoading ? 'Running Inference...' : 'Run Affinity Prediction (pKd)'}</span>
          <PlayCircle size={18} />
        </button>
      </form>

      {/* Recent Runs */}
      {history.length > 0 && (
        <div className="history-section">
          <div className="history-header">
            <History size={14} />
            <span>Recent Inputs</span>
          </div>
          <div className="history-list">
            {history.map((item) => (
              <button
                key={item.id}
                type="button"
                className="history-chip"
                onClick={() => onSelectHistory(item)}
                disabled={isLoading}
                title={`SMILES: ${item.smiles}`}
              >
                <span className="history-formula">{item.formula}</span>
                <span className="history-pkd">pKd {item.pkd.toFixed(2)}</span>
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
