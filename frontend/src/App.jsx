import { useRef, useState } from 'react';
import { AlertTriangle } from 'lucide-react';
import Header from './components/Header';
import ArchitecturePanel from './components/ArchitecturePanel';
import PredictionForm from './components/PredictionForm';
import LoaderCard from './components/LoaderCard';
import PredictionResult from './components/PredictionResult';

const HISTORY_STORAGE_KEY = 'crossdta_recent_predictions';

function loadInitialHistory() {
  try {
    const raw = localStorage.getItem(HISTORY_STORAGE_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch {
    return [];
  }
}

export default function App() {
  const [smiles, setSmiles] = useState('');
  const [protein, setProtein] = useState('');
  const [activePresetId, setActivePresetId] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState(loadInitialHistory);

  const resultRef = useRef(null);

  const handleSmilesChange = (val) => {
    setSmiles(val);
    setActivePresetId(null);
  };

  const handleProteinChange = (val) => {
    setProtein(val);
    setActivePresetId(null);
  };

  const handleSelectPreset = (preset) => {
    setSmiles(preset.smiles);
    setProtein(preset.protein);
    setActivePresetId(preset.id);
    setError(null);
  };

  const handleSelectHistory = (item) => {
    setSmiles(item.smiles);
    setProtein(item.protein);
    setActivePresetId(null);
    setError(null);
  };

  const handleSubmit = async ({ smiles: cleanSmiles, protein_sequence }) => {
    setIsLoading(true);
    setError(null);
    setResult(null);

    try {
      const response = await fetch('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          smiles: cleanSmiles,
          protein_sequence,
        }),
      });

      const data = await response.json();

      if (!response.ok || !data.success) {
        setError(data.error || 'An unknown error occurred during prediction.');
        return;
      }

      setResult(data);

      const newEntry = {
        id: Date.now(),
        smiles: cleanSmiles,
        protein: protein_sequence,
        formula: data.formula,
        pkd: data.pkd,
      };
      setHistory((prev) => {
        const deduped = prev.filter(
          (h) => !(h.smiles === cleanSmiles && h.protein === protein_sequence)
        );
        const updated = [newEntry, ...deduped].slice(0, 5);
        try {
          localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(updated));
        } catch {
          // Ignore storage quota errors
        }
        return updated;
      });

      setTimeout(() => {
        resultRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }, 60);
    } catch (err) {
      console.error(err);
      setError('Connection error. Ensure the server is running and models are initialized.');
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="app-container">
      <Header />

      <main className="app-main">
        <ArchitecturePanel />

        <section className="panel-right">
          <PredictionForm
            smiles={smiles}
            protein={protein}
            activePresetId={activePresetId}
            isLoading={isLoading}
            history={history}
            onSmilesChange={handleSmilesChange}
            onProteinChange={handleProteinChange}
            onSelectPreset={handleSelectPreset}
            onSelectHistory={handleSelectHistory}
            onSubmit={handleSubmit}
          />

          {isLoading && <LoaderCard />}

          {error && (
            <div className="error-box" role="alert">
              <AlertTriangle size={18} />
              <span>{error}</span>
            </div>
          )}

          <div ref={resultRef}>
            <PredictionResult result={result} />
          </div>
        </section>
      </main>
    </div>
  );
}
