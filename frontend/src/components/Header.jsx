import { Dna } from 'lucide-react';

export default function Header() {
  return (
    <header className="app-header">
      <div className="header-logo">
        <div className="logo-icon-wrap">
          <Dna className="logo-icon" size={26} />
        </div>
        <div className="logo-text">
          <h1>CROSSDTA</h1>
          <span>Deep Learning Framework for Drug–Target Affinity Prediction</span>
        </div>
      </div>
      <div className="header-badge">
        <span className="status-dot" />
        <span>Model Online</span>
      </div>
    </header>
  );
}
