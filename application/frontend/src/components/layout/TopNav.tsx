import React from 'react';
import { useLocation } from 'react-router-dom';
import { ShieldCheck, Activity, Terminal } from 'lucide-react';

export const TopNav: React.FC = () => {
  const location = useLocation();

  const getBreadcrumb = (path: string) => {
    switch (path) {
      case '/':
        return 'Mission Intelligence Dashboard';
      case '/analysis':
        return 'SAR Imagery Semantic Analysis Workspace';
      case '/performance':
        return 'Model Evaluation & Benchmark Telemetry';
      case '/classification':
        return 'Two-Stage Oil vs Look-Alike Discriminator';
      case '/dataset':
        return 'Synthetic Aperture Radar Dataset Manifest Explorer';
      case '/history':
        return 'Historical Telemetry & Inference Records';
      case '/registry':
        return 'Model Registry & Architecture Catalog';
      case '/settings':
        return 'System Configuration & Inference Profiles';
      default:
        return 'SAR Sentinel Mission Control';
    }
  };

  return (
    <header className="h-16 bg-[#080E1B] border-b border-border-custom px-6 flex items-center justify-between z-20 select-none">
      <div className="flex items-center space-x-3">
        <Terminal className="w-4 h-4 text-accent-cyan" />
        <h2 className="text-xs font-mono font-semibold tracking-wider text-text-primary uppercase">
          {getBreadcrumb(location.pathname)}
        </h2>
      </div>

      <div className="flex items-center space-x-4">
        {/* Active Pipeline Status */}
        <div className="hidden sm:flex items-center space-x-2 px-3 py-1 bg-[#0F1A2E] border border-border-custom rounded-full text-xs font-mono">
          <Activity className="w-3.5 h-3.5 text-accent-cyan" />
          <span className="text-text-secondary">Pipeline:</span>
          <span className="text-accent-cyan font-medium">U-Net + RF</span>
        </div>

        {/* System Health Indicator */}
        <div className="flex items-center space-x-2 px-3 py-1 bg-emerald-950/40 border border-emerald-800/50 rounded-full text-xs font-mono text-emerald-300">
          <ShieldCheck className="w-3.5 h-3.5 text-status-success" />
          <span className="hidden md:inline">SYSTEM ONLINE</span>
        </div>
      </div>
    </header>
  );
};
