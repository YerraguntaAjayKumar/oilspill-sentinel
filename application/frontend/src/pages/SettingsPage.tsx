import React, { useState, useEffect } from 'react';
import { Settings, Save, RotateCcw, CheckCircle, Wifi, Server, Database } from 'lucide-react';

export const SettingsPage: React.FC = () => {
  const [apiUrl, setApiUrl] = useState('http://localhost:8000');
  const [defaultThreshold, setDefaultThreshold] = useState(0.60);
  const [inferenceMode, setInferenceMode] = useState<'demo' | 'live'>('demo');
  const [maxUploadMB, setMaxUploadMB] = useState(500);
  const [saved, setSaved] = useState(false);

  useEffect(() => {
    const savedUrl = localStorage.getItem('sar_api_url');
    if (savedUrl) setApiUrl(savedUrl);
    const savedThresh = localStorage.getItem('sar_default_threshold');
    if (savedThresh) setDefaultThreshold(parseFloat(savedThresh));
    const savedMode = localStorage.getItem('sar_inference_mode') as 'demo' | 'live' | null;
    if (savedMode) setInferenceMode(savedMode);
  }, []);

  const handleSave = () => {
    localStorage.setItem('sar_api_url', apiUrl);
    localStorage.setItem('sar_default_threshold', defaultThreshold.toString());
    localStorage.setItem('sar_inference_mode', inferenceMode);
    setSaved(true);
    setTimeout(() => setSaved(false), 2500);
  };

  const handleReset = () => {
    setApiUrl('http://localhost:8000');
    setDefaultThreshold(0.60);
    setInferenceMode('demo');
    setMaxUploadMB(500);
    localStorage.clear();
  };

  return (
    <div className="space-y-6 max-w-4xl">
      {/* Header Banner */}
      <div className="p-5 bg-bg-card border border-border-custom rounded-lg space-y-1">
        <h2 className="text-base font-bold text-text-primary uppercase tracking-wide font-mono flex items-center space-x-2">
          <Settings className="w-5 h-5 text-accent-cyan" />
          <span>System Configuration & Operational Profiles</span>
        </h2>
        <p className="text-xs text-text-secondary">
          Configure API endpoints, default inference probability cutoffs, and execution profiles for the SAR Sentinel platform.
        </p>
      </div>

      {/* Configuration Form */}
      <div className="bg-bg-card border border-border-custom rounded-lg p-6 shadow-lg space-y-6">
        <div className="space-y-4 font-mono text-xs">
          {/* Backend API Endpoint */}
          <div className="space-y-1.5">
            <label className="text-text-primary font-semibold flex items-center space-x-2">
              <Server className="w-4 h-4 text-accent-cyan" />
              <span>FastAPI Backend URL</span>
            </label>
            <input
              type="text"
              value={apiUrl}
              onChange={(e) => setApiUrl(e.target.value)}
              className="w-full bg-[#0D1627] border border-border-custom rounded p-2.5 text-text-primary outline-none focus:border-accent-cyan"
              placeholder="http://localhost:8000"
            />
            <p className="text-[11px] text-text-secondary">
              REST endpoint hosting FastAPI inference routes and dataset manifest queries.
            </p>
          </div>

          {/* Default Threshold */}
          <div className="space-y-1.5 pt-3 border-t border-border-custom/50">
            <div className="flex justify-between items-center">
              <label className="text-text-primary font-semibold">
                Default Segmentation Threshold (τ)
              </label>
              <span className="text-accent-cyan font-bold bg-cyan-950/60 px-2 py-0.5 rounded border border-cyan-800">
                {defaultThreshold.toFixed(2)}
              </span>
            </div>
            <input
              type="range"
              min="0.10"
              max="0.90"
              step="0.05"
              value={defaultThreshold}
              onChange={(e) => setDefaultThreshold(parseFloat(e.target.value))}
              className="w-full accent-accent-cyan cursor-pointer"
            />
            <p className="text-[11px] text-text-secondary">
              Reported optimum: 0.60 (Dice: 0.8387, Precision: 0.8093, Recall: 0.8704).
            </p>
          </div>

          {/* Execution Mode */}
          <div className="space-y-2 pt-3 border-t border-border-custom/50">
            <label className="text-text-primary font-semibold block">Inference Execution Engine</label>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div
                onClick={() => setInferenceMode('demo')}
                className={`p-4 rounded-lg border cursor-pointer transition-all ${
                  inferenceMode === 'demo'
                    ? 'border-accent-cyan bg-cyan-950/20'
                    : 'border-border-custom bg-[#0D1627] hover:border-slate-600'
                }`}
              >
                <div className="font-bold text-text-primary mb-1">Demonstration Mode (Safe)</div>
                <p className="text-[11px] text-text-secondary leading-relaxed">
                  Operates immediately without requiring GPU, PyTorch, or MongoDB running locally. Uses verified sample telemetry and realistic masks.
                </p>
              </div>

              <div
                onClick={() => setInferenceMode('live')}
                className={`p-4 rounded-lg border cursor-pointer transition-all ${
                  inferenceMode === 'live'
                    ? 'border-accent-cyan bg-cyan-950/20'
                    : 'border-border-custom bg-[#0D1627] hover:border-slate-600'
                }`}
              >
                <div className="font-bold text-text-primary mb-1">Live PyTorch Model Engine</div>
                <p className="text-[11px] text-text-secondary leading-relaxed">
                  Executes forward pass directly against `unet_deep_sar_sentinel_best.pth` and `oil_spill_random_forest.joblib`.
                </p>
              </div>
            </div>
          </div>

          {/* Max Upload Limit */}
          <div className="space-y-1.5 pt-3 border-t border-border-custom/50">
            <label className="text-text-primary font-semibold">Max Upload Size Limit</label>
            <div className="flex items-center space-x-2">
              <input
                type="number"
                value={maxUploadMB}
                onChange={(e) => setMaxUploadMB(parseInt(e.target.value) || 500)}
                className="w-32 bg-[#0D1627] border border-border-custom rounded p-2 text-text-primary outline-none focus:border-accent-cyan"
              />
              <span className="text-text-secondary">MB (GeoTIFF multi-band imagery)</span>
            </div>
          </div>
        </div>

        {/* Action Buttons */}
        <div className="flex items-center justify-between pt-4 border-t border-border-custom">
          <button
            onClick={handleReset}
            className="inline-flex items-center space-x-2 px-4 py-2 bg-slate-800 hover:bg-slate-700 text-text-secondary rounded text-xs font-mono font-medium transition-colors"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            <span>Restore Defaults</span>
          </button>

          <div className="flex items-center space-x-3">
            {saved && (
              <span className="text-xs font-mono text-status-success flex items-center space-x-1">
                <CheckCircle className="w-4 h-4" />
                <span>Configuration Saved</span>
              </span>
            )}
            <button
              onClick={handleSave}
              className="inline-flex items-center space-x-2 px-5 py-2.5 bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-white font-mono font-bold text-xs uppercase tracking-wider rounded-lg shadow-md transition-all"
            >
              <Save className="w-4 h-4" />
              <span>Save Configuration</span>
            </button>
          </div>
        </div>
      </div>

      {/* System Diagnostics Info */}
      <div className="bg-[#090F1C] border border-border-custom rounded-lg p-5 font-mono text-xs space-y-3">
        <span className="text-text-secondary font-semibold uppercase tracking-wider block">
          Platform Architecture Decoupling Guarantee
        </span>
        <ul className="space-y-1 text-text-secondary text-[11px] list-disc list-inside">
          <li>Application code lives strictly within <code className="text-accent-cyan">application/</code></li>
          <li>All original training scripts, datasets, and models in repository root are untouched</li>
          <li>Independent virtual environment isolation protects ML pipelines from web dependencies</li>
        </ul>
      </div>
    </div>
  );
};
