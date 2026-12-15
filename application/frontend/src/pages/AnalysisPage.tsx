import React, { useState, useEffect } from 'react';
import { Link } from 'react-router-dom';
import { Play, AlertTriangle, RefreshCw, Info, ServerCrash } from 'lucide-react';
import { FileUpload } from '../components/ui/FileUpload';
import { ImageViewer } from '../components/ui/ImageViewer';
import { StatusBadge } from '../components/ui/StatusBadge';
import {
  uploadSarImage,
  runPrediction,
  getVisualizationUrl,
  getRegions,
} from '../api/analysis';
import { listModels, listPreprocessingProfiles } from '../api/models';
import { ModelEntry, PredictionResult, RegionResult } from '../types';

const labelStyle = (label: string): string => {
  if (label === 'oil') return 'text-orange-400 bg-orange-950/40 border-orange-800/50';
  if (label === 'lookalike') return 'text-sky-400 bg-sky-950/40 border-sky-800/50';
  return 'text-slate-400 bg-slate-800/40 border-slate-700/50';
};

export const AnalysisPage: React.FC = () => {
  const [models, setModels] = useState<ModelEntry[]>([]);
  const [profiles, setProfiles] = useState<any[]>([]);
  const [selectedModel, setSelectedModel] = useState<string>('deep_sar_unet_v1');
  const [selectedProfile, setSelectedProfile] = useState<string>('deep_sar_png_v1');
  const [threshold, setThreshold] = useState<number>(0.60);

  const [analysisId, setAnalysisId] = useState<string | null>(null);
  const [imageMeta, setImageMeta] = useState<any | null>(null);

  const [isUploading, setIsUploading] = useState(false);
  const [isPredicting, setIsPredicting] = useState(false);
  const [predictionResult, setPredictionResult] = useState<PredictionResult | null>(null);
  const [regions, setRegions] = useState<RegionResult[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    listModels('segmentation')
      .then((res) => {
        if (res.success && res.data.length > 0) {
          setModels(res.data);
          const active = res.data.find((m) => m.is_active);
          if (active) setSelectedModel(active.model_id);
        }
      })
      .catch(() => setModels([]));

    listPreprocessingProfiles()
      .then((res) => {
        if (res.success && res.data) setProfiles(res.data);
      })
      .catch(() => setProfiles([]));
  }, []);

  const handleFileSelect = async (file: File) => {
    setError(null);
    setPredictionResult(null);
    setRegions([]);
    setAnalysisId(null);
    setImageMeta(null);
    setIsUploading(true);

    try {
      const res = await uploadSarImage(file, threshold, selectedModel, selectedProfile);
      if (res.success && res.data) {
        setAnalysisId(res.data.analysis_id);
        setImageMeta(res.data);
      } else {
        setError('Upload did not return an analysis id.');
      }
    } catch (err: any) {
      const detail = err?.response?.data?.detail || err.message;
      setError(`Upload failed: ${detail}. Ensure the backend is running at the configured API URL.`);
    } finally {
      setIsUploading(false);
    }
  };

  const handleRunInference = async () => {
    if (!analysisId) return;
    setIsPredicting(true);
    setError(null);

    try {
      const res = await runPrediction(analysisId, threshold, selectedModel, selectedProfile);
      if (res.success && res.data) {
        setPredictionResult(res.data);
        try {
          const regionRes = await getRegions(analysisId);
          if (regionRes.success && Array.isArray(regionRes.data)) setRegions(regionRes.data);
        } catch {
          setRegions([]);
        }
      } else {
        setError('Inference did not return a result.');
      }
    } catch (err: any) {
      const detail = err?.response?.data?.detail || err.message;
      setError(`Inference failed: ${detail}`);
    } finally {
      setIsPredicting(false);
    }
  };

  const imageSize =
    imageMeta?.width && imageMeta?.height
      ? { width: imageMeta.width, height: imageMeta.height }
      : null;
  const isTiff = /\.tiff?$/i.test(imageMeta?.filename ?? '');

  return (
    <div className="space-y-6">
      {/* Header Info Banner */}
      <div className="p-4 bg-bg-card border border-border-custom rounded-lg flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h2 className="text-base font-bold text-text-primary uppercase tracking-wide font-mono">
            SAR Image Semantic Analysis Workspace
          </h2>
          <p className="text-xs text-text-secondary mt-0.5">
            Upload Sentinel-1 SAR imagery, run Stage-1 U-Net segmentation, then Stage-2 candidate-region classification.
          </p>
        </div>
        <div className="flex items-center space-x-2 text-xs font-mono text-text-secondary">
          <span className={`w-2 h-2 rounded-full ${error ? 'bg-status-danger' : 'bg-status-success'}`} />
          <span>{error ? 'Attention Required' : 'Segmentation Engine: Ready'}</span>
        </div>
      </div>

      {/* Error Banner */}
      {error && (
        <div className="p-3 bg-red-950/30 border border-red-900/60 rounded-lg flex items-start space-x-2 text-xs text-red-300">
          <ServerCrash className="w-4 h-4 shrink-0 mt-0.5 text-red-400" />
          <p className="leading-relaxed">{error}</p>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left Column: Upload & Parameters */}
        <div className="lg:col-span-5 space-y-5">
          <div className="bg-bg-card border border-border-custom rounded-lg p-5 shadow-lg space-y-4">
            <h3 className="text-xs font-mono font-semibold uppercase tracking-wider text-text-secondary">
              1. Satellite Observation Ingestion
            </h3>
            <FileUpload onFileSelect={handleFileSelect} isLoading={isUploading} />

            {imageMeta && (
              <div className="p-3 bg-[#0D1627] border border-border-custom rounded font-mono text-xs space-y-1.5">
                <div className="flex justify-between text-text-secondary">
                  <span>Filename:</span>
                  <span className="text-text-primary truncate max-w-[200px]">{imageMeta.filename}</span>
                </div>
                <div className="flex justify-between text-text-secondary">
                  <span>Dimensions:</span>
                  <span className="text-text-primary">{imageMeta.width} × {imageMeta.height} px</span>
                </div>
                <div className="flex justify-between text-text-secondary">
                  <span>SAR Bands:</span>
                  <span className="text-accent-cyan font-bold">{imageMeta.bands} channel(s)</span>
                </div>
                <div className="flex justify-between text-text-secondary">
                  <span>Analysis ID:</span>
                  <span className="text-accent-cyan">{imageMeta.analysis_id}</span>
                </div>
              </div>
            )}
          </div>

          <div className="bg-bg-card border border-border-custom rounded-lg p-5 shadow-lg space-y-4">
            <h3 className="text-xs font-mono font-semibold uppercase tracking-wider text-text-secondary">
              2. Inference Configuration
            </h3>

            <div className="space-y-1.5">
              <label className="text-xs font-medium text-text-primary">Segmentation Architecture</label>
              <select
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                className="w-full bg-[#0D1627] border border-border-custom rounded p-2 text-xs font-mono text-text-primary focus:border-accent-cyan outline-none"
              >
                {models.length === 0 && <option value="deep_sar_unet_v1">Deep-SAR U-Net (default)</option>}
                {models.map((m) => (
                  <option key={m.model_id} value={m.model_id}>
                    {m.name} {m.is_active ? '(Active)' : ''}
                  </option>
                ))}
              </select>
            </div>

            <div className="space-y-1.5">
              <label className="text-xs font-medium text-text-primary flex items-center justify-between">
                <span>Preprocessing Profile</span>
                <span title="Matches the normalization pipeline used during training">
                  <Info className="w-3.5 h-3.5 text-text-secondary" />
                </span>
              </label>
              <select
                value={selectedProfile}
                onChange={(e) => setSelectedProfile(e.target.value)}
                className="w-full bg-[#0D1627] border border-border-custom rounded p-2 text-xs font-mono text-text-primary focus:border-accent-cyan outline-none"
              >
                {profiles.length === 0 && <option value="deep_sar_png_v1">Deep-SAR PNG /255 (default)</option>}
                {profiles.map((p) => (
                  <option key={p.profile_id} value={p.profile_id}>
                    {p.name || p.profile_id}
                  </option>
                ))}
              </select>
              <p className="text-[11px] text-text-secondary/70">
                Crucial to prevent false-positive inflation on un-normalized SAR data.
              </p>
            </div>

            <div className="space-y-1.5 pt-2 border-t border-border-custom/50">
              <div className="flex justify-between items-center text-xs">
                <span className="font-medium text-text-primary">Probability Threshold (τ)</span>
                <span className="font-mono text-accent-cyan font-bold bg-cyan-950/60 px-2 py-0.5 rounded border border-cyan-800/60">
                  {threshold.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min="0.10"
                max="0.90"
                step="0.05"
                value={threshold}
                onChange={(e) => setThreshold(parseFloat(e.target.value))}
                className="w-full accent-accent-cyan cursor-pointer"
              />
              <div className="flex justify-between text-[10px] font-mono text-text-secondary">
                <span>0.10 (High Recall)</span>
                <span className="text-accent-cyan font-semibold">0.60 (Reported Best)</span>
                <span>0.90 (High Precision)</span>
              </div>
            </div>

            <button
              onClick={handleRunInference}
              disabled={!analysisId || isPredicting}
              className="w-full py-2.5 px-4 rounded-lg bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 disabled:opacity-40 disabled:cursor-not-allowed text-white font-mono text-xs font-bold tracking-wider uppercase flex items-center justify-center space-x-2 shadow-lg shadow-cyan-950/50 transition-all"
            >
              {isPredicting ? (
                <>
                  <RefreshCw className="w-4 h-4 animate-spin" />
                  <span>Computing Semantic Mask...</span>
                </>
              ) : (
                <>
                  <Play className="w-4 h-4 fill-white" />
                  <span>Execute Two-Stage Analysis</span>
                </>
              )}
            </button>
          </div>

          {predictionResult && (
            <div className="bg-bg-card border border-border-custom rounded-lg p-5 shadow-lg space-y-3">
              {predictionResult.region_count > 0 && (
                <Link to="/drift" className="inline-block text-sm text-accent-cyan underline">
                  Estimate drift from a known location
                </Link>
              )}
              <div className="flex items-center justify-between">
                <h3 className="text-xs font-mono font-semibold uppercase tracking-wider text-text-secondary">
                  Stage 1 — Segmentation Telemetry
                </h3>
                <StatusBadge
                  status={predictionResult.oil_pixel_percentage > 0 ? 'oil' : 'no_oil'}
                  label={predictionResult.oil_pixel_percentage > 0 ? 'Candidate Pixels' : 'Clean Sea Surface'}
                />
              </div>

              <div className="grid grid-cols-2 gap-3 pt-2">
                <div className="p-3 bg-[#0D1627] rounded border border-border-custom space-y-1">
                  <span className="text-[10px] font-mono text-text-secondary block">OIL COVERAGE</span>
                  <span className="text-lg font-bold font-mono text-amber-400">
                    {predictionResult.oil_pixel_percentage.toFixed(2)}%
                  </span>
                </div>
                <div className="p-3 bg-[#0D1627] rounded border border-border-custom space-y-1">
                  <span className="text-[10px] font-mono text-text-secondary block">DETECTED PIXELS</span>
                  <span className="text-lg font-bold font-mono text-text-primary">
                    {predictionResult.oil_pixel_count.toLocaleString()}
                  </span>
                </div>
                <div className="p-3 bg-[#0D1627] rounded border border-border-custom space-y-1">
                  <span className="text-[10px] font-mono text-text-secondary block">LATENCY</span>
                  <span className="text-sm font-bold font-mono text-accent-cyan">
                    {predictionResult.processing_duration_ms} ms
                  </span>
                </div>
                <div className="p-3 bg-[#0D1627] rounded border border-border-custom space-y-1">
                  <span className="text-[10px] font-mono text-text-secondary block">THRESHOLD</span>
                  <span className="text-sm font-bold font-mono text-text-primary">
                    τ = {predictionResult.threshold_used.toFixed(2)}
                  </span>
                </div>
              </div>

              <div className="flex items-center justify-between text-[11px] font-mono text-text-secondary px-1">
                <span>Segmentation model</span>
                <span className="text-accent-cyan">{predictionResult.model_id}</span>
              </div>

              <div className="pt-2 border-t border-border-custom/50">
                <h4 className="text-[11px] font-mono uppercase tracking-wider text-text-secondary mb-2">
                  Stage 2 — Candidate Region Classification
                </h4>
                <div className="grid grid-cols-3 gap-2 text-center">
                  <div className="p-2 bg-[#0D1627] rounded border border-border-custom">
                    <div className="text-lg font-bold font-mono text-text-primary">
                      {predictionResult.classification.total_regions}
                    </div>
                    <div className="text-[10px] font-mono text-text-secondary">REGIONS</div>
                  </div>
                  <div className="p-2 bg-[#0D1627] rounded border border-border-custom">
                    <div className="text-lg font-bold font-mono text-orange-400">
                      {predictionResult.classification.oil_regions}
                    </div>
                    <div className="text-[10px] font-mono text-text-secondary">OIL</div>
                  </div>
                  <div className="p-2 bg-[#0D1627] rounded border border-border-custom">
                    <div className="text-lg font-bold font-mono text-sky-400">
                      {predictionResult.classification.lookalike_regions}
                    </div>
                    <div className="text-[10px] font-mono text-text-secondary">LOOK-ALIKE</div>
                  </div>
                </div>
                {!predictionResult.classification.classification_available && (
                  <p className="text-[11px] text-text-secondary/80 mt-2">
                    Stage-2 classifier unavailable in this mode — regions are reported without an oil / look-alike decision.
                  </p>
                )}
              </div>

              <div className="p-3 bg-amber-950/30 border border-amber-900/50 rounded flex items-start space-x-2 text-xs text-amber-300">
                <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-amber-400" />
                <p className="leading-relaxed">
                  <strong>Scientific Notice:</strong> A segmentation mask is a statistical model prediction, not confirmation of
                  an oil spill. Natural look-alikes (wind shadows, biogenic films) also produce dark SAR signatures.
                </p>
              </div>
            </div>
          )}
        </div>

        {/* Right Column: Viewer + Region Table */}
        <div className="lg:col-span-7 space-y-4">
          <ImageViewer
            originalUrl={analysisId ? getVisualizationUrl(analysisId, 'image') : null}
            maskUrl={predictionResult ? getVisualizationUrl(analysisId!, 'mask') : null}
            probabilityUrl={predictionResult ? getVisualizationUrl(analysisId!, 'probability') : null}
            threshold={threshold}
            oilPixelPct={predictionResult?.oil_pixel_percentage}
            isLoading={isPredicting}
            regions={regions}
            imageSize={imageSize}
          />

          {regions.length > 0 && (
            <div className="bg-bg-card border border-border-custom rounded-lg overflow-hidden">
              <div className="px-4 py-2.5 border-b border-border-custom flex items-center justify-between">
                <h3 className="text-xs font-mono font-semibold uppercase tracking-wider text-text-secondary">
                  Candidate Regions ({regions.length})
                </h3>
                <span className="text-[11px] font-mono text-text-secondary/70">
                  Refined by Stage-2 Random Forest where available
                </span>
              </div>
              <div className="max-h-[320px] overflow-auto">
                <table className="w-full text-xs font-mono">
                  <thead className="bg-[#0D1627] text-text-secondary sticky top-0">
                    <tr>
                      <th className="text-left px-3 py-2">ID</th>
                      <th className="text-right px-3 py-2">Area (px)</th>
                      <th className="text-right px-3 py-2">Seg. Prob</th>
                      <th className="text-right px-3 py-2">RF Prob</th>
                      <th className="text-left px-3 py-2">Class</th>
                      <th className="text-left px-3 py-2">BBox [x0,y0,x1,y1]</th>
                      <th className="text-left px-3 py-2">Tracking</th>
                    </tr>
                  </thead>
                  <tbody>
                    {regions.map((r) => (
                      <tr key={r.region_id} className="border-t border-border-custom/50 hover:bg-[#0D1627]">
                        <td className="px-3 py-2 text-text-primary">R{r.region_id}</td>
                        <td className="px-3 py-2 text-right text-text-primary">{r.area_pixels.toLocaleString()}</td>
                        <td className="px-3 py-2 text-right text-cyan-300">{(r.segmentation_probability * 100).toFixed(1)}%</td>
                        <td className="px-3 py-2 text-right text-text-primary">
                          {r.classification_probability != null ? `${(r.classification_probability * 100).toFixed(1)}%` : '—'}
                        </td>
                        <td className="px-3 py-2">
                          <span className={`px-2 py-0.5 rounded border text-[10px] uppercase ${labelStyle(r.classification_label)}`}>
                            {r.classification_label}
                          </span>
                        </td>
                        <td className="px-3 py-2 text-text-secondary">[{r.bbox.join(', ')}]</td>
                        <td className="px-3 py-2">
                          {isTiff ? (
                            <Link className="text-accent-cyan underline"
                              to={'/tracking?analysis=' + encodeURIComponent(predictionResult?.analysis_id ?? '') + '&region=' + r.region_id}>
                              Live track this spill
                            </Link>
                          ) : (
                            <span className="text-text-secondary">GeoTIFF required</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
