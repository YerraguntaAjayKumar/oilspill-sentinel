import React, { useState } from 'react';
import { ZoomIn, ZoomOut, RotateCcw, Layers, Eye, Box } from 'lucide-react';

interface RegionBox {
  region_id: number;
  bbox: [number, number, number, number];
  classification_label: string;
}

interface ImageViewerProps {
  originalUrl?: string | null;
  maskUrl?: string | null;
  probabilityUrl?: string | null;
  threshold?: number;
  oilPixelPct?: number | null;
  isLoading?: boolean;
  regions?: RegionBox[];
  imageSize?: { width: number; height: number } | null;
}

type ViewMode = 'side_by_side' | 'overlay' | 'original' | 'mask' | 'probability';

const labelColor = (label: string): string => {
  if (label === 'oil') return '#fb923c';
  if (label === 'lookalike') return '#38bdf8';
  return '#94a3b8';
};

export const ImageViewer: React.FC<ImageViewerProps> = ({
  originalUrl,
  maskUrl,
  probabilityUrl,
  threshold = 0.6,
  oilPixelPct,
  isLoading = false,
  regions = [],
  imageSize = null,
}) => {
  const [zoom, setZoom] = useState(1);
  const [opacity, setOpacity] = useState(0.65);
  const [viewMode, setViewMode] = useState<ViewMode>('side_by_side');
  const [showRegions, setShowRegions] = useState(true);

  const handleZoomIn = () => setZoom((z) => Math.min(z + 0.25, 3));
  const handleZoomOut = () => setZoom((z) => Math.max(z - 0.25, 0.5));
  const handleReset = () => {
    setZoom(1);
    setOpacity(0.65);
  };

  const modeButton = (mode: ViewMode, label: string) => (
    <button
      onClick={() => setViewMode(mode)}
      className={`px-2.5 py-1 rounded transition-colors ${
        viewMode === mode
          ? 'bg-accent-blue/30 text-accent-cyan border border-cyan-800/60 font-medium'
          : 'text-text-secondary hover:text-text-primary'
      }`}
    >
      {label}
    </button>
  );

  const regionOverlay = imageSize ? (
    <svg
      viewBox={`0 0 ${imageSize.width} ${imageSize.height}`}
      preserveAspectRatio="none"
      className="absolute inset-0 w-full h-full pointer-events-none"
    >
      {regions.map((r) => {
        const [x0, y0, x1, y1] = r.bbox;
        const color = labelColor(r.classification_label);
        const sw = Math.max(1, imageSize.width / 250);
        return (
          <g key={r.region_id}>
            <rect
              x={x0}
              y={y0}
              width={Math.max(1, x1 - x0)}
              height={Math.max(1, y1 - y0)}
              fill="none"
              stroke={color}
              strokeWidth={sw}
            />
            <text
              x={x0}
              y={Math.max(10, y0 - 4)}
              fill={color}
              fontSize={Math.max(9, imageSize.width / 38)}
              fontFamily="monospace"
            >
              R{r.region_id}
            </text>
          </g>
        );
      })}
    </svg>
  ) : null;

  const withBoxes = (child: React.ReactNode) => (
    <div className="relative inline-block">
      {child}
      {showRegions && regions.length > 0 && imageSize ? regionOverlay : null}
    </div>
  );

  return (
    <div className="w-full bg-[#0B1320] border border-border-custom rounded-lg overflow-hidden flex flex-col shadow-xl">
      {/* Viewer Toolbar */}
      <div className="px-4 py-2.5 bg-[#0D1627] border-b border-border-custom flex flex-wrap items-center justify-between gap-3 text-xs">
        <div className="flex items-center space-x-1 bg-bg-card p-1 rounded-md border border-border-custom">
          {modeButton('side_by_side', 'Side-by-Side')}
          {modeButton('overlay', 'Overlay')}
          {modeButton('original', 'SAR Only')}
          {modeButton('mask', 'Mask')}
          {modeButton('probability', 'Probability')}
        </div>

        <div className="flex items-center space-x-4">
          {viewMode === 'overlay' && (
            <div className="flex items-center space-x-2 text-text-secondary font-mono">
              <Layers className="w-3.5 h-3.5 text-accent-cyan" />
              <span>Opacity:</span>
              <input
                type="range"
                min="0"
                max="1"
                step="0.05"
                value={opacity}
                onChange={(e) => setOpacity(parseFloat(e.target.value))}
                className="w-20 accent-accent-cyan cursor-pointer"
              />
              <span className="w-8 text-right font-mono">{Math.round(opacity * 100)}%</span>
            </div>
          )}

          {regions.length > 0 && (
            <button
              onClick={() => setShowRegions((s) => !s)}
              className={`flex items-center space-x-1 px-2 py-1 rounded border transition-colors ${
                showRegions
                  ? 'border-cyan-800/60 text-accent-cyan bg-cyan-950/40'
                  : 'border-border-custom text-text-secondary'
              }`}
              title="Toggle candidate region boxes"
            >
              <Box className="w-3.5 h-3.5" />
              <span>Regions ({regions.length})</span>
            </button>
          )}

          <div className="flex items-center space-x-1 text-text-secondary">
            <button onClick={handleZoomOut} className="p-1.5 rounded hover:bg-slate-700/50" title="Zoom Out">
              <ZoomOut className="w-4 h-4" />
            </button>
            <span className="font-mono text-[11px] w-10 text-center">{Math.round(zoom * 100)}%</span>
            <button onClick={handleZoomIn} className="p-1.5 rounded hover:bg-slate-700/50" title="Zoom In">
              <ZoomIn className="w-4 h-4" />
            </button>
            <button onClick={handleReset} className="p-1.5 rounded hover:bg-slate-700/50" title="Reset View">
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </div>

      {/* Main Image Canvas Area */}
      <div className="relative w-full min-h-[380px] max-h-[560px] overflow-auto flex items-center justify-center p-4 bg-[#060A12] select-none">
        {isLoading && (
          <div className="absolute inset-0 bg-[#080D18]/80 backdrop-blur-sm z-20 flex flex-col items-center justify-center space-y-3">
            <div className="w-8 h-8 border-2 border-accent-cyan border-t-transparent rounded-full animate-spin" />
            <span className="text-xs text-text-secondary font-mono">Processing SAR image inference...</span>
          </div>
        )}

        {!originalUrl && !maskUrl && !probabilityUrl ? (
          <div className="flex flex-col items-center justify-center text-text-secondary/60 space-y-2 py-16">
            <Eye className="w-10 h-10 stroke-[1.5]" />
            <p className="text-xs font-mono">No SAR imagery loaded for visualization</p>
          </div>
        ) : (
          <div
            style={{ transform: `scale(${zoom})`, transformOrigin: 'center center' }}
            className="transition-transform duration-100 ease-out flex items-center justify-center"
          >
            {viewMode === 'side_by_side' && (
              <div className="grid grid-cols-2 gap-4">
                <div className="flex flex-col items-center space-y-1.5">
                  <span className="text-[11px] font-mono tracking-wider uppercase text-text-secondary">
                    Sentinel-1 SAR Intensity
                  </span>
                  <div className="relative border border-border-custom rounded overflow-hidden shadow-lg bg-black">
                    {originalUrl ? (
                      <img src={originalUrl} alt="Original SAR" className="max-h-[360px] object-contain block" />
                    ) : (
                      <div className="w-[300px] h-[300px] bg-slate-900 flex items-center justify-center text-xs text-text-secondary">
                        Awaiting SAR Image
                      </div>
                    )}
                  </div>
                </div>

                <div className="flex flex-col items-center space-y-1.5">
                  <span className="text-[11px] font-mono tracking-wider uppercase text-text-secondary">
                    Predicted Mask (τ = {threshold.toFixed(2)})
                  </span>
                  <div className="relative border border-border-custom rounded overflow-hidden shadow-lg bg-black">
                    {maskUrl ? (
                      withBoxes(
                        <img src={maskUrl} alt="Predicted Mask" className="max-h-[360px] object-contain block" />
                      )
                    ) : (
                      <div className="w-[300px] h-[300px] bg-slate-900 flex items-center justify-center text-xs text-text-secondary font-mono">
                        Awaiting Prediction
                      </div>
                    )}
                  </div>
                </div>
              </div>
            )}

            {viewMode === 'overlay' && (
              <div className="relative border border-border-custom rounded overflow-hidden shadow-lg bg-black">
                {originalUrl ? (
                  withBoxes(
                    <>
                      <img src={originalUrl} alt="Original SAR" className="max-h-[420px] object-contain block" />
                      {maskUrl && (
                        <img
                          src={maskUrl}
                          alt="Mask Overlay"
                          style={{ opacity }}
                          className="absolute inset-0 w-full h-full object-contain filter invert hue-rotate-90 contrast-200 pointer-events-none"
                        />
                      )}
                    </>
                  )
                ) : (
                  <div className="w-[400px] h-[400px] bg-slate-900 flex items-center justify-center text-xs text-text-secondary">
                    SAR Image Required
                  </div>
                )}
              </div>
            )}

            {viewMode === 'original' && originalUrl && (
              <div className="border border-border-custom rounded overflow-hidden shadow-lg bg-black">
                {withBoxes(
                  <img src={originalUrl} alt="Original SAR" className="max-h-[420px] object-contain block" />
                )}
              </div>
            )}

            {viewMode === 'mask' && maskUrl && (
              <div className="border border-border-custom rounded overflow-hidden shadow-lg bg-black">
                {withBoxes(
                  <img src={maskUrl} alt="Predicted Mask" className="max-h-[420px] object-contain block filter invert hue-rotate-180" />
                )}
              </div>
            )}

            {viewMode === 'probability' && (
              <div className="flex flex-col items-center space-y-1.5">
                <span className="text-[11px] font-mono tracking-wider uppercase text-text-secondary">
                  U-Net Probability Map (per-pixel sigmoid)
                </span>
                <div className="border border-border-custom rounded overflow-hidden shadow-lg bg-black">
                  {probabilityUrl ? (
                    withBoxes(
                      <img src={probabilityUrl} alt="Probability Map" className="max-h-[420px] object-contain block" />
                    )
                  ) : (
                    <div className="w-[400px] h-[400px] bg-slate-900 flex items-center justify-center text-xs text-text-secondary font-mono">
                      Probability map not available
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Viewer Footer Telemetry */}
      <div className="px-4 py-2 bg-[#0D1627] border-t border-border-custom flex items-center justify-between text-xs text-text-secondary font-mono">
        <div className="flex items-center space-x-3">
          <span>Threshold: τ = {threshold.toFixed(2)}</span>
          {oilPixelPct !== undefined && oilPixelPct !== null && (
            <span className="text-amber-400">Oil Coverage: {oilPixelPct.toFixed(2)}%</span>
          )}
          {regions.length > 0 && (
            <span className="flex items-center space-x-2">
              <span className="text-orange-400">■ Oil {regions.filter((r) => r.classification_label === 'oil').length}</span>
              <span className="text-sky-400">■ Look-alike {regions.filter((r) => r.classification_label === 'lookalike').length}</span>
            </span>
          )}
        </div>
        <div className="text-[11px] text-text-secondary/70">U-Net Deep-SAR Inference View</div>
      </div>
    </div>
  );
};
