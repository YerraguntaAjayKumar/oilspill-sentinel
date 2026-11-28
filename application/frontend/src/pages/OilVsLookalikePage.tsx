import React, { useState } from 'react';
import { GitCompare, HelpCircle, AlertOctagon, CheckCircle2, ChevronRight, BarChart } from 'lucide-react';
import {
  Radar,
  RadarChart,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  ResponsiveContainer,
  Tooltip,
} from 'recharts';
import { ChartContainer } from '../components/ui/ChartContainer';
import { StatusBadge } from '../components/ui/StatusBadge';

export const OilVsLookalikePage: React.FC = () => {
  const [selectedPreset, setSelectedPreset] = useState<'sample_oil' | 'sample_lookalike'>('sample_oil');

  // The 12 geometric features extracted by scripts/run_oil_spill_pipeline.py
  const featureDefinitions = [
    { name: 'area_pixels', desc: 'Total connected region pixel area count', unit: 'pixels' },
    { name: 'width_pixels', desc: 'Bounding box horizontal dimension', unit: 'pixels' },
    { name: 'height_pixels', desc: 'Bounding box vertical dimension', unit: 'pixels' },
    { name: 'aspect_ratio', desc: 'Ratio of width to height (slick elongation indicator)', unit: 'ratio' },
    { name: 'perimeter_pixels', desc: 'Length of the boundary contour enclosing the candidate region', unit: 'pixels' },
    { name: 'compactness', desc: 'Isoperimetric quotient (4*pi*Area / Perimeter^2)', unit: '0.0 - 1.0' },
    { name: 'touches_edge', desc: 'Binary flag if region is clipped by patch boundaries', unit: '0 or 1' },
    { name: 'relative_dark_contrast', desc: 'Intensity ratio between candidate dark region and local sea background', unit: 'ratio' },
    { name: 'relative_std', desc: 'Ratio of standard deviation of pixel values within slick vs background', unit: 'ratio' },
    { name: 'relative_p10', desc: '10th percentile relative dark pixel contrast', unit: 'ratio' },
    { name: 'relative_p90', desc: '90th percentile contrast of slick boundary', unit: 'ratio' },
    { name: 'coefficient_variation', desc: 'Standard deviation divided by mean intensity within the region', unit: 'ratio' },
  ];

  // Normalized radar profiles comparing an oil slick against a natural look-alike (e.g. low-wind / biogenic)
  const radarData = [
    { feature: 'Contrast', Oil: 88, LookAlike: 45 },
    { feature: 'Elongation', Oil: 75, LookAlike: 30 },
    { feature: 'Perimeter', Oil: 80, LookAlike: 65 },
    { feature: 'Edge Sharpness', Oil: 82, LookAlike: 38 },
    { feature: 'Compactness', Oil: 40, LookAlike: 70 },
    { feature: 'Coeff Var', Oil: 30, LookAlike: 62 },
  ];

  const presets = {
    sample_oil: {
      type: 'oil',
      confidence: 0.94,
      title: 'Vessel Discharge Candidate (Slick #12)',
      features: {
        area_pixels: 4280,
        width_pixels: 240,
        height_pixels: 48,
        aspect_ratio: 5.0,
        perimeter_pixels: 580,
        compactness: 0.16,
        touches_edge: 0,
        relative_dark_contrast: 0.42,
        relative_std: 0.65,
        relative_p10: 0.38,
        relative_p90: 0.52,
        coefficient_variation: 0.18,
      },
      reasoning: 'High aspect ratio (elongated linear tail), sharp boundary contrast against ambient sea surface, and low internal texture variance characteristic of mineral oil films.',
    },
    sample_lookalike: {
      type: 'lookalike',
      confidence: 0.89,
      title: 'Ocean Wind Shadow / Biogenic Slick',
      features: {
        area_pixels: 12400,
        width_pixels: 160,
        height_pixels: 145,
        aspect_ratio: 1.1,
        perimeter_pixels: 820,
        compactness: 0.68,
        touches_edge: 1,
        relative_dark_contrast: 0.78,
        relative_std: 1.05,
        relative_p10: 0.72,
        relative_p90: 0.88,
        coefficient_variation: 0.42,
      },
      reasoning: 'Amorphous shape, rounded aspect ratio, diffuse boundaries, and high internal speckle variance consistent with atmospheric calm zones rather than petroleum slicks.',
    },
  };

  const activePreset = presets[selectedPreset];

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <div className="p-5 bg-bg-card border border-border-custom rounded-lg space-y-2">
        <h2 className="text-base font-bold text-text-primary uppercase tracking-wide font-mono flex items-center space-x-2">
          <GitCompare className="w-5 h-5 text-accent-cyan" />
          <span>Stage 2: Oil vs Look-Alike Discriminator</span>
        </h2>
        <p className="text-xs text-text-secondary leading-relaxed max-w-4xl">
          Dark patches in SAR imagery are caused by reduced radar backscatter. While petroleum oil dampens capillary gravity waves, natural phenomena—such as low-wind regions, biogenic organic films, and rain cells—produce visually indistinguishable dark patches. Our secondary Random Forest model evaluates 12 geometric and backscatter contrast features to reject false positives.
        </p>
      </div>

      {/* Two-Stage Pipeline Flow Diagram */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="p-4 bg-[#0D1627] border border-border-custom rounded-lg space-y-1.5">
          <div className="flex items-center justify-between text-xs font-mono text-accent-cyan font-bold">
            <span>STEP 1: U-NET MASK</span>
            <ChevronRight className="w-4 h-4" />
          </div>
          <p className="text-xs text-text-secondary">
            Deep-SAR U-Net predicts dark ocean pixels and outputs connected candidate segments.
          </p>
        </div>

        <div className="p-4 bg-[#0D1627] border border-border-custom rounded-lg space-y-1.5">
          <div className="flex items-center justify-between text-xs font-mono text-status-warning font-bold">
            <span>STEP 2: FEATURE EXTRACTION</span>
            <ChevronRight className="w-4 h-4" />
          </div>
          <p className="text-xs text-text-secondary">
            Connected components are analyzed for area, perimeter, elongation, compactness, and relative contrast.
          </p>
        </div>

        <div className="p-4 bg-[#0D1627] border border-border-custom rounded-lg space-y-1.5">
          <div className="flex items-center justify-between text-xs font-mono text-emerald-400 font-bold">
            <span>STEP 3: RANDOM FOREST</span>
            <CheckCircle2 className="w-4 h-4" />
          </div>
          <p className="text-xs text-text-secondary">
            400-estimator classifier scores candidate probability (ROC-AUC: 0.9917) and discards look-alikes.
          </p>
        </div>
      </div>

      {/* Main Analysis Section */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Radar Comparison Chart (5 cols) */}
        <div className="lg:col-span-5">
          <ChartContainer
            title="Slick vs Look-Alike Feature Radar"
            subtitle="Normalized characteristic signatures"
            badge="Normalized Scores"
          >
            <ResponsiveContainer width="100%" height={280}>
              <RadarChart data={radarData}>
                <PolarGrid stroke="#1E2D45" />
                <PolarAngleAxis dataKey="feature" stroke="#94A3B8" fontSize={11} />
                <PolarRadiusAxis stroke="#1E2D45" fontSize={9} />
                <Radar name="Petroleum Oil" dataKey="Oil" stroke="#22D3EE" fill="#22D3EE" fillOpacity={0.35} />
                <Radar name="Look-Alike Film" dataKey="LookAlike" stroke="#F59E0B" fill="#F59E0B" fillOpacity={0.3} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#101827',
                    border: '1px solid #1E2D45',
                    borderRadius: '6px',
                    fontSize: '11px',
                    color: '#F8FAFC',
                  }}
                />
              </RadarChart>
            </ResponsiveContainer>
            <div className="flex justify-center space-x-6 text-xs font-mono pt-3 border-t border-border-custom/50">
              <div className="flex items-center space-x-2">
                <span className="w-3 h-3 rounded-full bg-accent-cyan" />
                <span className="text-text-primary">Petroleum Oil</span>
              </div>
              <div className="flex items-center space-x-2">
                <span className="w-3 h-3 rounded-full bg-status-warning" />
                <span className="text-text-primary">Natural Look-Alike</span>
              </div>
            </div>
          </ChartContainer>
        </div>

        {/* Feature Inspector Panel (7 cols) */}
        <div className="lg:col-span-7 space-y-4">
          <div className="bg-bg-card border border-border-custom rounded-lg p-5 shadow-lg space-y-4">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <h3 className="text-xs font-mono font-semibold uppercase tracking-wider text-text-primary">
                Candidate Region Telemetry Inspector
              </h3>
              <div className="flex space-x-2 text-xs font-mono">
                <button
                  onClick={() => setSelectedPreset('sample_oil')}
                  className={`px-3 py-1.5 rounded transition-colors ${
                    selectedPreset === 'sample_oil'
                      ? 'bg-red-950/60 text-red-300 border border-red-800/80 font-bold'
                      : 'bg-[#0D1627] text-text-secondary hover:text-text-primary border border-border-custom'
                  }`}
                >
                  Oil Candidate Example
                </button>
                <button
                  onClick={() => setSelectedPreset('sample_lookalike')}
                  className={`px-3 py-1.5 rounded transition-colors ${
                    selectedPreset === 'sample_lookalike'
                      ? 'bg-amber-950/60 text-amber-300 border border-amber-800/80 font-bold'
                      : 'bg-[#0D1627] text-text-secondary hover:text-text-primary border border-border-custom'
                  }`}
                >
                  Look-Alike Example
                </button>
              </div>
            </div>

            <div className="p-4 bg-[#090F1C] border border-border-custom rounded-md space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-xs font-mono font-bold text-text-primary">{activePreset.title}</span>
                <StatusBadge status={activePreset.type} />
              </div>
              <p className="text-xs text-text-secondary leading-relaxed">
                {activePreset.reasoning}
              </p>
            </div>

            {/* 12 Features Grid */}
            <div className="space-y-2">
              <span className="text-[11px] font-mono uppercase text-text-secondary font-semibold">
                Extracted Feature Vector (12 Parameters)
              </span>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 font-mono text-xs">
                {Object.entries(activePreset.features).map(([key, val]) => (
                  <div key={key} className="p-2 bg-[#0D1627] border border-border-custom rounded flex justify-between items-center">
                    <span className="text-text-secondary text-[11px] truncate max-w-[100px]">{key}</span>
                    <span className="text-accent-cyan font-bold">{val}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Feature Catalog Table */}
      <div className="bg-bg-card border border-border-custom rounded-lg p-5 shadow-lg space-y-3">
        <h3 className="text-sm font-semibold tracking-wider uppercase text-text-primary">
          Complete Extracted Feature Catalog
        </h3>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs font-sans">
            <thead className="bg-[#0D1524] text-text-secondary uppercase font-mono border-b border-border-custom">
              <tr>
                <th className="py-2.5 px-4 font-semibold">Feature Identifier</th>
                <th className="py-2.5 px-4 font-semibold">Physical / Morphological Significance</th>
                <th className="py-2.5 px-4 font-semibold">Unit / Scale</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border-custom/50 font-mono text-xs">
              {featureDefinitions.map((f, i) => (
                <tr key={i} className="hover:bg-slate-800/30">
                  <td className="py-2.5 px-4 text-accent-cyan font-semibold">{f.name}</td>
                  <td className="py-2.5 px-4 text-text-primary font-sans">{f.desc}</td>
                  <td className="py-2.5 px-4 text-text-secondary">{f.unit}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
