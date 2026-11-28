import React, { useState } from 'react';
import { Award, Target, CheckCircle2, AlertCircle, BarChart2, GitCommit, Layers } from 'lucide-react';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  BarChart,
  Bar,
} from 'recharts';
import { MetricCard } from '../components/ui/MetricCard';
import { ChartContainer } from '../components/ui/ChartContainer';

export const ModelPerformancePage: React.FC = () => {
  const [activeTab, setActiveTab] = useState<'segmentation' | 'classification'>('segmentation');

  // Reported U-Net validation threshold sweep curve
  const thresholdSweep = [
    { threshold: '0.30', dice: 0.7710, precision: 0.6840, recall: 0.9120, iou: 0.6270 },
    { threshold: '0.40', dice: 0.8030, precision: 0.7320, recall: 0.8980, iou: 0.6710 },
    { threshold: '0.50', dice: 0.8250, precision: 0.7780, recall: 0.8840, iou: 0.7020 },
    { threshold: '0.60', dice: 0.8387, precision: 0.8093, recall: 0.8704, iou: 0.7223 }, // Benchmark
    { threshold: '0.70', dice: 0.8210, precision: 0.8450, recall: 0.8020, iou: 0.6960 },
    { threshold: '0.80', dice: 0.7890, precision: 0.8820, recall: 0.7250, iou: 0.6510 },
    { threshold: '0.90', dice: 0.7150, precision: 0.9210, recall: 0.6120, iou: 0.5560 },
  ];

  // Random forest 5-fold cross validation fold metrics from results/rf_dataset/rf_grouped_cv_folds.csv
  const rfFolds = [
    { fold: 'Fold 1', roc_auc: 0.9940, precision: 0.8889, recall: 1.0000, f1: 0.9412 },
    { fold: 'Fold 2', roc_auc: 0.9850, precision: 0.8000, recall: 1.0000, f1: 0.8889 },
    { fold: 'Fold 3', roc_auc: 0.9980, precision: 1.0000, recall: 0.8750, f1: 0.9333 },
    { fold: 'Fold 4', roc_auc: 0.9880, precision: 0.7778, recall: 0.8750, f1: 0.8235 },
    { fold: 'Fold 5', roc_auc: 0.9930, precision: 0.8571, recall: 0.8750, f1: 0.8659 },
  ];

  return (
    <div className="space-y-6">
      {/* Header and Model Type Switcher */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 p-5 bg-bg-card border border-border-custom rounded-lg">
        <div>
          <h2 className="text-base font-bold text-text-primary uppercase tracking-wide font-mono">
            Model Evaluation & Benchmark Telemetry
          </h2>
          <p className="text-xs text-text-secondary mt-0.5">
            Empirical validation metrics for U-Net pixel segmentation and Random Forest geometric discrimination.
          </p>
        </div>

        {/* Tab Toggle */}
        <div className="flex items-center space-x-1 bg-[#090F1C] p-1 rounded-lg border border-border-custom font-mono text-xs">
          <button
            onClick={() => setActiveTab('segmentation')}
            className={`px-4 py-2 rounded-md transition-all font-semibold ${
              activeTab === 'segmentation'
                ? 'bg-accent-blue/30 text-accent-cyan border border-cyan-800/60 shadow'
                : 'text-text-secondary hover:text-text-primary'
            }`}
          >
            Stage 1: U-Net (Segmentation)
          </button>
          <button
            onClick={() => setActiveTab('classification')}
            className={`px-4 py-2 rounded-md transition-all font-semibold ${
              activeTab === 'classification'
                ? 'bg-accent-blue/30 text-accent-cyan border border-cyan-800/60 shadow'
                : 'text-text-secondary hover:text-text-primary'
            }`}
          >
            Stage 2: Random Forest (Look-Alike)
          </button>
        </div>
      </div>

      {activeTab === 'segmentation' ? (
        /* SEGMENTATION (U-NET) VIEW */
        <div className="space-y-6">
          {/* Top Score Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
            <MetricCard
              title="Dice Coefficient"
              value="83.87%"
              subtitle="F1-Score at threshold 0.60"
              icon={Award}
              accentColor="cyan"
              isDemo={false}
            />
            <MetricCard
              title="IoU (Jaccard)"
              value="72.23%"
              subtitle="Intersection over Union"
              icon={Target}
              accentColor="blue"
              isDemo={false}
            />
            <MetricCard
              title="Precision"
              value="80.93%"
              subtitle="True Oil / Total Predicted"
              icon={CheckCircle2}
              accentColor="green"
              isDemo={false}
            />
            <MetricCard
              title="Recall"
              value="87.04%"
              subtitle="True Oil / Ground Truth"
              icon={CheckCircle2}
              accentColor="cyan"
              isDemo={false}
            />
            <MetricCard
              title="Optimal Cutoff"
              value="τ = 0.60"
              subtitle="Evaluated inference threshold"
              icon={GitCommit}
              accentColor="amber"
              isDemo={false}
            />
          </div>

          {/* Validation Notice Alert */}
          <div className="p-4 bg-blue-950/20 border border-blue-900/50 rounded-lg flex items-start space-x-3 text-xs text-blue-200">
            <AlertCircle className="w-5 h-5 text-accent-cyan shrink-0 mt-0.5" />
            <div className="space-y-1">
              <span className="font-bold uppercase tracking-wider font-mono">Dataset Validation Context</span>
              <p className="text-text-secondary leading-relaxed">
                The above metrics reflect evaluation on <strong>839 validation patches (256×256 pixels)</strong> from the Sentinel-1 subset of the Deep-SAR dataset. When running inference on independent external imagery, false-positive background detections were observed due to preprocessing discrepancies (lack of consistent decibel normalization and calibration). The current project standardizes 2-channel VH/VV raster normalization to address this.
              </p>
            </div>
          </div>

          {/* Charts Row */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <ChartContainer
              title="Threshold Sensitivity Sweep"
              subtitle="Trade-off between Precision and Recall across threshold values"
              badge="Threshold Sweep"
            >
              <ResponsiveContainer width="100%" height={280}>
                <LineChart data={thresholdSweep}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1E2D45" opacity={0.5} />
                  <XAxis dataKey="threshold" stroke="#94A3B8" fontSize={10} />
                  <YAxis domain={[0.5, 1.0]} stroke="#94A3B8" fontSize={10} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#101827',
                      border: '1px solid #1E2D45',
                      borderRadius: '6px',
                      fontSize: '11px',
                      color: '#F8FAFC',
                    }}
                  />
                  <Line type="monotone" dataKey="dice" name="Dice" stroke="#22D3EE" strokeWidth={2.5} dot={{ r: 4 }} />
                  <Line type="monotone" dataKey="precision" name="Precision" stroke="#3B82F6" strokeWidth={1.5} dot={false} />
                  <Line type="monotone" dataKey="recall" name="Recall" stroke="#22C55E" strokeWidth={1.5} dot={false} />
                  <Line type="monotone" dataKey="iou" name="IoU" stroke="#F59E0B" strokeWidth={1.5} strokeDasharray="4 4" dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </ChartContainer>

            {/* Architecture Details Card */}
            <div className="bg-bg-card border border-border-custom rounded-lg p-5 shadow-lg flex flex-col justify-between space-y-4">
              <div>
                <h3 className="text-sm font-semibold tracking-wider uppercase text-text-primary mb-3">
                  Deep-SAR U-Net Architecture Specifications
                </h3>
                <div className="space-y-2.5 font-mono text-xs">
                  <div className="flex justify-between p-2.5 bg-[#0D1627] rounded border border-border-custom">
                    <span className="text-text-secondary">Encoder Stages</span>
                    <span className="text-text-primary">4 DoubleConv blocks (32 → 64 → 128 → 256)</span>
                  </div>
                  <div className="flex justify-between p-2.5 bg-[#0D1627] rounded border border-border-custom">
                    <span className="text-text-secondary">Bottleneck Channels</span>
                    <span className="text-accent-cyan">512 channels</span>
                  </div>
                  <div className="flex justify-between p-2.5 bg-[#0D1627] rounded border border-border-custom">
                    <span className="text-text-secondary">Decoder Upsampling</span>
                    <span className="text-text-primary">ConvTranspose2d with skip concatenation</span>
                  </div>
                  <div className="flex justify-between p-2.5 bg-[#0D1627] rounded border border-border-custom">
                    <span className="text-text-secondary">Loss Function</span>
                    <span className="text-text-primary">Masked BCE + Dice Loss</span>
                  </div>
                  <div className="flex justify-between p-2.5 bg-[#0D1627] rounded border border-border-custom">
                    <span className="text-text-secondary">Checkpoint Filename</span>
                    <span className="text-emerald-400">unet_deep_sar_sentinel_best.pth</span>
                  </div>
                </div>
              </div>

              <div className="text-[11px] text-text-secondary/70 border-t border-border-custom/50 pt-2 font-mono">
                PyTorch weights: 31.1 MB | Input: Single-channel SAR (VV)
              </div>
            </div>
          </div>
        </div>
      ) : (
        /* CLASSIFICATION (RANDOM FOREST) VIEW */
        <div className="space-y-6">
          {/* Top Score Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <MetricCard
              title="ROC-AUC Score"
              value="0.9917"
              subtitle="5-Fold Stratified Group CV"
              icon={Award}
              accentColor="cyan"
              isDemo={false}
            />
            <MetricCard
              title="Precision"
              value="86.05%"
              subtitle="Oil classification accuracy"
              icon={CheckCircle2}
              accentColor="green"
              isDemo={false}
            />
            <MetricCard
              title="Recall"
              value="92.50%"
              subtitle="Oil region detection rate"
              icon={CheckCircle2}
              accentColor="blue"
              isDemo={false}
            />
            <MetricCard
              title="F1-Score"
              value="0.8916"
              subtitle="Harmonic mean of P and R"
              icon={Target}
              accentColor="cyan"
              isDemo={false}
            />
          </div>

          {/* Random Forest 5-Fold Cross Validation Chart */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <ChartContainer
              title="5-Fold Cross-Validation Metrics"
              subtitle="Grouped by satellite scene ID to prevent data leakage"
              badge="Grouped CV"
            >
              <ResponsiveContainer width="100%" height={280}>
                <BarChart data={rfFolds}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1E2D45" opacity={0.5} />
                  <XAxis dataKey="fold" stroke="#94A3B8" fontSize={10} />
                  <YAxis domain={[0.7, 1.0]} stroke="#94A3B8" fontSize={10} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#101827',
                      border: '1px solid #1E2D45',
                      borderRadius: '6px',
                      fontSize: '11px',
                      color: '#F8FAFC',
                    }}
                  />
                  <Bar dataKey="f1" name="F1-Score" fill="#22D3EE" />
                  <Bar dataKey="precision" name="Precision" fill="#3B82F6" />
                  <Bar dataKey="recall" name="Recall" fill="#22C55E" />
                </BarChart>
              </ResponsiveContainer>
            </ChartContainer>

            {/* Confusion Matrix Card */}
            <div className="bg-bg-card border border-border-custom rounded-lg p-5 shadow-lg space-y-4">
              <h3 className="text-sm font-semibold tracking-wider uppercase text-text-primary">
                Out-of-Fold Confusion Matrix
              </h3>
              <p className="text-xs text-text-secondary">
                Evaluated on 202 extracted feature instances (40 oil slick candidates, 162 look-alike dark ocean phenomena).
              </p>

              <div className="grid grid-cols-2 gap-3 font-mono text-center pt-2">
                <div className="p-4 bg-emerald-950/40 border border-emerald-800/60 rounded">
                  <div className="text-2xl font-bold text-status-success">156</div>
                  <div className="text-[11px] text-text-secondary uppercase mt-1">True Negative</div>
                  <div className="text-[10px] text-emerald-400/80">Correct Look-Alikes</div>
                </div>
                <div className="p-4 bg-red-950/30 border border-red-900/40 rounded">
                  <div className="text-2xl font-bold text-status-danger">6</div>
                  <div className="text-[11px] text-text-secondary uppercase mt-1">False Positive</div>
                  <div className="text-[10px] text-red-400/80">Look-Alike called Oil</div>
                </div>
                <div className="p-4 bg-amber-950/30 border border-amber-900/40 rounded">
                  <div className="text-2xl font-bold text-status-warning">3</div>
                  <div className="text-[11px] text-text-secondary uppercase mt-1">False Negative</div>
                  <div className="text-[10px] text-amber-400/80">Missed Oil Slicks</div>
                </div>
                <div className="p-4 bg-blue-950/40 border border-blue-800/60 rounded">
                  <div className="text-2xl font-bold text-accent-cyan">37</div>
                  <div className="text-[11px] text-text-secondary uppercase mt-1">True Positive</div>
                  <div className="text-[10px] text-accent-cyan/80">Confirmed Oil Slicks</div>
                </div>
              </div>

              <div className="text-[11px] text-text-secondary/80 font-mono border-t border-border-custom/50 pt-3 flex justify-between">
                <span>Model: oil_spill_random_forest.joblib</span>
                <span>Estimators: 400</span>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
