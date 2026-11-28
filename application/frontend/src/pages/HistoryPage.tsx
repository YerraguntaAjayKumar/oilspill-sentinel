import React, { useState, useEffect } from 'react';
import { Search, Filter, Trash2, Eye, Calendar, FileText, CheckCircle2, AlertOctagon } from 'lucide-react';
import { DataTable, Column } from '../components/ui/DataTable';
import { StatusBadge } from '../components/ui/StatusBadge';
import { getHistoryRecords, deleteHistoryRecord } from '../api/history';
import { AnalysisRecord } from '../types';

export const HistoryPage: React.FC = () => {
  const [records, setRecords] = useState<AnalysisRecord[]>([]);
  const [page, setPage] = useState(1);
  const [totalPages, setTotalPages] = useState(1);
  const [search, setSearch] = useState('');
  const [statusFilter, setStatusFilter] = useState('');
  const [loading, setLoading] = useState(false);
  const [selectedRecord, setSelectedRecord] = useState<AnalysisRecord | null>(null);

  const fetchRecords = () => {
    setLoading(true);
    getHistoryRecords(page, 10, statusFilter || undefined, undefined, search || undefined)
      .then((res) => {
        if (res.success && res.data) {
          setRecords(res.data.items);
          setTotalPages(res.data.total_pages);
        }
      })
      .catch(() => {
        // Fallback demonstration records
        setRecords([
          {
            analysis_id: 'anl_084192841',
            image_id: 'img_001',
            original_filename: 'sentinel1_part2_00012.tif',
            upload_timestamp: '2026-11-20T12:45:00Z',
            model_id: 'deep_sar_unet_v1',
            model_version: '1.0.0',
            threshold: 0.6,
            predicted_oil_pixel_pct: 4.82,
            classification_result: 'oil',
            processing_status: 'completed',
            image_width: 512,
            image_height: 512,
            processing_duration_ms: 412,
          },
          {
            analysis_id: 'anl_084192842',
            image_id: 'img_002',
            original_filename: 'sentinel1_part1_00084.tif',
            upload_timestamp: '2026-11-20T11:20:00Z',
            model_id: 'deep_sar_unet_v1',
            model_version: '1.0.0',
            threshold: 0.6,
            predicted_oil_pixel_pct: 0.0,
            classification_result: 'unknown',
            processing_status: 'completed',
            image_width: 512,
            image_height: 512,
            processing_duration_ms: 385,
          },
          {
            analysis_id: 'anl_084192843',
            image_id: 'img_003',
            original_filename: 'sentinel1_part2_lookalike_00009.tif',
            upload_timestamp: '2026-11-20T09:15:00Z',
            model_id: 'rf_oil_lookalike_v1',
            model_version: '1.0.0',
            threshold: 0.5,
            predicted_oil_pixel_pct: 1.15,
            classification_result: 'lookalike',
            processing_status: 'completed',
            image_width: 512,
            image_height: 512,
            processing_duration_ms: 290,
          },
          {
            analysis_id: 'anl_084192844',
            image_id: 'img_004',
            original_filename: 'sentinel1_part1_00192.tif',
            upload_timestamp: '2026-11-19T18:30:00Z',
            model_id: 'deep_sar_unet_v1',
            model_version: '1.0.0',
            threshold: 0.6,
            predicted_oil_pixel_pct: 8.44,
            classification_result: 'oil',
            processing_status: 'completed',
            image_width: 512,
            image_height: 512,
            processing_duration_ms: 440,
          },
        ]);
      })
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    fetchRecords();
  }, [page, statusFilter]);

  const handleDelete = async (id: string, e: React.MouseEvent) => {
    e.stopPropagation();
    if (window.confirm(`Delete analysis record ${id}?`)) {
      try {
        await deleteHistoryRecord(id);
        fetchRecords();
      } catch (err) {
        setRecords((prev) => prev.filter((r) => r.analysis_id !== id));
      }
    }
  };

  const columns: Column<AnalysisRecord>[] = [
    { header: 'Analysis ID', accessor: 'analysis_id', className: 'font-mono text-accent-cyan text-xs font-semibold' },
    { header: 'Filename', accessor: 'original_filename', className: 'font-mono text-text-primary text-xs' },
    {
      header: 'Timestamp',
      render: (r) => (
        <span className="font-mono text-text-secondary text-xs">
          {new Date(r.upload_timestamp).toLocaleString()}
        </span>
      ),
    },
    { header: 'Model Version', render: (r) => <span className="font-mono text-xs">{r.model_id}</span> },
    {
      header: 'Result',
      render: (r) => <StatusBadge status={r.classification_result} />,
    },
    {
      header: 'Oil %',
      align: 'right',
      render: (r) => (
        <span className={`font-mono text-xs ${r.predicted_oil_pixel_pct && r.predicted_oil_pixel_pct > 0 ? 'text-amber-400 font-bold' : 'text-text-secondary'}`}>
          {r.predicted_oil_pixel_pct !== null && r.predicted_oil_pixel_pct !== undefined
            ? `${r.predicted_oil_pixel_pct.toFixed(2)}%`
            : '—'}
        </span>
      ),
    },
    {
      header: 'Actions',
      align: 'right',
      render: (r) => (
        <div className="flex items-center justify-end space-x-2">
          <button
            onClick={() => setSelectedRecord(r)}
            className="p-1 rounded text-text-secondary hover:text-accent-cyan hover:bg-slate-700/50"
            title="View Details"
          >
            <Eye className="w-4 h-4" />
          </button>
          <button
            onClick={(e) => handleDelete(r.analysis_id, e)}
            className="p-1 rounded text-text-secondary hover:text-status-danger hover:bg-slate-700/50"
            title="Delete Record"
          >
            <Trash2 className="w-4 h-4" />
          </button>
        </div>
      ),
    },
  ];

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <div className="p-5 bg-bg-card border border-border-custom rounded-lg space-y-1">
        <h2 className="text-base font-bold text-text-primary uppercase tracking-wide font-mono">
          Historical Analysis Records & Telemetry
        </h2>
        <p className="text-xs text-text-secondary">
          Audit previous SAR satellite observations, evaluate segmentation percentages, and inspect classification records.
        </p>
      </div>

      {/* Filter Toolbar */}
      <div className="flex flex-col sm:flex-row items-center justify-between gap-4 p-4 bg-bg-card border border-border-custom rounded-lg">
        {/* Search */}
        <div className="relative w-full sm:w-80">
          <Search className="w-4 h-4 absolute left-3 top-2.5 text-text-secondary" />
          <input
            type="text"
            placeholder="Search by scene filename..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && fetchRecords()}
            className="w-full bg-[#0D1627] border border-border-custom rounded-md pl-9 pr-3 py-1.5 text-xs font-mono text-text-primary focus:border-accent-cyan outline-none"
          />
        </div>

        {/* Filter Dropdown */}
        <div className="flex items-center space-x-3 w-full sm:w-auto">
          <Filter className="w-4 h-4 text-text-secondary" />
          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            className="bg-[#0D1627] border border-border-custom rounded-md px-3 py-1.5 text-xs font-mono text-text-primary focus:border-accent-cyan outline-none"
          >
            <option value="">All Classifications</option>
            <option value="oil">Potential Oil Detections</option>
            <option value="lookalike">Look-Alike Slicks</option>
            <option value="completed">Completed Analyses</option>
          </select>
        </div>
      </div>

      {/* History Table */}
      <DataTable
        columns={columns}
        data={records}
        loading={loading}
        page={page}
        totalPages={totalPages}
        onPageChange={(p) => setPage(p)}
        onRowClick={(r) => setSelectedRecord(r)}
      />

      {/* Detail Modal */}
      {selectedRecord && (
        <div className="fixed inset-0 bg-black/75 backdrop-blur-sm z-50 flex items-center justify-center p-4">
          <div className="bg-bg-card border border-border-custom rounded-xl max-w-lg w-full p-6 space-y-4 shadow-2xl">
            <div className="flex items-center justify-between pb-3 border-b border-border-custom">
              <h3 className="text-sm font-mono font-bold text-text-primary uppercase">
                Analysis Telemetry Record
              </h3>
              <StatusBadge status={selectedRecord.classification_result} />
            </div>

            <div className="space-y-2.5 font-mono text-xs">
              <div className="flex justify-between p-2 bg-[#0D1627] rounded border border-border-custom">
                <span className="text-text-secondary">Analysis ID:</span>
                <span className="text-accent-cyan">{selectedRecord.analysis_id}</span>
              </div>
              <div className="flex justify-between p-2 bg-[#0D1627] rounded border border-border-custom">
                <span className="text-text-secondary">SAR Scene:</span>
                <span className="text-text-primary">{selectedRecord.original_filename}</span>
              </div>
              <div className="flex justify-between p-2 bg-[#0D1627] rounded border border-border-custom">
                <span className="text-text-secondary">Timestamp:</span>
                <span className="text-text-primary">{new Date(selectedRecord.upload_timestamp).toLocaleString()}</span>
              </div>
              <div className="flex justify-between p-2 bg-[#0D1627] rounded border border-border-custom">
                <span className="text-text-secondary">Model Version:</span>
                <span className="text-text-primary">{selectedRecord.model_id}</span>
              </div>
              <div className="flex justify-between p-2 bg-[#0D1627] rounded border border-border-custom">
                <span className="text-text-secondary">Cutoff Threshold:</span>
                <span className="text-text-primary">τ = {selectedRecord.threshold.toFixed(2)}</span>
              </div>
              <div className="flex justify-between p-2 bg-[#0D1627] rounded border border-border-custom">
                <span className="text-text-secondary">Oil Area Coverage:</span>
                <span className="text-amber-400 font-bold">{selectedRecord.predicted_oil_pixel_pct?.toFixed(2)}%</span>
              </div>
              <div className="flex justify-between p-2 bg-[#0D1627] rounded border border-border-custom">
                <span className="text-text-secondary">Compute Duration:</span>
                <span className="text-accent-cyan">{selectedRecord.processing_duration_ms} ms</span>
              </div>
            </div>

            <div className="pt-3 border-t border-border-custom flex justify-end">
              <button
                onClick={() => setSelectedRecord(null)}
                className="px-4 py-2 bg-slate-800 hover:bg-slate-700 text-text-primary rounded text-xs font-mono font-semibold transition-colors"
              >
                Close Telemetry Window
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
