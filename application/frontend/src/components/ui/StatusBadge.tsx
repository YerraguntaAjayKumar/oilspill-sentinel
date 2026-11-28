import React from 'react';

export type StatusType =
  | 'oil'
  | 'no_oil'
  | 'lookalike'
  | 'pending'
  | 'processing'
  | 'completed'
  | 'failed'
  | 'active'
  | 'inactive'
  | 'unknown';

interface StatusBadgeProps {
  status: StatusType | string;
  label?: string;
  size?: 'sm' | 'md';
}

export const StatusBadge: React.FC<StatusBadgeProps> = ({ status, label, size = 'sm' }) => {
  const normStatus = (status || 'unknown').toLowerCase().replace('-', '_');

  const config: Record<string, { bg: string; text: string; border: string; dot: string; defaultLabel: string }> = {
    oil: {
      bg: 'bg-red-950/50',
      text: 'text-red-300',
      border: 'border-red-800/60',
      dot: 'bg-red-500',
      defaultLabel: 'Potential Oil',
    },
    no_oil: {
      bg: 'bg-emerald-950/50',
      text: 'text-emerald-300',
      border: 'border-emerald-800/60',
      dot: 'bg-emerald-500',
      defaultLabel: 'No Oil Detected',
    },
    lookalike: {
      bg: 'bg-amber-950/50',
      text: 'text-amber-300',
      border: 'border-amber-800/60',
      dot: 'bg-amber-500',
      defaultLabel: 'Look-Alike Phenomenon',
    },
    completed: {
      bg: 'bg-blue-950/50',
      text: 'text-blue-300',
      border: 'border-blue-800/60',
      dot: 'bg-blue-500',
      defaultLabel: 'Completed',
    },
    processing: {
      bg: 'bg-cyan-950/50',
      text: 'text-cyan-300',
      border: 'border-cyan-800/60',
      dot: 'bg-cyan-400 animate-pulse',
      defaultLabel: 'Processing',
    },
    pending: {
      bg: 'bg-slate-900',
      text: 'text-slate-400',
      border: 'border-slate-700',
      dot: 'bg-slate-500',
      defaultLabel: 'Pending',
    },
    failed: {
      bg: 'bg-red-950/40',
      text: 'text-red-400',
      border: 'border-red-800/40',
      dot: 'bg-red-500',
      defaultLabel: 'Failed',
    },
    active: {
      bg: 'bg-emerald-950/50',
      text: 'text-emerald-300',
      border: 'border-emerald-800/60',
      dot: 'bg-emerald-500',
      defaultLabel: 'Active',
    },
    inactive: {
      bg: 'bg-slate-900',
      text: 'text-slate-500',
      border: 'border-slate-800',
      dot: 'bg-slate-600',
      defaultLabel: 'Inactive',
    },
  };

  const style = config[normStatus] || {
    bg: 'bg-slate-900',
    text: 'text-slate-400',
    border: 'border-slate-800',
    dot: 'bg-slate-500',
    defaultLabel: normStatus,
  };

  const pad = size === 'sm' ? 'px-2 py-0.5 text-xs' : 'px-3 py-1 text-sm';

  return (
    <span className={`inline-flex items-center space-x-1.5 font-medium rounded-full border ${style.bg} ${style.text} ${style.border} ${pad}`}>
      <span className={`w-1.5 h-1.5 rounded-full ${style.dot}`} />
      <span>{label || style.defaultLabel}</span>
    </span>
  );
};
