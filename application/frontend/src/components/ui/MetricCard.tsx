import React from 'react';
import { LucideIcon } from 'lucide-react';

interface MetricCardProps {
  title: string;
  value: string | number;
  subtitle?: string;
  icon?: LucideIcon;
  trend?: {
    value: string;
    positive: boolean;
  };
  isDemo?: boolean;
  accentColor?: 'cyan' | 'blue' | 'green' | 'amber' | 'red';
}

export const MetricCard: React.FC<MetricCardProps> = ({
  title,
  value,
  subtitle,
  icon: Icon,
  trend,
  isDemo = false,
  accentColor = 'cyan',
}) => {
  const accentBorder = {
    cyan: 'border-l-accent-cyan',
    blue: 'border-l-accent-blue',
    green: 'border-l-status-success',
    amber: 'border-l-status-warning',
    red: 'border-l-status-danger',
  }[accentColor];

  const iconBg = {
    cyan: 'text-accent-cyan bg-cyan-950/40 border-cyan-800/40',
    blue: 'text-accent-blue bg-blue-950/40 border-blue-800/40',
    green: 'text-status-success bg-green-950/40 border-green-800/40',
    amber: 'text-status-warning bg-amber-950/40 border-amber-800/40',
    red: 'text-status-danger bg-red-950/40 border-red-800/40',
  }[accentColor];

  return (
    <div className={`relative bg-bg-card border border-border-custom ${accentBorder} border-l-4 rounded-lg p-5 shadow-lg transition-all duration-200 hover:border-slate-600`}>
      <div className="flex items-start justify-between">
        <div className="space-y-1">
          <div className="flex items-center space-x-2">
            <span className="text-xs font-semibold tracking-wider uppercase text-text-secondary">{title}</span>
            {isDemo && (
              <span className="px-1.5 py-0.5 text-[10px] font-mono tracking-tight text-amber-300 bg-amber-950/60 border border-amber-800/60 rounded">
                Demo
              </span>
            )}
          </div>
          <div className="text-2xl font-bold tracking-tight text-text-primary font-mono">{value}</div>
          {subtitle && <p className="text-xs text-text-secondary/80">{subtitle}</p>}
        </div>
        {Icon && (
          <div className={`p-2.5 rounded-lg border ${iconBg}`}>
            <Icon className="w-5 h-5" />
          </div>
        )}
      </div>
      {trend && (
        <div className="mt-3 pt-3 border-t border-border-custom/50 flex items-center text-xs">
          <span className={`font-medium ${trend.positive ? 'text-status-success' : 'text-status-danger'}`}>
            {trend.positive ? '↑' : '↓'} {trend.value}
          </span>
          <span className="ml-1 text-text-secondary/70">vs prior benchmark</span>
        </div>
      )}
    </div>
  );
};
