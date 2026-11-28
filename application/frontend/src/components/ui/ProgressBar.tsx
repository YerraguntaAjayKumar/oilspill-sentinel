import React from 'react';

interface ProgressBarProps {
  value: number; // 0 to 100
  label?: string;
  colorClass?: string;
}

export const ProgressBar: React.FC<ProgressBarProps> = ({
  value,
  label,
  colorClass = 'bg-accent-cyan',
}) => {
  const clamped = Math.min(Math.max(value, 0), 100);

  return (
    <div className="w-full space-y-1">
      {label && (
        <div className="flex justify-between text-xs font-mono text-text-secondary">
          <span>{label}</span>
          <span>{clamped.toFixed(1)}%</span>
        </div>
      )}
      <div className="w-full h-1.5 bg-slate-800 rounded-full overflow-hidden">
        <div
          style={{ width: `${clamped}%` }}
          className={`h-full ${colorClass} transition-all duration-300 rounded-full`}
        />
      </div>
    </div>
  );
};
