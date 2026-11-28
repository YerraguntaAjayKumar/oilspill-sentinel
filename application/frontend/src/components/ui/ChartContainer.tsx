import React from 'react';

interface ChartContainerProps {
  title: string;
  subtitle?: string;
  badge?: string;
  children: React.ReactNode;
  action?: React.ReactNode;
}

export const ChartContainer: React.FC<ChartContainerProps> = ({
  title,
  subtitle,
  badge,
  children,
  action,
}) => {
  return (
    <div className="bg-bg-card border border-border-custom rounded-lg p-5 shadow-lg flex flex-col justify-between">
      <div className="flex items-start justify-between mb-4">
        <div>
          <div className="flex items-center space-x-2">
            <h3 className="text-sm font-semibold tracking-wide uppercase text-text-primary">{title}</h3>
            {badge && (
              <span className="px-2 py-0.5 text-[10px] font-mono font-medium text-accent-cyan bg-cyan-950/50 border border-cyan-800/50 rounded">
                {badge}
              </span>
            )}
          </div>
          {subtitle && <p className="text-xs text-text-secondary mt-0.5">{subtitle}</p>}
        </div>
        {action && <div>{action}</div>}
      </div>
      <div className="w-full flex-1 min-h-[260px]">{children}</div>
    </div>
  );
};
