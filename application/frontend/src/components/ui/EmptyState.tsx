import React from 'react';
import { LucideIcon, Inbox } from 'lucide-react';

interface EmptyStateProps {
  title: string;
  description?: string;
  icon?: LucideIcon;
  action?: React.ReactNode;
}

export const EmptyState: React.FC<EmptyStateProps> = ({
  title,
  description,
  icon: Icon = Inbox,
  action,
}) => {
  return (
    <div className="flex flex-col items-center justify-center p-12 text-center bg-bg-card/40 border border-border-custom rounded-lg space-y-3">
      <div className="p-3 bg-slate-800/40 border border-border-custom rounded-full text-text-secondary">
        <Icon className="w-8 h-8 stroke-[1.5]" />
      </div>
      <div className="space-y-1">
        <h4 className="text-sm font-semibold text-text-primary tracking-wide">{title}</h4>
        {description && <p className="text-xs text-text-secondary max-w-sm">{description}</p>}
      </div>
      {action && <div className="pt-2">{action}</div>}
    </div>
  );
};
