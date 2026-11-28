import React from 'react';

interface LoadingSpinnerProps {
  message?: string;
  size?: 'sm' | 'md' | 'lg';
}

export const LoadingSpinner: React.FC<LoadingSpinnerProps> = ({ message = 'Loading...', size = 'md' }) => {
  const spinnerSize = size === 'sm' ? 'w-4 h-4' : size === 'lg' ? 'w-10 h-10' : 'w-6 h-6';

  return (
    <div className="flex flex-col items-center justify-center p-8 space-y-3">
      <div className={`${spinnerSize} border-2 border-accent-cyan border-t-transparent rounded-full animate-spin`} />
      {message && <span className="text-xs text-text-secondary font-mono tracking-wider">{message}</span>}
    </div>
  );
};
