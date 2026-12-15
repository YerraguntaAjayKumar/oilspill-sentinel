import React from 'react';
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { AppShell } from './components/layout/AppShell';
import { DashboardPage } from './pages/DashboardPage';
import { AnalysisPage } from './pages/AnalysisPage';
import { DriftPage } from './pages/DriftPage';
import { TrackingPage } from './pages/TrackingPage';
import { ModelPerformancePage } from './pages/ModelPerformancePage';
import { OilVsLookalikePage } from './pages/OilVsLookalikePage';
import { DatasetExplorerPage } from './pages/DatasetExplorerPage';
import { HistoryPage } from './pages/HistoryPage';
import { ModelRegistryPage } from './pages/ModelRegistryPage';
import { SettingsPage } from './pages/SettingsPage';

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      refetchOnWindowFocus: false,
      retry: 1,
    },
  },
});

export const App: React.FC = () => {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <Routes>
          <Route path="/" element={<AppShell />}>
            <Route index element={<DashboardPage />} />
            <Route path="analysis" element={<AnalysisPage />} />
            <Route path="drift" element={<DriftPage />} />
            <Route path="tracking" element={<TrackingPage />} />
            <Route path="performance" element={<ModelPerformancePage />} />
            <Route path="classification" element={<OilVsLookalikePage />} />
            <Route path="dataset" element={<DatasetExplorerPage />} />
            <Route path="history" element={<HistoryPage />} />
            <Route path="registry" element={<ModelRegistryPage />} />
            <Route path="settings" element={<SettingsPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </QueryClientProvider>
  );
};

export default App;
