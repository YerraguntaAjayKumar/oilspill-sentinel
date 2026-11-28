import { apiClient } from './client';
import { APIResponse, DashboardSummary } from '../types';

export const getDashboardSummary = async (): Promise<APIResponse<DashboardSummary>> => {
  const res = await apiClient.get<APIResponse<DashboardSummary>>('/api/v1/dashboard/summary');
  return res.data;
};

export const getDashboardActivity = async () => {
  const res = await apiClient.get<APIResponse<Array<{ date: string; analyses: number; oil_detected: number; lookalike: number; no_oil: number }>>>('/api/v1/dashboard/activity');
  return res.data;
};

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
  database: string;
}

export const getHealth = async (): Promise<HealthResponse> => {
  const res = await apiClient.get<HealthResponse>('/health');
  return res.data;
};
