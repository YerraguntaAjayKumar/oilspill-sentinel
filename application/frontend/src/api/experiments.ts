import { apiClient } from './client';
import { APIResponse, ExperimentRecord } from '../types';

export const listExperiments = async (modelType?: string): Promise<APIResponse<ExperimentRecord[]>> => {
  const params = modelType ? { model_type: modelType } : {};
  const res = await apiClient.get<APIResponse<ExperimentRecord[]>>('/api/v1/experiments', { params });
  return res.data;
};

export const getExperimentDetail = async (expId: string): Promise<APIResponse<ExperimentRecord>> => {
  const res = await apiClient.get<APIResponse<ExperimentRecord>>(`/api/v1/experiments/${expId}`);
  return res.data;
};
