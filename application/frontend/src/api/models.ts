import { apiClient } from './client';
import { APIResponse, ModelEntry, ModelStatus } from '../types';

export const listModels = async (modelType?: string): Promise<APIResponse<ModelEntry[]>> => {
  const params = modelType ? { model_type: modelType } : {};
  const res = await apiClient.get<APIResponse<ModelEntry[]>>('/api/v1/models', { params });
  return res.data;
};

export const getModelStatus = async (): Promise<APIResponse<ModelStatus>> => {
  const res = await apiClient.get<APIResponse<ModelStatus>>('/api/v1/models/status');
  return res.data;
};

export const getModelDetail = async (modelId: string): Promise<APIResponse<ModelEntry>> => {
  const res = await apiClient.get<APIResponse<ModelEntry>>(`/api/v1/models/${modelId}`);
  return res.data;
};

export const activateModel = async (modelId: string): Promise<APIResponse<ModelEntry>> => {
  const res = await apiClient.post<APIResponse<ModelEntry>>(`/api/v1/models/${modelId}/activate`);
  return res.data;
};

export const registerModel = async (modelData: any): Promise<APIResponse<ModelEntry>> => {
  const res = await apiClient.post<APIResponse<ModelEntry>>('/api/v1/models/register', modelData);
  return res.data;
};

export const listPreprocessingProfiles = async (): Promise<APIResponse<any[]>> => {
  const res = await apiClient.get<APIResponse<any[]>>('/api/v1/models/preprocessing-profiles');
  return res.data;
};
