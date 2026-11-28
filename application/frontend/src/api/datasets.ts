import { apiClient } from './client';
import { APIResponse, DatasetSummary, PaginatedResponse } from '../types';

export const getDatasetSummary = async (): Promise<APIResponse<DatasetSummary>> => {
  const res = await apiClient.get<APIResponse<DatasetSummary>>('/api/v1/datasets/summary');
  return res.data;
};

export const getDatasetDistribution = async (): Promise<APIResponse<any[]>> => {
  const res = await apiClient.get<APIResponse<any[]>>('/api/v1/datasets/distribution');
  return res.data;
};

export const getDatasetBatches = async (): Promise<APIResponse<any[]>> => {
  const res = await apiClient.get<APIResponse<any[]>>('/api/v1/datasets/batches');
  return res.data;
};

export const getDatasetScenes = async (page = 1, pageSize = 20, category?: string): Promise<APIResponse<PaginatedResponse<any>>> => {
  const params: any = { page, page_size: pageSize };
  if (category) params.category = category;
  const res = await apiClient.get<APIResponse<PaginatedResponse<any>>>('/api/v1/datasets/scenes', { params });
  return res.data;
};

export const getDatasetPatches = async (): Promise<APIResponse<any>> => {
  const res = await apiClient.get<APIResponse<any>>('/api/v1/datasets/patches');
  return res.data;
};
