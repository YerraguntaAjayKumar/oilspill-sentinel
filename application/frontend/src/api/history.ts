import { apiClient } from './client';
import { APIResponse, AnalysisRecord, PaginatedResponse } from '../types';

export const getHistoryRecords = async (
  page = 1,
  pageSize = 10,
  status?: string,
  modelId?: string,
  search?: string
): Promise<APIResponse<PaginatedResponse<AnalysisRecord>>> => {
  const params: any = { page, page_size: pageSize };
  if (status) params.status = status;
  if (modelId) params.model_id = modelId;
  if (search) params.search = search;
  const res = await apiClient.get<APIResponse<PaginatedResponse<AnalysisRecord>>>('/api/v1/history', { params });
  return res.data;
};

export const deleteHistoryRecord = async (analysisId: string): Promise<APIResponse<any>> => {
  const res = await apiClient.delete<APIResponse<any>>(`/api/v1/history/${analysisId}`);
  return res.data;
};
