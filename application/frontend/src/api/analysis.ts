import { apiClient } from './client';
import {
  APIResponse,
  AnalysisRecord,
  PaginatedResponse,
  PredictionResult,
  RegionResult,
} from '../types';

export const uploadSarImage = async (
  file: File,
  threshold = 0.6,
  modelId?: string,
  preprocessingProfileId?: string
): Promise<APIResponse<{ analysis_id: string; image_id: string; filename: string; width: number; height: number; bands: number }>> => {
  const formData = new FormData();
  formData.append('file', file);
  const params: Record<string, string | number> = { threshold };
  if (modelId) params.model_id = modelId;
  if (preprocessingProfileId) params.preprocessing_profile_id = preprocessingProfileId;
  const res = await apiClient.post('/api/v1/analysis/upload', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
    params,
  });
  return res.data;
};

export const runPrediction = async (
  analysisId: string,
  threshold = 0.6,
  modelId?: string,
  preprocessingProfileId?: string
): Promise<APIResponse<PredictionResult>> => {
  const params: Record<string, string | number> = { threshold };
  if (modelId) params.model_id = modelId;
  if (preprocessingProfileId) params.preprocessing_profile_id = preprocessingProfileId;
  const res = await apiClient.post(`/api/v1/analysis/${analysisId}/predict`, null, { params, timeout: 300_000 });
  return res.data;
};

export const getAnalysisDetail = async (analysisId: string): Promise<APIResponse<AnalysisRecord>> => {
  const res = await apiClient.get(`/api/v1/analysis/${analysisId}`);
  return res.data;
};

export const getAnalysisStatus = async (analysisId: string): Promise<APIResponse<any>> => {
  const res = await apiClient.get(`/api/v1/analysis/${analysisId}/status`);
  return res.data;
};

export const getRegions = async (analysisId: string): Promise<APIResponse<RegionResult[]>> => {
  const res = await apiClient.get(`/api/v1/analysis/${analysisId}/regions`);
  return res.data;
};

export const getAnalysisMetrics = async (analysisId: string): Promise<APIResponse<any>> => {
  const res = await apiClient.get(`/api/v1/analysis/${analysisId}/metrics`);
  return res.data;
};

export type VisualizationType = 'image' | 'mask' | 'probability' | 'overlay';

export const getVisualizationUrl = (analysisId: string, type: VisualizationType = 'image'): string => {
  const base = apiClient.defaults.baseURL || 'http://localhost:8000';
  return `${base}/api/v1/analysis/${analysisId}/visualization?view_type=${type}`;
};

export const listAnalyses = async (
  page = 1,
  pageSize = 10,
  status?: string
): Promise<APIResponse<PaginatedResponse<AnalysisRecord>>> => {
  const params: any = { page, page_size: pageSize };
  if (status) params.status = status;
  const res = await apiClient.get('/api/v1/analysis', { params });
  return res.data;
};
