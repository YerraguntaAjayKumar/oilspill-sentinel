import { apiClient } from './client';
import { APIResponse, SupportedConfig } from '../types';

export const getSupportedConfig = async (): Promise<APIResponse<SupportedConfig>> => {
  const res = await apiClient.get<APIResponse<SupportedConfig>>('/api/v1/config');
  return res.data;
};
