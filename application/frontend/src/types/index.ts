export interface APIResponse<T> {
  success: boolean;
  data: T;
  message: string;
  error: string;
}

export interface PaginatedResponse<T> {
  items: T[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface DashboardSummary {
  total_analyses: number;
  oil_detections: number;
  no_oil_detections: number;
  lookalike_classifications: number;
  active_model_name: string;
  dataset_total_scenes: number;
  dataset_total_patches: number;
  is_demonstration_data?: boolean;
}

export type ClassificationLabel = 'oil' | 'lookalike' | 'no_oil' | 'unknown';

export interface AnalysisRecord {
  analysis_id: string;
  image_id: string;
  original_filename: string;
  upload_timestamp: string;
  model_id: string;
  model_version: string;
  threshold: number;
  predicted_oil_pixel_pct: number | null;
  classification_result: ClassificationLabel;
  classification_score?: number | null;
  processing_status: 'pending' | 'processing' | 'completed' | 'failed';
  image_width: number | null;
  image_height: number | null;
  processing_duration_ms: number | null;
  region_count?: number | null;
  oil_region_count?: number | null;
  lookalike_region_count?: number | null;
  stage2_model_id?: string | null;
  error_message?: string | null;
}

export interface RegionResult {
  region_id: number;
  area_pixels: number;
  bbox: [number, number, number, number];
  centroid: [number, number];
  segmentation_probability: number;
  features: Record<string, number>;
  classification_label: 'oil' | 'lookalike' | 'unknown';
  classification_probability: number | null;
  classification_available: boolean;
}

export interface ClassificationSummary {
  total_regions: number;
  oil_regions: number;
  lookalike_regions: number;
  classification_available: boolean;
  classification_model_id: string | null;
}

export interface PredictionResult {
  analysis_id: string;
  oil_pixel_count: number;
  total_pixel_count: number;
  oil_pixel_percentage: number;
  threshold_used: number;
  model_id: string;
  processing_duration_ms: number;
  prediction_map_available: boolean;
  probability_map_available: boolean;
  binary_mask_available: boolean;
  overlay_available: boolean;
  regions_available: boolean;
  region_count: number;
  classification: ClassificationSummary;
  classification_result: ClassificationLabel;
  classification_score: number | null;
  warning: string;
}

export interface ModelStatusEntry {
  model_id: string;
  name: string;
  model_type: string;
  version: string;
  is_active: boolean;
  checkpoint_available: boolean;
  inference_enabled: boolean;
  execution_mode: 'live' | 'demonstration';
  loaded: boolean;
}

export interface ModelStatus {
  inference_enabled: boolean;
  mode: string;
  active_segmentation_model: string | null;
  active_classification_model: string | null;
  models: ModelStatusEntry[];
}

export interface SupportedConfig {
  supported_file_formats: string[];
  max_upload_size_mb: number;
  inference_enabled: boolean;
  segmentation_threshold: { min: number; max: number; step: number; default: number; reported_best: number };
  overlay_opacity: { min: number; max: number; step: number; default: number };
  visualization_views: string[];
  model_types: string[];
  preprocessing_profiles: { profile_id: string; name: string; input_channels: number }[];
}

export interface ModelEntry {
  model_id: string;
  name: string;
  model_type: string;
  version: string;
  architecture: string;
  metrics: Record<string, number>;
  is_active: boolean;
  registration_date: string;
  notes: string;
}

export interface DatasetSummary {
  total_scenes: number;
  oil_scenes: number;
  no_oil_scenes: number;
  lookalike_scenes: number;
  total_patches: number;
  train_patches: number;
  val_patches: number;
  test_patches: number;
  train_scenes: number;
  val_scenes: number;
  test_scenes: number;
  patch_size: number;
  stride: number;
  total_batches: number;
  normalization_profile: Record<string, unknown>;
}

export interface ExperimentRecord {
  experiment_id: string;
  name: string;
  model_type: string;
  metrics: {
    dice?: number;
    iou?: number;
    precision?: number;
    recall?: number;
    f1?: number;
    roc_auc?: number;
    threshold?: number;
  };
  created_date: string;
  source: string;
  notes: string;
}

export interface ActivityRecord {
  date: string;
  count: number;
}

export interface HistoryRecord extends AnalysisRecord {
  notes?: string;
}
