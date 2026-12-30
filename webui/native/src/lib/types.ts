export type StringMap = Record<string, string>;

export interface PackageLoadTarget {
  family: string;
  model_path: string;
  load_options: StringMap;
  session_options: StringMap;
}

export interface InstallPackageChoice {
  id: string;
  label: string;
  path: string;
  format: string;
  precision: string;
  load_target?: PackageLoadTarget;
  load_target_error?: string;
  load_options?: StringMap;
  session_options?: StringMap;
}

export interface CatalogEntry {
  id: string;
  display_name: string;
  display_name_en?: string;
  family: string;
  path: string;
  task: string;
  mode: string;
  workflow?: string;
  weights_url?: string;
  arena?: boolean;
  download_id?: string;
  install_packages?: InstallPackageChoice[];
  min_vram_gb?: number;
  input_hint?: string;
  input_hint_en?: string;
  default_text?: string;
  default_options?: Record<string, unknown>;
  load_options?: StringMap;
  session_options?: StringMap;
  request_options?: string[];
  required_request_options?: string[];
  languages?: string[];
  builtin_voices?: string[];
  default_voice?: string;
  added_timestamp?: number;
  added_date?: string;
  first_tag?: string | null;
  tag_order?: number | null;
  // A model the server config defines under an id the catalog does not have.
  configured?: boolean;
}

export interface ParamSpec {
  name: string;
  group?: 'lora';
  type: 'slider' | 'number' | 'bool' | 'text' | 'choice';
  scope?: 'request' | 'session';
  session_option?: string;
  label: string;
  label_en?: string;
  info?: string;
  info_en?: string;
  default?: unknown;
  minimum?: number;
  maximum?: number;
  step?: number;
  choices?: Array<string | number>;
  placeholder?: string;
  placeholder_en?: string;
  lines?: number;
}

export interface LoadedModel {
  id: string;
  family: string;
  task: string;
  mode: string;
  path: string;
  session_options?: StringMap;
  loaded: boolean;
  // Registered from the server config rather than loaded through the UI.
  configured?: boolean;
}

export interface ServerHealth {
  status: string;
  version?: string;
  backend: string;
  models: number;
  ui: boolean;
  ui_management: boolean;
}

export interface AudioOutput {
  id: string;
  url: string;
  blob?: Blob;
}
