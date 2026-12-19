declare module 'virtual:model-history' {
  import type { ModelSpecHistory } from '$lib/model_library_sort';
  export const modelHistory: Record<string, ModelSpecHistory>;
}
