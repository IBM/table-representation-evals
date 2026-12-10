import { isObject, type JsonObject, type DataRow, type RunRequest } from './api.ts';

export interface GenerationSpec { schema_version: '1.0'; template_id: 'product-identity-v1'; title: string; entity_count: number; seed: number; missing_brand_rate: number; format_variation: number; typo_rate: number; label_policy: 'preserves' | 'invalidates' }
export interface GenerationCapabilities { available: boolean; reason?: string; setup_command?: string; adapter?: { id: string; version: string; license: string }; templates: { id: string; title: string; description: string; bounds: JsonObject; default_spec: GenerationSpec }[]; limits?: JsonObject }
export interface GenerationPreview { valid: boolean; fingerprint: string; dataset_id: string; spec: GenerationSpec; counts: Record<string, number>; preview: { left: DataRow[]; right: DataRow[] }; label_coverage: JsonObject; split_audit: JsonObject; diagnostics: { severity: string; code: string; message: string }[]; lineage: JsonObject; costs: JsonObject; limitations: string[] }
export interface GenerationResult { dataset_id: string; scenario_id: string; already_exists: boolean; summary?: unknown }
export const GENERATION_DEFAULTS: GenerationSpec = { schema_version: '1.0', template_id: 'product-identity-v1', title: 'Controlled product matching', entity_count: 100, seed: 19, missing_brand_rate: .15, format_variation: .3, typo_rate: .05, label_policy: 'preserves' };
export const GENERATION_CONTROLS = [
  { id: 'missing_brand_rate', label: 'Missing brand', description: 'Remove the brand field and brand text from selected source-B records.', max: 1 },
  { id: 'format_variation', label: 'Formatting variation', description: 'Change case, spacing, and unit/currency formatting in source B.', max: 1 },
  { id: 'typo_rate', label: 'Title typos', description: 'Swap neighboring title characters in selected source-B records.', max: .5 },
] as const;
export type GenerationControl = typeof GENERATION_CONTROLS[number]['id'] | 'label_policy';
export interface Intervention { control: GenerationControl; value: number | 'invalidates' }
export interface RobustnessRequest { scenario_id: string; evaluation_mode: 'annotated' | 'exploration'; recipe_ids: string[]; split: 'development' | 'evaluation'; limit: number; k: number; serialization: 'headers' | 'values'; variants: Intervention[]; cell_timeout_seconds: number }
export interface RobustnessPreview { preview_id: string; request: RobustnessRequest; cases: { id: string; oracle_match_available?: boolean }[]; variants: { id: string; scenario_id: string; label_policy: string; intervention: Record<string, { before: unknown; after: unknown }>; fingerprint: string; counts: JsonObject }[]; matrix_size: number; selected_cases: number; origin: string; independent_unit: string; limitations: string[]; cost_note: string; recipes?: { id: string; status: string; reason?: string }[] }

export function generationCanPublish(preview: GenerationPreview | null, reviewed: string, current: string) { return !!preview?.valid && !!preview.fingerprint && reviewed === current; }
export function controlledBound(request: RobustnessRequest) { return request.limit * request.recipe_ids.length * (request.variants.length + 1); }
export function controlledComparisonAvailable(value: unknown, request: Pick<RunRequest, 'evaluation_mode'>) {
  const evidence = originEvidence(value);
  return request.evaluation_mode !== 'exploration' && evidence.origin === 'synthetic_constructed' && evidence.lineage.label_policy !== 'invalidates';
}
export function interventionText(intervention: Record<string, { before: unknown; after: unknown }>) {
  return Object.entries(intervention).map(([key, change]) => {
    if (key === 'label_policy') return 'Reassign source-B attributes · labels invalidated';
    const control = GENERATION_CONTROLS.find(item => item.id === key);
    return `${control?.label ?? key}: ${Number(change.before) * 100}% → ${Number(change.after) * 100}%`;
  }).join(' · ') || 'Unchanged baseline';
}

export function originEvidence(value: unknown) {
  const root = isObject(value) ? value : {};
  const metadata = isObject(root.metadata) ? root.metadata : {};
  const provenance = isObject(root.provenance) ? root.provenance : {};
  const data = isObject(provenance.data) ? provenance.data : {};
  const dataset = isObject(root.dataset) ? root.dataset : {};
  const lineage = [root.generation, metadata.generation, data.generation, root.lineage].find(isObject) ?? {};
  const plan = isObject(root.plan) ? root.plan : {};
  const origin = [root.origin, metadata.origin, data.origin, dataset.origin, lineage.origin, plan.origin].find(item => typeof item === 'string') as string | undefined;
  const labelOrigin = [root.label_origin, metadata.label_origin, data.label_origin, lineage.label_origin].find(item => typeof item === 'string') as string | undefined;
  return { origin, labelOrigin, lineage };
}
export function originLabel(origin?: string) { return ({ synthetic_constructed: 'Constructed synthetic', synthetic_fitted: 'Fitted synthetic', real_perturbed: 'Perturbed real data', real_acquired: 'Acquired data', real_imported: 'Imported data' } as Record<string, string>)[origin ?? ''] ?? (origin ? 'Recorded origin: ' + origin : 'Origin not recorded'); }
