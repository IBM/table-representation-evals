import { isStaticDemo, readPublished } from './publication.ts';

export type JsonObject = Record<string, unknown>;
export type Operation = 'search' | 'compare' | 'predict';
export type Level = 'table' | 'column' | 'cell' | 'row' | 'workflow';
export type Transformation = 'none' | 'rows' | 'columns' | 'shuffle';
export type TaskFamily = 'analytics' | 'record_retrieval' | 'regression';
export interface DataRow { id: string; values: JsonObject; source?: unknown }
export interface DataColumn { id: string; name: string; type?: string }
export interface DataTable { id?: string; name?: string; columns: DataColumn[]; rows: DataRow[]; row_count?: number; preview_limit?: number }
export interface SelectableRecord extends DataRow { label: string; table_id?: string }
export interface ScenarioSummary { id: string; title: string; subtitle?: string; question?: string; description?: string; data_status: string; dataset?: unknown; counts?: JsonObject; task_id?: string; dataset_id?: string; task_family?: TaskFamily; renderer?: TaskFamily; operations?: Operation[]; levels?: Level[]; operation_levels?: Partial<Record<Operation, Level[]>>; task_support?: 'interactive' | 'upstream_only' | 'planned'; default_request?: Partial<RunRequest>; guide?: { title: string; body: string }[]; primer_url?: string }
export interface Example { id: string; title: string; query?: string; record_id?: string; table_id?: string; witness?: JsonObject }
export interface Scenario extends ScenarioSummary { tables: DataTable[]; records: SelectableRecord[]; examples: Example[]; guide: { title: string; body: string }[]; metadata: JsonObject; default_request?: Partial<RunRequest> }
export interface Recipe { id: string; label: string; kind: string; operations: Operation[]; levels: Level[]; available: boolean; description: string; reason?: string; metadata?: JsonObject }
export interface RunRequest { scenario_id: string; evaluation_mode?: 'annotated' | 'exploration'; evaluation_split?: 'development' | 'evaluation' | null; operation: Operation; recipe_ids: string[]; query: string; phrase?: string | null; level: Level; table_id?: string | null; record_id?: string | null; example_id?: string | null; k: number; transformation: Transformation; column_id?: string | null; seed: number; candidate_scope: 'all' | 'cross_source'; serialization: 'headers' | 'values'; feature_overrides: JsonObject; witness?: JsonObject | null; policy: 'fixed' | 'task_aware'; budget_ms?: number | null }
export interface RankedItem { id: string; label: string; rank: number; score: number; level?: string; table_id?: string; row_id?: string; column_id?: string; value?: unknown; values?: JsonObject; source?: unknown; annotation?: unknown }
export interface Result { recipe_id: string; label: string; kind: string; status: string; duration_ms?: number; metadata?: JsonObject; level?: string; query?: string; ranked_items?: RankedItem[]; candidate_count?: number; metrics?: JsonObject; similarities?: JsonObject; triplet_margin?: number | null; triplet_pass?: boolean | null; exact?: { relation_equal?: boolean; column_multisets_equal?: boolean }; before?: unknown; after?: unknown; witness?: JsonObject; transformation?: JsonObject; prediction?: number; actual?: number | null; error?: number | null; absolute_error?: number | null; unit?: string; record_id?: string; features?: JsonObject; what_if?: boolean }
export interface OperatorPlan { stage?: string; level: string; recipe_id?: string; recipe_ids?: string[]; decision?: JsonObject; calibration_scope?: string; live_scope?: string; scope_transfer?: boolean }
export interface Selection extends JsonObject { policy?: string; selected_recipe_ids?: string[]; reason?: string; evidence?: unknown; operator_plan?: OperatorPlan[]; budget_ms?: number | null; budget_verified?: boolean; fallback?: boolean; budget_semantics?: string; scope_warning?: string }
export interface RunTrace { schema_version: string; id: string; scenario_id: string; task_family?: TaskFamily; task_id?: string; dataset_id?: string; operation: Operation; created_at: string; status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled'; execution: 'computed' | 'cached'; progress?: { phase?: string; completed?: number; total?: number }; request: RunRequest; results: Result[]; outcome?: JsonObject; evidence?: JsonObject; provenance?: JsonObject; timings?: { total_ms?: number; phases?: JsonObject }; selection?: Selection; warnings?: string[]; errors?: { recipe_id?: string; message: string }[]; cached_from?: string | null; replay_of?: string | null }

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  if (isStaticDemo) return readPublished<T>(path, init);
  const response = await fetch(`/api${path}`, { ...init, headers: { 'Content-Type': 'application/json', ...init?.headers } });
  if (!response.ok) {
    const body = await response.json().catch(() => ({})) as JsonObject;
    const detail = typeof body.detail === 'string' ? body.detail : body.detail ? JSON.stringify(body.detail) : typeof body.message === 'string' ? body.message : response.statusText;
    throw new Error(detail || `Request failed (${response.status}).`);
  }
  return response.json() as Promise<T>;
}
export function submitRun(request: RunRequest) { return api<RunTrace>('/runs', { method: 'POST', body: JSON.stringify(request) }); }
export function stringValue(value: unknown): string {
  if (value === null || value === undefined) return '—';
  if (typeof value === 'string') return value;
  // Source values must retain the received number; result metrics format their own precision.
  if (typeof value === 'number') return Object.is(value, -0) ? '-0' : String(value);
  if (typeof value === 'boolean') return value ? 'Yes' : 'No';
  return JSON.stringify(value);
}
export function humanize(value: string): string { return value.replace(/[_-]/g, ' ').replace(/\b\w/, c => c.toUpperCase()); }
export function timeLabel(ms: number | undefined): string { if (ms == null) return 'Not recorded'; return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(2)} s`; }
export function isObject(value: unknown): value is JsonObject { return typeof value === 'object' && value !== null && !Array.isArray(value); }
export function normalizeTable(value: unknown, name = 'Records'): DataTable | null {
  if (!value) return null;
  const object = isObject(value) ? value : {};
  const rawRows = Array.isArray(value) ? value : Array.isArray(object.rows) ? object.rows : Array.isArray(object.records) ? object.records : [];
  if (!rawRows.length && !Array.isArray(object.columns)) return null;
  const rows: DataRow[] = rawRows.filter(isObject).map((r, index) => ({ id: String(r.id ?? r.row_id ?? index), values: isObject(r.values) ? r.values : Object.fromEntries(Object.entries(r).filter(([key]) => !['id', 'row_id', 'source'].includes(key))), source: r.source }));
  const cols = Array.isArray(object.columns) ? object.columns : Object.keys(rows[0]?.values ?? {});
  const columns: DataColumn[] = cols.map(c => typeof c === 'string' ? { id: c, name: c } : isObject(c) ? { id: String(c.id ?? c.name), name: String(c.name ?? c.id), type: typeof c.type === 'string' ? c.type : undefined } : { id: String(c), name: String(c) });
  return { name: typeof object.name === 'string' ? object.name : name, columns, rows, row_count: typeof object.row_count === 'number' ? object.row_count : rows.length };
}
