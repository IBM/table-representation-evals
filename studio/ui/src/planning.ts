import type { Operation, Level, RunRequest, ScenarioSummary, Recipe, TaskFamily, JsonObject } from './api';

export interface UseCase {
  id: string; title: string; description: string; task_id: string; operation: Operation; level: Level;
  support: 'interactive' | 'upstream_only' | 'planned'; required_inputs: string[]; label_requirement: string; limitations: string[];
}
export interface PlanRequest {
  schema_version: '1.0';
  goal: { intent_id: string | null; description: string; record_relation: 'same_entity' | 'similar' | 'substitute' | 'unsure' };
  inputs: { data_source: 'example' | 'own' | 'synthetic' | 'none'; dataset_id: string | null; source_count: number; target_column: string | null; language: string | null };
  truth: { labels: 'none' | 'partial' | 'complete' | 'unknown'; definition: string };
  constraints: { budget_ms: number | null; offline: boolean; hardware: 'cpu' | 'gpu' | 'unknown'; preparation: 'minimal' | 'available' };
}
export interface PlanDataset { id: string; title: string; scenario_id: string | null; origin: string; label_origin?: string; generation?: JsonObject }
export interface PlanPreview {
  schema_version: string; id: string; request: PlanRequest; status: string;
  task: { id: string; title: string; family: TaskFamily | null; operation: Operation; level: Level; support: string } | null;
  compatible_datasets: PlanDataset[];
  dataset: (PlanDataset & { data_status: string; counts: { tables: number; records: number } }) | null;
  recommendation: { tier: 'starter' | 'insufficient'; reason: string; recipes: { id: string; label: string; kind: string; available: boolean; reason?: string; role: 'baseline' | 'candidate' }[] };
  evaluation: { metrics: { id: string; title: string; direction: string; unit?: string | null; requirement: string }[]; can_score: boolean; label_policy: string; split_policy: string; evidence_scope: 'example' | 'bound_dataset' | 'synthetic_constructed' | 'none'; annotation_count: number };
  assumptions: string[]; missing_evidence: string[]; questions: string[]; run_request: RunRequest | null;
}
export interface PlanDraft { schema_version: string; id: string; title: string; plan: PlanRequest; created_at: string; updated_at: string }

export const PLAN_STEPS = ['Goal', 'Inputs', 'Correctness', 'Constraints', 'Review'] as const;

export function initialPlan(useCase?: UseCase): PlanRequest {
  return {
    schema_version: '1.0',
    goal: { intent_id: useCase?.id ?? null, description: '', record_relation: 'unsure' },
    inputs: { data_source: 'example', dataset_id: null, source_count: useCase?.level === 'row' && useCase.operation === 'search' ? 2 : 1, target_column: null, language: null },
    truth: { labels: 'unknown', definition: '' },
    constraints: { budget_ms: null, offline: true, hardware: 'cpu', preparation: 'minimal' },
  };
}

export function catalogReadiness(useCase: UseCase, scenarios: ScenarioSummary[], recipes: Recipe[]) {
  const examples = scenarios.filter(item => item.task_id === useCase.task_id);
  const eligible = recipes.filter(recipe => recipe.operations.includes(useCase.operation) && (useCase.operation !== 'search' || useCase.level === 'workflow' || !recipe.levels.length || recipe.levels.includes(useCase.level)));
  const readyModels = eligible.filter(item => item.available).length;
  return {
    task: useCase.support === 'interactive' ? 'Interactive' : useCase.support === 'upstream_only' ? 'Upstream only' : 'Planned',
    data: examples.some(item => item.data_status === 'ready') ? 'Example ready' : examples.length ? 'Preparation needed' : 'No prepared example',
    models: useCase.support !== 'interactive' ? 'Task adapter needed' : readyModels ? `${readyModels} available` : 'Setup needed',
    evidence: 'Review in plan',
  };
}

export function planCanLaunch(preview: PlanPreview | null, previewSignature: string, currentSignature: string) {
  return !!preview?.run_request && previewSignature === currentSignature;
}

export function scenarioSlug(title: string) {
  return title.toLowerCase().normalize('NFKD').replace(/[\u0300-\u036f]/g, '').replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 110) || 'my-scenario';
}
