import type { Result, RunTrace } from './api';

export const WORKFLOW_STAGES = [
  { level: 'table', title: 'Find a table', representation: 'Whole tables', purpose: 'Choose the dataset to search next.' },
  { level: 'column', title: 'Find relevant columns', representation: 'Columns', purpose: 'Find the attributes the question refers to.' },
  { level: 'cell', title: 'Find stored values', representation: 'Cell values', purpose: 'Locate values and their source coordinates.' },
] as const;

export function completedRanking(result: Result) {
  return result.status === 'completed' && Array.isArray(result.ranked_items);
}

export function workflowScope(run: RunTrace): string {
  if (run.request.table_id) return `Bound table: ${run.request.table_id}. Both later tasks search this explicitly chosen table.`;
  const tables = [...new Set(run.results.filter(r => r.level === 'table' && completedRanking(r))
    .map(r => r.ranked_items?.[0]?.table_id).filter(Boolean))];
  if (!tables.length) return 'No discovered table is recorded yet. Later tasks need a table before they can search within it.';
  if (tables.length > 1) return 'Each method’s top table defines its own downstream search scope. The methods did not all search the same table.';
  return `Discovered table: ${tables[0]}. Its columns and values become the candidates for both later tasks.`;
}

export function rankingCheck(result: Result, exploration = false): string {
  if (!completedRanking(result)) return 'No completed ranking recorded';
  if (exploration || typeof result.metrics?.relevant_count !== 'number' || result.metrics.relevant_count === 0) return 'Quality not evaluated for this ranking';
  const rank = (result.ranked_items ?? []).find(item => {
    const annotation = item.annotation;
    const object = typeof annotation === 'object' && annotation !== null ? annotation as Record<string, unknown> : undefined;
    const label = object ? object.label ?? object.status ?? object.match ?? object.relevant : annotation;
    return label === true || label === 1 || ['positive', 'match', 'relevant', 'annotated_match'].includes(String(label).toLowerCase());
  })?.rank;
  return rank ? `First annotated target: rank ${rank}` : 'No annotated target in the returned list';
}
