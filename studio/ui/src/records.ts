import type { SelectableRecord } from './api';

export interface RecordScope { scenarioId: string; recordId?: string | null; tableId?: string | null }
export interface LoadedRecord { scope: string; record: SelectableRecord }
export function recordScopeKey(scope: RecordScope) { return JSON.stringify([scope.scenarioId, scope.recordId ?? null, scope.tableId ?? null]); }
export function sourceRecordSelection(records: SelectableRecord[], scope: RecordScope, loaded?: LoadedRecord) {
  const matches = (record: SelectableRecord) => record.id === scope.recordId && (!scope.tableId || record.table_id === scope.tableId);
  const selected = records.find(matches) ?? (loaded?.scope === recordScopeKey(scope) && matches(loaded.record) ? loaded.record : undefined);
  // The bounded preview stays bounded; only the current out-of-preview record is added.
  const options = selected ? records.includes(selected) ? records : [...records.filter(record => record.id !== selected.id), selected] : records.filter(record => record.id !== scope.recordId);
  return { selected, options };
}
