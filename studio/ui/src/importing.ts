import type { DataRow } from './api';

export interface ImportDiagnostic { severity: 'error' | 'warning'; code: string; message: string; source?: string; row?: number; column?: string; count?: number }
export interface CSVInspection { valid: boolean; headers: string[]; rows: Record<string, string>[]; row_count: number; diagnostics: ImportDiagnostic[] }
export interface CSVSource { name: string; filename: string; csv_text: string; id_column: string }
export interface ImportField { id: string; name: string; left_column: string | null; right_column: string | null }
export interface ImportLabels { filename: string; csv_text: string; left_id_column: string; right_id_column: string; label_column: string; split_column: string | null; default_split: 'train' | 'valid' | 'test' }
export interface RecordImportSpec { schema_version: '1.0'; title: string; dataset_id?: string; left: CSVSource; right: CSVSource; fields: ImportField[]; labels?: ImportLabels; require_entity_disjoint: boolean }
export interface RecordImportPreview {
  valid: boolean; fingerprint: string; dataset_id: string; fields: ImportField[];
  counts: { left_records: number; right_records: number; records: number; features: number; labeled_pairs: number };
  preview: { left: DataRow[]; right: DataRow[] };
  label_coverage: { known_pairs: number; possible_cross_source_pairs: number; unknown_pairs: number; judged_fraction: number | null; positive_pairs: number; negative_pairs: number; split_counts: Record<'train' | 'valid' | 'test', number> };
  split_audit: { entity_disjoint: boolean | null; known_component_overlap: Record<string, number>; positive_component_overlap: Record<string, number>; negative_within_positive_component: number; scope: string };
  diagnostics: ImportDiagnostic[]; diagnostic_counts: Record<string, number>;
}
export interface RecordImportResult { dataset_id: string; scenario_id: string; already_exists: boolean; summary: RecordImportPreview }

export function suggestedId(headers: string[]) { return headers.find(name => /^(id|record[_ -]?id|sku)$/i.test(name)) ?? ''; }
export function featureId(value: string) { return value.toLowerCase().normalize('NFKD').replace(/[\u0300-\u036f]/g, '').replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 100) || 'field'; }
export function suggestedFields(left: string[], right: string[], leftId: string, rightId: string): ImportField[] {
  const used = new Set<string>();
  return left.filter(column => column !== leftId && right.includes(column) && column !== rightId).slice(0, 32).map(column => {
    const stem = featureId(column); let id = stem; let suffix = 2;
    while (used.has(id)) id = `${stem}-${suffix++}`;
    used.add(id);
    return { id, name: column, left_column: column, right_column: column };
  });
}
export function excludeIdentifiers(fields: ImportField[], leftId: string, rightId: string) {
  return fields.map(field => ({ ...field, left_column: field.left_column === leftId ? null : field.left_column, right_column: field.right_column === rightId ? null : field.right_column }));
}
export function importCanCommit(preview: RecordImportPreview | null, reviewedSignature: string, currentSignature: string) {
  return !!preview?.valid && !!preview.fingerprint && reviewedSignature === currentSignature;
}
