import { useRef, useState } from 'react';
import { api } from './api';
import { Badge, Details, Dialog, JsonBlock, TableView } from './components';
import Icon from './Icon';
import { featureId, suggestedId, type CSVInspection, type ImportDiagnostic } from './importing';
import './importer.css';

interface NumericPreview {
  valid: boolean; fingerprint: string; dataset_id: string;
  counts: { rows: number; features: number; train: number; development: number; test: number };
  target: { column: string; name: string; unit: string };
  missing_features: Record<string, number>; split: { method?: string; scope?: string; group_count?: number; [key: string]: unknown };
  diagnostics: ImportDiagnostic[];
}
interface ImportResult { dataset_id: string; scenario_id: string; already_exists: boolean; summary?: unknown; next_step?: string }
const STEPS = ['Source', 'Target and features', 'Split', 'Review'];
const message = (error: unknown) => error instanceof Error ? error.message : 'The request could not be completed.';

export default function NumericImporter({ onClose, onImported, destination = 'workspace' }: {
  onClose: () => void; onImported: (result: ImportResult) => Promise<void>; destination?: 'workspace' | 'plan';
}) {
  const [step, setStep] = useState(0);
  const [title, setTitle] = useState('');
  const [filename, setFilename] = useState('');
  const [csvText, setCsvText] = useState('');
  const [inspection, setInspection] = useState<CSVInspection | null>(null);
  const [idColumn, setIdColumn] = useState('');
  const [targetColumn, setTargetColumn] = useState('');
  const [targetName, setTargetName] = useState('');
  const [unit, setUnit] = useState('');
  const [selected, setSelected] = useState<string[]>([]);
  const [method, setMethod] = useState<'provided' | 'group' | 'random'>('provided');
  const [splitColumn, setSplitColumn] = useState('');
  const [groups, setGroups] = useState<string[]>([]);
  const [seed, setSeed] = useState(42);
  const [preview, setPreview] = useState<NumericPreview | null>(null);
  const [reviewedSignature, setReviewedSignature] = useState('');
  const [working, setWorking] = useState(false);
  const [reading, setReading] = useState(false);
  const [error, setError] = useState('');
  const [published, setPublished] = useState<ImportResult | null>(null);
  const generation = useRef(0);
  const heading = useRef<HTMLHeadingElement>(null);
  const headers = inspection?.headers ?? [];
  const excluded = new Set([idColumn, targetColumn, ...(method === 'provided' ? [splitColumn] : [])]);
  const featureColumns = selected.filter(column => headers.includes(column) && !excluded.has(column));
  const used = new Set<string>();
  const features = featureColumns.map(column => {
    const stem = featureId(column); let id = stem, suffix = 2;
    while (used.has(id)) id = `${stem}-${suffix++}`;
    used.add(id); return { id, name: column, column };
  });
  const effectiveGroups = groups.filter(column => headers.includes(column) && column !== targetColumn && column !== idColumn && column !== splitColumn);
  const spec = { schema_version: '1.0', title: title.trim(), source: { name: title.trim(), filename, csv_text: csvText, id_column: idColumn },
    features, target: { column: targetColumn, name: targetName.trim(), unit: unit.trim() },
    split: { method, ...(method === 'provided' ? { column: splitColumn } : {}), group_columns: method === 'random' ? [] : effectiveGroups, seed } };
  const signature = JSON.stringify(spec);
  const currentPreview = reviewedSignature === signature ? preview : null;
  const sourceReady = !!title.trim() && !!inspection?.valid && !!idColumn;
  const featuresReady = sourceReady && !!targetColumn && targetColumn !== idColumn && !!targetName.trim() && !!unit.trim() && features.length > 0 && features.length <= 32;
  const splitReady = featuresReady && (method !== 'provided' || !!splitColumn && splitColumn !== idColumn && splitColumn !== targetColumn) && (method !== 'group' || effectiveGroups.length > 0);
  const busy = working || reading;
  function move(index: number) { setStep(index); setError(''); requestAnimationFrame(() => heading.current?.focus()); }
  function toggle(column: string, values: string[], update: (values: string[]) => void) { update(values.includes(column) ? values.filter(value => value !== column) : [...values, column]); }
  async function loadFile(file: File | undefined) {
    if (!file) return;
    const version = ++generation.current;
    setReading(true); setError(''); setInspection(null); setCsvText(''); setFilename(file.name);
    setSelected([]); setGroups([]); setTargetColumn(''); setTargetName(''); setSplitColumn(''); setIdColumn('');
    try {
      if (file.size > 5_000_000) throw new Error('Choose a CSV of at most 5 MB.');
      let text: string;
      try { text = new TextDecoder('utf-8', { fatal: true }).decode(await file.arrayBuffer()); }
      catch { throw new Error('Save this file as a UTF-8 CSV and try again.'); }
      const result = await api<CSVInspection>('/datasets/records/inspect', { method: 'POST', body: JSON.stringify({ csv_text: text, filename: file.name }) });
      if (generation.current !== version) return;
      setCsvText(text); setInspection(result); setIdColumn(suggestedId(result.headers));
      setSplitColumn(result.headers.includes('split') ? 'split' : '');
    } catch (cause) { if (generation.current === version) setError(message(cause)); }
    finally { if (generation.current === version) setReading(false); }
  }
  async function review() {
    setWorking(true); setError('');
    try { const result = await api<NumericPreview>('/datasets/regression/preview', { method: 'POST', body: signature }); setPreview(result); setReviewedSignature(signature); move(3); }
    catch (cause) { setError(message(cause)); }
    finally { setWorking(false); }
  }
  async function publish() {
    if (!currentPreview?.valid || busy) return;
    setWorking(true); setError('');
    try { setPublished(await api<ImportResult>('/datasets/regression/import', { method: 'POST', body: JSON.stringify({ spec, expected_fingerprint: currentPreview.fingerprint }) })); }
    catch (cause) { setError(message(cause)); }
    finally { setWorking(false); }
  }
  async function openImported() {
    if (!published) return;
    setWorking(true); setError('');
    try { await onImported(published); }
    catch (cause) { setError(`The dataset is saved. ${message(cause)}`); }
    finally { setWorking(false); }
  }
  function diagnostics(items: ImportDiagnostic[]) {
    return <ul className="import-diagnostics">{items.map((item, index) => <li key={index} className={item.severity}><Icon name={item.severity === 'error' ? 'warning' : 'info'} size={17} /><div><strong>{item.message}</strong><span>{[item.row && `Row ${item.row}`, item.column].filter(Boolean).join(' · ')}</span></div></li>)}</ul>;
  }
  return <Dialog open onClose={() => { if (!busy) onClose(); }} title="Import numeric prediction data" subtitle="Choose a target, numeric features, and an explicit split." wide type="modal"><div className="record-importer">
    {error && <p className="notice warning" role="alert">{error}</p>}
    {published ? <section className="import-success"><Badge tone="good">{published.already_exists ? 'Existing package verified' : 'Dataset imported'}</Badge><h3>{title}</h3><p>The data and split are saved. Fit a pipeline for this dataset before running predictions; fitted models from another dataset cannot be reused here.</p><a href="/docs/regression-data.md" target="_blank" rel="noreferrer">Dataset-specific fitting instructions</a><Details title="Preparation command"><p className="small">Run from the Studio directory with the prepared local environment.</p><pre>{`.venv/bin/python scripts/train_prediction.py --dataset ${published.dataset_id} --recipes raw-xgb`}</pre></Details><button className="button primary" disabled={busy} onClick={openImported}>{destination === 'plan' ? 'Use in this plan' : 'Open imported workspace'}</button></section> : <>
      <p className="import-intro">Your CSV stays in this local workspace. Use 30–10,000 rows, a unique record ID, a finite numeric target, and up to 32 numeric features. The target, record ID, and split column stay out of model inputs.</p>
      <nav className="import-steps" aria-label="Numeric import steps">{STEPS.map((name, index) => <button key={name} className={step === index ? 'current' : ''} aria-current={step === index ? 'step' : undefined} disabled={busy || index > step} onClick={() => move(index)}><span>{index + 1}</span>{name}</button>)}</nav>
      <h3 ref={heading} tabIndex={-1} className="import-step-title">{step + 1}. {STEPS[step]}</h3>
      <fieldset className="import-form" disabled={busy}>
        {step === 0 && <><label className="field">Dataset name<input value={title} maxLength={200} onChange={event => setTitle(event.target.value)} /></label><label className="field">Numeric data CSV<input type="file" accept=".csv,text/csv" onChange={event => { void loadFile(event.target.files?.[0]); event.target.value = ''; }} /></label>{filename && <p className="import-filename">{filename}</p>}{reading && <p role="status">Inspecting CSV…</p>}{inspection && <>{diagnostics(inspection.diagnostics)}<label className="field">Record ID column<select value={idColumn} onChange={event => setIdColumn(event.target.value)}><option value="">Choose a unique identifier</option>{headers.map(column => <option key={column}>{column}</option>)}</select></label><p>{inspection.row_count.toLocaleString()} rows parsed.</p><Details title="Inspect source rows"><TableView table={{ columns: headers.map(name => ({ id: name, name })), rows: inspection.rows.map((values, index) => ({ id: String(index), values })), row_count: inspection.row_count }} caption="Original CSV, including the target" maxRows={5} /></Details></>}</>}
        {step === 1 && <><div className="import-label-grid"><label className="field">Numeric target column<select value={targetColumn} onChange={event => { setTargetColumn(event.target.value); setTargetName(event.target.value); }}><option value="">Choose the value to predict</option>{headers.filter(column => column !== idColumn).map(column => <option key={column}>{column}</option>)}</select></label><label className="field">Target display name<input value={targetName} maxLength={200} onChange={event => setTargetName(event.target.value)} /></label><label className="field">Target unit<input value={unit} maxLength={80} placeholder="For example, dB, USD, or unitless" onChange={event => setUnit(event.target.value)} /></label></div><h4>Numeric input features</h4><p className="small">Choose columns available before observing the target. Missing feature values can remain empty; imputation will fit only on training rows. Text categories are not supported by this numeric importer.</p><div className="import-label-grid">{headers.filter(column => !excluded.has(column)).map(column => <label className="plan-checkbox" key={column}><input type="checkbox" checked={featureColumns.includes(column)} disabled={!featureColumns.includes(column) && featureColumns.length >= 32} onChange={() => toggle(column, selected, setSelected)} /><span>{column}</span></label>)}</div><p className="import-ids">Excluded: {idColumn}{targetColumn && ` · ${targetColumn}`}{method === 'provided' && splitColumn && ` · ${splitColumn}`}</p><p>{features.length} of 32 features selected.</p></>}
        {step === 2 && <><label className="field">Split policy<select value={method} onChange={event => setMethod(event.target.value as typeof method)}><option value="provided">Preserve a supplied split column</option><option value="group">Keep repeated entities or settings together</option><option value="random">Seeded random rows</option></select></label>{method === 'provided' && <><label className="field">Split column<select value={splitColumn} onChange={event => setSplitColumn(event.target.value)}><option value="">Choose a split column</option>{headers.filter(column => column !== idColumn && column !== targetColumn).map(column => <option key={column}>{column}</option>)}</select></label><p className="small">Use train, valid/development, and test/evaluation. Every partition must contain rows. The split column is removed from features.</p></>}{method !== 'random' && <><h4>{method === 'group' ? 'Columns defining one independent group' : 'Optional group-overlap check'}</h4><p className="small">Use entity or physical-setting columns when several rows describe the same unit. The target cannot define groups. Supplied splits with a shared declared group are rejected.</p><div className="import-label-grid">{headers.filter(column => column !== idColumn && column !== targetColumn && column !== splitColumn).map(column => <label className="plan-checkbox" key={column}><input type="checkbox" checked={effectiveGroups.includes(column)} disabled={!effectiveGroups.includes(column) && effectiveGroups.length >= 8} onChange={() => toggle(column, groups, setGroups)} /><span>{column}</span></label>)}</div></>}{method === 'random' && <p className="notice warning">Random rows may put repeated entities or physical settings in different splits. Use grouped or supplied splits when row independence is not justified.</p>}{method !== 'provided' && <><label className="field">Split seed<input type="number" min={0} max={4294967295} value={seed} onChange={event => setSeed(Math.max(0, Math.min(4294967295, Math.floor(Number(event.target.value) || 0))))} /></label><p className="small">Approximately 60% training, 20% development, and 20% evaluation, by {method === 'group' ? 'whole groups' : 'rows'}.</p></>}</>}
        {step === 3 && (currentPreview ? <><div className="import-review-heading"><Badge tone={currentPreview.valid ? 'good' : 'warning'}>{currentPreview.valid ? 'Ready to import' : 'Correct the listed issues'}</Badge><span>{title}</span></div><dl className="import-counts"><div><dt>Rows</dt><dd>{currentPreview.counts.rows.toLocaleString()}</dd></div><div><dt>Features</dt><dd>{currentPreview.counts.features}</dd></div><div><dt>Target</dt><dd>{currentPreview.target.name}</dd></div><div><dt>Unit</dt><dd>{currentPreview.target.unit}</dd></div></dl>{diagnostics(currentPreview.diagnostics)}<section className="import-evidence"><h4>Preserved evaluation protocol</h4><dl className="import-splits"><div><dt>Training</dt><dd>{currentPreview.counts.train}</dd></div><div><dt>Development</dt><dd>{currentPreview.counts.development}</dd></div><div><dt>Evaluation</dt><dd>{currentPreview.counts.test}</dd></div></dl><p>{currentPreview.split.scope}</p><p>The target and identifiers are excluded from all representation features. Importing data does not fit a predictor or establish its quality.</p></section><Details title="Missing features and import identity"><JsonBlock value={{ missing_features: currentPreview.missing_features, dataset_id: currentPreview.dataset_id, fingerprint: currentPreview.fingerprint, split: currentPreview.split }} /></Details></> : <p className="notice warning">The mapping changed. Preview again before importing.</p>)}
      </fieldset>
      <div className="import-actions"><button className="button subtle" disabled={step === 0 || busy} onClick={() => move(step - 1)}>Back</button><div>{step < 2 ? <button className="button primary" disabled={busy || !(step === 0 ? sourceReady : featuresReady)} onClick={() => move(step + 1)}>Continue<Icon name="chevron" size={16} /></button> : <><button className={`button ${step === 2 || !currentPreview ? 'primary' : 'subtle'}`} disabled={busy || !splitReady} onClick={review}>{working ? 'Checking…' : step === 2 ? 'Preview import' : 'Preview again'}</button>{step === 3 && <button className="button primary" disabled={busy || !currentPreview?.valid} onClick={publish}>{working ? 'Importing…' : 'Import dataset'}</button>}</>}</div></div>
    </>}
  </div></Dialog>;
}
