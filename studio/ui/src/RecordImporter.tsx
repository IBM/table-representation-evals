import { useRef, useState } from 'react';
import { api, humanize } from './api';
import { Badge, Details, Dialog, JsonBlock, TableView } from './components';
import Icon from './Icon';
import { excludeIdentifiers, importCanCommit, suggestedFields, suggestedId, type CSVInspection, type CSVSource, type ImportDiagnostic, type ImportField, type ImportLabels, type RecordImportPreview, type RecordImportResult, type RecordImportSpec } from './importing';
import './importer.css';

const STEPS = ['Sources', 'Fields', 'Judgments', 'Review'];
const blankSource = (name: string): CSVSource => ({ name, filename: '', csv_text: '', id_column: '' });
function errorMessage(error: unknown) { return error instanceof Error ? error.message : 'This request could not be completed.'; }
function Diagnostics({ items, blocked = false }: { items: ImportDiagnostic[]; blocked?: boolean }) {
  return items.length ? <ul className="import-diagnostics">{items.map((item, index) => <li key={index} className={item.severity}><Icon name={item.severity === 'error' ? 'warning' : 'info'} size={17} /><div><strong>{blocked && item.code === 'no_labels' ? 'No valid pair judgments are available. Correct the validation errors before importing.' : item.message}</strong>{(item.source || item.row || item.column || item.count) && <span>{[item.source && `Source ${item.source}`, item.row && `row ${item.row}`, item.column && `column ${item.column}`, item.count && `${item.count.toLocaleString()} occurrences`].filter(Boolean).join(' · ')}</span>}</div></li>)}</ul> : null;
}

export default function RecordImporter({ onClose, onImported, destination = 'workspace' }: { onClose: () => void; onImported: (result: RecordImportResult) => Promise<void>; destination?: 'workspace' | 'plan' }) {
  const [step, setStep] = useState(0);
  const [title, setTitle] = useState('');
  const [datasetId, setDatasetId] = useState('');
  const [left, setLeft] = useState(() => blankSource('Source A'));
  const [right, setRight] = useState(() => blankSource('Source B'));
  const [inspections, setInspections] = useState<Partial<Record<'left' | 'right' | 'labels', CSVInspection>>>({});
  const [fields, setFields] = useState<ImportField[]>([]);
  const [labels, setLabels] = useState<ImportLabels>();
  const [entityDisjoint, setEntityDisjoint] = useState(false);
  const [loading, setLoading] = useState<Partial<Record<'left' | 'right' | 'labels', boolean>>>({});
  const [fileErrors, setFileErrors] = useState<Partial<Record<'left' | 'right' | 'labels', string>>>({});
  const [preview, setPreview] = useState<RecordImportPreview | null>(null);
  const [reviewedSignature, setReviewedSignature] = useState('');
  const [working, setWorking] = useState(false);
  const [error, setError] = useState('');
  const [published, setPublished] = useState<RecordImportResult | null>(null);
  const fileVersions = useRef({ left: 0, right: 0, labels: 0 });
  const heading = useRef<HTMLHeadingElement>(null);
  const spec: RecordImportSpec = { schema_version: '1.0', title: title.trim(), ...(datasetId.trim() ? { dataset_id: datasetId.trim() } : {}), left, right, fields, ...(labels ? { labels } : {}), require_entity_disjoint: entityDisjoint };
  const signature = JSON.stringify(spec);
  const sourcesReady = !!title.trim() && !!left.name.trim() && !!right.name.trim() && (!datasetId.trim() || /^[a-z0-9][a-z0-9._-]{0,127}$/.test(datasetId.trim())) && !!inspections.left?.valid && !!inspections.right?.valid && !!left.id_column && !!right.id_column;
  const fieldsReady = fields.length > 0 && fields.every(field => field.name.trim() && /^[a-z0-9][a-z0-9._-]{0,127}$/.test(field.id) && (field.left_column || field.right_column));
  const labelsReady = !labels || !!inspections.labels?.valid && !!labels.left_id_column && !!labels.right_id_column && !!labels.label_column;
  const reading = Object.values(loading).some(Boolean);
  const commitReady = importCanCommit(preview, reviewedSignature, signature) && !working && !reading;
  const currentPreview = reviewedSignature === signature ? preview : null;

  function move(index: number) { setStep(index); setError(''); requestAnimationFrame(() => heading.current?.focus()); }
  function sourceChange(side: 'left' | 'right', changes: Partial<CSVSource>) {
    const next = { ...(side === 'left' ? left : right), ...changes };
    (side === 'left' ? setLeft : setRight)(next);
    if (changes.id_column !== undefined) setFields(previous => excludeIdentifiers(previous, side === 'left' ? next.id_column : left.id_column, side === 'right' ? next.id_column : right.id_column));
  }
  async function loadFile(side: 'left' | 'right' | 'labels', file: File | undefined) {
    if (!file) return;
    const revision = ++fileVersions.current[side];
    setLoading(previous => ({ ...previous, [side]: true })); setFileErrors(previous => ({ ...previous, [side]: '' })); setError('');
    setInspections(previous => ({ ...previous, [side]: undefined }));
    if (side === 'labels') setLabels({ filename: file.name, csv_text: '', left_id_column: '', right_id_column: '', label_column: '', split_column: null, default_split: 'test' });
    else { sourceChange(side, { filename: file.name, csv_text: '', id_column: '' }); setFields([]); }
    try {
      const limit = side === 'labels' ? 3_000_000 : 5_000_000;
      if (file.size > limit) throw new Error(`Choose a CSV of at most ${(limit / 1_000_000)} MB.`);
      let csvText: string;
      try { csvText = new TextDecoder('utf-8', { fatal: true }).decode(await file.arrayBuffer()); }
      catch { throw new Error('This file is not valid UTF-8. Save it as a UTF-8 CSV and try again.'); }
      if (!csvText.trim()) throw new Error('The CSV is empty. Include a header and at least one data row.');
      const inspection = await api<CSVInspection>('/datasets/records/inspect', { method: 'POST', body: JSON.stringify({ csv_text: csvText, filename: file.name }) });
      if (fileVersions.current[side] !== revision) return;
      setInspections(previous => ({ ...previous, [side]: inspection }));
      if (side === 'labels') {
        const pick = (name: string) => inspection.headers.includes(name) ? name : '';
        setLabels({ filename: file.name, csv_text: csvText, left_id_column: pick('left_id'), right_id_column: pick('right_id'), label_column: pick('label'), split_column: pick('split') || null, default_split: 'test' });
      } else (side === 'left' ? setLeft : setRight)(previous => ({ ...previous, filename: file.name, csv_text: csvText, id_column: suggestedId(inspection.headers) }));
    } catch (error) { if (fileVersions.current[side] === revision) setFileErrors(previous => ({ ...previous, [side]: errorMessage(error) })); }
    finally { if (fileVersions.current[side] === revision) setLoading(previous => ({ ...previous, [side]: false })); }
  }
  function next() {
    if (step === 0 && !fields.length) {
      const suggestions = suggestedFields(inspections.left?.headers ?? [], inspections.right?.headers ?? [], left.id_column, right.id_column);
      setFields(suggestions.length ? suggestions : [{ id: 'description', name: 'Description', left_column: null, right_column: null }]);
    }
    move(step + 1);
  }
  function patchField(index: number, changes: Partial<ImportField>) { setFields(previous => previous.map((field, position) => position === index ? { ...field, ...changes } : field)); }
  function addField() {
    const used = new Set(fields.map(field => field.id)); let suffix = fields.length + 1;
    while (used.has(`field-${suffix}`)) suffix++;
    setFields(previous => [...previous, { id: `field-${suffix}`, name: '', left_column: null, right_column: null }]);
  }
  async function review() {
    setWorking(true); setError('');
    try { const value = await api<RecordImportPreview>('/datasets/records/preview', { method: 'POST', body: signature }); setPreview(value); setReviewedSignature(signature); move(3); }
    catch (error) { setError(errorMessage(error)); }
    finally { setWorking(false); }
  }
  async function continueWith(result: RecordImportResult) {
    setWorking(true); setError('');
    try { await onImported(result); }
    catch (error) { setError(`The dataset is saved. ${errorMessage(error)} Retry opening it below.`); }
    finally { setWorking(false); }
  }
  async function publish() {
    if (!commitReady || !currentPreview) return;
    setWorking(true); setError('');
    try {
      const result = await api<RecordImportResult>('/datasets/records/import', { method: 'POST', body: JSON.stringify({ spec, expected_fingerprint: currentPreview.fingerprint }) });
      setPublished(result); await continueWith(result);
    } catch (error) { setError(errorMessage(error)); }
    finally { setWorking(false); }
  }
  const destinationLabel = destination === 'plan' ? 'Use in this plan' : 'Open imported workspace';

  return <Dialog open onClose={() => { if (!working) onClose(); }} title="Import record collections" subtitle="Map two CSV sources to the shared record-retrieval task." wide type="modal"><div className="record-importer">
    {error && <div className="notice warning" role="alert"><Icon name="warning" size={18} /><span>{error}</span></div>}
    {published ? <div className="import-success"><Badge tone="good">{published.already_exists ? 'Existing package verified' : 'Dataset imported'}</Badge><h3>{title}</h3><p>The reviewed dataset is saved locally. Its source files, mapping, and judgments retain the same content identity.</p><button className="button primary" disabled={working} onClick={() => continueWith(published)}>{destinationLabel}</button></div> : <>
      <p className="import-intro">Your files stay in this Studio workspace. Review the mapping and diagnostics before saving a dataset. Source identifiers connect judgments; they are excluded from representation features.</p>
      <nav className="import-steps" aria-label="Record import steps">{STEPS.map((name, index) => <button key={name} className={step === index ? 'current' : ''} aria-current={step === index ? 'step' : undefined} disabled={working || reading || index > step && (index === 1 ? !sourcesReady : index === 2 ? !sourcesReady || !fieldsReady : !preview)} onClick={() => move(index)}><span>{index + 1}</span>{name}</button>)}</nav>
      <h3 ref={heading} tabIndex={-1} className="import-step-title">{step + 1}. {STEPS[step]}</h3>
      <fieldset className="import-form" disabled={working}>
      {step === 0 && <>
        <label className="field">Dataset name<input value={title} maxLength={200} onChange={event => setTitle(event.target.value)} placeholder="For example, our two supplier catalogs" /></label>
        <div className="import-source-grid">{(['left', 'right'] as const).map(side => {
          const source = side === 'left' ? left : right, inspection = inspections[side], label = side === 'left' ? 'A' : 'B';
          return <section className="import-source" key={side} aria-label={`Source ${label}`}><h4>Source {label}</h4><label className="field">CSV file for source {label}<input type="file" accept=".csv,text/csv" onChange={event => { void loadFile(side, event.target.files?.[0]); event.target.value = ''; }} /></label>{source.filename && <p className="import-filename">{source.filename}</p>}<p className="field-hint">UTF-8 · up to 5 MB and 10,000 records</p>{loading[side] && <p role="status">Inspecting CSV…</p>}{fileErrors[side] && <p className="notice warning" role="alert">{fileErrors[side]}</p>}{inspection && <><Diagnostics items={inspection.diagnostics} /><label className="field">Source {label} name<input value={source.name} maxLength={200} onChange={event => sourceChange(side, { name: event.target.value })} /></label><label className="field">Source {label} ID column<select value={source.id_column} onChange={event => sourceChange(side, { id_column: event.target.value })}><option value="">Choose the unique record identifier</option>{inspection.headers.map(column => <option key={column} value={column}>{column}</option>)}</select></label><p className="field-hint">{inspection.row_count.toLocaleString()} records parsed. IDs must be unique within this source.</p><Details title={`Inspect source ${label} rows`}><TableView table={{ columns: inspection.headers.map(name => ({ id: name, name })), rows: inspection.rows.map((values, index) => ({ id: String(index), values })), row_count: inspection.row_count }} caption={`Source ${label} · raw CSV`} maxRows={5} /></Details></>}</section>;
        })}</div>
        <Details title="Choose a stable dataset identifier"><p className="small">Leave this blank to derive the identifier from the reviewed content. Existing packages are immutable; use a new identifier for an intentional revision.</p><label className="field">Dataset identifier <span className="optional">optional</span><input value={datasetId} maxLength={128} pattern="[a-z0-9][a-z0-9._-]{0,127}" onChange={event => setDatasetId(event.target.value)} placeholder="Derived from content when omitted" /></label></Details>
      </>}
      {step === 1 && <>
        <p className="import-intro">Map descriptive columns into shared features. Exact same-name columns are suggested; check that their meaning agrees. A feature may be missing on one side. Both sources need at least one mapped feature.</p>
        <p className="import-ids">Excluded identifiers: <strong>A · {left.id_column}</strong><strong>B · {right.id_column}</strong></p>
        <div className="import-field-list">{fields.map((field, index) => <fieldset className="import-mapping" key={index}><legend>Feature {index + 1}</legend><label className="field">Feature {index + 1} name<input value={field.name} maxLength={200} onChange={event => patchField(index, { name: event.target.value })} /></label>{(['left', 'right'] as const).map(side => <label className="field" key={side}>Feature {index + 1} · source {side === 'left' ? 'A' : 'B'}<select value={field[`${side}_column`] ?? ''} onChange={event => patchField(index, { [`${side}_column`]: event.target.value || null })}><option value="">Not present in this source</option>{(inspections[side]?.headers ?? []).filter(column => column !== (side === 'left' ? left.id_column : right.id_column)).map(column => <option key={column} value={column}>{column}</option>)}</select></label>)}<label className="field import-field-id">Feature {index + 1} identifier<input value={field.id} maxLength={128} onChange={event => patchField(index, { id: event.target.value })} /></label><button className="text-button" aria-label={`Remove feature ${index + 1}`} onClick={() => setFields(previous => previous.filter((_, position) => position !== index))}>Remove</button></fieldset>)}</div><button className="button secondary" disabled={fields.length >= 32} onClick={addField}>Add a feature</button><p className="field-hint">{fields.length} of 32 mapped features. Missing values are preserved; empty records are rejected in preview.</p>
      </>}
      {step === 2 && <>
        <div className="plan-callout"><Icon name="info" size={20} /><div><strong>Judgments are optional.</strong><p>Without labels, this dataset supports exploration. Omitted pairs remain unknown, and similarity does not prove identity.</p></div></div>
        <label className="field">Pair judgments CSV <span className="optional">optional</span><input type="file" accept=".csv,text/csv" onChange={event => { void loadFile('labels', event.target.files?.[0]); event.target.value = ''; }} /></label>{labels?.filename && <p className="import-filename">{labels.filename}</p>}<p className="field-hint">Up to 3 MB and 100,000 pairs. Use original source IDs; labels must be 1 (same entity) or 0 (different entities).</p>{loading.labels && <p role="status">Inspecting judgments…</p>}{fileErrors.labels && <p className="notice warning" role="alert">{fileErrors.labels}</p>}
        {labels && <><button className="text-button" onClick={() => { fileVersions.current.labels++; setLabels(undefined); setLoading(previous => ({ ...previous, labels: false })); setInspections(previous => ({ ...previous, labels: undefined })); setFileErrors(previous => ({ ...previous, labels: '' })); }}>Continue without judgments</button>{inspections.labels && <><Diagnostics items={inspections.labels.diagnostics} /><div className="import-label-grid">{([['left_id_column', 'Judgment source A ID column'], ['right_id_column', 'Judgment source B ID column'], ['label_column', 'Judgment label column']] as const).map(([key, label]) => <label className="field" key={key}>{label}<select value={labels[key]} onChange={event => setLabels({ ...labels, [key]: event.target.value })}><option value="">Choose a column</option>{inspections.labels?.headers.map(column => <option key={column} value={column}>{column}</option>)}</select></label>)}<label className="field">Judgment split column<select value={labels.split_column ?? ''} onChange={event => setLabels({ ...labels, split_column: event.target.value || null })}><option value="">No split column · choose one split for all judgments</option>{inspections.labels.headers.map(column => <option key={column} value={column}>{column}</option>)}</select></label>{!labels.split_column && <label className="field">Split for all judgments<select value={labels.default_split} onChange={event => setLabels({ ...labels, default_split: event.target.value as ImportLabels['default_split'] })}><option value="test">Test / evaluation</option><option value="valid">Validation / development</option><option value="train">Training</option></select></label>}</div><p className="field-hint">Supplied splits are preserved. Accepted values: train, valid / development, test / evaluation. No random split is invented.</p></>}
        <label className="plan-checkbox"><input type="checkbox" checked={entityDisjoint} onChange={event => setEntityDisjoint(event.target.checked)} /><span>Require known identity groups to stay in separate splits<small>Shared groups produce an error when checked, or a visible warning otherwise. Unknown identities cannot be audited.</small></span></label></>}
      </>}
      {step === 3 && <>
        {!currentPreview ? <div className="notice warning"><Icon name="warning" size={18} /><span>The files or mapping have changed. Preview them again before importing.</span></div> : <>
          <div className="import-review-heading"><Badge tone={currentPreview.valid ? 'good' : 'warning'}>{currentPreview.valid ? 'Ready to import' : 'Correct the listed issues'}</Badge><span>{title}</span></div>
          <dl className="import-counts"><div><dt>Source A</dt><dd>{currentPreview.counts.left_records.toLocaleString()} records</dd></div><div><dt>Source B</dt><dd>{currentPreview.counts.right_records.toLocaleString()} records</dd></div><div><dt>Mapped features</dt><dd>{currentPreview.counts.features}</dd></div><div><dt>Judged pairs</dt><dd>{currentPreview.label_coverage.known_pairs.toLocaleString()} of {currentPreview.label_coverage.possible_cross_source_pairs.toLocaleString()}</dd></div></dl>
          <Diagnostics items={currentPreview.diagnostics} blocked={!currentPreview.valid} />
          <section className="import-evidence"><h4>Judgment coverage</h4><p>{currentPreview.label_coverage.positive_pairs.toLocaleString()} known matches · {currentPreview.label_coverage.negative_pairs.toLocaleString()} known nonmatches · <strong>{currentPreview.label_coverage.unknown_pairs.toLocaleString()} unknown pairs</strong></p><p>{!currentPreview.valid ? 'Import is blocked until the listed validation issues are corrected. No dataset has been imported.' : currentPreview.label_coverage.known_pairs ? 'Only supplied judgments can support evaluation. Sparse labels do not establish complete retrieval quality.' : 'This dataset will open in exploration mode, with correctness labels and quality metrics withheld.'}</p><dl className="import-splits">{Object.entries(currentPreview.label_coverage.split_counts).map(([name, count]) => <div key={name}><dt>{name === 'valid' ? 'Development' : humanize(name)}</dt><dd>{count.toLocaleString()} pairs</dd></div>)}</dl><h4>Identity-group split audit</h4><p>{currentPreview.split_audit.entity_disjoint === null ? 'No labeled identity groups are available to audit.' : currentPreview.split_audit.entity_disjoint ? 'No known identity group overlaps the supplied labeled splits.' : 'Known identity groups overlap the supplied labeled splits.'}</p><dl className="import-splits">{Object.entries(currentPreview.split_audit.known_component_overlap).map(([name, count]) => <div key={name}><dt>{name.replaceAll('valid', 'development').replace(':', ' / ')}</dt><dd>{count.toLocaleString()} shared groups</dd></div>)}</dl><p className="field-hint">{currentPreview.split_audit.scope}</p></section>
          <div className="import-mapped-previews">{(['left', 'right'] as const).map(side => <TableView key={side} caption={`Mapped source ${side === 'left' ? 'A' : 'B'} · representation features`} table={{ columns: currentPreview.fields.map(field => ({ id: field.id, name: field.name })), rows: currentPreview.preview[side], row_count: side === 'left' ? currentPreview.counts.left_records : currentPreview.counts.right_records }} maxRows={5} />)}</div>
          <Details title="Import identity and validation details"><p className="small">Import repeats validation against this exact fingerprint. A different version never overwrites an existing package.</p><JsonBlock value={{ dataset_id: currentPreview.dataset_id, fingerprint: currentPreview.fingerprint, diagnostic_counts: currentPreview.diagnostic_counts, split_audit: currentPreview.split_audit }} /></Details>
        </>}
      </>}
      </fieldset>
      <div className="import-actions"><button className="button subtle" disabled={step === 0 || working || reading} onClick={() => move(step - 1)}>Back</button><div>{step < 2 ? <button className="button primary" disabled={working || reading || (step === 0 ? !sourcesReady || !left.name.trim() || !right.name.trim() : !fieldsReady)} onClick={next}>Continue<Icon name="chevron" size={16} /></button> : <><button className={`button ${step === 2 || !currentPreview ? 'primary' : 'subtle'}`} disabled={working || reading || !sourcesReady || !fieldsReady || !labelsReady} onClick={review}>{working ? 'Checking…' : step === 2 ? 'Preview import' : 'Preview again'}</button>{step === 3 && <button className="button primary" disabled={!commitReady} onClick={publish}><Icon name="download" size={16} />{working ? 'Importing…' : destination === 'plan' ? 'Import and use in plan' : 'Import and open workspace'}</button>}</>}</div></div>
    </>}
  </div></Dialog>;
}
