import { useCallback, useEffect, useMemo, useState } from 'react';
import Icon, { type IconName } from './Icon';
import { api, humanize, isObject, stringValue, submitRun, timeLabel, type DataTable, type JsonObject, type Level, type Operation, type RankedItem, type Recipe, type RunRequest, type RunTrace, type Scenario, type ScenarioSummary, type Transformation } from './api';
import { Badge, Details, Dialog, EmptyState, JsonBlock, KeyValues, Logo, TableView } from './components';
import { EvidenceView, ResultView } from './Results';

const SCENARIOS: { id: string; title: string; tag: string; icon: IconName; summary: string; question: string; concept: string; limit: string; primer: string; guide: { title: string; body: string }[] }[] = [
  { id: 'grounded-analytics', title: 'Find the right data', tag: 'Meaning & relationships', icon: 'table', summary: 'Discover a table. Inspect its fields. Challenge what the representation remembers.', question: 'Does finding the right table mean understanding its relationships?', concept: 'An embedding turns a table or part of it into numbers. Similar descriptions can help us find relevant data, but that does not guarantee that relationships between values are preserved.', limit: 'Reordering whole records preserves this relation. Moving one column’s values can change the facts. One unchanged query answer does not prove equal tables.', primer: 'relationships', guide: [{ title: 'Discover', body: 'Start with an example question, choose a representation level, and compare the available retrieval recipes.' }, { title: 'Inspect', body: 'Select a result to see the actual table, attribute, or value behind its rank. The evidence panel shows candidate scope and model input.' }, { title: 'Challenge', body: 'Switch to Challenge relationships. Compare a harmless reorder with moving values independently, then inspect the read-only count.' }, { title: 'Choose', body: 'Use task outcomes and measured cost to choose a recipe. Export the trace or replay the exact experiment.' }] },
  { id: 'catalog-matching', title: 'Match the same product', tag: 'Similarity & identity', icon: 'link', summary: 'Compare listings across sources. Separate useful similarity from a real identity match.', question: 'Are these records the same product—or just similar?', concept: 'A ranked list tells us which records to inspect first. Different descriptions can name one product, while very similar descriptions can name different variants.', limit: 'Similarity is not a probability of identity. Annotated matches, annotated nonmatches, and unannotated pairs are different states.', primer: 'identity', guide: [{ title: 'Select a record', body: 'Choose a product listing from the real dataset. Its attributes become the query for candidate retrieval.' }, { title: 'Compare candidates', body: 'Run the selected recipes and inspect the positions of annotated matches. Scores are comparable within each recipe.' }, { title: 'Investigate a difference', body: 'Select a candidate and compare its source attributes. Inspect missing values, conflicting attributes, and the original annotation state.' }, { title: 'Challenge the setup', body: 'Try another serialization or candidate scope. The new request produces a distinct run and retains its own evidence.' }] },
  { id: 'prediction-readiness', title: 'Predict a value', tag: 'Representation & prediction', icon: 'chart', summary: 'Compare fitted pipelines on held-out records, then look beyond one prediction.', question: 'Did the representation keep the information this prediction needs?', concept: 'A predictor uses known attributes to estimate a target. A representation good at finding similar records may discard information that matters for numeric prediction.', limit: 'One accurate example does not establish overall accuracy. An edited record has no observed target. Native prediction quality is a property of the full pipeline.', primer: 'prediction', guide: [{ title: 'Choose a held-out record', body: 'Inspect the available input features. The target is kept out of the inference inputs.' }, { title: 'Predict', body: 'Run the fitted pipelines on the same record. Compare their predictions before revealing the observed value.' }, { title: 'Reveal and contextualize', body: 'Reveal the target to inspect individual errors, then compare each pipeline’s held-out aggregate metrics.' }, { title: 'Explore and audit', body: 'Try a what-if feature edit, or inspect the split and fitted artifacts. Edited records have unknown ground truth and do not change evaluation metrics.' }] },
];

function baseRequest(id: string): RunRequest {
  return { scenario_id: id, operation: id === 'prediction-readiness' ? 'predict' : 'search', recipe_ids: [], query: '', phrase: null, level: id === 'grounded-analytics' ? 'table' : 'row', table_id: null, record_id: null, example_id: null, k: 5, transformation: 'none', column_id: null, seed: 19, candidate_scope: 'all', serialization: 'headers', feature_overrides: {}, witness: null, policy: 'fixed', budget_ms: null };
}
function recipeFits(recipe: Recipe, request: RunRequest) { return recipe.operations?.includes(request.operation) && (request.operation !== 'search' || !recipe.levels?.length || recipe.levels.includes(request.level)); }
function errorMessage(error: unknown) { return error instanceof Error ? error.message : 'Something went wrong. Please try again.'; }
function datasetName(value: unknown) { if (typeof value === 'string') return value; if (isObject(value)) return String(value.name ?? value.candidate ?? value.title ?? 'Versioned scenario data'); return 'Scenario data'; }
function sourceName(value: unknown, fallback: string) { if (!isObject(value)) return value ? stringValue(value) : fallback; return [value.name ?? value.side ?? value.database, value.original_id != null ? `record ${value.original_id}` : null].filter(Boolean).join(' · ') || fallback; }
function witnessFilters(request: RunRequest): JsonObject[] { return isObject(request.witness) && Array.isArray(request.witness.filters) ? request.witness.filters.filter(isObject) : []; }
function variationColumn(table: DataTable | undefined, witness?: JsonObject | null): string | null {
  if (!table) return null;
  const filters = witness && Array.isArray(witness.filters) ? witness.filters.filter(isObject) : [];
  const preferred = filters.length ? String(filters[filters.length - 1].column_id ?? '') : '';
  const varies = (id: string) => new Set(table.rows.map(row => JSON.stringify(row.values[id]))).size > 1;
  if (preferred && table.columns.some(c => c.id === preferred) && varies(preferred)) return preferred;
  return table.columns.find(c => varies(c.id))?.id ?? table.columns[0]?.id ?? null;
}

export default function App() {
  const [active, setActive] = useState(() => { const id = new URLSearchParams(location.search).get('scenario'); return SCENARIOS.some(s => s.id === id) ? id! : 'grounded-analytics'; });
  const [summaries, setSummaries] = useState<ScenarioSummary[]>([]);
  const [details, setDetails] = useState<Record<string, Scenario>>({});
  const [recipes, setRecipes] = useState<Recipe[]>([]);
  const [requests, setRequests] = useState<Record<string, RunRequest>>({});
  const [runs, setRuns] = useState<Record<string, RunTrace>>({});
  const [history, setHistory] = useState<RunTrace[]>([]);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState('');
  const [health, setHealth] = useState<JsonObject | null>(null);
  const [connectionError, setConnectionError] = useState('');
  const [loading, setLoading] = useState(true);
  const [detailLoading, setDetailLoading] = useState(false);
  const [error, setError] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [cancelling, setCancelling] = useState<string[]>([]);
  const [panel, setPanel] = useState<'evidence' | 'explain' | 'history' | 'data' | null>(null);
  const [primer, setPrimer] = useState(false);
  const [primerSection, setPrimerSection] = useState<string | undefined>();
  const [guide, setGuide] = useState(false);
  const [guideStep, setGuideStep] = useState(0);
  const [inspected, setInspected] = useState<RankedItem | null>(null);
  const [whatIf, setWhatIf] = useState(false);
  const [previewOpen, setPreviewOpen] = useState(true);
  const [previewTableId, setPreviewTableId] = useState<string | null>(null);
  const [focusMode, setFocusMode] = useState(false);
  const [refresh, setRefresh] = useState(0);

  const meta = SCENARIOS.find(s => s.id === active) ?? SCENARIOS[0];
  const scenario = details[active];
  const summary = summaries.find(s => s.id === active);
  const request = requests[active] ?? baseRequest(active);
  const run = runs[active];
  const busy = submitting || (run && ['queued', 'running'].includes(run.status));
  const table = scenario?.tables?.find(t => t.id === request.table_id) ?? scenario?.tables?.[0];
  const previewTable = scenario?.tables?.find(t => t.id === previewTableId) ?? table;
  const selectedRecord = scenario?.records?.find(r => r.id === request.record_id);
  const eligible = recipes.filter(r => recipeFits(r, request));
  const ready = scenario?.data_status === 'ready';
  const steps = scenario?.guide?.length ? scenario.guide : meta.guide;

  const patch = useCallback((changes: Partial<RunRequest>) => setRequests(previous => ({ ...previous, [active]: { ...(previous[active] ?? baseRequest(active)), ...changes } })), [active]);
  const receiveRun = useCallback((value: RunTrace) => {
    setRuns(previous => ({ ...previous, [value.scenario_id]: value }));
    setHistory(previous => [value, ...previous.filter(r => r.id !== value.id)].slice(0, 30));
  }, []);

  useEffect(() => {
    let alive = true;
    setLoading(true); setConnectionError('');
    Promise.all([api<{ scenarios: ScenarioSummary[] }>('/scenarios'), api<{ recipes: Recipe[] }>('/capabilities'), api<JsonObject>('/health')]).then(([s, c, h]) => {
      if (alive) { setSummaries(s.scenarios); setRecipes(c.recipes); setHealth(h); }
    }).catch(e => { if (alive) setConnectionError(errorMessage(e)); }).finally(() => { if (alive) setLoading(false); });
    return () => { alive = false; };
  }, [refresh]);

  useEffect(() => {
    if (connectionError || loading || details[active]) return;
    let alive = true;
    setDetailLoading(true); setError('');
    api<Scenario>(`/scenarios/${encodeURIComponent(active)}`).then(value => {
      if (!alive) return;
      setDetails(previous => ({ ...previous, [active]: value }));
      setRequests(previous => {
        if (previous[active]) return previous;
        const initial = { ...baseRequest(active), ...value.default_request, scenario_id: active };
        initial.table_id ??= value.tables?.[0]?.id ?? null;
        if (active !== 'grounded-analytics') initial.record_id ??= value.records?.[0]?.id ?? null;
        initial.column_id ??= variationColumn(value.tables?.find(t => t.id === initial.table_id) ?? value.tables?.[0], initial.witness);
        initial.recipe_ids = initial.recipe_ids?.length ? initial.recipe_ids : recipes.filter(r => r.available && recipeFits(r, initial)).slice(0, active === 'prediction-readiness' ? 3 : 2).map(r => r.id);
        return { ...previous, [active]: initial };
      });
    }).catch(e => { if (alive) setError(errorMessage(e)); }).finally(() => { if (alive) setDetailLoading(false); });
    return () => { alive = false; };
  }, [active, details, recipes, loading, connectionError]);

  useEffect(() => {
    const pending = Object.values(runs).filter(r => ['queued', 'running'].includes(r.status));
    if (!pending.length) return;
    let stopped = false;
    const timer = window.setInterval(() => Promise.all(pending.map(r => api<RunTrace>(`/runs/${encodeURIComponent(r.id)}`).then(value => { if (!stopped) receiveRun(value); }).catch(e => { if (!stopped) setError(errorMessage(e)); }))), 900);
    return () => { stopped = true; clearInterval(timer); };
  }, [runs, receiveRun]);

  useEffect(() => {
    const requested = new URLSearchParams(location.search).get('run');
    if (!requested || loading || connectionError) return;
    api<RunTrace>(`/runs/${encodeURIComponent(requested)}`).then(value => { setActive(value.scenario_id); setRequests(p => ({ ...p, [value.scenario_id]: value.request })); setWhatIf(Object.keys(value.request.feature_overrides ?? {}).length > 0); setPreviewOpen(value.operation !== 'compare'); receiveRun(value); }).catch(e => setError(errorMessage(e)));
  }, [loading, connectionError, receiveRun]);

  async function execute() {
    setSubmitting(true); setError(''); setInspected(null);
    try { receiveRun(await submitRun({ ...request, feature_overrides: whatIf ? request.feature_overrides : {} })); }
    catch (e) { setError(errorMessage(e)); }
    finally { setSubmitting(false); }
  }
  async function replay(value: RunTrace) {
    setSubmitting(true); setError('');
    try { const result = await api<RunTrace>(`/runs/${encodeURIComponent(value.id)}/replay`, { method: 'POST' }); setActive(result.scenario_id); setRequests(p => ({ ...p, [result.scenario_id]: result.request })); receiveRun(result); setWhatIf(Object.keys(result.request.feature_overrides ?? {}).length > 0); setPanel(null); }
    catch (e) { setError(errorMessage(e)); }
    finally { setSubmitting(false); }
  }
  async function cancel() { if (run) { try { const response = await api<RunTrace & { cancellation_requested?: boolean }>(`/runs/${encodeURIComponent(run.id)}/cancel`, { method: 'POST' }); receiveRun(response); if (response.cancellation_requested) setCancelling(previous => [...previous, run.id]); } catch (e) { setError(errorMessage(e)); } } }
  function openPrimer(section?: string) { setPrimerSection(section); setPrimer(true); }
  function changeScenario(id: string) { setActive(id); setInspected(null); setError(''); setGuideStep(0); setPreviewOpen(!(id === 'grounded-analytics' && requests[id]?.operation === 'compare')); setWhatIf(Object.keys(requests[id]?.feature_overrides ?? {}).length > 0); const url = new URL(location.href); url.searchParams.set('scenario', id); url.searchParams.delete('run'); historyReplace(url); }
  function changeOperation(operation: Operation) {
    if (operation === 'compare') { setPreviewOpen(false); if (guide) setGuideStep(2); }
    const next = { ...request, operation, level: operation === 'compare' ? 'table' as Level : request.level, table_id: operation === 'compare' ? request.table_id ?? previewTable?.id ?? null : request.table_id, transformation: operation === 'compare' && request.transformation === 'none' ? 'rows' as Transformation : request.transformation };
    const available = recipes.filter(r => r.available && recipeFits(r, next));
    next.recipe_ids = operation === 'compare'
      ? (available.some(r => r.id === 'tarte') ? ['exact', 'minilm', 'tarte'] : ['exact', 'tfidf', 'minilm']).filter(id => available.some(r => r.id === id))
      : available.slice(0, 2).map(r => r.id);
    patch(next);
  }
  function chooseExample(id: string) {
    const example = scenario?.examples?.find(e => e.id === id);
    if (example) patch({ example_id: id, query: example.query ?? request.query, phrase: null, record_id: example.record_id ?? request.record_id, table_id: request.level === 'workflow' ? null : example.table_id ?? request.table_id, witness: example.witness ?? request.witness, column_id: variationColumn(scenario?.tables.find(t => t.id === (example.table_id ?? request.table_id)), example.witness), feature_overrides: {} });
  }
  function chooseTable(id: string) { const chosen = scenario?.tables.find(t => t.id === id); patch({ table_id: id || null, column_id: variationColumn(chosen), witness: null }); setPreviewTableId(id || null); }
  async function openHistory() { setPanel('history'); setHistoryLoading(true); setHistoryError(''); try { const response = await api<{ runs: RunTrace[] }>('/runs?limit=30'); setHistory(response.runs); } catch (e) { setHistoryError(errorMessage(e)); } finally { setHistoryLoading(false); } }
  function chooseHistory(value: RunTrace) { setActive(value.scenario_id); setRequests(p => ({ ...p, [value.scenario_id]: value.request })); receiveRun(value); setPanel(null); setInspected(null); setWhatIf(Object.keys(value.request.feature_overrides ?? {}).length > 0); setPreviewOpen(value.operation !== 'compare'); setGuideStep(0); const url = new URL(location.href); url.searchParams.set('run', value.id); url.searchParams.set('scenario', value.scenario_id); historyReplace(url); }
  function changeWitness(index: number, change: JsonObject) { const filters = witnessFilters(request); filters[index] = { ...filters[index], ...change }; patch({ witness: { filters } }); }
  function selectRecord(id: string) { const r = scenario?.records?.find(item => item.id === id); patch({ record_id: id, table_id: r?.table_id ?? request.table_id, feature_overrides: {} }); setWhatIf(false); }
  const targetColumn = String(scenario?.metadata?.target_column ?? '');
  const inputValues = useMemo(() => Object.fromEntries(Object.entries(selectedRecord?.values ?? {}).filter(([key]) => key !== targetColumn)), [selectedRecord, targetColumn]);
  const fixedSelectionMissing = !request.recipe_ids.some(id => eligible.some(r => r.id === id && r.available));
  const controlsChanged = !!run && requestIdentity({ ...request, feature_overrides: whatIf ? request.feature_overrides : {} }) !== requestIdentity(run.request);
  const firstStep = active === 'grounded-analytics' ? request.operation === 'compare' ? 'Reorder rows, then move values within one column.' : 'Use an example question to find a relevant table.' : active === 'catalog-matching' ? 'Choose a product listing and look for its counterpart.' : 'Predict a held-out diamond’s price before revealing it.';
  const observe = active === 'grounded-analytics' ? request.operation === 'compare' ? 'Did the facts change even though each column kept the same values?' : 'Which recipe retrieves useful data, and what did it actually receive?' : active === 'catalog-matching' ? 'Does a high similarity score retrieve an annotated identity match?' : 'Does a good prediction here also hold across the evaluation split?';

  return <>
    <a className="skip-link" href="#workspace">Skip to the experiment</a>
    <header className="topbar"><div className="topbar-inner"><a href="/" className="brand-link" aria-label="TEmBed Studio home"><Logo /></a><span className="research-label">Tabular representation workbench</span><nav className="top-actions" aria-label="Workspace tools"><button className="button subtle" aria-label="Open learning lab" onClick={() => openPrimer()}><Icon name="book" size={18} /><span>Learning lab</span></button><button className="button subtle" aria-label="Open run history" onClick={openHistory}><Icon name="history" size={18} /><span>Run history</span>{history.length > 0 && <span className="count-bubble">{history.length}</span>}</button><div className={`connection-status ${connectionError ? 'offline' : ''}`}><span aria-hidden="true" />{loading ? 'Connecting' : connectionError ? 'API unavailable' : 'Local workspace'}</div><button className="icon-button" aria-label="Refresh available models and data" title="Refresh available models and data" onClick={() => { setDetails({}); setRefresh(value => value + 1); }}><Icon name="refresh" size={16} /></button></nav></div></header>
    <main className={`page ${focusMode ? 'focused-workspace' : ''}`}>
      <section className="intro-section" aria-labelledby="intro-title"><div><div className="eyebrow">Make representation choices observable</div><h1 id="intro-title">What should your data remember?</h1><p>A representation is the form of your data a model works with. Compare what different representations retain across three familiar tasks.</p></div><button className="intro-primer" onClick={() => openPrimer()}><span className="primer-icon"><Icon name="book" size={25} /></span><span><strong>New to embeddings?</strong><small>Start with four small experiments.</small></span><Icon name="external" size={17} /></button></section>
      <div className="scenario-tabs" role="tablist" aria-label="Choose a data task">{SCENARIOS.map(item => { const s = summaries.find(v => v.id === item.id); return <button className={`scenario-tab ${active === item.id ? 'active' : ''}`} key={item.id} role="tab" id={`tab-${item.id}`} data-scenario={item.id} tabIndex={active === item.id ? 0 : -1} onKeyDown={event => { const index = SCENARIOS.findIndex(s => s.id === item.id); let next = index; if (event.key === 'ArrowRight') next = (index + 1) % SCENARIOS.length; else if (event.key === 'ArrowLeft') next = (index + SCENARIOS.length - 1) % SCENARIOS.length; else if (event.key === 'Home') next = 0; else if (event.key === 'End') next = SCENARIOS.length - 1; else return; event.preventDefault(); changeScenario(SCENARIOS[next].id); document.querySelector<HTMLButtonElement>(`[data-scenario="${SCENARIOS[next].id}"]`)?.focus(); }} aria-selected={active === item.id} aria-controls="workspace" onClick={() => changeScenario(item.id)}><span className={`scenario-icon ${item.id}`}><Icon name={item.icon} size={24} /></span><span className="scenario-text"><span className="scenario-tag">{item.tag}</span><strong>{item.title}</strong><span className="scenario-description">{item.summary}</span></span>{active === item.id && <span className="active-check" aria-hidden="true"><Icon name="check" size={14} /></span>}{s?.data_status === 'unavailable' && <span className="scenario-unavailable">Data unavailable</span>}</button>; })}</div>
      {connectionError && <div className="connection-notice" role="alert"><Icon name="warning" size={22} /><div><strong>The execution API is not reachable.</strong><p>{connectionError} Start the local Studio service, then reconnect. The learning lab remains available independently.</p></div><button className="button secondary" onClick={() => { setDetails({}); setRefresh(v => v + 1); }}><Icon name="refresh" size={17} />Reconnect</button></div>}

      <section className="workspace" id="workspace" tabIndex={-1} aria-labelledby={`tab-${active}`} role="tabpanel">
        <div className="workspace-heading"><div><div className="workspace-kicker"><Icon name={meta.icon} size={17} /><span>{meta.title}</span>{summary && <Badge tone={summary.data_status === 'ready' ? 'good' : 'warning'}>{summary.data_status === 'ready' ? 'Data ready' : humanize(summary.data_status)}</Badge>}</div><h2 id="workspace-title">{scenario?.question ?? meta.question}</h2></div><div className="workspace-help"><button className={`button ${focusMode ? 'selected' : 'subtle'}`} onClick={() => setFocusMode(!focusMode)} aria-pressed={focusMode}><Icon name="layers" size={17} />{focusMode ? 'Show overview' : 'Focus workspace'}</button><button className={`button ${guide ? 'selected' : 'subtle'}`} onClick={() => setGuide(!guide)} aria-pressed={guide}><Icon name="spark" size={17} />Guide me</button><button className="button subtle" onClick={() => setPanel('explain')}><Icon name="info" size={17} />Explain this</button></div></div>
        {guide && <div className="guide-panel"><div className="guide-progress" aria-label={`Guide step ${guideStep + 1} of ${steps.length}`}>{steps.map((step, i) => <button key={i} onClick={() => setGuideStep(i)} aria-current={i === guideStep ? 'step' : undefined} className={i === guideStep ? 'current' : ''}>{i + 1}<span>{step.title}</span></button>)}</div><div className="guide-body"><p><strong>{steps[guideStep]?.title}.</strong> {steps[guideStep]?.body}</p><button className="button subtle" onClick={() => guideStep < steps.length - 1 ? setGuideStep(guideStep + 1) : setGuide(false)}>{guideStep < steps.length - 1 ? 'Next step' : 'Finish guide'}</button></div></div>}
        {error && <div className="notice warning" role="alert"><Icon name="warning" size={18} /><span>{error}</span><button className="icon-button" aria-label="Dismiss error" onClick={() => setError('')}><Icon name="close" size={17} /></button></div>}
        <div className="workspace-grid">
          <aside className="controls-panel" aria-label="Experiment controls"><fieldset className="controls-fields" disabled={!scenario || detailLoading || loading} aria-label="Scenario configuration">
            <div className="controls-heading"><h3>Your experiment</h3>{run ? <a className="text-button result-jump" href="#results">View result</a> : <Icon name="settings" size={18} />}</div>
            {active === 'grounded-analytics' && <div className="segmented" aria-label="Choose operation"><button className={request.operation === 'search' ? 'active' : ''} aria-pressed={request.operation === 'search'} onClick={() => changeOperation('search')}>Find data</button><button className={request.operation === 'compare' ? 'active' : ''} aria-pressed={request.operation === 'compare'} onClick={() => changeOperation('compare')}>Challenge</button></div>}
            {!!scenario?.examples?.length && <label className="field">Start from an example<select value={request.example_id ?? ''} onChange={e => chooseExample(e.target.value)}><option value="">Choose an example</option>{scenario.examples.map(e => <option key={e.id} value={e.id}>{e.title}</option>)}</select></label>}
            {active === 'grounded-analytics' && request.operation === 'search' && <><label className="field">What are you looking for?<textarea value={request.query} onChange={e => patch({ query: e.target.value, example_id: null })} placeholder="Describe the data you need…" rows={3} /></label><label className="field">Represent and search<select value={request.level} onChange={e => { const next = { ...request, level: e.target.value as Level }; patch({ level: next.level, table_id: next.level === 'workflow' ? null : request.table_id ?? previewTable?.id ?? null, recipe_ids: recipes.filter(r => r.available && recipeFits(r, next)).slice(0, 2).map(r => r.id) }); }}><option value="table">Tables · find a dataset</option><option value="column">Columns · find an attribute</option><option value="cell">Values · ground a phrase</option><option value="workflow">Linked workflow · table to value</option></select></label>{['cell', 'workflow'].includes(request.level) && <label className="field">Phrase to ground <span className="optional">optional</span><input value={request.phrase ?? ''} onChange={e => patch({ phrase: e.target.value || null, example_id: null })} placeholder="A name or value from the question" /></label>}</>}
            {(request.operation === 'compare' || ['column', 'cell', 'workflow'].includes(request.level)) && <label className="field">{request.level === 'workflow' ? 'Downstream candidate scope' : 'Table to inspect'}<select aria-label={request.level === 'workflow' ? 'Downstream candidate scope' : 'Table to inspect'} value={request.table_id ?? ''} onChange={e => chooseTable(e.target.value)}>{request.level === 'workflow' && <option value="">Use discovered top table</option>}{scenario?.tables?.map(t => <option key={t.id} value={t.id}>{request.level === 'workflow' ? `Bind to ${t.name ?? t.id}` : t.name ?? t.id}</option>)}</select>{request.level === 'workflow' && <span className="field-hint scope-hint">Column and value search share this table scope. Value search does not require a correct top-ranked column.</span>}</label>}
            {active !== 'grounded-analytics' && <label className="field">{active === 'catalog-matching' ? 'Product listing' : 'Held-out record'}<select value={request.record_id ?? ''} onChange={e => selectRecord(e.target.value)}>{scenario?.records?.map(r => <option key={r.id} value={r.id}>{r.label || r.id}</option>)}</select></label>}
            {request.operation === 'compare' && <><label className="field">Change to inspect<select value={request.transformation} onChange={e => patch({ transformation: e.target.value as Transformation })}><option value="none">Original · no change</option><option value="rows">Reorder whole rows</option><option value="columns">Reorder named columns</option><option value="shuffle">Move values within one column</option></select></label><label className="field">Column for value shuffling<select value={request.column_id ?? ''} onChange={e => patch({ column_id: e.target.value })}>{table?.columns.map(c => <option key={c.id} value={c.id}>{c.name}</option>)}</select></label><p className="field-hint">The sample stays fixed. The run also compares a benign reorder with a verified relationship change.</p></>}
            <fieldset className="recipe-picker"><legend>{request.policy === 'task_aware' ? 'Candidate recipes for selection' : request.operation === 'predict' ? 'Compare prediction pipelines' : 'Compare representations'}</legend>{eligible.length === 0 && <p className="field-hint">{loading ? 'Loading available recipes…' : 'No recipes reported for this operation.'}</p>}{eligible.map(recipe => <label key={recipe.id} className={`recipe-option ${!recipe.available ? 'unavailable' : ''}`} title={recipe.reason ?? recipe.description}><input type="checkbox" data-recipe={recipe.id} checked={request.recipe_ids.includes(recipe.id)} disabled={!recipe.available} onChange={e => patch({ recipe_ids: e.target.checked ? [...request.recipe_ids, recipe.id] : request.recipe_ids.filter(id => id !== recipe.id) })} /><span><strong>{recipe.label}</strong><small>{recipe.available ? recipe.kind === 'embedding' ? 'Learned representation' : recipe.kind === 'exact' ? 'Exact control' : recipe.kind === 'predictor' ? 'Fitted prediction pipeline' : 'Lexical baseline' : recipe.reason ?? 'Unavailable'}</small></span></label>)}</fieldset>
            <details className="advanced-controls"><summary><span>Recipe & scope settings</span><Icon name="chevron" size={16} /></summary><div>
              <label className="field">Selection policy<select value={request.policy} onChange={e => patch({ policy: e.target.value as RunRequest['policy'] })}><option value="fixed">Compare selected recipes</option><option value="task_aware">Choose from measured evidence</option></select></label>
              <label className="field">Latency budget <span className="optional">ms, optional</span><input type="number" min="1" step="100" value={request.budget_ms ?? ''} onChange={e => patch({ budget_ms: e.target.value ? Math.max(1, Number(e.target.value)) : null })} placeholder="No budget constraint" /></label><p className="field-hint">Selection considers the checked recipes. The budget is not a hard real-time guarantee. The trace records available measurements and any fallback.</p>
              {request.operation === 'search' && <><label className="field">Results to return<input type="number" min="1" max="50" value={request.k} onChange={e => patch({ k: Math.min(50, Math.max(1, Number(e.target.value))) })} /></label><label className="field">Serialization<select value={request.serialization} onChange={e => patch({ serialization: e.target.value as RunRequest['serialization'] })}><option value="headers">Include column names</option><option value="values">Values only</option></select></label></>}
              {active === 'catalog-matching' && <label className="field">Candidate scope<select value={request.candidate_scope} onChange={e => patch({ candidate_scope: e.target.value as RunRequest['candidate_scope'] })}><option value="all">Combined corpus · exclude self</option><option value="cross_source">Other source only</option></select></label>}
              {request.operation === 'compare' && <><label className="field">Transformation seed<input type="number" min="0" max="2147483647" value={request.seed} onChange={e => patch({ seed: Number(e.target.value) })} /></label><div className="witness-editor"><span className="field-label">Read-only count filters</span>{witnessFilters(request).map((filter, i) => <div className="filter-row" key={i}><select aria-label={`Filter ${i + 1} column`} value={String(filter.column_id ?? '')} onChange={e => changeWitness(i, { column_id: e.target.value })}>{table?.columns.map(c => <option key={c.id} value={c.id}>{c.name}</option>)}</select><input aria-label={`Filter ${i + 1} value`} value={String(filter.value ?? '')} onChange={e => changeWitness(i, { value: e.target.value })} /><button className="icon-button" aria-label={`Remove filter ${i + 1}`} onClick={() => patch({ witness: witnessFilters(request).length > 1 ? { filters: witnessFilters(request).filter((_, j) => j !== i) } : null })}><Icon name="close" size={15} /></button></div>)}<button className="text-button" onClick={() => patch({ witness: { filters: [...witnessFilters(request), { column_id: table?.columns[0]?.id, value: '' }] } })}>Add a filter</button><p className="field-hint">No filters counts all rows. Equal counts alone do not establish equal relations.</p></div></>}
            </div></details>
            <div className="run-action"><button className="button primary run-button" onClick={execute} disabled={!ready || !!busy || fixedSelectionMissing}>{busy ? <span className="spinner small-spinner" /> : <Icon name="play" size={17} />}{busy ? 'Experiment in progress' : request.operation === 'compare' ? 'Run structural comparison' : request.operation === 'predict' ? 'Compare predictions' : 'Run comparison'}</button>{busy && run && <button className="text-button" onClick={cancel} disabled={cancelling.includes(run.id)}>{cancelling.includes(run.id) ? 'Cancellation requested · waiting for worker' : 'Cancel experiment'}</button>}<p>{!ready ? detailLoading || loading ? 'Loading scenario data…' : 'This scenario is not ready to execute.' : fixedSelectionMissing ? 'Select at least one available recipe to run.' : request.policy === 'task_aware' ? 'Chooses among checked recipes and saves its evidence.' : 'Runs on the selected data. Every result is traceable.'}</p></div>
          </fieldset></aside>
          <div className="workspace-canvas">
            <div className="canvas-toolbar"><div className="dataset-label"><Icon name="layers" size={17} /><span>{datasetName(scenario?.dataset ?? summary?.dataset)}</span><button className="text-button" onClick={() => setPanel('data')}>Provenance</button></div><button className={`button compact ${previewOpen ? 'selected' : 'subtle'}`} onClick={() => setPreviewOpen(!previewOpen)} aria-expanded={previewOpen}><Icon name="table" size={16} />{previewOpen ? 'Hide input' : 'Show input'}</button></div>
            {!ready && !loading && !detailLoading && <div className="notice warning"><Icon name="info" size={18} /><span>{scenario?.description ?? 'Data preparation is pending. Open provenance for availability and source details.'}</span></div>}
            {(loading || detailLoading) && <div className="loading-data" role="status"><span className="spinner" /><span>Loading the scenario and its available recipes…</span></div>}
            {previewOpen && scenario && <div className="input-preview">
              {active === 'grounded-analytics' && table && <><div className="input-caption"><div><span className="eyebrow">Source preview · does not change experiment scope</span><h3>{previewTable?.name ?? previewTable?.id}</h3></div>{scenario.tables.length > 1 && <select aria-label="Preview table" value={previewTable?.id} onChange={e => setPreviewTableId(e.target.value)}>{scenario.tables.map(t => <option key={t.id} value={t.id}>{t.name ?? t.id}</option>)}</select>}</div>{previewTable && <TableView table={previewTable} caption="Actual source records · preview can differ from model-visible input" maxRows={6} />}</>}
              {active !== 'grounded-analytics' && selectedRecord && <><div className="input-caption"><div><span className="eyebrow">{active === 'catalog-matching' ? 'Selected source record' : 'Inference features · target excluded'}</span><h3>{selectedRecord.label || selectedRecord.id}</h3></div><Badge>{sourceName(selectedRecord.source, selectedRecord.id)}</Badge></div><KeyValues value={inputValues} limit={16} showMissing />{active === 'prediction-readiness' && <><label className="what-if-toggle"><input type="checkbox" checked={whatIf} onChange={e => { setWhatIf(e.target.checked); if (!e.target.checked) patch({ feature_overrides: {} }); }} /><span>Try a what-if edit <small>Observed target and error become unknown.</small></span></label>{whatIf && <div className="feature-editor">{Object.entries(inputValues).map(([key, value]) => <label className="field" key={key}>{humanize(key)}<input type={typeof value === 'number' ? 'number' : 'text'} step="any" value={String(request.feature_overrides[key] ?? value ?? '')} onChange={e => patch({ feature_overrides: { ...request.feature_overrides, [key]: typeof value === 'number' && e.target.value !== '' ? Number(e.target.value) : e.target.value } })} /></label>)}</div>}</>}</>}
            </div>}
            <section className="results-section" id="results" tabIndex={-1} data-run-status={run?.status ?? "empty"} data-run-id={run?.id ?? ""} aria-labelledby="results-title"><div className="results-toolbar"><div><span className="eyebrow">Experiment results</span><h3 id="results-title">{run ? run.operation === 'compare' ? 'Relationships under change' : run.operation === 'predict' ? 'Predictions and held-out evidence' : 'Ranked evidence' : 'Make a comparison. See what matters.'}</h3></div><div className="results-actions">{run && <><Badge tone={run.status === 'completed' ? 'good' : run.status === 'failed' ? 'warning' : 'neutral'}>{['running', 'queued'].includes(run.status) ? humanize(run.status) : run.execution === 'cached' ? 'From cache' : run.status === 'completed' ? 'Computed run' : humanize(run.status)}</Badge><button className="button compact subtle" onClick={() => replay(run)} disabled={!!busy} title="Recompute the saved request"><Icon name="refresh" size={16} />Replay</button><a className="button compact subtle" href={`/api/runs/${encodeURIComponent(run.id)}/export`} download><Icon name="download" size={16} />Export trace</a><a className="button compact subtle" href={`/api/runs/${encodeURIComponent(run.id)}/recipe`} download><Icon name="layers" size={16} />Save recipe</a></>}<button className="button compact secondary" onClick={() => setPanel('evidence')} disabled={!run}><Icon name="inspect" size={16} />Inspect evidence</button></div></div>
              {run ? <><div className="run-context"><code>{run.id.slice(0, 12)}</code><span>{timeLabel(run.timings?.total_ms)}</span><span>{humanize(run.operation)} · {humanize(run.request.level)}</span><span>{controlsChanged ? 'Controls changed since this run' : 'Saved result · controls match this run'}</span></div>{controlsChanged && <div className="pending-changes" role="status"><Icon name="info" size={17} /><span><strong>Ready for a new comparison.</strong> The results below still use the saved inputs. Run again to apply your changes.</span></div>}<ResultView run={run} compact={focusMode} onInspect={item => { setInspected(item); }} /></> : <div className="experiment-start"><EmptyState icon={active === 'prediction-readiness' ? 'chart' : 'search'} title={firstStep} body="Compare the selected recipes on the same input. Every result comes from a real run, with its evidence attached." /><div className="observation-prompt"><span className="eyebrow">What to look for</span><p>{observe}</p><button className="text-button" onClick={() => { setGuide(true); setGuideStep(0); }}>Walk me through this task</button></div></div>}
            </section>
          </div>
        </div>
      </section>
      <footer className="app-footer"><span>TEmBed Studio <span className="footer-divider">/</span> Discover · Inspect · Challenge · Choose</span><span>Task evidence, not a universal leaderboard.</span></footer>
    </main>

    <div className="sr-only" role="status" aria-live="polite" aria-atomic="true">{run ? `${meta.title}: experiment ${run.status}.` : ''}</div>
    <Dialog open={panel === 'evidence'} onClose={() => setPanel(null)} title="Inspect the evidence" subtitle="The same experiment, all the way down.">{run ? <EvidenceView run={run} /> : <EmptyState title="Run an experiment first" body="The evidence drawer will contain actual inputs, candidate scope, recipes, costs, and provenance." />}</Dialog>
    <Dialog open={panel === 'explain'} onClose={() => setPanel(null)} title="Understand this experiment" subtitle={meta.title}><div className="explain-content"><span className="explain-symbol"><Icon name={meta.icon} size={32} /></span><h3>{meta.question}</h3><p>{meta.concept}</p><div className="takeaway"><strong>What to keep in mind</strong><p>{meta.limit}</p></div><h4>One workspace, three depths</h4><ol className="explain-steps"><li><strong>Start with the task.</strong> Read the data and observe a concrete outcome.</li><li><strong>Understand the mechanism.</strong> Explore what a representation receives and how the task uses it.</li><li><strong>Investigate the evidence.</strong> Inspect the actual input, candidate restrictions, labels, timing, and reproducible configuration.</li></ol><button className="button secondary" onClick={() => { setPanel(null); openPrimer(meta.primer); }}><Icon name="book" size={18} />Open the interactive primer</button><p className="small">Opening a primer or evidence drawer preserves your selected case and run.</p></div></Dialog>
    <Dialog open={panel === 'data'} onClose={() => setPanel(null)} title="Data and provenance" subtitle="What is loaded, where it came from, and what it covers."><div className="evidence-view"><Badge tone={ready ? 'good' : 'warning'}>{scenario?.data_status ?? 'Not loaded'}</Badge><h3>{datasetName(scenario?.dataset)}</h3>{scenario?.description && <p>{scenario.description}</p>}{scenario?.counts && <KeyValues value={scenario.counts} />}<Details title="Dataset metadata" open><JsonBlock value={scenario?.metadata ?? { status: 'Unavailable' }} /></Details><Details title="Runtime health"><JsonBlock value={health} /></Details><p className="small">A bounded preview is not the candidate universe or the model input. Each run records its actual scope and coverage.</p></div></Dialog>
    <Dialog open={panel === 'history'} onClose={() => setPanel(null)} title="Run history" subtitle="Return to a saved result or recompute its original request."><div className="history-list">{historyLoading && <div className="history-loading" role="status"><span className="spinner small-spinner" />Loading saved experiments…</div>}{historyError && <div className="notice warning" role="alert"><span>Could not refresh history. {historyError}</span><button className="text-button" onClick={openHistory}>Retry</button></div>}{history.length ? history.map(value => <article key={value.id} className="history-card"><button className="history-main" onClick={() => chooseHistory(value)}><div><Badge tone={value.status === 'completed' ? 'good' : value.status === 'failed' ? 'warning' : 'neutral'}>{humanize(value.status)}</Badge><span className="small">{new Date(value.created_at).toLocaleString()}</span></div><h3>{SCENARIOS.find(s => s.id === value.scenario_id)?.title ?? value.scenario_id}</h3><p>{value.request.query || value.request.record_id || humanize(value.operation)}</p><code>{value.id}</code></button><div className="history-actions"><button className="text-button" onClick={() => replay(value)} disabled={!!busy}>Replay original inputs</button><a href={`/api/runs/${encodeURIComponent(value.id)}/export`} download>Export trace</a></div></article>) : !historyLoading && !historyError ? <EmptyState icon="inspect" title="No experiments saved yet" body="Completed and failed runs will appear here with their original inputs and evidence." /> : null}</div></Dialog>
    <Dialog open={!!inspected} onClose={() => setInspected(null)} title="Inspect a ranked result" subtitle="Source attributes and annotation state, without changing the run.">{inspected && <div className="evidence-view"><div className="eyebrow">Rank {inspected.rank} · {inspected.level ?? 'record'}</div><h3 className="inspected-title">{inspected.label}</h3>{inspected.values && <KeyValues value={inspected.values} limit={40} showMissing />}<Details title="Source coordinates" open><KeyValues value={{ id: inspected.id, table: inspected.table_id, row: inspected.row_id, column: inspected.column_id, value: inspected.value, source: inspected.source }} /></Details><Details title="Annotation and ranking evidence" open><JsonBlock value={{ rank: inspected.rank, score: inspected.score, annotation: inspected.annotation ?? 'Unannotated' }} /><p className="small">Labels are attached after retrieval. An unannotated pair is not a proven nonmatch, and a raw similarity score is not a probability.</p></Details></div>}</Dialog>
    <Dialog open={primer} onClose={() => setPrimer(false)} title="Learning lab" subtitle="Synthetic examples, real calculations. No background required." wide type="modal"><iframe className="primer-frame" title="TEmBed Studio interactive primer" src={primer ? `/docs/primers/lab.html${primerSection ? `#${primerSection}` : ''}` : undefined} /><div className="primer-footer"><span>Your experiment stays exactly where you left it.</span><a href="/docs/primers/lab.html" target="_blank" rel="noreferrer">Open in a separate tab</a></div></Dialog>
  </>;
}

function historyReplace(url: URL) { window.history.replaceState({}, '', url); }

// Compare only UI-controlled fields; server-only defaults do not imply an edit.
function requestIdentity(request: RunRequest) {
  const defaults = baseRequest(request.scenario_id);
  function stable(value: unknown): unknown {
    if (Array.isArray(value)) return value.map(stable);
    if (isObject(value)) return Object.fromEntries(Object.entries(value).sort(([a], [b]) => a.localeCompare(b)).map(([key, item]) => [key, stable(item)]));
    return value;
  }
  return JSON.stringify(stable(Object.fromEntries(Object.keys(defaults).map(key => [key, request[key as keyof RunRequest] ?? defaults[key as keyof RunRequest]]))));
}
