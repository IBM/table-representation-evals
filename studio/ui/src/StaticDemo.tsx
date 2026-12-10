import { useEffect, useRef, useState } from 'react';
import { api, stringValue, type JsonObject, type RankedItem, type Recipe, type RunTrace, type Scenario, type ScenarioSummary } from './api';
import { Badge, Details, Dialog, EmptyState, JsonBlock, KeyValues, Logo, TableView } from './components';
import { EvidenceView, ResultView } from './Results';
import ExperimentBrief, { TermsGuide } from './ExperimentBrief';
import ComparisonWorkbench from './ComparisonWorkbench';
import Icon from './Icon';
import { getPublication, resourceUrl, siteUrl, studioSourceUrl, type Publication } from './publication';
import { scenarioPresentation } from './scenarios';
import './static.css';
import { IntroductionLink } from './introduction/Introduction';

const INSTALLATION = `${studioSourceUrl}/docs/installation.md`;
const REPRODUCTION = `${studioSourceUrl}/docs/benchmark-bridge.md`;
const TEMBED_BIBTEX = `@article{VogelSDSHS26,
  author = {Liane Vogel and Kavitha Srinivas and Niharika D'Souza and
            Sola Shirai and Oktie Hassanzadeh and Horst Samulowitz},
  title = {Towards Universal Tabular Embeddings: A Benchmark Across Data Tasks},
  journal = {Proceedings of the VLDB Endowment},
  volume = {20},
  number = {2},
  pages = {229--242},
  year = {2026},
  doi = {10.14778/3849423.3849436},
  url = {https://doi.org/10.14778/3849423.3849436}
}`;
function message(error: unknown) { return error instanceof Error ? error.message : 'The published evidence could not be loaded.'; }
function currentSelection() { const query = new URLSearchParams(location.search); return { scenario: query.get('scenario'), run: query.get('run'), report: query.get('report') }; }

export default function StaticDemo() {
  const focusAfterNavigation = useRef(false);
  const [publication, setPublication] = useState<Publication>();
  const [scenarios, setScenarios] = useState<ScenarioSummary[]>([]);
  const [recipes, setRecipes] = useState<Recipe[]>([]);
  const [selection, setSelection] = useState(currentSelection);
  const [scenario, setScenario] = useState<Scenario>();
  const [run, setRun] = useState<RunTrace>();
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [retry, setRetry] = useState(0);
  const [panel, setPanel] = useState<'evidence' | 'explain' | 'data' | 'primer' | 'publication' | 'transfer' | null>(null);
  const [inspected, setInspected] = useState<RankedItem>();
  const [report, setReport] = useState<string | null>(null);
  const [returnReport, setReturnReport] = useState<string | null>(null);
  const [tableId, setTableId] = useState('');
  const [offset, setOffset] = useState(0);
  const [guide, setGuide] = useState(true);
  const [notices, setNotices] = useState<JsonObject>();

  useEffect(() => {
    let alive = true;
    setLoading(true); setError('');
    Promise.all([getPublication(), api<{ scenarios: ScenarioSummary[] }>('/scenarios'), api<{ recipes: Recipe[] }>('/capabilities')]).then(([p, s, c]) => {
      if (alive) { setPublication(p); setScenarios(s.scenarios); setRecipes(c.recipes); }
    }).catch(error => { if (alive) { setError(message(error)); setLoading(false); } });
    return () => { alive = false; };
  }, [retry]);

  useEffect(() => {
    const back = () => { setSelection(currentSelection()); setPanel(null); setReport(null); setReturnReport(null); };
    window.addEventListener('popstate', back);
    return () => window.removeEventListener('popstate', back);
  }, []);

  useEffect(() => {
    if (!publication) return;
    let alive = true;
    const entry = selection.run ? publication.runs.find(item => item.id === selection.run) : undefined;
    const comparison = selection.report ? publication.experiments.find(item => item.id === selection.report) : undefined;
    const id = selection.scenario ?? entry?.scenario_id ?? comparison?.scenario_id ?? publication.scenarios[0].id;
    const initial = entry ?? publication.runs.find(item => item.scenario_id === id && item.featured);
    setLoading(true); setError(''); setRun(undefined); setScenario(undefined); setInspected(undefined);
    if ((selection.run && !entry) || (selection.report && !comparison) || !initial || initial.scenario_id !== id || (comparison && comparison.scenario_id !== id)) {
      setError('This link does not identify an experiment in the published collection. Choose a task below to continue.'); setLoading(false);
      return;
    }
    Promise.all([api<Scenario>(`/scenarios/${id}`), api<RunTrace>(`/runs/${initial.id}`)]).then(([s, r]) => {
      if (!alive) return;
      const discovered = r.results.find(result => result.level === 'table')?.ranked_items?.[0]?.table_id;
      setScenario(s); setRun(r); setTableId(r.request.table_id ?? discovered ?? s.tables[0]?.id ?? ''); setOffset(0);
      setReport(comparison?.id ?? null); setLoading(false);
    }).catch(error => { if (alive) { setError(message(error)); setLoading(false); } });
    return () => { alive = false; };
  }, [publication, selection, retry]);

  useEffect(() => {
    if (!loading && !error && focusAfterNavigation.current) {
      const workspace = document.getElementById('published-workspace');
      workspace?.focus({ preventScroll: true });
      workspace?.scrollIntoView({ block: 'start' });
      focusAfterNavigation.current = false;
    }
  }, [loading, error]);

  function navigate(scenarioId: string, runId?: string, reportId?: string) {
    focusAfterNavigation.current = true;
    const url = new URL(location.href);
    url.hash = '';
    url.search = '';
    url.searchParams.set('scenario', scenarioId);
    if (runId) url.searchParams.set('run', runId);
    if (reportId) url.searchParams.set('report', reportId);
    window.history.pushState({}, '', url);
    setSelection(currentSelection()); setReport(null); setPanel(null); setInspected(undefined);
  }
  function openReport(id: string) {
    const entry = publication?.experiments.find(item => item.id === id);
    if (entry) { setReturnReport(id); navigate(entry.scenario_id, undefined, id); }
  }
  function inspectCase(value: RunTrace) { setReturnReport(report); navigate(value.scenario_id, value.id); }
  async function openPublication() {
    setPanel('publication');
    try { setNotices(await api<JsonObject>('/publication/notices')); }
    catch (error) { setError(message(error)); }
  }

  const entry = publication?.runs.find(item => item.id === run?.id);
  const featured = publication?.runs.filter(item => item.scenario_id === scenario?.id && item.featured) ?? [];
  const comparisons = publication?.experiments.filter(item => item.scenario_id === scenario?.id) ?? [];
  const meta = scenarioPresentation(scenario, run?.request);
  const selectedTable = scenario?.tables.find(table => table.id === tableId) ?? scenario?.tables[0];
  const sourceRecord = run?.request.record_id ? scenario?.tables.flatMap(table => table.rows.map(row => ({ ...row, table_id: table.id }))).find(row => row.id === run.request.record_id && (!run.request.table_id || row.table_id === run.request.table_id)) : undefined;
  const inspectedTable = scenario?.tables.find(table => table.id === inspected?.table_id);
  const inspectedRecord = inspectedTable?.rows.find(row => row.id === (inspected?.row_id ?? inspected?.id));
  const sourceFeatures = sourceRecord ? Object.fromEntries(Object.entries(sourceRecord.values).filter(([key]) => run?.operation !== 'predict' || key !== scenario?.metadata?.target_column)) : {};
  const hasBundle = !!run && !!publication?.routes[`/api/runs/${run.id}/bundle`];

  return <>
    <a className="skip-link" href="#published-workspace">Skip to the experiment</a>
    <header className="topbar static-topbar"><div className="topbar-inner"><a className="brand-home" href={siteUrl('')} aria-label="TEmBed Studio public demo home"><Logo /></a><nav className="top-actions" aria-label="Demo resources"><button className="button subtle" onClick={() => setPanel('primer')}><Icon name="book" size={17} />Learning lab</button><button className="button subtle" onClick={openPublication}>About this collection</button><a className="button secondary" href={INSTALLATION} target="_blank" rel="noreferrer">Run Studio locally<Icon name="external" size={14} /></a></nav></div></header>
    <main className="page static-page">
      <section className="static-intro"><div><span className="eyebrow">TEmBed Studio · From a data problem to a tested choice</span><h1>Find the right method for your table data.</h1><p>Find useful data, match records, or predict a value. Compare methods on the same inputs, inspect what they miss, and keep an experiment you can repeat.</p><div className="static-intro-actions"><IntroductionLink className="button primary">Meet TEmBed · 5-minute tour</IntroductionLink><a className="button secondary" href="#published-workspace">Explore the example <span aria-hidden="true">↓</span></a></div></div><div className="publication-label"><Badge tone="purple">Precomputed public demo</Badge><p>Real experiments, recorded in advance. Click through results here; run Studio locally to try your own data.</p></div></section>
      <nav className="static-scenarios" aria-label="Published tasks">{(['analytics', 'record_retrieval', 'regression'] as const).map(family => {
        const items = scenarios.filter(item => scenarioPresentation(item).family === family);
        if (!items.length) return null;
        return <section className="static-task-group" key={family}><h2><Icon name={scenarioPresentation(items[0]).icon} size={21} />{family === 'analytics' ? 'Find and verify data' : family === 'record_retrieval' ? 'Match records across sources' : 'Predict a numeric value'}</h2><p>{family === 'analytics' ? 'Link table discovery to column and value search.' : family === 'record_retrieval' ? 'Check identity, beyond similar wording.' : 'Test whether a representation keeps useful signals.'}</p><div>{items.map(item => <button className={scenario?.id === item.id ? 'active' : ''} key={item.id} aria-pressed={scenario?.id === item.id} onClick={() => { setReturnReport(null); navigate(item.id); }}>{item.title}<span aria-hidden="true"> →</span></button>)}</div></section>;
      })}</nav>
      <TermsGuide />
      {error && <div className="notice warning" role="alert"><span>{error}</span><button className="button secondary" onClick={() => setRetry(value => value + 1)}>Retry loading</button></div>}
      {loading && <div className="static-loading" role="status"><span className="spinner" />Loading published evidence…</div>}
      {!loading && scenario && run && <section id="published-workspace" tabIndex={-1} className="workspace static-workspace" aria-label="Published experiment">
        <div className="workspace-heading"><div><div className="workspace-kicker"><Icon name={meta.icon} size={17} /><span>{scenario.title}</span><Badge tone="purple">Precomputed</Badge></div><h2>{entry?.title ?? 'Recorded comparison case'}</h2></div><div className="workspace-help"><button className="button subtle" aria-pressed={guide} onClick={() => setGuide(!guide)}><Icon name="book" size={16} />{guide ? 'Hide guide' : 'Guide me'}</button><button className="button subtle" onClick={() => setPanel('explain')}><Icon name="info" size={16} />Explain this</button></div></div>
        <div className="static-columns"><aside className="static-controls" aria-label="Saved experiment selection">
          <span className="eyebrow">Choose a saved example</span><div className="static-run-list">{featured.map(item => <button key={item.id} className={run.id === item.id ? 'active' : ''} aria-pressed={run.id === item.id} onClick={() => navigate(item.scenario_id, item.id)}><span>{item.operation === 'compare' ? 'Check relationships' : item.operation === 'predict' ? 'Compare predictions' : 'Follow retrieval'}</span><strong>{item.title}</strong></button>)}</div>
          {!entry?.featured && <p className="notice">You are inspecting one recorded result from a comparison report.</p>}
          <section className="static-comparisons"><h3>Compare the same cases</h3><p>Test whether a result holds across more examples. Compare methods on the same cases.</p>{comparisons.map(item => <button className="button secondary" key={item.id} onClick={() => openReport(item.id)}><Icon name="chart" size={17} /><span>{item.title.replace(/recipes/gi, 'methods')}<small>{item.planned} recorded case × method × variant results</small></span></button>)}{returnReport && <button className="text-button" onClick={() => openReport(returnReport)}>Back to the comparison report</button>}</section>
          <Details title="Recorded experiment settings"><KeyValues value={{ question: run.request.query || undefined, record: run.request.record_id, task_scope: run.request.level === 'workflow' ? 'Linked table, column, and value retrieval' : run.request.level, candidate_methods: run.request.recipe_ids.map(id => recipes.find(recipe => recipe.id === id)?.label ?? id).join(', '), transformation: run.request.transformation, column: run.request.column_id, seed: run.request.seed, cutoff: run.request.k, candidates: run.request.candidate_scope, serialization: run.request.serialization }} limit={12} />{Object.keys(run.request.feature_overrides).length > 0 && <><h4>Recorded feature changes</h4><KeyValues value={run.request.feature_overrides} /></>}</Details>
          <p className="static-note">Settings describe this saved experiment. To try another question or transformation, <a href={INSTALLATION} target="_blank" rel="noreferrer">run Studio locally</a>.</p>
        </aside><div className="static-results">
          {guide && <ExperimentBrief key={`brief-${run.id}`} run={run} scenario={scenario} />}
          <div className="static-result-toolbar"><div><Badge tone="purple">Precomputed result</Badge></div><div><button className="button secondary" onClick={() => setPanel('evidence')}><Icon name="inspect" size={16} />Inspect evidence</button><a className="button subtle" href={resourceUrl(`/api/runs/${run.id}/export`)} download><Icon name="download" size={16} />Export trace</a><button className="button subtle" onClick={() => setPanel('transfer')}>Reproduce locally</button></div></div>
          <p className="static-timing-note">You are exploring a saved result. Scores and timings come from the original run; clicking here does not run a model.</p>
          <ResultView key={`result-${run.id}`} run={run} compact onInspect={setInspected} />
          <Details key={`source-${run.id}`} title={sourceRecord ? 'Inspect the original input record' : 'Inspect the source table'}>
            <div className="static-source-heading"><h3>{sourceRecord ? 'Input attributes' : 'Source preview'}</h3><button className="button subtle" onClick={() => setPanel('data')}>Browse source data</button></div>
            {sourceRecord ? <div className="static-source-record"><code>{sourceRecord.id}</code><KeyValues value={sourceFeatures} limit={32} /><p className="small">{Object.keys(run.request.feature_overrides).length ? 'Original features shown here; recorded edits appear in the settings and trace.' : run.operation === 'predict' ? 'The target is excluded from these input attributes. Reveal it in the prediction result.' : 'The same source record is retained with this result.'}</p></div> : selectedTable && <TableView table={selectedTable} maxRows={5} caption={`${selectedTable.name ?? selectedTable.id} · source preview`} />}
          </Details>
          <section className="static-next"><h3>What to try next</h3>{featured.filter(item => item.id !== run.id).map(item => <button key={item.id} className="button secondary" onClick={() => navigate(item.scenario_id, item.id)}>{item.operation === 'compare' ? 'Next investigation: ' : 'Another saved example: '}{item.title} →</button>)}{comparisons[0] && <button className="button secondary" onClick={() => openReport(comparisons[0].id)}>Compare methods across more cases →</button>}<p>Bring your own question or data to <a href={INSTALLATION} target="_blank" rel="noreferrer">local Studio</a> to run a new experiment.</p></section>
        </div></div>
      </section>}
      {!loading && !scenario && !error && <EmptyState title="Choose a published task" body="Open a saved experiment to explore its results and evidence." />}
      <footer className="static-footer"><span>TEmBed Studio · Task evidence, not a universal leaderboard.</span><button className="text-button" onClick={openPublication}>Provenance, data sources, and licenses</button></footer>
    </main>
    <Dialog open={panel === 'evidence'} onClose={() => setPanel(null)} title="Inspect evidence" subtitle="Published inputs, results, and recorded provenance.">{run && <EvidenceView run={run} />}</Dialog>
    <Dialog open={panel === 'explain'} onClose={() => setPanel(null)} title="Explain this experiment"><div className="explain-content"><h3>{meta.observation}</h3><p>{meta.concept}</p><div className="takeaway"><strong>What this result can establish</strong><p>{meta.limit}</p></div><p>Inspect the comparison’s scored denominators, then open individual cases. Similarity, identity judgments, structural equality, and prediction error answer different questions.</p><button className="button secondary" onClick={() => setPanel('primer')}>Open the learning lab</button></div></Dialog>
    <Dialog open={panel === 'primer'} onClose={() => setPanel(null)} title="Learning lab" subtitle="Synthetic teaching examples with live browser calculations; separate from the precomputed research results." wide type="modal"><iframe className="primer-frame" title="TEmBed representation learning lab" src={siteUrl('docs/primers/lab.html')} /></Dialog>
    <Dialog open={panel === 'data'} onClose={() => setPanel(null)} title="Browse source data" subtitle="The bounded serving slice used by these recorded experiments." wide type="modal"><div className="static-dialog-body">{scenario && <><label className="field">Table<select aria-label="Table" value={tableId} onChange={event => { setTableId(event.target.value); setOffset(0); }}>{scenario.tables.map(table => <option key={table.id} value={table.id}>{table.name ?? table.id}</option>)}</select></label>{selectedTable && <><TableView table={{ ...selectedTable, rows: selectedTable.rows.slice(offset, offset + 25) }} maxRows={25} /><div className="static-pagination"><button className="button secondary" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - 25))}>Previous records</button><span>Rows {offset + 1}–{Math.min(offset + 25, selectedTable.rows.length)} of {selectedTable.rows.length}</span><button className="button secondary" disabled={offset + 25 >= selectedTable.rows.length} onClick={() => setOffset(offset + 25)}>Next records</button></div></>}<Details title="Dataset provenance and scope"><JsonBlock value={scenario.metadata} /><a href={resourceUrl(`/api/scenarios/${scenario.id}/sources`)} download>Download source manifest</a><br /><a href={resourceUrl(`/api/scenarios/${scenario.id}/annotations`)} download>Download recorded annotations</a></Details></>}</div></Dialog>
    <Dialog open={!!inspected} onClose={() => setInspected(undefined)} title="Inspect retrieved source" subtitle={inspected?.id}><div className="static-dialog-body">{inspected && <><KeyValues value={{ score: inspected.score, rank: inspected.rank, table: inspected.table_id, column: inspected.column_id, annotation: inspected.annotation }} />{inspectedRecord ? <><h3>Source record</h3><code>{inspectedRecord.id}</code><KeyValues value={inspectedRecord.values} limit={32} /></> : inspectedTable && <TableView table={inspectedTable} maxRows={8} />}<Details title="Complete ranked-item evidence" open><JsonBlock value={inspected} /></Details><p className="small">Unknown annotations remain unknown. Similarity scores are not identity probabilities.</p></>}</div></Dialog>
    <Dialog open={panel === 'transfer'} onClose={() => setPanel(null)} title="Reproduce locally" subtitle="A static website cannot start Python workers or verify your local model installation."><div className="static-dialog-body"><p>Download the recorded experiment and restore its declared source, dependencies, data, and models in Studio. The portable bundle retains expected outputs for comparison.</p>{run && hasBundle ? <><a className="button secondary" href={resourceUrl(`/api/runs/${run.id}/bundle`)} download><Icon name="download" size={17} />Download portable bundle</a><p>From the TEmBed checkout, inspect prerequisites first:</p><pre className="json-block">{`studio/.venv/bin/python studio/scripts/reproduce.py \\\n  --bundle ${run.id}.json --inspect`}</pre><p>For a supported fixed-recipe search or structural run:</p><pre className="json-block">{`studio/.venv/bin/python studio/scripts/reproduce.py \\\n  --bundle ${run.id}.json \\\n  --artifact-root /tmp/tembed-reproduction-${run.id.slice(0, 8)}`}</pre></> : <p>The complete case trace is downloadable. A portable bundle is included for each featured experiment; open its saved example to download it.</p>}<p className="notice">Prediction requires restoring dataset-specific fitted pipelines. Measured recipe selection requires its calibration environment. A downloaded bundle does not establish that these prerequisites are installed.</p><a href={REPRODUCTION} target="_blank" rel="noreferrer">Read reproduction and benchmark-transfer instructions</a></div></Dialog>
    <Dialog open={panel === 'publication'} onClose={() => setPanel(null)} title="About this collection" subtitle="What was recorded, what runs here, and where the evidence comes from."><div className="static-dialog-body">{publication && <><p>{publication.notice}</p><KeyValues value={{ published: publication.published_at, scenarios: publication.scenarios.length, saved_runs: publication.runs.length, comparisons: publication.experiments.length }} /><h3>TEmBed paper</h3><p>Liane Vogel, Kavitha Srinivas, Niharika D’Souza, Sola Shirai, Oktie Hassanzadeh, and Horst Samulowitz. (2026). <cite><a href="https://doi.org/10.14778/3849423.3849436" target="_blank" rel="noreferrer">Towards Universal Tabular Embeddings: A Benchmark Across Data Tasks</a></cite>. PVLDB 20(2): 229–242.</p><Details title="BibTeX citation"><pre className="json-block"><code>{TEMBED_BIBTEX}</code></pre><a href={`data:application/x-bibtex;charset=utf-8,${encodeURIComponent(TEMBED_BIBTEX)}`} download="tembed.bib">Download BibTeX (.bib)</a></Details><h3>Publication and provenance</h3><p>{publication.export_policy}</p><a href={siteUrl('demo/manifest.json')} download>Download publication manifest and checksums</a><Details title="Public-copy transformations"><JsonBlock value={publication.publication_changes} /></Details><p><a href={siteUrl('frontend-licenses.txt')} download>Download frontend dependency licenses</a></p><h3>What can I change?</h3><p>Navigate tasks, select saved experiments, filter comparison cells, inspect source records, reveal observed targets, and download evidence. These interactions do not recompute research results. The learning lab performs separate, clearly labeled synthetic calculations in your browser.</p><p>Use local Studio to enter a new question, import data, construct examples, fit predictors, compare a new suite, or recompute a saved request.</p>{notices && <><Details title="Data, model, and dependency notices"><pre className="static-notices">{stringValue(notices.notice)}</pre></Details><Details title="Software license"><pre className="static-notices">{stringValue(notices.license)}</pre></Details></>}</>}</div></Dialog>
    {report && scenario && run && <ComparisonWorkbench key={report} scenario={scenario} scenarios={scenarios} request={run.request} recipes={recipes} initialReportId={report} onReportOpened={(_, id) => { if (id !== report) openReport(id); else setReturnReport(id); }} onCatalogChanged={async () => {}} onClose={() => { navigate(scenario.id, run.id); setReturnReport(report); }} onInspect={inspectCase} />}
  </>;
}
