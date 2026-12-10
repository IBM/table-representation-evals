import { useState } from 'react';
import Icon from './Icon';
import { humanize, isObject, normalizeTable, stringValue, timeLabel, type JsonObject, type RankedItem, type Result, type RunTrace } from './api';
import { Badge, Details, EmptyState, JsonBlock, KeyValues, TableView } from './components';
import WorkflowResults from './WorkflowResults';
import { OriginNotice } from './DataOrigin';
import { isStaticDemo, resourceUrl } from './publication';

function metricLabel(key: string) { return ({ rmse: 'RMSE', mae: 'MAE', mrr: 'Reciprocal rank', map: 'Average precision', relevant_count: 'Annotated targets', predicted_list_cutoff: 'Rank cutoff', test_count: 'Held-out records' } as Record<string, string>)[key] ?? humanize(key); }
function structuralScore(value: unknown): string { return typeof value === 'number' ? value.toFixed(8) : stringValue(value); }
function marginLabel(value: number): string { return value !== 0 && Math.abs(value) < 0.001 ? value.toExponential(4) : value.toFixed(6); }
function metricValue(value: unknown, key: string) {
  if (typeof value !== 'number') return stringValue(value);
  if (/(rmse|mae|error|ms|seconds)/i.test(key)) return value.toLocaleString(undefined, { maximumFractionDigits: 2 });
  return value.toLocaleString(undefined, { maximumFractionDigits: 4 });
}
function Metrics({ metrics }: { metrics?: JsonObject }) {
  if (!metrics) return null;
  const measured = isObject(metrics.test) ? metrics.test : metrics;
  const values = Object.entries(measured).filter(([key, value]) => typeof value === 'number' && !(key === 'count' && measured.test_count != null)).slice(0, 6);
  if (!values.length) return null;
  return <div className="inline-metrics">{values.map(([key, value]) => <div key={key}><span>{metricLabel(key)}</span><strong>{metricValue(value, key)}</strong></div>)}</div>;
}

function InputEvidence({ run }: { run: RunTrace }) {
  const snippets: { path: string; input: JsonObject }[] = [];
  const seen = new Set<string>();
  const artifacts = new Map<string, JsonObject>();
  function visit(value: unknown, path: string, depth = 0) {
    if (depth > 12 || snippets.length >= 24) return;
    if (Array.isArray(value)) { value.slice(0, 40).forEach((item, index) => visit(item, `${path}[${index}]`, depth + 1)); return; }
    if (!isObject(value)) return;
    if (isObject(value.inputs_artifact) && typeof value.inputs_artifact.url === 'string' && value.inputs_artifact.url.startsWith('/api/inputs/')) artifacts.set(value.inputs_artifact.url, value.inputs_artifact);
    if (typeof value.model_input === 'string' || typeof value.serialized_text === 'string') {
      const identity = JSON.stringify([value.model_input ?? value.serialized_text, value.model_visible_text]);
      if (!seen.has(identity)) { seen.add(identity); snippets.push({ path, input: value }); }
      return;
    }
    for (const [key, child] of Object.entries(value)) visit(child, `${path}.${key}`, depth + 1);
  }
  visit(run.evidence, 'evidence');
  run.results.forEach((result, index) => {
    // The snippet preview is bounded; corpus artifact access must remain complete.
    const indexMetadata = result.metadata?.index;
    if (isObject(indexMetadata) && isObject(indexMetadata.inputs_artifact)) {
      const artifact = indexMetadata.inputs_artifact;
      if (typeof artifact.url === 'string' && artifact.url.startsWith('/api/inputs/')) artifacts.set(artifact.url, artifact);
    }
    visit(result.metadata, `results[${index}].metadata`);
  });
  if (!snippets.length && !artifacts.size) return <JsonBlock value={run.evidence ?? { note: 'No serialized encoder input is recorded for this operation. Inspect task-specific inputs below.' }} />;
  return <div className="input-evidence">{Array.from(artifacts.entries()).map(([url, artifact]) => <a className="input-artifact" href={resourceUrl(url)} download key={url}><Icon name="download" size={16} /><span>Full corpus input artifact <small>{stringValue(artifact.count)} recorded inputs · hash-verified JSON</small></span></a>)}<p className="small">The encoder can only respond to content it receives. A truncated input may omit facts visible in the source table.</p>{snippets.slice(0, 10).map(({ path, input }, index) => <article className="input-snippet" key={index}><div className="input-snippet-heading"><strong>{input.variant ? humanize(String(input.variant)) : `Recorded input ${index + 1}`}</strong>{typeof input.truncated === 'boolean' && <Badge tone={input.truncated ? 'warning' : 'good'}>{input.truncated ? 'Truncated' : 'No token truncation'}</Badge>}</div>{input.token_count_used != null && <p className="small">{stringValue(input.token_count_used)} tokens used of {stringValue(input.token_count_before_truncation)} before truncation</p>}<pre>{stringValue(input.model_visible_text ?? input.model_input ?? input.serialized_text)}</pre><details><summary>Input details and source path</summary><code>{path}</code><JsonBlock value={input} /></details></article>)}{snippets.length > 10 && <p className="small">Showing the first 10 recorded snippets. The full trace retains the remaining recorded input evidence and the declared corpus coverage.</p>}</div>;
}
function annotationLabel(annotation: unknown): { title: string; tone: 'good' | 'warning' | 'neutral' } {
  const value = isObject(annotation) ? annotation.label ?? annotation.status ?? annotation.match ?? annotation.relevant : annotation;
  if (value === 1 || value === true || ['match', 'positive', 'relevant', 'annotated_match'].includes(String(value).toLowerCase())) return { title: 'Annotated match', tone: 'good' };
  if (value === 0 || value === false || ['nonmatch', 'negative', 'non-match', 'annotated_nonmatch'].includes(String(value).toLowerCase())) return { title: 'Annotated nonmatch', tone: 'warning' };
  return { title: 'Unannotated', tone: 'neutral' };
}
function RankingCard({ result, catalog, exploration, onInspect }: { result: Result; catalog: boolean; exploration: boolean; onInspect: (item: RankedItem) => void }) {
  const [expanded, setExpanded] = useState(false);
  const items = result.ranked_items ?? [];
  return <article className="result-card"><div className="result-card-head"><div><h3>{result.label}</h3><p>{result.level ? humanize(result.level) : 'Record'} retrieval · {result.candidate_count?.toLocaleString() ?? '—'} candidates</p></div><span className="timing"><Icon name="clock" size={14} />{timeLabel(result.duration_ms)}</span></div>
    <ol className="ranking-list">{(expanded ? items : items.slice(0, 3)).map(item => { const annotation = annotationLabel(item.annotation); return <li key={`${item.id}-${item.rank}`}><button onClick={() => onInspect(item)} className="ranked-item"><span className="rank-number">{item.rank}</span><span className="rank-content"><strong>{item.label || String(item.value ?? item.id)}</strong><span className="rank-context">{item.table_id && <span>{item.table_id}</span>}{item.column_id && <span>{item.column_id}</span>}{catalog && <Badge tone={exploration ? 'neutral' : annotation.tone}>{exploration ? 'Not evaluated' : annotation.title}</Badge>}</span></span><span className="rank-score"><strong>{typeof item.score === 'number' ? item.score.toFixed(3) : '—'}</strong><small>score</small></span><Icon name="inspect" size={16} /></button></li>; })}</ol>
    {result.ranked_items?.length === 0 && <p className="muted result-note">No candidates were returned for this scope.</p>}
    {items.length > 3 && <button className="text-button ranking-expand" onClick={() => setExpanded(!expanded)} aria-expanded={expanded}>{expanded ? 'Show top 3 results' : `Show all ${items.length} results`}</button>}
    <Details title="Ranking metrics"><Metrics metrics={exploration ? undefined : result.metrics} /><p className="small">Reciprocal rank rewards finding the first annotated target early. Average precision also considers the remaining annotated targets in this returned list. Partial labels do not measure a complete answer.</p></Details><p className="result-note">Scores are comparable within this method’s ranking. {exploration ? 'Annotations and quality metrics are withheld for this exploration.' : catalog ? 'Unannotated does not mean nonmatch.' : 'Select a result to inspect its source evidence.'}</p>
  </article>;
}
function StructureResults({ results, compact }: { results: Result[]; compact?: boolean }) {
  const reference = results.find(r => r.before && r.after) ?? results[0];
  const before = normalizeTable(reference.before, 'Original records'), after = normalizeTable(reference.after, 'Transformed records');
  const witness = reference.witness;
  const exact = reference.exact ?? {};
  const changed = reference.transformation?.changed_cells;
  return <div className="structure-results">
    <div className="outcome-metrics"><div><span>Whole-record relationships</span><strong className={exact.relation_equal === false ? 'text-amber' : 'text-teal'}>{exact.relation_equal === true ? 'Preserved' : exact.relation_equal === false ? 'Changed' : 'Not evaluated'}</strong></div><div><span>Column value collections</span><strong>{exact.column_multisets_equal === true ? 'Preserved' : exact.column_multisets_equal === false ? 'Changed' : 'Not evaluated'}</strong></div>{witness && <div><span>Read-only count · before / after</span><strong>{stringValue(witness.before_count)} <span className="metric-divider">/</span> {stringValue(witness.after_count)}</strong></div>}</div>
    {before && after && <div className="table-comparison"><TableView table={before} caption="Original · frozen input sample" maxRows={compact ? 5 : 12} /><TableView table={after} caption="Transformed · changed cells highlighted" compareWith={before} maxRows={compact ? 5 : 12} /></div>}
    <p className="supporting-text">{changed != null && <>{stringValue(changed)} changed cells. </>}Exact equality and a query consequence are separate from model similarity. One unchanged query result does not prove equal tables.</p>
    <article className="result-card"><div className="result-card-head"><div><h3>What did each representation retain?</h3><p>Anchor-relative comparisons · scores remain within each model</p></div></div><div className="data-table-wrap" role="region" aria-label="Measured structural comparison" tabIndex={0}><table className="data-table comparison-matrix"><caption>Measured structural comparison</caption><thead><tr><th scope="col">Method</th><th scope="col">Reordered score</th><th scope="col">Shuffled score</th><th scope="col">Triplet margin</th><th scope="col">Test outcome</th><th scope="col">Time</th></tr></thead><tbody>{results.map((r, i) => <tr key={`${r.recipe_id}-${i}`}><th scope="row">{r.label}</th><td>{structuralScore(r.similarities?.reordered)}</td><td>{structuralScore(r.similarities?.shuffled)}</td><td>{r.triplet_margin != null ? marginLabel(r.triplet_margin) : 'Not applicable'}</td><td>{r.recipe_id === 'exact' || r.triplet_pass == null ? <Badge>Exact control</Badge> : <Badge tone={r.triplet_pass ? 'good' : 'warning'}>{r.triplet_pass ? 'Passed' : r.triplet_margin === 0 ? 'Tied · not passed' : 'Not passed'}</Badge>}</td><td>{timeLabel(r.duration_ms)}</td></tr>)}</tbody></table></div><p className="result-note">Triplet margin = similarity to the benign reorder minus similarity to the relationship-breaking shuffle. A positive margin passes this declared test; a strict pass can have a very small numerical difference. It is not a general integrity guarantee. The exact control uses binary equality scores, not learned similarity.</p></article>
  </div>;
}
function predictionValue(value: number | null | undefined, unit?: string) {
  if (value == null) return 'Unknown';
  if (unit === 'USD' || unit === '$') return new Intl.NumberFormat(undefined, { style: 'currency', currency: 'USD', maximumFractionDigits: 2 }).format(value);
  return `${value.toLocaleString(undefined, { maximumFractionDigits: 2 })}${unit ? ` ${unit}` : ''}`;
}
function ErrorDistributions({ results, whatIf }: { results: Result[]; whatIf: boolean }) {
  const distributions = results.flatMap(result => {
    const metrics = result.metrics;
    const value = metrics?.error_distribution ?? (isObject(metrics?.test) ? metrics.test.error_distribution : undefined);
    if (!isObject(value) || !Array.isArray(value.bins)) return [];
    const bins = value.bins.filter(isObject).filter(bin => typeof bin.lower === 'number' && typeof bin.upper === 'number' && typeof bin.count === 'number');
    return bins.length ? [{ result, value, bins }] : [];
  });
  if (!distributions.length) return null;
  const maxCount = Math.max(1, ...distributions.flatMap(d => d.bins.map(b => Number(b.count))));
  return <Details title="Look beyond the average: held-out error distributions"><p className="supporting-text">These counts summarize actual saved predictions on held-out records. The horizontal scale is shared across pipelines. {whatIf ? 'The edited record has no observed error and does not contribute to these frozen distributions.' : 'They describe the evaluation split, separately from the selected record above.'}</p><div className="distribution-grid">{distributions.map(({ result, value, bins }) => <figure className="distribution-card" key={result.recipe_id}><figcaption><strong>{result.label}</strong><span>{stringValue(value.count)} held-out records · absolute error in {stringValue(value.unit)}</span></figcaption><table className="distribution-table"><thead><tr><th scope="col">Error interval</th><th scope="col">Records</th></tr></thead><tbody>{bins.map((bin, index) => <tr key={index}><th scope="row">{stringValue(bin.lower)}–{stringValue(bin.upper)}{bin.upper_inclusive ? ' inclusive' : ''}</th><td><span className="distribution-bar" aria-hidden="true" style={{ width: `${Number(bin.count) / maxCount * 100}%` }} /><span className="distribution-count">{stringValue(bin.count)}</span></td></tr>)}</tbody></table>{isObject(value.quantiles) && <div className="distribution-quantiles"><span>Median <strong>{predictionValue(Number(value.quantiles['0.5']), String(value.unit))}</strong></span><span>90th percentile <strong>{predictionValue(Number(value.quantiles['0.9']), String(value.unit))}</strong></span></div>}<p className="small">Lower bounds included; upper bounds excluded except the last bin. Full split identity and source hash are in the trace.</p></figure>)}</div></Details>;
}
function SelectionPlan({ run }: { run: RunTrace }) {
  const selection = run.selection;
  if (!selection) return null;
  const plan = selection.operator_plan;
  return <section className="selection-plan" aria-label="Method selection evidence"><div className="selection-note"><Icon name="layers" size={19} /><div><strong>{selection.policy === 'task_aware' ? 'Selection from measured evidence' : 'Selected method comparison'}</strong><p>{selection.reason ?? 'The selected methods ran under this request’s declared scope.'}</p>{selection.selected_recipe_ids?.length ? <span className="small">{selection.selected_recipe_ids.join(' · ')}</span> : null}</div></div>{plan?.length ? <><div className="operator-plan">{plan.map((operator, index) => { const decision = operator.decision ?? {}; const ids = operator.recipe_ids ?? [operator.recipe_id ?? '']; const result = run.results.find(r => r.level === operator.level && ids.includes(r.recipe_id)); return <article className="operator-card" key={operator.level}><span className="eyebrow">{index + 1} · {operator.level === 'cell' ? 'Ground values' : operator.level === 'column' ? 'Find columns' : 'Discover a table'}</span><h3>{result?.label ?? ids.join(' / ')}</h3><Badge tone={decision.fallback === true ? 'warning' : decision.budget_verified === true ? 'good' : 'neutral'}>{decision.fallback === true ? 'Explicit fallback' : selection.budget_ms == null ? 'No budget constraint' : decision.budget_verified === true ? 'Within measured budget' : 'Budget unverified'}</Badge><p>{operator.live_scope}</p><details><summary>Why this method?</summary><p>{stringValue(decision.reason)}</p><JsonBlock value={{ calibration_scope: operator.calibration_scope, decision }} /></details></article>; })}</div><p className="supporting-text"><strong>Candidate binding: </strong>{run.request.table_id ? `Explicit table ${run.request.table_id}.` : 'Each workflow uses its discovered top table for column and value search.'} Column and value searches share that table independently.</p></> : null}{selection.policy === 'task_aware' && selection.budget_semantics && <p className="supporting-text">{selection.budget_ms != null && <strong>{selection.budget_ms.toLocaleString()} ms requested. </strong>}{selection.budget_semantics}</p>}{selection.scope_warning && <p className="supporting-text">{selection.scope_warning}</p>}</section>;
}
function PredictionResults({ results, exploration }: { results: Result[]; exploration: boolean }) {
  const [revealed, setRevealed] = useState(false);
  const whatIf = results.some(r => r.what_if);
  const first = results[0];
  const numericError = results.filter(r => r.absolute_error != null).map(r => r.absolute_error!);
  const maxError = Math.max(...numericError, 1);
  return <div>
    <div className="prediction-observation"><div><span className="eyebrow">{exploration ? 'Exploratory prediction' : whatIf ? 'Edited record · what-if' : 'Selected held-out record'}</span><h3>{exploration ? 'Predictions without correctness labels.' : whatIf ? 'The observed target is unknown.' : revealed ? `Observed target: ${predictionValue(first.actual, first.unit)}` : 'Predict first. Then reveal the observed value.'}</h3><p>{exploration ? 'Observed targets and prediction quality are withheld for this plan. Collect suitable labels before comparing accuracy.' : whatIf ? 'These predictions are exploratory. There is no measured error for this edited record.' : 'The target is kept out of inference. Reveal it here to inspect this record’s prediction error.'}</p></div>{!whatIf && !exploration && <button className="button secondary" onClick={() => setRevealed(!revealed)} aria-pressed={revealed}><Icon name={revealed ? 'check' : 'inspect'} size={17} />{revealed ? 'Hide observed value' : 'Reveal observed value'}</button>}</div>
    <div className="prediction-grid">{results.map((r, i) => <article className="result-card prediction-card" key={`${r.recipe_id}-${i}`}><div className="result-card-head"><div><h3>{r.label}</h3><p>{r.metadata?.pipeline_type ? stringValue(r.metadata.pipeline_type) : 'Fitted prediction pipeline'}</p></div></div><div className="prediction-number"><span>Predicted value</span><strong>{predictionValue(r.prediction, r.unit)}</strong></div><div className="prediction-error"><span>Absolute error on this record</span><strong>{exploration ? 'Not evaluated' : whatIf ? 'Unknown' : revealed ? predictionValue(r.absolute_error, r.unit) : 'Target hidden'}</strong>{revealed && !whatIf && !exploration && r.absolute_error != null && <div className="error-track" aria-hidden="true"><span style={{ width: `${r.absolute_error / maxError * 100}%` }} /></div>}</div><Metrics metrics={exploration ? undefined : r.metrics} /><div className="prediction-card-foot"><span>{exploration ? 'Quality not evaluated' : 'Held-out aggregates above'}</span><span>{timeLabel(r.duration_ms)} inference</span></div></article>)}</div>
    {!exploration && <><p className="supporting-text">RMSE and MAE summarize prediction error across held-out records; lower is better. RMSE penalizes large errors more strongly. One record’s error answers a different question. Native predictor accuracy describes its full pipeline, not extracted embedding quality.</p><ErrorDistributions results={results} whatIf={whatIf} /></>}
  </div>;
}
export function ResultView({ run, onInspect, compact }: { run: RunTrace; compact?: boolean; onInspect: (item: RankedItem) => void }) {
  const successful = run.results.filter(r => !['failed', 'unavailable', 'unsupported', 'error'].includes(r.status));
  const structure = successful.filter(r => r.kind === 'structure' || r.before || r.exact);
  const predictions = successful.filter(r => r.kind === 'prediction' || r.prediction !== undefined);
  const retrieval = successful.filter(r => r.ranked_items !== undefined);
  const workflow = run.request.level === 'workflow' && run.operation === 'search';
  const busy = ['queued', 'running'].includes(run.status);
  if (busy && !successful.length) return <div className="working-state" role="status"><span className="spinner" /><h3>{run.status === 'queued' ? 'Your experiment is queued.' : 'Computing your experiment.'}</h3><p>{run.progress?.phase ? humanize(run.progress.phase) : 'Preparing the selected data and recipes.'}</p><p className="small">Results will appear with their inputs, timing, and provenance.</p></div>;
  if (run.status === 'cancelled' && !successful.length) return <EmptyState title="Experiment cancelled" body="Your inputs are preserved. Adjust the configuration or run the experiment again." />;
  return <div className="result-content">
    <OriginNotice value={run} />
    {!workflow && Boolean(run.outcome?.title) && <div className="result-outcome"><span className="eyebrow">Observed outcome</span><h2>{stringValue(run.outcome?.title)}</h2>{Boolean(run.outcome?.summary) && <p>{stringValue(run.outcome?.summary)}</p>}</div>}
    {workflow && <WorkflowResults key={run.id} run={run} renderRanking={result => <RankingCard result={result} catalog={false} exploration={run.request.evaluation_mode === 'exploration'} onInspect={onInspect} />} />}
    {workflow && run.selection && <Details title="Why these methods? Selection and cost evidence"><SelectionPlan run={run} /></Details>}
    {structure.length > 0 && <StructureResults results={structure} compact={compact} />}
    {predictions.length > 0 && <PredictionResults key={run.id} results={predictions} exploration={run.request.evaluation_mode === 'exploration'} />}
    {!workflow && retrieval.length > 0 && <div className={`ranking-grid ${retrieval.length === 1 ? 'single' : ''}`}>{retrieval.map((r, i) => <RankingCard key={`${r.recipe_id}-${r.level}-${i}`} result={r} catalog={run.task_family === 'record_retrieval' || (!run.task_family && run.operation === 'search' && r.level === 'row')} exploration={run.request.evaluation_mode === 'exploration'} onInspect={onInspect} />)}</div>}
    {!workflow && run.selection && <Details title="Method selection and settings"><SelectionPlan run={run} /></Details>}
    {run.warnings?.map((warning, i) => <div className="notice" key={i}><Icon name="info" size={17} /><span>{warning}</span></div>)}
    {run.errors?.map((error, i) => <div className="notice warning" key={i}><Icon name="warning" size={17} /><span>{error.recipe_id && <strong>{error.recipe_id}: </strong>}{error.message}</span></div>)}
    {!successful.length && !run.errors?.length && <EmptyState title="No completed results" body="Inspect the run record for its execution state and available evidence." />}
  </div>;
}
export function EvidenceView({ run }: { run: RunTrace }) {
  const [copyState, setCopyState] = useState<'idle' | 'copied' | 'failed'>('idle');
  const copy = async () => { try { await navigator.clipboard.writeText(JSON.stringify(run, null, 2)); setCopyState('copied'); } catch { setCopyState('failed'); } };
  return <div className="evidence-view"><div className="evidence-meta"><Badge tone={run.status === 'completed' ? 'good' : 'neutral'}>{humanize(run.status)}</Badge><Badge>{isStaticDemo ? 'Precomputed result' : run.execution === 'cached' ? 'Matching cached run' : 'Computed run'}</Badge><code>{run.id}</code></div><div className="evidence-actions"><a className="button secondary" href={resourceUrl(`/api/runs/${encodeURIComponent(run.id)}/export`)} download><Icon name="download" size={17} />Export trace</a><button className="button subtle" onClick={copy}><Icon name={copyState === 'copied' ? 'check' : 'copy'} size={17} />{copyState === 'copied' ? 'Copied' : 'Copy JSON'}</button></div>{copyState === 'failed' && <p className="notice warning" role="status">Clipboard access is unavailable. Use Export trace to save the same JSON.</p>}<p className="small">{isStaticDemo ? 'This is published evidence from an earlier computation. Timings and cache states describe that original execution. Public copies redact local paths and process IDs; the publication manifest records those changes and checksums. Recompute locally with the recorded prerequisites.' : 'This is the saved run’s evidence. Editing controls does not change this record. Replay recomputes its original request after verifying artifact identities.'}</p>
    <Details title="Execution and timing" open><KeyValues value={{ execution: run.execution, status: run.status, created_at: run.created_at, total_time: timeLabel(run.timings?.total_ms), cached_from: run.cached_from, replay_of: run.replay_of }} />{run.timings?.phases && <KeyValues value={run.timings.phases} />}</Details>
    <Details title="Actual model-visible inputs and coverage" open><InputEvidence run={run} /></Details>
    <Details title="Candidate scope, labels, and metrics"><JsonBlock value={{ requested_scope: run.request.candidate_scope, result_metrics: run.results.map(r => ({ recipe: r.recipe_id, level: r.level, candidate_count: r.candidate_count, metrics: r.metrics })), evaluation_evidence: run.evidence }} /></Details>
    <Details title="Selection policy and its evidence"><JsonBlock value={run.selection} /></Details>
    <Details title="Transformations and task evidence"><JsonBlock value={run.evidence} /></Details>
    <Details title="Code, data, and model provenance"><JsonBlock value={run.provenance} /></Details>
    <Details title="Immutable request"><JsonBlock value={run.request} /></Details>
    <Details title="Complete run JSON"><JsonBlock value={run} /></Details>
  </div>;
}
