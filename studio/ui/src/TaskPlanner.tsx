import { useEffect, useRef, useState } from 'react';
import { api, humanize, type Recipe, type RunRequest, type ScenarioSummary } from './api';
import { Badge, Details, EmptyState, JsonBlock } from './components';
import Icon from './Icon';
import './planner.css';
import RecordImporter from './RecordImporter';
import NumericImporter from './NumericImporter';
import ControlledExample from './ControlledExample';
import { OriginBadge, OriginNotice } from './DataOrigin';
import { originLabel } from './generation';
import { catalogReadiness, initialPlan, PLAN_STEPS, planCanLaunch, scenarioSlug, type PlanDraft, type PlanPreview, type PlanRequest, type UseCase } from './planning';

function message(error: unknown) { return error instanceof Error ? error.message : 'The request could not be completed.'; }

export default function TaskPlanner({ scenarios, recipes, availabilityLoading, availabilityError, onOpenBenchmark, onLaunch, onScenarioCreated }: {
  scenarios: ScenarioSummary[]; recipes: Recipe[]; availabilityLoading: boolean; availabilityError: string; onOpenBenchmark: () => void;
  onLaunch: (request: RunRequest) => Promise<void>; onScenarioCreated: () => Promise<void>;
}) {
  const [useCases, setUseCases] = useState<UseCase[]>([]);
  const [drafts, setDrafts] = useState<PlanDraft[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState('');
  const [reload, setReload] = useState(0);
  const [building, setBuilding] = useState(false);
  const [importing, setImporting] = useState(false);
  const [numericImporting, setNumericImporting] = useState(false);
  const [generating, setGenerating] = useState(false);
  const [step, setStep] = useState(0);
  const [plan, setPlan] = useState<PlanRequest>(() => initialPlan());
  const [draftId, setDraftId] = useState<string>();
  const [title, setTitle] = useState('');
  const [preview, setPreview] = useState<PlanPreview | null>(null);
  const [previewSignature, setPreviewSignature] = useState('');
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewRetry, setPreviewRetry] = useState(0);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [working, setWorking] = useState(false);
  const [scenarioTitle, setScenarioTitle] = useState('');
  const [scenarioId, setScenarioId] = useState('');
  const [created, setCreated] = useState<{ request: RunRequest; signature: string } | null>(null);
  const heading = useRef<HTMLHeadingElement>(null);
  const signature = JSON.stringify(plan);
  const latestSignature = useRef(signature);
  latestSignature.current = signature;
  const selected = useCases.find(item => item.id === plan.goal.intent_id);
  const currentPreview = previewSignature === signature ? preview : null;
  const launchable = planCanLaunch(preview, previewSignature, signature);
  const compatible = preview?.request.goal.intent_id === plan.goal.intent_id && preview.request.inputs.data_source === plan.inputs.data_source ? preview.compatible_datasets : [];

  useEffect(() => {
    let active = true;
    setLoading(true); setLoadError('');
    Promise.all([api<{ use_cases: UseCase[] }>('/use-cases'), api<{ drafts: PlanDraft[] }>('/plans/drafts')])
      .then(([catalog, saved]) => { if (active) { setUseCases(catalog.use_cases); setDrafts(saved.drafts); } })
      .catch(error => { if (active) setLoadError(message(error)); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [reload]);

  useEffect(() => {
    if (!building) return;
    const controller = new AbortController();
    setPreviewLoading(true); setError('');
    const timer = window.setTimeout(() => {
      api<PlanPreview>('/plans/preview', { method: 'POST', body: signature, signal: controller.signal })
        .then(value => { if (!controller.signal.aborted) { setPreview(value); setPreviewSignature(signature); } })
        .catch(error => { if (!controller.signal.aborted) setError(message(error)); })
        .finally(() => { if (!controller.signal.aborted) setPreviewLoading(false); });
    }, 250);
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [signature, building, previewRetry]);

  function begin(useCase?: UseCase) {
    setPlan(initialPlan(useCase)); setDraftId(undefined); setTitle(useCase?.title ?? '');
    setPreview(null); setPreviewSignature(''); setNotice(''); setError(''); setCreated(null);
    setScenarioTitle(''); setScenarioId(''); setStep(0); setBuilding(true);
  }
  function update<T extends keyof PlanRequest>(section: T, changes: Partial<PlanRequest[T]>) {
    setPlan(previous => ({ ...previous, [section]: { ...(previous[section] as object), ...changes } }));
    setNotice('');
  }
  function chooseGoal(id: string) {
    const choice = useCases.find(item => item.id === id);
    setPlan(previous => ({ ...previous, goal: { ...previous.goal, intent_id: id || null }, inputs: { ...previous.inputs, dataset_id: null, source_count: choice?.level === 'row' && choice.operation === 'search' ? 2 : 1 } }));
    if (!title) setTitle(choice?.title ?? '');
  }
  function move(index: number) { setStep(index); requestAnimationFrame(() => heading.current?.focus()); }
  async function saveDraft() {
    setWorking(true); setError('');
    try {
      const saved = await api<PlanDraft>('/plans/drafts', { method: 'POST', body: JSON.stringify({ id: draftId, title: title.trim() || selected?.title || 'Untitled use case', plan }) });
      setDraftId(saved.id); setTitle(previous => previous === title ? saved.title : previous); setDrafts(previous => [saved, ...previous.filter(item => item.id !== saved.id)]);
      setNotice(latestSignature.current === signature ? 'Draft saved in this local workspace. You can resume it from the use-case catalog.' : 'The earlier version was saved. Save again to include your latest changes.');
    } catch (error) { setError(message(error)); }
    finally { setWorking(false); }
  }
  function resume(draft: PlanDraft) {
    setPlan(draft.plan); setDraftId(draft.id); setTitle(draft.title); setPreview(null); setPreviewSignature('');
    setCreated(null); setNotice(''); setError(''); setScenarioTitle(''); setScenarioId(''); setStep(0); setBuilding(true);
  }
  async function removeDraft(id: string) {
    setWorking(true); setLoadError('');
    try { await api(`/plans/drafts/${encodeURIComponent(id)}`, { method: 'DELETE' }); setDrafts(previous => previous.filter(item => item.id !== id)); }
    catch (error) { setLoadError(message(error)); }
    finally { setWorking(false); }
  }
  async function launch() {
    if (!launchable || !currentPreview?.run_request) return;
    setWorking(true); setError('');
    try { await onLaunch(created?.signature === signature ? created.request : currentPreview.run_request); }
    catch (error) { setError(message(error)); }
    finally { setWorking(false); }
  }
  async function saveScenario() {
    if (!launchable || !scenarioTitle.trim()) return;
    setWorking(true); setError('');
    try {
      const value = await api<{ scenario: ScenarioSummary; plan: PlanPreview }>('/plans/scenarios', { method: 'POST', body: JSON.stringify({ id: scenarioId.trim() || scenarioSlug(scenarioTitle), title: scenarioTitle.trim(), description: plan.goal.description, plan }) });
      await onScenarioCreated();
      if (value.plan.run_request) setCreated({ request: { ...value.plan.run_request, scenario_id: value.scenario.id }, signature });
      setNotice(`Scenario “${value.scenario.title}” is saved with its reviewed task and dataset binding.`);
    } catch (error) { setError(message(error)); }
    finally { setWorking(false); }
  }
  function exportPlan() {
    if (!currentPreview) return;
    const url = URL.createObjectURL(new Blob([JSON.stringify({ title: title || selected?.title, ...currentPreview }, null, 2)], { type: 'application/json' }));
    const link = document.createElement('a'); link.href = url; link.download = `${scenarioSlug(title || selected?.title || 'evaluation-plan')}.json`; link.click(); URL.revokeObjectURL(url);
  }

  if (!building) return <section id="planner" tabIndex={-1} className="planner-home" aria-labelledby="planner-home-title">
    <div className="planner-intro"><div><span className="eyebrow">From a question to a useful experiment</span><h1 id="planner-home-title">What do you want to do<br className="wide-only" /> with your tables?</h1><p>Start with the outcome you need. Studio helps you choose a task, review the evidence, and compare suitable approaches.</p></div><button className="intro-primer" onClick={onOpenBenchmark}><span className="primer-icon"><Icon name="layers" size={25} /></span><span><strong>Build a benchmark</strong><small>Choose tasks and methods directly.</small></span><Icon name="chevron" size={17} /></button></div>
    <div className="catalog-heading"><div><span className="eyebrow">Start with a use case</span><h2>Choose a starting point</h2><p>The task, data, models, and evidence have separate readiness states.</p></div><button className="button secondary" onClick={() => begin()}><Icon name="spark" size={17} />Define a new use case</button></div>
    {loadError && <div className="notice warning" role="alert"><Icon name="warning" size={18} /><span>{loadError}</span><button className="text-button" onClick={() => setReload(value => value + 1)}>Retry</button></div>}
    {loading ? <div className="loading-data" role="status"><span className="spinner" />Loading use cases and saved plans…</div> : <div className="use-case-grid">{useCases.map(item => {
      const readiness = catalogReadiness(item, scenarios, recipes);
      if (availabilityLoading || availabilityError) { readiness.data = availabilityLoading ? 'Checking…' : 'Unavailable'; readiness.models = availabilityLoading ? 'Checking…' : 'Unavailable'; }
      return <article className="use-case-card" key={item.id} data-use-case={item.id}>
        <div className="use-case-card-title"><span className="use-case-icon"><Icon name={item.operation === 'predict' ? 'chart' : item.operation === 'compare' ? 'shuffle' : item.level === 'row' ? 'link' : 'table'} size={23} /></span><h3>{item.title}</h3></div>
        <p>{item.description}</p><dl className="readiness-grid">{Object.entries(readiness).map(([label, status]) => <div key={label}><dt>{humanize(label)}</dt><dd>{status}</dd></div>)}</dl>
        <div className="use-case-requirements"><strong>You’ll need</strong><span>{item.required_inputs.join(' · ')}</span></div>
        <button className="button subtle" onClick={() => begin(item)}>Build a plan<Icon name="chevron" size={16} /></button>{item.operation === 'search' && item.level === 'row' && <button className="button subtle generation-catalog-action" onClick={() => { begin(item); move(1); setGenerating(true); }}>Create a controlled example</button>}
      </article>;
    })}</div>}
    {!loading && !loadError && !useCases.length && <EmptyState title="No use-case templates are available" body="You can still open the benchmark workspace and inspect registered scenarios." />}
    {drafts.length > 0 && <section className="saved-plans" aria-labelledby="saved-plans-title"><div className="catalog-heading"><div><span className="eyebrow">Stored on this workspace</span><h2 id="saved-plans-title">Continue a saved plan</h2></div></div><div className="draft-list">{drafts.map(draft => <article key={draft.id}><div><h3>{draft.title}</h3><p>Updated {new Date(draft.updated_at).toLocaleString()}</p></div><div><button className="button subtle" onClick={() => resume(draft)}>Resume</button><button className="text-button" aria-label={`Delete draft ${draft.title}`} disabled={working} onClick={() => removeDraft(draft.id)}>Delete</button></div></article>)}</div></section>}
  </section>;

  return <section id="planner" tabIndex={-1} className="plan-builder" aria-labelledby="builder-title">
    <div className="builder-heading"><div><button className="text-button" onClick={() => setBuilding(false)}>← Use-case catalog</button><span className="eyebrow">An inspectable evaluation plan</span><h1 id="builder-title">{selected?.title ?? 'Define your use case'}</h1><p>Describe what matters. Review the task and evidence before running a comparison.</p></div><button className="button secondary" disabled={working} onClick={saveDraft}><Icon name="download" size={16} />{working ? 'Saving…' : 'Save draft'}</button></div>
    <nav className="plan-steps" aria-label="Evaluation plan steps">{PLAN_STEPS.map((name, index) => <button key={name} aria-current={step === index ? 'step' : undefined} className={step === index ? 'current' : index < step ? 'visited' : ''} onClick={() => move(index)}><span>{index + 1}</span>{name}</button>)}</nav>
    {error && <div className="notice warning" role="alert"><Icon name="warning" size={18} /><span>{error}</span></div>}
    {notice && <div className="notice" role="status"><Icon name="check" size={18} /><span>{notice}</span></div>}
    <div className="plan-body"><div className="plan-form"><h2 ref={heading} tabIndex={-1}>{step + 1}. {PLAN_STEPS[step]}</h2>
      {step === 0 && <>
        <p className="plan-step-intro">What result would help you make a decision? You do not need to choose a model.</p>
        <label className="field">Plan name<input value={title} maxLength={200} onChange={event => setTitle(event.target.value)} placeholder="A name you can return to" /></label>
        <label className="field">What do you want to achieve?<select value={plan.goal.intent_id ?? ''} onChange={event => chooseGoal(event.target.value)}><option value="">I need help choosing a task</option>{useCases.map(item => <option key={item.id} value={item.id}>{item.title}</option>)}</select></label>
        <label className="field">Describe your situation <span className="optional">optional</span><textarea rows={4} maxLength={4000} value={plan.goal.description} onChange={event => update('goal', { description: event.target.value })} placeholder="For example: I need to reconcile two supplier catalogs before a human reviews the candidates." /></label>
        <p className="field-hint">Your description is saved with the plan. The structured choices below make the task mapping explicit.</p>
        {selected?.operation === 'search' && selected.level === 'row' && <fieldset className="plan-options"><legend>What relationship should the records have?</legend>{([['same_entity', 'The same real entity', 'Two descriptions of the same product, person, or publication.'], ['similar', 'Similar records', 'Related content, even when the underlying entities differ.'], ['substitute', 'Suitable substitutes', 'Alternatives that satisfy a need; identity labels do not establish this.'], ['unsure', 'I’m not sure yet', 'Keep the ambiguity visible in the proposed plan.']] as const).map(([value, label, description]) => <label key={value}><input type="radio" name="record-relation" checked={plan.goal.record_relation === value} onChange={() => update('goal', { record_relation: value })} /><span><strong>{label}</strong><small>{description}</small></span></label>)}</fieldset>}
      </>}
      {step === 1 && <>
        <p className="plan-step-intro">Choose what this experiment will use. An example can explain the workflow before your own data is ready.</p>
        <fieldset className="plan-options"><legend>Available data</legend>{([['example', 'Use a prepared example', 'Explore an acquired dataset with recorded provenance.'], ['own', 'Use my own data', 'Bind a compatible dataset imported into this workspace.'], ['synthetic', 'Use a controlled example', 'Constructed records with declared oracle labels; separate from real-data evidence.'], ['none', 'I do not have data yet', 'Save the evaluation plan and its missing prerequisites.']] as const).filter(([value]) => value !== 'synthetic' || selected?.operation === 'search' && selected.level === 'row').map(([value, label, description]) => <label key={value}><input type="radio" name="data-source" checked={plan.inputs.data_source === value} onChange={() => update('inputs', { data_source: value, dataset_id: null })} /><span><strong>{label}</strong><small>{description}</small></span></label>)}</fieldset>
        {plan.inputs.data_source !== 'none' && <label className="field">Dataset<select value={plan.inputs.dataset_id ?? (currentPreview?.dataset?.id || '')} onChange={event => update('inputs', { dataset_id: event.target.value || null })}><option value="">{compatible.length ? 'Choose a compatible dataset' : previewLoading ? 'Checking compatible datasets…' : 'No compatible dataset is ready'}</option>{compatible.map(item => <option key={item.id} value={item.id}>{item.title} · {originLabel(item.origin)}</option>)}</select></label>}
        {plan.inputs.data_source === 'synthetic' && <div className="planner-import-action"><p className="notice">Constructed identity labels apply only to this template. They do not establish relevance for similarity or substitute goals.</p><button className="button secondary" onClick={() => setGenerating(true)}>Create a controlled example</button></div>}
        {plan.inputs.data_source === 'own' && <div className="planner-import-action">{!compatible.length && <p className="notice">No compatible imported dataset is registered yet. Save this plan or import a supported dataset.</p>}{selected?.operation === 'search' && selected.level === 'row' ? <button className="button secondary" onClick={() => setImporting(true)}><Icon name="download" size={16} />Import two record CSVs</button> : selected?.operation === 'predict' ? <button className="button secondary" onClick={() => setNumericImporting(true)}><Icon name="chart" size={16} />Import numeric prediction CSV</button> : <p className="field-hint">CSV import supports corresponding-record retrieval and numeric prediction. Other tasks need a compatible prepared dataset.</p>}</div>}
        <div className="plan-two-fields"><label className="field">Number of sources<input type="number" min={1} max={10} value={plan.inputs.source_count} onChange={event => update('inputs', { source_count: Math.min(10, Math.max(1, Math.floor(Number(event.target.value)))) })} /></label><label className="field">Language <span className="optional">optional</span><input value={plan.inputs.language ?? ''} maxLength={80} onChange={event => update('inputs', { language: event.target.value || null })} placeholder="For example, English" /></label></div>
        {selected?.operation === 'predict' && <label className="field">Target column <span className="optional">optional for an example</span><input value={plan.inputs.target_column ?? ''} maxLength={128} onChange={event => update('inputs', { target_column: event.target.value || null })} placeholder="The numeric value you want to predict" /></label>}
      </>}
      {step === 2 && <>
        <p className="plan-step-intro">What would count as a correct answer? Studio checks the bound dataset’s annotations before reporting quality.</p>
        <label className="field">Available correctness labels<select value={plan.truth.labels} onChange={event => update('truth', { labels: event.target.value as PlanRequest['truth']['labels'] })}><option value="unknown">I’m not sure</option><option value="none">No labels yet</option><option value="partial">Some judged examples</option><option value="complete">A fully labeled evaluation set</option></select></label>
        <label className="field">Define a correct result <span className="optional">optional</span><textarea rows={4} maxLength={4000} value={plan.truth.definition} onChange={event => update('truth', { definition: event.target.value })} placeholder="For example: the same product and variant, judged by a reviewer." /></label>
        <div className="plan-callout"><Icon name="info" size={20} /><div><strong>Exploration is useful before evaluation.</strong><p>Without suitable labels you can inspect results and collect judgments. A nearest neighbor is not a proven match, and selecting “fully labeled” does not create evidence.</p></div></div>
        {selected?.operation === 'compare' && <p className="field-hint">Controlled structural comparisons can use an exact relationship check. That witness answers a specific question about the transformation.</p>}
      </>}
      {step === 3 && <>
        <p className="plan-step-intro">Set practical limits so the plan can explain which comparisons are feasible.</p>
        <div className="plan-two-fields"><label className="field">Available hardware<select value={plan.constraints.hardware} onChange={event => update('constraints', { hardware: event.target.value as PlanRequest['constraints']['hardware'] })}><option value="cpu">CPU</option><option value="gpu">GPU</option><option value="unknown">I’m not sure</option></select></label><label className="field">Preparation budget<select value={plan.constraints.preparation} onChange={event => update('constraints', { preparation: event.target.value as PlanRequest['constraints']['preparation'] })}><option value="minimal">Minimal setup</option><option value="available">Time for preparation or training</option></select></label></div>
        <label className="field">Query latency budget <span className="optional">milliseconds, optional</span><input type="number" min={1} max={600000} value={plan.constraints.budget_ms ?? ''} onChange={event => update('constraints', { budget_ms: event.target.value ? Math.min(600000, Math.max(1, Number(event.target.value))) : null })} placeholder="No budget constraint" /></label>
        <label className="plan-checkbox"><input type="checkbox" checked={plan.constraints.offline} onChange={event => update('constraints', { offline: event.target.checked })} /><span>Execution must work offline<small>Data and model artifacts must already be available locally.</small></span></label>
        <p className="field-hint">These are requirements to evaluate. They do not turn unmeasured latency or unavailable hardware into a performance guarantee.</p>
      </>}
      {step === 4 && <>
        {previewLoading || !currentPreview ? <div className="loading-data" role="status"><span className="spinner" />{error ? 'Update the plan or retry the preview.' : 'Checking the task, data, and available evidence…'}{error && <button className="text-button" onClick={() => setPreviewRetry(value => value + 1)}>Retry preview</button>}</div> : <>
          <div className="plan-review-heading"><Badge tone={launchable ? 'good' : 'warning'}>{launchable ? currentPreview.evaluation.can_score ? 'Ready for evaluation' : 'Exploration' : currentPreview.status === 'ready' ? 'Setup needed' : humanize(currentPreview.status)}</Badge><span className="small">Review the assumptions before opening an experiment.</span></div>
          <div className="plan-summary-grid"><article><span className="eyebrow">Proposed task</span><h3>{currentPreview.task?.title ?? 'Task not yet determined'}</h3><p>{currentPreview.task ? `${humanize(currentPreview.task.operation)} · ${humanize(currentPreview.task.level)}` : 'Choose a goal or clarify the intended result.'}</p></article><article><span className="eyebrow">Bound dataset</span><h3>{currentPreview.dataset?.title ?? 'Data still needed'}</h3><OriginBadge value={currentPreview.dataset} /><p>{currentPreview.dataset ? `${currentPreview.dataset.counts.records.toLocaleString()} records · ${humanize(currentPreview.dataset.data_status)}` : 'This plan can be saved before data is available.'}</p></article></div>
          <OriginNotice value={currentPreview.dataset} />
          {!currentPreview.evaluation.can_score && <div className="plan-callout exploration-callout"><Icon name="info" size={20} /><div><strong>Explore results; quality is not established.</strong><p>{currentPreview.evaluation.label_policy}</p><p>The experiment will withhold annotations and quality metrics that do not support this goal.</p></div></div>}
          {currentPreview.evaluation.evidence_scope === 'example' && <p className="notice">Evidence belongs to the prepared example. It does not establish the best approach for your own workload.</p>}
          <div className="plan-review-section"><h3>{currentPreview.recommendation.tier === 'starter' ? 'Suitable starting comparisons' : 'More evidence is needed'}</h3><p>{currentPreview.recommendation.reason}</p><div className="plan-recipes">{currentPreview.recommendation.recipes.map(recipe => <article key={recipe.id}><div><strong>{recipe.label}</strong><span>{recipe.role === 'baseline' ? 'Baseline' : 'Candidate'}</span></div><Badge tone={recipe.available ? 'good' : 'warning'}>{recipe.available ? 'Available' : 'Setup needed'}</Badge>{recipe.reason && <p>{recipe.reason}</p>}</article>)}</div></div>
          <div className="plan-review-section"><h3>{currentPreview.evaluation.can_score ? 'Evaluation measures' : 'Measurements to prepare'}</h3>{currentPreview.evaluation.metrics.length ? <ul className="metric-plan-list">{currentPreview.evaluation.metrics.map(metric => <li key={metric.id}><strong>{metric.title}</strong><span>{metric.direction === 'lower' ? 'Lower is better' : 'Higher is better'}{metric.unit ? ` · ${metric.unit}` : ''}</span><p>{metric.requirement}</p></li>)}</ul> : <p>Choose a task and correctness definition before selecting a metric.</p>}<p className="field-hint">{currentPreview.evaluation.split_policy}</p></div>
          {currentPreview.questions.length > 0 && <div className="plan-review-section plan-gaps"><h3>Questions to resolve</h3><ul>{currentPreview.questions.map((value, index) => <li key={index}>{value}</li>)}</ul></div>}
          {currentPreview.missing_evidence.length > 0 && <div className="plan-review-section plan-gaps"><h3>What is still missing</h3><ul>{currentPreview.missing_evidence.map((value, index) => <li key={index}>{value}</li>)}</ul></div>}
          <Details title="Assumptions and evidence scope" open><ul className="plan-assumptions">{currentPreview.assumptions.map((value, index) => <li key={index}>{value}</li>)}</ul><p>{currentPreview.evaluation.label_policy}</p><p className="small">Verified annotation count: {currentPreview.evaluation.annotation_count.toLocaleString()} · Evidence scope: {humanize(currentPreview.evaluation.evidence_scope)}</p></Details>
          <Details title="Complete plan specification"><JsonBlock value={currentPreview} /></Details>
          <div className="plan-launch"><button className="button primary" disabled={!launchable || working} onClick={launch}><Icon name="play" size={17} />{currentPreview.evaluation.can_score ? 'Open evaluation workspace' : 'Open exploration workspace'}</button><button className="button subtle" onClick={exportPlan}><Icon name="download" size={16} />Export plan</button><p>Opening the workspace applies this configuration. You choose the case and start the run there.</p></div>
          {launchable && <details className="save-scenario"><summary>Save this as a reusable scenario</summary><p>A scenario reuses this task and dataset. It adds no executable code.</p><label className="field">Scenario name<input value={scenarioTitle} maxLength={200} onChange={event => setScenarioTitle(event.target.value)} placeholder="A clear title for this use case" /></label><label className="field">Scenario identifier<input value={scenarioId || scenarioSlug(scenarioTitle)} maxLength={128} pattern="[a-z0-9][a-z0-9._-]*" onChange={event => setScenarioId(event.target.value)} /></label><button className="button secondary" disabled={working || !scenarioTitle.trim() || created?.signature === signature} onClick={saveScenario}>{created?.signature === signature ? 'Scenario saved' : 'Save scenario'}</button></details>}
        </>}
      </>}
      <div className="plan-navigation"><button className="button subtle" disabled={step === 0} onClick={() => move(step - 1)}>Back</button>{step < 4 && <button className="button primary" onClick={() => move(step + 1)}>{step === 3 ? 'Review plan' : 'Continue'}<Icon name="chevron" size={16} /></button>}</div>
    </div><aside className="plan-aside"><span className="eyebrow">Your starting point</span><h3>{selected?.title ?? 'A new use case'}</h3><p>{selected?.description ?? 'Choose a goal and describe the outcome you need. Unresolved choices stay visible in the review.'}</p>{selected && <><h4>Expected inputs</h4><ul>{selected.required_inputs.map(value => <li key={value}>{value}</li>)}</ul><h4>Correctness evidence</h4><p>{selected.label_requirement}</p>{selected.limitations.map((value, index) => <p className="plan-limit" key={index}>{value}</p>)}</>}<button className="text-button" onClick={onOpenBenchmark}>Open the benchmark workspace</button></aside></div>
    {generating && <ControlledExample destination="plan" onClose={() => setGenerating(false)} onCreated={async result => { await onScenarioCreated(); update('inputs', { data_source: 'synthetic', dataset_id: result.dataset_id, source_count: 2 }); setGenerating(false); setNotice('Constructed example is bound to this plan. Review the oracle assumptions and your correctness goal before launching.'); }} />}
    {numericImporting && <NumericImporter destination="plan" onClose={() => setNumericImporting(false)} onImported={async result => { await onScenarioCreated(); update('inputs', { data_source: 'own', dataset_id: result.dataset_id, source_count: 1 }); setNumericImporting(false); setNotice('Imported numeric data is bound to this plan. Fit a dataset-specific pipeline, then review the plan before launching.'); }} />}
    {importing && <RecordImporter destination="plan" onClose={() => setImporting(false)} onImported={async result => { await onScenarioCreated(); update('inputs', { data_source: 'own', dataset_id: result.dataset_id, source_count: 2 }); setImporting(false); setNotice('Imported dataset is bound to this plan. Review its correctness evidence before launching.'); }} />}
  </section>;
}
