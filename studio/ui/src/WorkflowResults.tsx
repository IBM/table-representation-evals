import { useState, type ReactNode } from 'react';
import type { Result, RunTrace } from './api';
import { completedRanking, rankingCheck, WORKFLOW_STAGES, workflowScope } from './workflow';
import './workflow.css';

export default function WorkflowResults({ run, renderRanking }: { run: RunTrace; renderRanking: (result: Result) => ReactNode }) {
  const [active, setActive] = useState<string>('table');
  const selected = WORKFLOW_STAGES.find(stage => stage.level === active)!;
  const results = run.results.filter(result => result.level === active);
  return <section className="workflow-results" aria-label="Linked retrieval workflow">
    <div className="workflow-intro"><span className="eyebrow">One question · three connected tasks</span><h3>Follow the data through the workflow</h3></div>
    <div className="workflow-map" aria-label="Table discovery feeds column search and value search">
      {WORKFLOW_STAGES.map(stage => {
        const recorded = run.results.filter(result => result.level === stage.level);
        const completed = recorded.filter(completedRanking);
        const names = [...new Set(recorded.map(result => result.label))];
        return <button key={stage.level} className={`workflow-node workflow-${stage.level} ${active === stage.level ? 'active' : ''}`} aria-pressed={active === stage.level} aria-controls="workflow-ranking" onClick={() => setActive(stage.level)}>
          <span className="eyebrow">{stage.representation}</span><strong>{stage.title}</strong><span>{names.join(' / ') || 'No method result recorded'}</span>
          <small>{completed.length === 1 ? `Top result: ${completed[0].ranked_items?.[0]?.label ?? 'No candidates returned'}` : `${completed.length} completed rankings`}</small>
          {completed.length === 1 && <small>{rankingCheck(completed[0], run.request.evaluation_mode === 'exploration')}</small>}
          <span className="workflow-action">{active === stage.level ? 'Viewing this task ↓' : 'Inspect this task →'}</span>
        </button>;
      })}
      <div className="workflow-connection" aria-label="Selected table feeds both searches"><svg viewBox="0 0 70 300" aria-hidden="true"><path d="M0 150 H25 V75 H62 M25 150 V225 H62 M54 67 L62 75 L54 83 M54 217 L62 225 L54 233" fill="none" stroke="currentColor" strokeWidth="2" /></svg></div>
    </div>
    <p className="workflow-scope">{workflowScope(run)} <strong>Column and value searches are independent within that table.</strong></p>
    <section id="workflow-ranking" className="workflow-ranking" aria-label={`${selected.title} results`}>
      <h4>{selected.title}</h4><p>{selected.purpose} Select a ranked item to inspect its source.</p>
      <div className={`ranking-grid ${results.length === 1 ? 'single' : ''}`}>{results.map((result, index) => <div key={`${result.recipe_id}-${index}`}><p className="workflow-check">{rankingCheck(result, run.request.evaluation_mode === 'exploration')}</p>{completedRanking(result) ? renderRanking(result) : <p className="notice warning">{result.label}: {result.status}. Inspect the run errors for details.</p>}</div>)}</div>
      {!results.length && <p className="notice">This task has no recorded result. It may not have run; inspect the execution evidence.</p>}
    </section>
    <p className="workflow-takeaway"><strong>What this establishes:</strong> a linked retrieval workflow with inspectable intermediate results. Partial annotations score individual tasks; they do not certify an answer to the full question. Check the original records to connect the retrieved facts.</p>
  </section>;
}
