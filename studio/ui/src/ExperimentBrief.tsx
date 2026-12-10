import type { RunTrace, Scenario } from './api';
import { Details } from './components';
import './guidance.css';

export function TermsGuide() {
  return <Details title="Tasks, representations, methods, workflows — what’s the difference?">
    <dl className="studio-terms">
      <div><dt>Task</dt><dd>The job: find a table, match records, or predict a number.</dd></div>
      <div><dt>Representation</dt><dd>The form of the data a method uses: a table, column, row, or value encoded as features or vectors.</dd></div>
      <div><dt>Method</dt><dd>The model or baseline and its input settings. Saved traces call this a “recipe.” It includes more than a model name.</dd></div>
      <div><dt>Workflow</dt><dd>Connected tasks: one task’s output becomes another’s input or search scope. Comparing models side by side is a different operation.</dd></div>
    </dl>
  </Details>;
}

export default function ExperimentBrief({ run, scenario }: { run: RunTrace; scenario: Scenario }) {
  const workflow = run.operation === 'search' && run.request.level === 'workflow';
  const structure = run.operation === 'compare';
  const prediction = run.operation === 'predict';
  const dataSearch = run.operation === 'search' && run.request.level !== 'row';
  const edited = Object.keys(run.request.feature_overrides ?? {}).length > 0;
  const exploration = run.request.evaluation_mode === 'exploration';
  const goal = dataSearch ? run.request.query : structure
    ? 'Would a change to the table break the facts your application relies on?'
    : prediction ? `How well can known attributes predict ${String(scenario.metadata?.target_column ?? 'the target value')}?`
    : exploration ? 'Which records are useful for this goal?' : 'Which record in another source describes the same entity?';
  const payoff = workflow ? 'See where a question succeeds or fails as it moves from a whole table to its columns and values.'
    : structure ? 'Test whether a method notices broken relationships, even when the individual values stay the same.'
    : prediction ? 'Compare prediction errors before choosing a pipeline for your numeric task.'
    : dataSearch ? 'Compare methods for finding the sources this question needs.'
    : 'Compare methods on the same source record, then check what their high scores actually mean.';
  const action = workflow ? 'Select each task in the map below to inspect its ranking. Then open a result to check the source.'
    : structure ? 'Read the before/after count, inspect the changed rows, then compare the methods’ margins.'
    : prediction ? edited ? 'Compare the recorded predictions for the edited input. Its true outcome is unknown.' : 'Compare predictions, reveal the observed value, then check errors across held-out records.'
    : dataSearch ? 'Open a ranked item to inspect its source. An annotated retrieval target covers only part of the question.'
    : exploration ? 'Open a ranked candidate and inspect whether it meets your criteria. Quality is not evaluated.' : 'Open a ranked candidate. Distinguish an annotated match from an unannotated pair.';
  return <section className="experiment-brief" aria-label="Experiment goal">
    <span className="eyebrow">{workflow ? 'Connected tasks · multiple representation levels' : structure ? 'Structural test · table representations' : prediction ? 'One prediction task · alternative pipelines' : 'One retrieval task · alternative methods'}</span>
    <h3>{goal}</h3><p>{payoff}</p><p className="brief-action"><strong>Try this:</strong> {action}</p>
  </section>;
}
