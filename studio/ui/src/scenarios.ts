import type { IconName } from './Icon';
import type { Level, Operation, RunRequest, ScenarioSummary, TaskFamily } from './api';

const PRESENTATIONS: Record<TaskFamily, { icon: IconName; concept: string; limit: string; firstStep: string; observation: string }> = {
  analytics: {
    icon: 'table',
    concept: 'An embedding turns a table or part of it into numbers. Similar descriptions can help us find relevant data, but that does not guarantee that relationships between values are preserved.',
    limit: 'Reordering whole records preserves this relation. Moving one column’s values can change the facts. One unchanged query answer does not prove equal tables.',
    firstStep: 'Use an example question to find relevant data.',
    observation: 'Can we find the table, attributes, and values needed for this question?',
  },
  record_retrieval: {
    icon: 'link',
    concept: 'A ranked list tells us which records to inspect first. Different descriptions can name one entity, while very similar descriptions can name different entities.',
    limit: 'Similarity is not a probability of identity. Annotated matches, annotated nonmatches, and unannotated pairs are different states.',
    firstStep: 'Choose a source record and look for its counterpart.',
    observation: 'Does a high similarity score retrieve an annotated identity match?',
  },
  regression: {
    icon: 'chart',
    concept: 'A predictor uses known attributes to estimate a target. A representation good at finding similar records may discard information that matters for numeric prediction.',
    limit: 'One accurate example does not establish overall accuracy. An edited record has no observed target. Native prediction quality is a property of the full pipeline.',
    firstStep: 'Predict a held-out record’s target before revealing it.',
    observation: 'Does a good prediction here also hold across the evaluation split?',
  },
};

export const LEVEL_LABELS: Record<Level, string> = {
  table: 'Tables · find a dataset',
  column: 'Columns · find an attribute',
  cell: 'Values · ground a phrase',
  row: 'Rows · find a record',
  workflow: 'Linked tasks · table → columns and values',
};

export const OPERATION_LABELS: Record<Operation, string> = { search: 'Find data', compare: 'Challenge', predict: 'Predict' };

export function taskFamily(descriptor?: ScenarioSummary, request?: Partial<RunRequest>): TaskFamily {
  if (descriptor?.renderer && Object.hasOwn(PRESENTATIONS, descriptor.renderer)) return descriptor.renderer;
  if (descriptor?.task_family && Object.hasOwn(PRESENTATIONS, descriptor.task_family)) return descriptor.task_family;
  // Older saved traces contain operation and level, but no registry descriptor.
  const operation = request?.operation ?? descriptor?.default_request?.operation ?? descriptor?.operations?.[0];
  const level = request?.level ?? descriptor?.default_request?.level ?? descriptor?.levels?.[0];
  return operation === 'predict' ? 'regression' : level === 'row' ? 'record_retrieval' : 'analytics';
}

export function baseRequest(id: string, descriptor?: ScenarioSummary): RunRequest {
  return {
    evaluation_mode: 'annotated', operation: descriptor?.operations?.[0] ?? 'search', recipe_ids: [], query: '', phrase: null,
    level: descriptor?.levels?.[0] ?? 'table', table_id: null, record_id: null, example_id: null,
    k: 5, transformation: 'none', column_id: null, seed: 19, candidate_scope: 'all', serialization: 'headers',
    feature_overrides: {}, witness: null, policy: 'fixed', budget_ms: null,
    ...descriptor?.default_request, scenario_id: id,
  };
}

export function scenarioPresentation(descriptor?: ScenarioSummary, request?: Partial<RunRequest>) {
  const family = taskFamily(descriptor, request);
  const presentation = PRESENTATIONS[family];
  if (family === 'record_retrieval' && request?.evaluation_mode === 'exploration') {
    return {
      ...presentation,
      family,
      title: 'Explore record candidates',
      question: 'Which candidate records are useful for your goal?',
      primer: descriptor?.primer_url?.split('#')[1],
      concept: 'A ranked list suggests records to inspect. Whether a candidate is useful depends on your goal and the criteria you apply to it.',
      limit: 'Similarity scores do not establish relevance to your goal. Quality is not evaluated in this exploration; collect suitable judgments before comparing retrieval quality.',
      firstStep: 'Choose a source record and inspect candidate relevance.',
      observation: 'Which candidates fit your criteria, and what evidence is still missing?',
      guide: [
        { title: 'Define a useful candidate', body: 'Choose a source record and describe what would make another record useful for your goal.' },
        { title: 'Inspect the candidate scope', body: 'Review the source restriction and ranked records. Check that the candidate pool fits the comparison you need.' },
        { title: 'Collect relevant judgments', body: 'Inspect candidates against your criteria and record their relevance. This exploration withholds correctness labels and quality metrics.' },
      ],
    };
  }
  return {
    ...presentation,
    family,
    title: descriptor?.title ?? 'Saved experiment',
    question: descriptor?.question ?? 'What does this experiment tell us?',
    primer: descriptor?.primer_url?.split('#')[1],
    guide: descriptor?.guide?.length ? descriptor.guide : [{ title: 'Inspect the evidence', body: 'Review the task, available inputs, and saved result before choosing a new comparison.' }],
    firstStep: request?.operation === 'compare' ? 'Reorder rows, then move values within one column.' : presentation.firstStep,
    observation: request?.operation === 'compare' ? 'Did the facts change even though each column kept the same values?' : presentation.observation,
  };
}
