import { isObject } from './api';
import { Badge, Details, JsonBlock, KeyValues } from './components';
import { originEvidence, originLabel } from './generation';

export function OriginBadge({ value }: { value: unknown }) {
  const { origin } = originEvidence(value);
  return origin ? <Badge tone={origin.startsWith('synthetic') ? 'purple' : 'neutral'}>{originLabel(origin)}</Badge> : null;
}
export function OriginNotice({ value }: { value: unknown }) {
  const { origin, labelOrigin, lineage } = originEvidence(value);
  if (!origin?.startsWith('synthetic') && origin !== 'real_perturbed') return null;
  const spec = isObject(lineage.spec) ? lineage.spec : {};
  return <section className="origin-notice" aria-label="Data origin and assumptions"><div><OriginBadge value={value} />{labelOrigin && <Badge tone={labelOrigin === 'oracle' ? 'purple' : 'warning'}>{labelOrigin === 'oracle' ? 'Oracle labels' : 'Labels: ' + labelOrigin}</Badge>}</div><p>Results describe this constructed setting and its declared assumptions. They are kept separate from acquired or imported real-data evidence.</p>{Object.keys(lineage).length > 0 && <Details title="Generation lineage"><KeyValues value={{ template: spec.template_id, seed: spec.seed, entities: spec.entity_count, family_id: lineage.family_id, label_policy: lineage.label_policy ?? spec.label_policy, label_origin: labelOrigin }} /><JsonBlock value={lineage} /></Details>}</section>;
}
