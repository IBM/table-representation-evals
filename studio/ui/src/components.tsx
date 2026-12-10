import { useEffect, useRef, useId, type ReactNode } from 'react';
import Icon from './Icon';
import { humanize, isObject, stringValue, type DataTable, type JsonObject } from './api';

export function Logo() { return <span className="brand"><span className="brand-mark" aria-hidden="true">{Array.from({ length: 9 }, (_, i) => <i key={i} />)}</span><span>TEmBed <strong>Studio</strong></span></span>; }
export function Badge({ children, tone = 'neutral' }: { children: ReactNode; tone?: 'neutral' | 'good' | 'warning' | 'purple' }) { return <span className={`badge ${tone}`}>{children}</span>; }
export function EmptyState({ title, body, icon = 'inspect' }: { title: string; body: string; icon?: 'inspect' | 'search' | 'chart' | 'warning' }) { return <div className="empty-state"><span className="empty-icon"><Icon name={icon} size={28} /></span><h3>{title}</h3><p>{body}</p></div>; }
export function TableView({ table, caption, selectedId, onSelect, maxRows = 8, compareWith }: { table: DataTable; caption?: string; selectedId?: string; onSelect?: (id: string) => void; maxRows?: number; compareWith?: DataTable }) {
  const count = table.row_count ?? table.rows.length;
  const label = caption ?? table.name ?? 'Data preview';
  const captionId = useId();
  return <div className="table-frame"><div className="table-caption" id={captionId}><span>{label}</span><span>{Math.min(table.rows.length, maxRows).toLocaleString()} shown of {count.toLocaleString()}</span></div><div className="data-table-wrap" role="region" aria-labelledby={captionId} tabIndex={0}><table className="data-table"><caption className="sr-only">{label}</caption><thead><tr>{onSelect && <th scope="col" className="select-column">Select</th>}{table.columns.map(c => <th key={c.id} scope="col"><span>{c.name}</span>{c.type && <small>{c.type}</small>}</th>)}</tr></thead><tbody>{table.rows.slice(0, maxRows).map(row => <tr key={row.id} className={selectedId === row.id ? 'selected-row' : undefined}>{onSelect && <td><button className="table-select" aria-label={`Select record ${row.id}`} aria-pressed={selectedId === row.id} onClick={() => onSelect(row.id)}><Icon name={selectedId === row.id ? 'check' : 'inspect'} size={15} /></button></td>}{table.columns.map(c => { const original = compareWith?.rows.find(r => r.id === row.id); const changed = original && JSON.stringify(original.values[c.id]) !== JSON.stringify(row.values[c.id]); return <td key={c.id} className={changed ? 'changed-cell' : undefined} title={stringValue(row.values[c.id])}>{changed && <span className="sr-only">Changed from {stringValue(original.values[c.id])} to </span>}{stringValue(row.values[c.id])}</td>; })}</tr>)}</tbody></table>{table.rows.length === 0 && <p className="table-empty">No records in this preview.</p>}</div></div>;
}
export function KeyValues({ value, limit = 12, showMissing = false }: { value: JsonObject; limit?: number; showMissing?: boolean }) {
  return <dl className="key-values">{Object.entries(value).filter(([, v]) => showMissing || (v !== null && v !== undefined)).slice(0, limit).map(([key, v]) => <div key={key}><dt>{humanize(key)}</dt><dd>{v === null || v === undefined || v === '' ? <span className="missing-value">Not provided</span> : typeof v === 'object' ? <code>{JSON.stringify(v)}</code> : stringValue(v)}</dd></div>)}</dl>;
}
export function JsonBlock({ value }: { value: unknown }) { return <pre className="json-block">{JSON.stringify(value, null, 2)}</pre>; }
export function Dialog({ open, onClose, title, subtitle, children, wide = false, type = 'drawer' }: { open: boolean; onClose: () => void; title: string; subtitle?: string; children: ReactNode; wide?: boolean; type?: 'drawer' | 'modal' }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = ref.current;
    if (!open || !dialog) return;
    const trigger = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const overflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    if (!dialog.open) dialog.showModal();
    return () => { dialog.close(); document.body.style.overflow = overflow; if (trigger?.isConnected) trigger.focus({ preventScroll: true }); };
  }, [open]);
  return <dialog ref={ref} className={`dialog ${type} ${wide ? 'wide' : ''}`} onCancel={event => { event.preventDefault(); onClose(); }} onClick={event => { if (event.target === ref.current) onClose(); }} aria-label={title}>
    <div className="dialog-content"><div className="dialog-heading"><div><h2>{title}</h2>{subtitle && <p>{subtitle}</p>}</div><button className="icon-button" aria-label={`Close ${title}`} onClick={onClose}><Icon name="close" /></button></div>{children}</div>
  </dialog>;
}
export function Details({ title, children, open }: { title: string; children: ReactNode; open?: boolean }) { return <details className="evidence-details" open={open}><summary>{title}<Icon name="chevron" size={17} /></summary><div className="details-content">{children}</div></details>; }
export function objectEntries(value: unknown): JsonObject { return isObject(value) ? value : { value }; }
