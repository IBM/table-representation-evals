import { useEffect, useRef, useState, type ReactNode } from 'react';
import content from './content.json';
import { benchmarkUrl, benchmarkFile, durationLabel, readTourHash, starterCommand, starterConfig, tourHash, type TourLocation, type TourMode, type TourSlide } from './model';
import { isStaticDemo, siteUrl, studioSourceUrl } from '../publication';
import { Logo } from '../components';
import './introduction.css';

export const decks: Record<TourMode, TourSlide[]> = content;
export function IntroductionLink({ children = 'Start here · 5 min', className = 'button secondary' }: { children?: ReactNode; className?: string }) {
  return <a className={className} href={tourHash('essentials', 'decisions')} data-introduction-link>{children}</a>;
}
function SourceLink({ path, children }: { path: string; children: ReactNode }) { return <a href={benchmarkFile(path)} target="_blank" rel="noreferrer">{children} ↗</a>; }
function Cards({ cards }: { cards: string[][] }) {
  return <div className="tour-cards">{cards.map(([tag, title, detail]) => <div className="tour-card" key={tag}><span className="eyebrow">{tag}</span><h3>{title}</h3><p>{detail}</p></div>)}</div>;
}
function Choice({ options, value, onChange, label }: { options: string[]; value: number; onChange: (v: number) => void; label: string }) {
  return <div className="tour-choices" role="group" aria-label={label}>{options.map((s, i) => <button key={s} aria-pressed={value === i} onClick={() => onChange(i)}>{s}</button>)}</div>;
}
const levels = [
  ['Cell', 'One value in context', 'TAIL_NUM: N627AE', 'Find a stored value and its source location.'],
  ['Row', 'One record', 'TAIL_NUM: N627AE; ORIGIN: PHL; DEST: MDT', 'Keep related flight facts together.'],
  ['Column', 'One attribute', 'DEST · MDT, BOS, …', 'Find the field that represents the destination.'],
  ['Table', 'One dataset', 'Airlines · flight dates, aircraft, routes, times', 'Discover where the answer may be found.'],
];
const library = [
  ['Prepare inputs', 'Shared serializers', 'Reuse table-to-text preparation for supported text-based methods. Headers, values, and row limits affect what reaches the model.', 'approaches/benchmark_approaches_src/sentence_transformer/approach_utils.py'],
  ['Connect a model', 'Component interfaces', 'Implement the capabilities your model supports: for example, setup a model and return one embedding per row. Existing tasks can use those components.', 'benchmark_src/approach_interfaces/row_embedding_interface.py'],
  ['Define a test', 'Tasks + datasets', 'Use configured task implementations, dataset loaders, and evaluation procedures. Declare the method, task, and dataset in a run configuration.', 'configs/README.md'],
  ['Run and measure', 'Runner + evaluation', 'The runner resolves configurations and dispatches jobs to the configured environments. Results and resolved configurations make the experiment inspectable.', 'run_experiments.py'],
];
function downloadConfig() {
  const url = URL.createObjectURL(new Blob([starterConfig], { type: 'text/yaml' }));
  const a = document.createElement('a'); a.href = url; a.download = 'studio_first_run.yaml'; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function Starter() {
  const [copied, setCopied] = useState('');
  async function copy() {
    try { await navigator.clipboard.writeText(starterConfig); setCopied('Configuration copied'); }
    catch { setCopied('Clipboard unavailable. Download the YAML or select the code.'); }
  }
  return <div className="tour-starter"><p className="tour-small">After <SourceLink path="README.md#section-2-installation">benchmark setup</SourceLink> and dataset preparation, save as <code>configs/runs/studio_first_run.yaml</code>.</p><pre tabIndex={0} aria-label="Starter benchmark YAML"><code>{starterConfig}</code></pre><div className="tour-code-actions"><button className="button secondary" onClick={copy}>Copy YAML</button><button className="button secondary" onClick={downloadConfig}>Download YAML</button><span role="status" className="tour-small">{copied}</span></div><p className="tour-command"><code>{starterCommand}</code></p><p className="tour-small">Runs the full selected dataset. See <SourceLink path="configs/README.md">configuration options</SourceLink> or <SourceLink path="README.md#section-3-how-to-add-your-approach">add your own method</SourceLink>.</p></div>;
}
function Adoption() {
  const example = isStaticDemo ? `${siteUrl('')}?scenario=grounded-analytics&run=d09f6efb8f3149cbb80f2cccead88ab1` : `${siteUrl('')}?scenario=grounded-analytics`;
  return <div className="tour-adoption">
    <a href={example}><span className="eyebrow">Explore</span><h3>Follow the flight workflow →</h3><p>{isStaticDemo ? 'Open the actual saved results in this app.' : 'Open the flight use case in your local workspace.'}</p></a>
    <a href={`${studioSourceUrl}/docs/installation.md`} target="_blank" rel="noreferrer"><span className="eyebrow">Experiment</span><h3>Run Studio locally ↗</h3><p>Try new questions and supported data imports.</p></a>
    <a href={`${benchmarkUrl}#section-2-installation`} target="_blank" rel="noreferrer"><span className="eyebrow">Evaluate</span><h3>Use the TEmBed library ↗</h3><p>Set up selected approaches and run a configured benchmark.</p></a>
    <a href={`${benchmarkUrl}#section-3-how-to-add-your-approach`} target="_blank" rel="noreferrer"><span className="eyebrow">Extend</span><h3>Bring your own method ↗</h3><p>Implement its component interfaces and register the approach.</p></a>
  </div>;
}
function Visual({ slide, pause }: { slide: TourSlide; pause: () => void }) {
  const [choice, setChoice] = useState(0);
  const change = (n: number) => { pause(); setChoice(n); };
  const id = slide.id;
  if (id === 'representation') return <><Choice options={levels.map(x => x[0])} value={choice} onChange={change} label="Representation level" /><div className="tour-focus" aria-live="polite"><span className="eyebrow">{levels[choice][0]} representation</span><h3>{levels[choice][1]}</h3><code>{levels[choice][2]}</code><p>{levels[choice][3]}</p></div><p className="tour-small">Select a level to see what it represents. These are explanatory examples, before encoding into vectors.</p></>;
  if (id === 'library') return <><Choice options={library.map(x => x[0])} value={choice} onChange={change} label="TEmBed library components" /><div className="tour-focus" aria-live="polite"><span className="eyebrow">Reusable TEmBed component</span><h3>{library[choice][1]}</h3><p>{library[choice][2]}</p><SourceLink path={library[choice][3]}>Inspect the implementation</SourceLink></div><p className="tour-small">Python packages in the source checkout: <code>benchmark_src</code> and <code>benchmark_approaches_src</code>.</p></>;
  if (id === 'reuse') return <><div className="tour-reuse"><div><span className="eyebrow">TEmBed supplies</span><h3>Reusable evaluation components</h3><p>Serializers · reference metrics · annotations · selected model adapters</p></div><span className="tour-arrow" aria-hidden="true">↓</span><div><span className="eyebrow">Studio adds</span><h3>An interactive experiment</h3><p>Connected tasks · source inspection · comparisons · recorded traces</p></div></div><p className="tour-small"><a href={`${studioSourceUrl}/integration/tembed/README.md`} target="_blank" rel="noreferrer">See exactly what Studio reuses ↗</a>. Studio’s bounded search and value text are adaptations.</p></>;
  if (id === 'workflow' || id === 'methods') {
    const methods = id === 'methods';
    const outcomes = ['The annotated table is ranked first. This selected table becomes the candidate scope for both later searches.', 'E5 ranks the annotated column third. The column result does not constrain value search.', 'TF-IDF returns N627AE, but the annotated value target is absent. Inspect the retrieved source before drawing a conclusion.'];
    return <><div className="tour-workflow" role="group" aria-label="Linked retrieval tasks"><button aria-pressed={choice === 0} onClick={() => change(0)}><span className="eyebrow">Whole tables{methods ? ' · Granite' : ''}</span><h3>1. Discover a table</h3><p>Choose the scope for both searches.</p></button><div className="tour-fork"><span aria-hidden="true">↳</span><button aria-pressed={choice === 1} onClick={() => change(1)}><span className="eyebrow">Columns{methods ? ' · E5' : ''}</span><h3>2. Find relevant fields</h3></button><span aria-hidden="true">↳</span><button aria-pressed={choice === 2} onClick={() => change(2)}><span className="eyebrow">Values{methods ? ' · TF-IDF' : ''}</span><h3>3. Retrieve stored values</h3></button></div></div><div className="tour-observation" aria-live="polite">{outcomes[choice]}</div><p className="tour-small">Select a task to inspect its recorded outcome. Column and value searches run independently inside the discovered table.</p></>;
  }
  if (id === 'airline' || id === 'requirements' || id === 'inspection') return <><div className="tour-question"><span className="eyebrow">An operations analyst asks</span><h3>When was this flight scheduled to leave, and when did it actually depart?</h3></div><Cards cards={[
    ['Route', 'Philadelphia → Harrisburg', 'PHL → MDT'], ['Flight', '13 August 2018', 'Aircraft N627AE'],
    ...(id === 'inspection' ? [['Scheduled', '17:19', 'Stored as 1719'], ['Actual', '17:22', 'Stored as 1722']] : [])
  ]} /><p className="tour-small">{id === 'inspection' ? 'Times read from the same recorded source row. Partial retrieval annotations do not certify the full answer.' : 'Illustrative team scenario; the example uses recorded public BIRD flight data.'}</p></>;
  if (id === 'change' || id === 'consequence') return <><Choice options={['Reorder whole rows', 'Move destinations']} value={choice} onChange={change} label="Table transformation" /><div className="tour-focus" aria-live="polite"><span className="eyebrow">{choice ? 'Changed relationships' : 'Preserved relationships'}</span><h3>{choice ? '6 → 4 flights on the route' : 'Each flight keeps its facts'}</h3><p>{choice ? 'N627AE now has destination BOS instead of MDT. Each column still contains the same values.' : 'The same records appear in a different order. Date, aircraft, route, and times remain connected.'}</p></div>{id === 'consequence' && <div className="tour-observation"><strong>Recorded comparison:</strong> MiniLM fails. TARTE passes, with a margin of approximately 0.00000393. Inspect the margin as well as the label.</div>}<p className="tour-small">Select a change to see its consequence. These illustrate a recorded structural test, not a new model run.</p></>;
  if (id === 'integrate') return <Starter />;
  if (id === 'adopt' || id === 'resolution') return <Adoption />;
  if (id === 'outcomes') return <Cards cards={[
    ['Table', 'Known target: rank 1', 'A useful first step: the annotated table is found.'],
    ['Column', 'Known target: rank 3', 'Two columns rank above the annotated field.'],
    ['Value', 'Known target: missing', 'The aircraft identifier is retrieved; the annotated target is not.']
  ]} />;
  if (id === 'comparison') return <div className="tour-chart"><p className="tour-small">Table discovery · mean average precision at 10 results (MAP@10)</p>{[['TF-IDF', 0.5343], ['MiniLM', 0.6654], ['E5 base', 0.8889], ['Granite R2', 0.9]].map(([name, score]) => <div key={name}><span>{name}</span><div className="tour-bar"><i style={{ width: `${Number(score) * 100}%` }} /></div><strong>{Number(score).toFixed(4)}</strong></div>)}<p className="tour-small">8 scored questions per method · 32 recorded results · this suite only</p></div>;
  if (id === 'studio') return <Cards cards={[
    ['Define', 'Start with a goal', 'Choose the task, data, and what counts as correct.'], ['Test', 'Compare methods', 'Use the same cases and keep outcomes and costs visible.'], ['Understand', 'Inspect and keep', 'Open source evidence and preserve the experiment.']
  ]} />;
  return <Cards cards={slide.cards ?? []} />;
}
function SlideSources({ id }: { id: string }) {
  if (['decisions', 'representation', 'tradeoffs', 'benchmark', 'library'].includes(id)) return <SourceLink path="README.md">TEmBed tasks and software</SourceLink>;
  if (['reuse', 'studio'].includes(id)) return <a href={`${studioSourceUrl}/integration/tembed/README.md`} target="_blank" rel="noreferrer">Studio’s integration boundary ↗</a>;
  if (['integrate', 'adopt', 'resolution'].includes(id)) return <SourceLink path="configs/README.md">Run configuration reference</SourceLink>;
  return <a href={`${studioSourceUrl}/docs/introduction.md#recorded-evidence`} target="_blank" rel="noreferrer">Recorded evidence and interpretation ↗</a>;
}
function Deck({ route, navigate, close }: { route: TourLocation; navigate: (r: TourLocation) => void; close: () => void }) {
  const slides = decks[route.mode]; const index = slides.findIndex(s => s.id === route.id); const slide = slides[index];
  const [playing, setPlaying] = useState(false); const [outline, setOutline] = useState(false); const [notes, setNotes] = useState(true);
  const clockKey = `${route.mode}/${route.id}`;
  const [clock, setClock] = useState({ key: clockKey, seconds: 0 }); const [status, setStatus] = useState('');
  const seconds = clock.key === clockKey ? clock.seconds : 0;
  const title = useRef<HTMLHeadingElement>(null); const root = useRef<HTMLDivElement>(null);
  const elapsed = slides.slice(0, index).reduce((n, s) => n + s.seconds, 0); const total = slides.reduce((n, s) => n + s.seconds, 0);
  const pause = () => setPlaying(false);
  function go(next: number, manual = true) { if (manual) pause(); navigate({ mode: route.mode, id: slides[Math.max(0, Math.min(next, slides.length - 1))].id }); }
  function mode(value: TourMode) { pause(); navigate({ mode: value, id: decks[value].some(s => s.id === route.id) ? route.id : decks[value][0].id }); }
  useEffect(() => { setClock({ key: clockKey, seconds: 0 }); title.current?.focus({ preventScroll: true }); window.scrollTo({ top: 0 }); root.current?.scrollTo({ top: 0 }); }, [clockKey]);
  useEffect(() => {
    if (!playing) return;
    const timer = window.setInterval(() => setClock(value => ({ key: clockKey, seconds: value.key === clockKey ? value.seconds + 1 : 1 })), 1000);
    return () => clearInterval(timer);
  }, [playing, clockKey]);
  useEffect(() => {
    if (!playing || seconds < slide.seconds) return;
    if (index === slides.length - 1) { setClock({ key: clockKey, seconds: slide.seconds }); pause(); }
    else go(index + 1, false);
  }, [playing, seconds, clockKey]);
  useEffect(() => {
    const hidden = () => { if (document.hidden) pause(); };
    document.addEventListener('visibilitychange', hidden); return () => document.removeEventListener('visibilitychange', hidden);
  }, []);
  async function fullscreen() {
    try { if (document.fullscreenElement) await document.exitFullscreen(); else await root.current?.requestFullscreen(); }
    catch { setStatus('Fullscreen is unavailable in this browser. The deck still works in this window.'); }
  }
  async function share() {
    pause();
    try { await navigator.clipboard.writeText(location.href); setStatus('Link to this slide copied'); }
    catch { setStatus('Copy this slide’s URL from your browser’s address bar.'); }
  }
  return <div ref={root} className="introduction" onKeyDown={event => {
    if (event.key === 'Escape' && !document.fullscreenElement) { close(); return; }
    if (event.altKey || event.ctrlKey || event.metaKey || (event.target instanceof HTMLElement && event.target.closest('button,a,input,select,textarea,summary,pre,[contenteditable]'))) return;
    if (event.key === 'ArrowRight' || event.key === 'PageDown') { event.preventDefault(); go(index + 1); }
    if (event.key === 'ArrowLeft' || event.key === 'PageUp') { event.preventDefault(); go(index - 1); }
    if (event.key === 'Home') { event.preventDefault(); go(0); }
    if (event.key === 'End') { event.preventDefault(); go(slides.length - 1); }
  }}>
    <header className="tour-header"><button className="tour-brand" onClick={close} aria-label="Return to Studio"><Logo /></button><nav aria-label="Introduction versions"><button aria-pressed={route.mode === 'essentials'} onClick={() => mode('essentials')}>Essentials · 5 min</button><button aria-pressed={route.mode === 'complete'} onClick={() => mode('complete')}>Full story · {Math.round(decks.complete.reduce((n, s) => n + s.seconds, 0) / 60)} min</button></nav><button className="button subtle" onClick={close}>Back to Studio</button></header>
    <div className="tour-tools"><button className="text-button" aria-expanded={outline} aria-controls="tour-outline" onClick={() => { pause(); setOutline(!outline); }}>Contents {outline ? '−' : '+'}</button><span>{index + 1} / {slides.length}</span><div /><button className="text-button" aria-pressed={notes} onClick={() => { pause(); setNotes(!notes); }}>{notes ? 'Hide' : 'Show'} explanation</button><button className="text-button" onClick={share}>Share slide</button><button className="text-button" onClick={fullscreen}>Fullscreen</button></div>
    {outline && <nav id="tour-outline" className="tour-outline" aria-label="Introduction contents">{slides.map((s, n) => <button key={s.id} aria-current={index === n ? 'step' : undefined} onClick={() => { go(n); setOutline(false); }}>{n + 1}. {s.title}</button>)}</nav>}
    <main className="tour-main" aria-label="Interactive introduction"><div className="tour-heading"><span className="eyebrow">{slide.act.replace(/^\d+ · /, '')}</span><h1 ref={title} tabIndex={-1}>{slide.title}</h1><p>{slide.subtitle}</p></div><div className={`tour-body ${notes ? '' : 'without-notes'}`}><section className="tour-visual" aria-label="Slide illustration" onClick={pause}><Visual key={`${route.mode}-${slide.id}`} slide={slide} pause={pause} /></section>{notes && <aside className="tour-narration" aria-label="Slide explanation"><span className="eyebrow">The story</span>{slide.narration.map(p => <p key={p}>{p}</p>)}</aside>}</div><p className="tour-takeaway">{slide.takeaway}</p><div className="tour-source"><SlideSources id={slide.id} /><span role="status">{status}</span></div></main>
    <footer className="tour-footer"><div className="tour-progress" role="progressbar" aria-label="Introduction progress" aria-valuemin={0} aria-valuemax={total} aria-valuenow={elapsed + seconds}><span style={{ width: `${100 * (elapsed + seconds) / total}%` }} /></div><button className="button secondary" disabled={index === 0} onClick={() => go(index - 1)}>← Previous</button><div className="tour-playback"><button className="button subtle" aria-pressed={playing} onClick={() => { if (!playing && index === slides.length - 1 && seconds >= slide.seconds) go(0); setPlaying(!playing); }}>{playing ? 'Pause' : 'Play'} tour</button><span>{durationLabel(elapsed + seconds)} / {durationLabel(total)} · text, no audio</span></div>{index < slides.length - 1 ? <button className="button primary" onClick={() => go(index + 1)}>Next →</button> : <button className="button primary" onClick={close}>Explore Studio →</button>}</footer>
  </div>;
}
export default function IntroductionHost({ children }: { children: ReactNode }) {
  const [route, setRoute] = useState(() => readTourHash(location.hash, decks));
  const opener = useRef<HTMLElement | null>(null); const previousHash = useRef(''); const scroll = useRef(0); const wasOpen = useRef(!!route);
  useEffect(() => {
    const change = (event: HashChangeEvent) => {
      const next = readTourHash(location.hash, decks);
      if (next && !wasOpen.current) { opener.current = document.activeElement as HTMLElement; scroll.current = window.scrollY; previousHash.current = new URL(event.oldURL).hash; }
      if (!next) previousHash.current = location.hash;
      setRoute(next);
    };
    window.addEventListener('hashchange', change); return () => window.removeEventListener('hashchange', change);
  }, []);
  useEffect(() => {
    if (!route && wasOpen.current) { window.scrollTo({ top: scroll.current }); (opener.current ?? document.querySelector<HTMLElement>('[data-introduction-link]'))?.focus({ preventScroll: true }); }
    wasOpen.current = !!route;
  }, [route]);
  function navigate(next: TourLocation) { history.replaceState(history.state, '', `${location.pathname}${location.search}${tourHash(next.mode, next.id)}`); setRoute(next); }
  function close() { if (document.fullscreenElement) void document.exitFullscreen(); history.replaceState(history.state, '', `${location.pathname}${location.search}${previousHash.current}`); setRoute(null); }
  return <><div hidden={!!route}>{children}</div>{route && <Deck route={route} navigate={navigate} close={close} />}</>;
}
