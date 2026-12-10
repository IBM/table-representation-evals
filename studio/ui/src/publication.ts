import type { ScenarioSummary } from './api';

export interface PublishedRun { id: string; scenario_id: string; operation: string; title: string; description: string; created_at: string; featured: boolean }
export interface PublishedComparison { id: string; scenario_id: string; title: string; planned: number }
export interface Publication {
  schema_version: '1.0'; mode: 'precomputed'; title: string; description: string; published_at: string;
  notice: string; export_policy: string; scenarios: Pick<ScenarioSummary, 'id' | 'title'>[];
  runs: PublishedRun[]; experiments: PublishedComparison[];
  routes: Record<string, string>; files: Record<string, { sha256: string; bytes: number }>;
  publication_changes: Record<string, unknown>;
}

export const isStaticDemo = import.meta.env?.MODE === 'static';
export const studioSourceUrl = import.meta.env?.VITE_STUDIO_SOURCE_URL ?? 'https://github.com/IBM/table-representation-evals/blob/main/studio';
export function siteUrl(path: string) { return `${import.meta.env?.BASE_URL ?? '/'}${path.replace(/^\//, '')}`; }
let publication: Publication | undefined;
let pending: Promise<Publication> | undefined;
const files = new Map<string, Promise<unknown>>();

export function publicationRoute(manifest: Publication, path: string): string {
  const route = path.startsWith('/api/') ? path : `/api${path}`;
  const file = manifest.routes[route];
  if (!file || !manifest.files[file] || !/^[a-zA-Z0-9_./-]+\.json$/.test(file) || file.split('/').includes('..') || file.startsWith('/')) {
    throw new Error('This evidence is not included in the published collection.');
  }
  return file;
}

export async function getPublication(): Promise<Publication> {
  if (!pending) pending = fetch(siteUrl('demo/manifest.json')).then(async response => {
    if (!response.ok) throw new Error('The published demo collection could not be loaded.');
    const value = await response.json() as Publication;
    if (value.schema_version !== '1.0' || value.mode !== 'precomputed' || !value.runs?.length || !value.scenarios?.length || !value.files || !value.routes) {
      throw new Error('The published demo collection is invalid or incomplete.');
    }
    publication = value;
    return value;
  }).catch(error => { pending = undefined; throw error; });
  return pending;
}

export async function readPublished<T>(path: string, init?: RequestInit): Promise<T> {
  if (init?.method && init.method.toUpperCase() !== 'GET') throw new Error('This public demo shows precomputed results. Run Studio locally to compute a new experiment.');
  const manifest = await getPublication();
  const file = publicationRoute(manifest, path);
  if (!files.has(file)) files.set(file, (async () => {
    const response = await fetch(siteUrl(`demo/${file}`));
    if (!response.ok) throw new Error('The published evidence could not be loaded. Please retry.');
    const content = await response.arrayBuffer();
    const digest = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', content)), byte => byte.toString(16).padStart(2, '0')).join('');
    if (content.byteLength !== manifest.files[file].bytes || digest !== manifest.files[file].sha256) {
      throw new Error('This evidence does not match the published checksum. Reload the page to load the current collection.');
    }
    return JSON.parse(new TextDecoder().decode(content));
  })().catch(error => { files.delete(file); throw error; }));
  // Consumers may edit view state; the cached published evidence stays unchanged.
  return structuredClone(await files.get(file)) as T;
}

export function resourceUrl(path: string): string {
  if (!isStaticDemo) return path;
  if (!publication) throw new Error('Load the published collection before opening evidence.');
  return siteUrl(`demo/${publicationRoute(publication, path)}`);
}
