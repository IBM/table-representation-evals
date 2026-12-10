export type TourMode = 'essentials' | 'complete';
export interface TourSlide {
  id: string; act: string; title: string; subtitle: string; takeaway: string;
  narration: string[]; seconds: number; visual?: string; cards?: string[][];
}
export interface TourLocation { mode: TourMode; id: string }
export function tourHash(mode: TourMode, id: string) { return `#introduction/${mode}/${encodeURIComponent(id)}`; }
export function readTourHash(hash: string, decks: Record<TourMode, TourSlide[]>): TourLocation | null {
  if (hash !== '#introduction' && !hash.startsWith('#introduction/')) return null;
  const parts = hash.split('/');
  const mode: TourMode = parts[1] === 'complete' ? 'complete' : 'essentials';
  const id = decks[mode].some(s => s.id === parts[2]) ? parts[2] : decks[mode][0].id;
  return { mode, id };
}
export function durationLabel(seconds: number) { return `${Math.floor(seconds / 60)}:${String(Math.round(seconds % 60)).padStart(2, '0')}`; }
export const starterConfig = `# Save as configs/runs/studio_first_run.yaml in a prepared TEmBed checkout.
benchmark_output_dir: studio_first_run
approaches:
  - name: sentence_transformer
    params:
      embedding_model: all-MiniLM-L6-v2
    tasks: [row_similarity_search]
    task_datasets:
      row_similarity_search: [Amazon-Google]
    task_params:
      row_similarity_search:
        top_k: 10
`;
export const starterCommand = 'bash run.sh studio_first_run';
export const benchmarkUrl = 'https://github.com/IBM/table-representation-evals';
export const benchmarkFile = (path: string) => `${benchmarkUrl}/blob/main/${path}`;
