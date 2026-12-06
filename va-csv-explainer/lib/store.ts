import type { Dataset } from "./profile";

// Uploaded datasets live in server memory: this app runs locally for a small
// team, and nothing has to survive a restart.
const globalStore = globalThis as unknown as { __datasets?: Map<string, Dataset> };
const datasets = (globalStore.__datasets ??= new Map());

export function saveDataset(dataset: Dataset) {
  datasets.set(dataset.id, dataset);
}

export function getDataset(id: string): Dataset | undefined {
  return datasets.get(id);
}
