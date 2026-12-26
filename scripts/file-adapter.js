import { stories as recordedFrames } from '../runs/frames.js'
export const stories=recordedFrames
export const ensureFrames=async()=>stories

// Used only inside the self-contained export. All keys are fixed by the
// application. A reader's text cannot add a module or a fetch target.
export async function asset(path, { signal } = {}) {
  signal?.throwIfAborted()
  const id = /^\.\/runs\/([a-z]+)\.json$/.exec(path)?.[1]
  const entry = id && document.getElementById('recording-' + id)
  if (!entry) throw Error('Unknown local resource.')
  return new Response(entry.textContent, { headers: { 'Content-Type':'application/json' } })
}

// No imports remain in the worker bundle. A classic worker also works on
// browsers that reject module workers from an opaque file origin.
export const workerType = 'classic'
export function workerURL(path) {
  const key = { './worker.js':'training', '../study/worker.js':'study', './readout-worker.js':'readout', './decoder-worker.js':'decoder', './text-worker.js':'classifier' }[path]
  const url = key && document.getElementById('offline-lab').dataset[key]
  if (!url) throw Error('Unknown local worker.')
  return url
}
