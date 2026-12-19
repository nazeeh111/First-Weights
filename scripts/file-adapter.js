// Used only inside the self-contained export. All keys are fixed by the
// application. A reader's text cannot add a module or a fetch target.
export async function asset(path, { signal } = {}) {
  signal?.throwIfAborted()
  const id = /^\.\/runs\/([a-z]+)\.json$/.exec(path)?.[1]
  const entry = id && document.getElementById('recording-' + id)
  if (!entry) throw Error('Unknown local resource.')
  return new Response(entry.textContent, { headers: { 'Content-Type':'application/json' } })
}

export function workerURL(path) {
  const key = { './worker.js':'training', '../study/worker.js':'study' }[path]
  const url = key && document.getElementById('offline-lab').dataset[key]
  if (!url) throw Error('Unknown local worker.')
  return url
}
