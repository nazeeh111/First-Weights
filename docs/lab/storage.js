// Nothing is persisted for a private run until the user explicitly chooses Save.
const database = 'first-weights-v1'
export async function stored(action, value) {
  if (!globalThis.indexedDB) throw Error('Local storage is unavailable. Download the experiment file instead.')
  const db = await new Promise((resolve, reject) => {
    const request = indexedDB.open(database, 1)
    request.onupgradeneeded = () => request.result.createObjectStore('experiments', { keyPath: 'id' })
    request.onerror = () => reject(request.error)
    request.onblocked = () => reject(Error('Close other copies of First Weights and retry.'))
    request.onsuccess = () => resolve(request.result)
  })
  try {
    return await new Promise((resolve, reject) => {
      const tx = db.transaction('experiments', ['save', 'delete'].includes(action) ? 'readwrite' : 'readonly')
      const store = tx.objectStore('experiments')
      let request
      if (action === 'save') request = store.add(value)
      if (action === 'open') request = store.get(value)
      if (action === 'delete') request = store.delete(value)
      const metadata = []
      if (action === 'list') {
        request = store.openCursor()
        request.onsuccess = () => {
          const cursor = request.result
          if (!cursor) return
          const { id, name, time, bytes, step, pairs } = cursor.value
          metadata.push({ id, name, time, bytes, step, pairs })
          cursor.continue()
        }
      }
      tx.onabort = () => reject(tx.error ?? Error('Local save failed. Download a copy instead.'))
      tx.oncomplete = () => resolve(action === 'list' ? metadata.sort((a, b) => b.time - a.time) : request.result)
    })
  } finally { db.close() }
}

export function download(name, content, type = 'application/json') {
  const blob = new Blob([content], { type })
  const a = document.createElement('a')
  const url = URL.createObjectURL(blob)
  a.href = url
  a.download = name
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 10000)
}
