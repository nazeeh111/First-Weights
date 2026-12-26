// The standalone build replaces only this adapter with embedded assets.
// Training, replay, the UI and the research workers use the same modules.
// Keep the 2.67 MB of replay samples off direct Build and Studio visits.
// Node's synchronous projection API expects prepared frames on import.
export const stories=Object.create(null)
let loadingFrames
export function ensureFrames(){
  loadingFrames??=import('../runs/frames.js').then(data=>Object.assign(stories,data.stories))
  return loadingFrames
}
if(typeof window==='undefined'&&typeof self==='undefined')await ensureFrames()

export const asset = (path, options) => fetch(path, options)
export const workerType = 'module'
export const workerURL = path => new URL(path, import.meta.url)
