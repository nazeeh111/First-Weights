// The standalone build replaces only this adapter with embedded assets.
// Training, replay, the UI and the research workers use the same modules.
export const asset = (path, options) => fetch(path, options)
export const workerType = 'module'
export const workerURL = path => new URL(path, import.meta.url)
