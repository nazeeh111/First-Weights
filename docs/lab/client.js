import { activityDeadline } from './deadline.js'
import { workerURL, workerType } from './source.js'

// A broken worker must reject pending UI actions. The user can always start
// another worker, even if the browser never resolves a GPU/driver promise.
export class Client {
  constructor(path, events) {
    this.worker = new Worker(workerURL(path), { type: workerType })
    this.pending = new Map()
    this.seq = 0
    // A stalled module import does not necessarily generate a worker error.
    this.cancelWatch=activityDeadline(()=>{
      this.close('The local worker could not start. Reload the lab or try the offline file.')
      events({type:'fatal'})
    },45000)
    this.worker.onmessage = ({ data }) => {
      this.cancelWatch()
      if (data.type==='started')return
      if (data.type) return events(data)
      const request = this.pending.get(data.id)
      if (!request) return
      this.pending.delete(data.id)
      if (data.error) request.reject(Object.assign(new Error(data.error), { recovery: data.recovery }))
      else request.resolve(data.value)
    }
    this.worker.onerror = event => {
      this.close(event.message ? 'Worker error. ' + event.message : 'Worker failed to start or stopped.')
      events({ type: 'fatal' })
    }
    this.worker.onmessageerror = this.worker.onerror
  }

  send(type, options = {}) {
    return new Promise((resolve, reject) => {
      if (this.closed) return reject(Error('Worker stopped. Reopen a saved run or the recording.'))
      const id = ++this.seq
      this.pending.set(id, { resolve, reject })
      this.worker.postMessage({ type, options, id })
    })
  }

  pace({hz,stop}, headSide = null) { if (!this.closed) this.worker.postMessage({type:'pace',options:{hz,stop,headSide}}) }
  pause() { this.worker.postMessage({ type: 'pause' }) }

  close(message = 'Worker stopped.') {
    if(this.closed)return
    this.cancelWatch()
    this.closed = true
    this.worker.terminate()
    for (const entry of this.pending.values()) entry.reject(Error(message))
    this.pending.clear()
  }
}
