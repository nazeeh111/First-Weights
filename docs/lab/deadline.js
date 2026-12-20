// Browser clocks may run while background tabs are suspended. A watchdog
// should measure time during which this page can actually make progress.
export function activityDeadline(fn,ms,visibility=document,now=()=>performance.now(),set=setTimeout,clear=clearTimeout) {
  let timer,start,remaining=ms,ended=false
  const stop=()=>{
    if(ended)return
    ended=true
    clear(timer)
    visibility.removeEventListener('visibilitychange',schedule)
  }
  function expire(){
    if(ended)return
    if(visibility.hidden)return schedule()
    stop()
    fn()
  }
  function schedule(){
    if(ended)return
    clear(timer)
    if(visibility.hidden){
      if(start!=null)remaining=Math.max(0,remaining-(now()-start))
      start=null
    } else {
      start=now()
      timer=set(expire,remaining)
    }
  }
  visibility.addEventListener('visibilitychange',schedule)
  schedule()
  return stop
}
