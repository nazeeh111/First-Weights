// GitHub can truncate an annotation even when the step succeeds. Pack the
// actual escaped UTF-8 text, since check names have very different lengths.
export const annotation=s=>String(s).replaceAll('%','%25').replaceAll('\r','%0D').replaceAll('\n','%0A')
export function workflowNotes(checks){
  const notes=[]
  const message=(at,names)=>'::notice::Workflow checks '+annotation(JSON.stringify({at,names}))
  for(let at=0;at<checks.length;){
    const names=[]
    while(at+names.length<checks.length){
      const next=checks[at+names.length]
      if(Buffer.byteLength(message(at,[...names,next]))>3970)break
      names.push(next)
    }
    if(!names.length)throw Error('A workflow check name exceeds one annotation.')
    notes.push(message(at,names))
    at+=names.length
  }
  // Keep the other two slots for timing and accessibility.
  if(notes.length>8)throw Error('The browser report needs a separate step for check names.')
  return notes
}
