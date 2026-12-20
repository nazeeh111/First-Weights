import { requireThat, limits } from '../engine/data.js'
import { Laboratory } from '../engine/branches.js'

// Normalization and all engine constraints come from Laboratory, including
// challenge alphabets, optimizer settings and interventions. Use a separate
// worker, never the one that owns the current experiment.
export const maxRecipe=2*1024*1024
export function recipeConfig(raw) {
  let input
  if(typeof raw==='string') {
    requireThat(raw.length<=maxRecipe && new TextEncoder().encode(raw).length<=maxRecipe,
      'Open a JSON recipe up to 2 MiB.')
    try{input=JSON.parse(raw)}
    catch{throw Error('This file is not valid recipe JSON.')}
  } else input=raw
  requireThat(input?.spec && input.texts && !input.body && !input.format,
    'Choose a text and model recipe. Open full experiments through Files.')
  const run=new Laboratory({...input,privateText:true})
  try{return run.config}
  finally{run.runtime.close()}
}

// A single-line input or textarea can otherwise silently alter the recipe.
export function editable(c) {
  return !/[\r\n]/.test(c.title+c.prompt) && !/\r/.test(c.texts.train+c.texts.validation) &&
    !c.tests?.some(row=>/[\r\n]/.test(row.prompt+row.answer))
}

// Scan the raw training split for exact completed occurrences of the
// effective prompt. A matching suffix without a next token cannot vote.
export function continuations(text,prompt,context) {
  const chars=[...prompt]
  const needle=chars.slice(-context).join('')
  requireThat(needle && chars.length<=512 && text.length<=limits.bytes,'Enter a valid prompt and training split.')
  const counts=new Map()
  let total=0
  for(let at=text.indexOf(needle);at!==-1;at=text.indexOf(needle,at+1)){
    const code=text.codePointAt(at+needle.length)
    if(code==null)break
    const symbol=String.fromCodePoint(code)
    counts.set(symbol,(counts.get(symbol)??0)+1)
    total++
  }
  return {needle,total,truncated:chars.length>context,
    counts:[...counts].sort((a,b)=>b[1]-a[1] || a[0].codePointAt(0)-b[0].codePointAt(0))}
}

export function leakage(text,tests) {
  return tests.filter(({prompt,answer})=>text.includes(prompt+answer)).length
}
