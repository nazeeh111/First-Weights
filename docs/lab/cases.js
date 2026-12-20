// Public, bounded study coordinates shared by the website and Node.
// Loading a link cannot supply text, a backend, a recipe or executable code.
import {alphabet,recipe} from './lessons.js'
import {requireThat} from '../engine/data.js'

const scale=x=>x/1e6
export function dateRoute(hash) {
  if(hash==='#selection')return {}
  const matched=/^#selection\/(740(?:0[1-9]|[12]\d|3[0-2]))\/([1-9]|1\d|2[0-4])\/([1-9]|1\d|2[0-4])$/.exec(hash)
  return matched?{seed:+matched[1],prompt:matched[2]-1,date:matched[3]-1}:null
}

export const locationFor=s=>'#selection/'+s.seed+'/'+(s.prompt+1)+'/'+(s.date+1)
export const observation=(row,k)=>row.observations.find(s=>s.step===row.events[k])

// An exploratory description of the published cells. Five distinct letters
// start the loop. The sixth and seventh letters repeat the first two.
export const studyVocab=['',...alphabet,'|']
export function studyOutcome(prompt,from,to) {
  const target=prompt[2]
  const before=studyVocab[from]===target
  const after=studyVocab[to]===target
  return before?(after?'right':'lost'):after?'corrected':from===to?'wrong':'miss'
}

// Count individual flips on the diagonal, without reweighting seeds.
// Keep their coordinates so each count doubles as a reproducible case list.
export function ownFlips(data){
  const lists={corrected:[],lost:[],miss:[]}
  for(const row of data.rows)for(const k of row.eligible){
    const point=observation(row,k)
    if(point.from[k]===point.to[k])continue
    const outcome=studyOutcome(data.prompts[k],point.from[k],point.to[k])
    lists[outcome].push({seed:row.seed,prompt:k,date:k})
  }
  return lists
}

export function dateCase(data,choice) {
  const row=data.rows.find(r=>r.seed===choice.seed)
  if(!row || ![choice.prompt,choice.date].every(k=>row.eligible.includes(k)))return null
  const i=choice.prompt, t=observation(row,choice.date)
  return {seed:row.seed,prompt:data.prompts[i],step:t.step,
    target:data.prompts[i][2],outcome:studyOutcome(data.prompts[i],t.from[i],t.to[i]),
    control:t.b,alternative:t.changed,from:+t.from[i],to:+t.to[i],
    originalP:scale(t.p[i]),changedP:scale(t.alternative[i]),gap:scale(t.gap[i]),
    address:locationFor(choice)}
}


export function checkStudyCase(scan,row,c) {
  if(!c || scan.side!=='B' || row.step!==c.step)return null
  return c.seed===scan.seed && c.prompt===scan.prompt && c.step===scan.step &&
    scan.result.hash===c.control && row.end.hash===c.alternative &&
    scan.result.top===c.from && row.end.top===c.to &&
    Math.abs(scan.result.probs[c.from]-c.originalP)<=5.01e-7 &&
    Math.abs(row.end.probs[c.from]-c.changedP)<=5.01e-7
}


export function caseRecipe(entry){
  const c=recipe('copy')
  requireThat(/^[A-H]{7}$/.test(entry.prompt) && Number.isInteger(entry.seed) && entry.seed>=74001 && entry.seed<=74032,
    'Choose a case in the prompt-by-step study.')
  c.prompt=entry.prompt
  c.spec.seed=entry.seed
  c.updates=32
  return c
}

export function validateStudy(data) {
  const required=test=>requireThat(test,'The installed timing study is incomplete. Check the release files.')
  required(data.protocol==='3e609bddc8b673a416f155328d2d3f5d67f88097' && data.rows.length===32 && data.prompts.length===24)
  required(data.prompts.every(p=>typeof p==='string' && /^[A-H]{7}$/.test(p) &&
    p.slice(0,2)===p.slice(5) && new Set(p).size===5))
  required(data.primary.seeds===32 && Object.values(data.counts).every(Number.isInteger))
  for(const [i,r] of data.rows.entries()) {
    required(r.seed===74001+i && r.events.length===24 && Number.isInteger(r.ownCount) && Number.isInteger(r.otherCount))
    required(r.events.every(s=>s===null || Number.isInteger(s) && s>=129 && s<=160))
    const ids=r.events.flatMap((d,k)=>d>=130?[k]:[])
    required(ids.length>=2 && JSON.stringify(ids)===JSON.stringify(r.eligible))
    const steps=[...new Set(ids.map(j=>r.events[j]))].sort((a,b)=>a-b)
    required(r.observations.length===steps.length)
    for(const [index,s] of r.observations.entries()) {
      required(s.step===steps[index] && /^\d{24}$/.test(s.from) && /^\d{24}$/.test(s.to))
      required([s.b,s.changed].every(hash=>/^[a-f0-9]{8}$/.test(hash)))
      for(const values of [s.p,s.alternative,s.gap])
        required(values.length===24 && values.every(x=>Number.isInteger(x) && x>=0 && x<=1e6))
    }
    let own=0,others=0
    for(const j of ids){
      const point=observation(r,j)
      for(const k of ids)if(point.from[k]!==point.to[k]){
        if(k===j)own++
        else others++
      }
    }
    required(r.ownCount===own && r.otherCount===others)
  }
  return data
}
