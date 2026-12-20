import { alphabet, copying, copyBanks } from '../docs/lab/lessons.js'
import { stream } from '../docs/engine/data.js'
import { readFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'

export const protocol='3e609bddc8b673a416f155328d2d3f5d67f88097'
export const seeds=Array.from({length:32},(_,i)=>74001+i)
export const hash=b=>createHash('sha256').update(b).digest('hex')
export const read=async path=>JSON.parse(await readFile(path))
export async function inputs(){
  const source=['research/selection-plan.md','research/selection-bank.mjs','research/selection.mjs','docs/lab/lessons.js',
    ...['cpu','graph','data','model','branches','experiment','selection'].map(name=>'docs/engine/'+name+'.js'),
    ...['controls','transfer','routing'].map(name=>'results/'+name+'.json')]
  const sources={}
  for(const path of source)sources[path]=hash(await readFile(path))
  return sources
}

export async function bank(){
  const exclude=new Set(['BEACHBE','BECAHBE','BEAHCBE'])
  for(const {prompt,alternate} of Object.values(copyBanks()).flat()) {
    exclude.add(prompt)
    if(alternate)exclude.add(alternate)
  }
  for(const {prompt,changed,control} of (await read('results/controls.json')).tests)
    for(const s of [prompt,changed,control])exclude.add(s)
  for(const name of ['transfer','routing'])
    for(const row of (await read('results/'+name+'.json')).bank)exclude.add(row.prompt)
  const {train,validation}=copying().texts
  const random=stream(741901)
  const prompts=[]
  for(let draws=0;prompts.length<24;draws++) {
    if(draws>100000)throw Error('No eligible prompt.')
    const letters=[...alphabet]
    const word=Array.from({length:5},()=>letters.splice(Math.floor(random.next()*letters.length),1)[0]).join('')
    const p=word+word.slice(0,2)
    if(word[2]!==alphabet[prompts.length%8] || exclude.has(p) || train.includes(p) || validation.includes(p))continue
    prompts.push(p)
    exclude.add(p)
  }
  return prompts
}
