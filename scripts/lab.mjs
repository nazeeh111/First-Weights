#!/usr/bin/env node
// A programmatic entrance to the browser's actual CPU experiment. No DOM,
// server, remote fetches, runtime installs or duplicate training code.
import { constants } from 'node:fs'
import { link, open, unlink } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { randomUUID,createHash } from 'node:crypto'
import { teachCli } from './teach.mjs'
import { integer, limits, rate, requireThat } from '../docs/engine/data.js'
import { Laboratory } from '../docs/engine/branches.js'
import { comparison, fingerprint, validPrompt } from '../docs/engine/experiment.js'
import { metricsCSV, recover, replay, save } from '../docs/engine/archive.js'
import { weightTrace } from '../docs/engine/microscope.js'
import { decisionScan, keepDecision } from '../docs/engine/decision.js'
import { dateCase, dateRoute, validateStudy, caseRecipe, checkStudyCase } from '../docs/lab/cases.js'
import { lessons, recipe } from '../docs/lab/lessons.js'
import { stories } from '../docs/runs/frames.js'

const format='first-weights/cli-1'
const options={
  recipe:['out'],
  case:['out'],
  train:['to','seed','out'],
  resume:['pair','to','out'],
  inspect:['pair','side','step','prompt-file','mute','weight'],
  decide:['pair','side','step','change','prompt-file','out'],
  fork:['pair','side','step','updates','rate-a','rate-b','out'],
  replay:[],
  metrics:['out'],
  teach:['question','side','seed','rank','targets','rate','momentum','omit','to','test','out'],
  adapter:['side','step','out'],
  features:['base','out']
}
const help=`First Weights · local CPU lab
  node scripts/lab.mjs describe
  node scripts/lab.mjs case '#selection/74001/1/2' [--out FILE]
  node scripts/lab.mjs recipe  copy --out work/copy.recipe.json
  node scripts/lab.mjs train   copy|RECIPE [--seed N] [--to STEP] [--out FILE]
  node scripts/lab.mjs resume  FILE [--pair N] [--to STEP] --out FILE
  node scripts/lab.mjs inspect SOURCE [--pair N] [--step N] [--side A|B] [--mute L2H1] [--weight N] [--prompt-file FILE]
  node scripts/lab.mjs decide  SOURCE [--pair N] [--step N] [--side A|B] [--change STEP] [--prompt-file FILE] [--out FILE]
  node scripts/lab.mjs fork    SOURCE [--pair N] [--step N] [--side A|B] --updates N --rate-a R --rate-b R --out FILE
  node scripts/lab.mjs replay  SOURCE
  node scripts/lab.mjs metrics SOURCE --out CSV
  node scripts/lab.mjs teach LESSON [--to N] [--question N] [--side A|B] [--omit N] [--test eight] [--out FILE]
  node scripts/lab.mjs adapter LESSON [--step N] [--side A|B] --out ZIP
  node scripts/lab.mjs features DESIGN --base MODEL_DIRECTORY --out FILE

LESSON is vela, a quoted public #studio link or a local lesson or feature file.
Questions, omitted examples and answer labels are one-based. Set --omit 0 to restore.
Use --rank, --rate, --momentum, --targets and --seed to restart both adapters.

SOURCE is copy, flags, conflict, sky or a local .fw.json. Steps are absolute.
Number pairs and heads from 1, weights from 0. Branch B is the default.
Outputs are new files. Archives and recipe files contain text. Console
results from file inputs use numeric token IDs. See CONTRIBUTING.md.`

function parse([command,input,...args]) {
  if(!command || ['help','--help','-h'].includes(command))return {command:'help'}
  if(command==='describe' && !input)return {command}
  requireThat(Object.hasOwn(options,command) && !!input,'Expected a command and source. Use --help.')
  const flags=Object.create(null)
  for(let i=0;i<args.length;i+=2){
    const key=args[i].slice(2)
    const value=args[i+1]
    requireThat(args[i].startsWith('--') && options[command].includes(key) &&
      !Object.hasOwn(flags,key) && value && !value.startsWith('--'),'Unknown, duplicate or incomplete option. Use --help.')
    flags[key]=value
  }
  if(['resume','fork','metrics','features','adapter'].includes(command))requireThat(flags.out,'Choose an unused --out path.')
  const side=flags.side??'B'
  requireThat(side==='A'||side==='B','Choose --side A or B.')
  const number=(name,fallback)=>{
    if(flags[name]==null && fallback!==undefined)return fallback
    requireThat(/^(?:0|[1-9]\d*)$/.test(flags[name]),'Expected a nonnegative integer for --'+name+'.')
    return integer(Number(flags[name]),0,Number.MAX_SAFE_INTEGER,name)
  }
  return {command,input,flags,side,number}
}

// Do not include a user's file contents, path or malformed JSON in diagnostics.
async function read(path,max) {
  let file
  try {
    file=await open(path,constants.O_RDONLY|constants.O_NONBLOCK)
    const stat=await file.stat()
    if(!stat.isFile() || stat.size>max)throw Error()
    const bytes=Buffer.alloc(stat.size+1)
    let n=0
    while(n<bytes.length){
      const {bytesRead}=await file.read(bytes,n,bytes.length-n,n)
      if(!bytesRead)break
      n+=bytesRead
    }
    if(n!==stat.size)throw Error()
    return new TextDecoder('utf-8',{fatal:true}).decode(bytes.subarray(0,n))
  } catch {throw Error('Use a readable UTF-8 file of at most '+max+' bytes.')}
  finally {await file?.close()}
}

// Publish a complete file in one same-directory operation. An existing
// target (even a symlink) is never opened for writing.
async function writeNew(path,text) {
  const tmp=join(dirname(path),'.first-weights-'+randomUUID()+'.tmp')
  let file
  try {
    file=await open(tmp,'wx',0o600)
    await file.writeFile(text)
    await file.sync()
    await file.close()
    await link(tmp,path)
  } catch(err){
    throw Error(err.code==='EEXIST'?'Output already exists. Choose an unused path.':
      'Could not write a new file. Use an existing directory on a filesystem that supports hard links.')
  } finally {
    if(file) {
      await file.close()
      await unlink(tmp)
    }
  }
  return {bytes:Buffer.byteLength(text),sha256:createHash('sha256').update(text).digest('hex')}
}

function extent(exp) {
  const pair=exp.pair
  const base=pair?.A.rows[0].step??exp.config.warmup
  const step=(pair?.A??exp.stem).rows.at(-1).step
  return {base,step,limit:base+(pair?.limit??exp.config.updates)}
}

function metadata(exp) {
  const {base,step,limit}=extent(exp)
  const pair=exp.pair
  const score=pair && comparison(pair)
  const first=score?.first
  return {seed:exp.config.spec.seed,parameters:exp.engine.plan.weights.count,
    pair:pair?exp.active+1:null,pairs:exp.pairs.length,base,step,limit,
    firstDisagreement:first==null?null:base+first,done:exp.done,
    meanValidationLoss:score?{A:score.meanA,B:score.meanB}:null,
    winner:score?.winner??null,
    state:pair?{A:pair.A.rows.at(-1).hash,B:pair.B.rows.at(-1).hash}:{shared:exp.stem.rows.at(-1).hash}}
}

async function document(input,builtin) {
  if(builtin) {
    const path=new URL('../docs/runs/'+input+'.json',import.meta.url)
    return recover(await read(path,limits.archive),null,{pinned:stories[input].digest})
  }
  return recover(await read(input,limits.archive))
}

async function configFor(input,builtin,flags,number) {
  const config=builtin?recipe(input):JSON.parse(await read(input,2*1024*1024))
  if(!builtin)config.privateText=true
  if(flags.seed)config.spec.seed=number('seed')
  return config
}

export async function runLab(args) {
  const {command,input,flags,side,number}=parse(args)
  if(command==='help')return help
  if(command==='describe')return {format,options,lessons:Object.keys(lessons),limits,
    version:1,coordinates:{pair:1,layer:1,head:1,weight:0,token:0,step:'absolute'},
    defaults:{side:'B',step:'first disagreement for decide, last step otherwise'},
    output:'One JSON object. Local inputs omit raw text. Exit 2 for a replay mismatch.'}
  if(['features','teach','adapter'].includes(command))
    return teachCli({command,input,flags,side,number},{format,read,writeNew})
  const builtin=Object.hasOwn(lessons,input)
  const visible=(builtin || command==='case') && !flags['prompt-file']
  const report={format,command,source:builtin?input:'file'}
  if(command==='recipe'){
    requireThat(builtin,'Select a built-in recipe.')
    const config=recipe(input)
    if(!flags.out)return config
    return {...report,output:await writeNew(flags.out,JSON.stringify(config,null,2)+'\n')}
  }
  let exp,trial
  if(command==='case'){
    const coords=dateRoute(input.replace(/^https:\/\/nazeeh111\.github\.io\/First-Weights\//,''))
    requireThat(coords?.seed,'Use a timing study link or a quoted #selection/SEED/PROMPT/DATE coordinate.')
    const measured=validateStudy(JSON.parse(await read(new URL('../docs/runs/selection.json',import.meta.url),limits.archive)))
    trial=dateCase(measured,coords)
    requireThat(trial,'The selected prompt or date was excluded. Choose an eligible cell.')
    report.source=trial.address
    exp=new Laboratory(caseRecipe(trial))
    while(!exp.done)await exp.advance()
  } else if(command==='train'){
    exp=new Laboratory(await configFor(input,builtin,flags,number))
  } else {
    requireThat(!(command==='resume' && builtin),'Resume needs a partial experiment file.')
    const result=await document(input,builtin)
    report.sourceDigest=result.digest
    exp=result.exp
  }
  try {
    if(flags.pair)exp.active=integer(number('pair'),1,exp.pairs.length,'Comparison')-1
    const {base,step,limit}=extent(exp)
    if(command==='replay')return {...report,experiment:metadata(exp),replay:await replay(exp)}
    if(command==='metrics')return {...report,output:await writeNew(flags.out,metricsCSV(exp))}
    if(command==='train'||command==='resume'){
      const to=integer(number('to',limit),step,limit,'Training endpoint')
      for(let t=step;t<to;t++)await exp.advance()
    } else {
      const fallback=trial?.step??(command==='decide'?metadata(exp).firstDisagreement??step:step)
      const end=integer(number('step',fallback),0,step,'Inspection step')
      const prompt=flags['prompt-file']?validPrompt(await read(flags['prompt-file'],2048)):
        (exp.pair?.prompt??exp.config.prompt)
      const vocab=exp.engine.vocab
      const token=id=>visible?(vocab[id]||'UNK'):id
      if(command==='inspect'){
        const state=await exp.seek(side,end-base)
        const before=exp.engine.probe(state,prompt)
        const probe=p=>({top:token(p.top),id:p.top,p:p.probs[p.top],probabilities:p.probs,logits:p.logits})
        report.probe={step:end,side:end<=base?'shared':side,state:fingerprint(state),...probe(before),
          attention:before.attention,components:before.components}
        if(visible)Object.assign(report.probe,{vocab,prompt})
        if(flags.mute){
          const parsed=/^L(\d+)H(\d+)$/.exec(flags.mute)
          requireThat(parsed,'Use --mute L2H1 for layer 2 head 1.')
          const edit={kind:'head',layer:Number(parsed[1])-1,head:Number(parsed[2])-1}
          const after=exp.engine.probe(state,prompt,edit)
          report.muted={head:flags.mute,...probe(after),delta:after.probs[before.top]-before.probs[before.top]}
        }
        if(flags.weight){
          const {examples,...weight}=await weightTrace(exp,side,end-base,number('weight'))
          report.weight=weight
        }
      }
      if(command==='fork'){
        requireThat(exp.pair,'First finish the shared prefix.')
        const rates=['rate-a','rate-b'].map(key=>rate(Number(flags[key])))
        await exp.fork(side,end-base,{prompt,updates:number('updates'),rateA:rates[0],rateB:rates[1]})
        while(!exp.done)await exp.advance()
      }
      if(command==='decide' || trial){
        const scan=await decisionScan(exp,{side,step:end,prompt})
        const change=number('change',trial?.step??scan.flips[0]??end)
        const chosen=scan.rows.find(r=>r.step===change)
        requireThat(chosen,'Use --change from '+scan.from+' to '+end+'.')
        if(trial){
          report.verified=checkStudyCase(scan,chosen,trial)
          requireThat(report.verified,'The local result differs from the published study. No fork was written.')
          report.answer={target:trial.target,outcome:trial.outcome,
            originalCorrect:scan.vocab[scan.result.top]===trial.target,
            changedCorrect:scan.vocab[chosen.end.top]===trial.target}
        }
        report.decision={pair:scan.pair+1,side,step:end,from:scan.from,kind:scan.kind,updates:scan.updates,
          change,original:token(scan.result.top),p:scan.result.probs[scan.result.top],control:scan.result.hash,
          flips:scan.flips,changed:token(chosen.end.top),alternative:chosen.end.hash,delta:chosen.delta,
          trials:scan.rows.map(r=>({step:r.step,firstDifference:r.firstChange,changed:token(r.end.top),
            delta:r.delta,hash:r.end.hash,...(r.batch?{batch:r.batch}:{from:r.originalRate,to:r.changedRate})}))}
        if(flags.out) {
          if(!visible)exp.config.privateText=true
          await keepDecision(exp,{side,step:end,prompt,change,expected:chosen.end.hash})
        }
      }
    }
    report.experiment=metadata(exp)
    if(flags.out)report.output=await writeNew(flags.out,await save(exp)+'\n')
    return report
  } finally {exp.runtime.close()}
}

if(process.argv[1] && import.meta.url===pathToFileURL(process.argv[1]).href) {
  try {
    const result=await runLab(process.argv.slice(2))
    console.log(typeof result==='string'?result:JSON.stringify(result,null,2))
    if(result.replay?.mismatch)process.exitCode=2
  } catch(error) {
    const message=error instanceof SyntaxError || error instanceof TypeError || error.code ?
      'Invalid file or configuration. Check the input and its format.' : error.message
    console.error(JSON.stringify({format,error:message}))
    process.exitCode=1
  }
}
