// Compare the scores as numbers. Keep schema, decisions, strings and
// integer IDs exact. Record every non-zero floating discrepancy by file.
import assert from 'node:assert/strict'
import {readFile} from 'node:fs/promises'

export function verifyNumbers(stored,computed,path) {
  let worst=0,location='',differences=0
  function visit(a,b,at) {
    if(a!==null && typeof a==='object'){
      assert.ok(b!==null && typeof b==='object',at)
      assert.equal(Array.isArray(a),Array.isArray(b),at)
      assert.deepEqual(Object.keys(a).sort(),Object.keys(b).sort(),at)
      for(const k of Object.keys(a))visit(a[k],b[k],at+'.'+k)
    } else if(a!==b && typeof a==='number' && typeof b==='number' &&
      !Number.isInteger(a) && !Number.isInteger(b)){
      const diff=Math.abs(a-b)
      assert.ok(Number.isFinite(diff) && diff<=128*Number.EPSILON,
        at+' mismatch. Stored '+a+' recomputed '+b)
      if(diff>worst){worst=diff;location=at}
      differences++
    } else assert.equal(a,b,at)
  }
  visit(stored,computed,path)
  return {path,worst,location,differences}
}

export async function checkProjection(id,report,csv){
  const summary='docs/runs/'+id+'.json'
  const table='results/'+id+'.csv'
  const parse=text=>text.split('\n').map(line=>line.split(',').map(s=>
    /^-?\d+\.\d+(?:e-?\d+)?$/.test(s)?Number(s):s))
  const comparisons=[
    verifyNumbers(JSON.parse(await readFile(summary,'utf8')),report,summary),
    verifyNumbers(parse(await readFile(table,'utf8')),parse(csv),table)]
  console.log('::notice::Summary parity '+JSON.stringify(comparisons))
}
