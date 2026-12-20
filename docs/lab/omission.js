import { button, fmt, num, pct, select, signed } from './ui.js'

const names={aligned:'Gradient alignment',surprise:'Biggest surprise',same:'Same letter',uniform:'Any position',residual:'Outputs only'}
const place=i=>'Row '+(Math.floor(i/12)+1)+' · answer '+(i%12+1)
const fixed=v=>fmt(v,6)

export function omissionPanel({omission,transfer},{seed=70004,checkpoint=160}) {
  const first=omission.fixed, cases=first.points
  const event=omission.split
  const point=cases.find(c=>c.seed===seed)
  const trial=transfer.estimates.find(t=>t.step===checkpoint)
  const axis=Math.max(...trial.methods.map(m=>m.absolute))
  const primary=trial.methods.find(m=>m.name==='surprise').difference
  return `<div class="study-block" id="answer-study">
    <div class="spread"><h2>Which training answer matters?</h2><span class="caption">Controlled omissions</span></div>
    <p>A batch has 96 next-letter questions. We can skip one loss and repeat the update. Should we pick the model’s biggest mistake, or the answer whose gradient is most aligned with the test question?</p>
    <div class="omission-panels">
      <section>
        <h3>One prompt · step 160</h3>
        <p>Predict <bdi>A</bdi> after <bdi>BEACHBE</bdi>. The aligned choice moved the log probability more in <b>${first.wins} of ${first.seeds} seeds</b>. No single omission flipped the winning letter.</p>
        <div class="omission-track" role="group" aria-label="Rerun a seed">
          ${cases.map(c=>button('omissionSeed',String(c.seed).slice(-2),null,c.contrast>0?'better':'worse',
            `data-seed="${c.seed}" aria-label="Seed ${c.seed} · ${c.contrast>0?'alignment':'surprise'} moved more"
             aria-pressed="${c.seed===seed}"`)).join('')}
        </div>
        <div class="spread"><b>Seed ${seed}</b><span>${point.contrast>0?'Alignment':'Surprise'} moved more</span></div>
        <div class="omit-readout">
          ${[['aligned',point.alignedSlot],['surprise',point.surpriseSlot],['best',point.bestSlot]].map(([k,i])=>
            `<span>${names[k] || 'Largest measured'}<small>${place(i)}</small><code>${fixed(point[k])}</code></span>`).join('')}
        </div>
        ${button('replaySeed','Train seed '+seed+' to step 160','play','secondary')}
        <p class="small">Both paths start from random weights. The lab checks the original branch B fingerprint and opens its aligned answer. Test all 96 to find the largest movement.</p>
      </section>
      <section>
        <div class="spread"><h3>32 new prompts</h3>
          ${select('replicationStep','Checkpoint',[[160,'Step 160'],[512,'Step 512']],checkpoint,'id="replication-step"')}</div>
        <p>Each method chooses one loss per prompt. Bars show the average absolute change in log probability of the correct letter. A longer bar means more movement, in either direction.</p>
        <div class="omission-bars">${trial.methods.map(m=>`<div><span>${names[m.name]}</span><i style="--fill:${m.absolute*100/axis}%"></i><code>${fixed(m.absolute)}</code></div>`).join('')}</div>
        <p>Alignment minus surprise averaged <b>${signed(primary.mean,6)} nats</b>. The 95% paired interval was ${fixed(primary.low)} to ${fixed(primary.high)} across 12 new seeds.</p>
        <p>Before intervention the model solved ${pct(trial.accuracy)}. The aligned omission changed the winner in ${trial.methods[0].flips} of 384 cases.</p>
      </section>
    </div>
    <details><summary>What about the first time the branches disagree?</summary>
      <p>${event.seeds} of ${first.seeds} seeds split by step 160. At that first disagreement ${event.flips} of ${num(event.omissions)} omissions changed B’s prediction, all in ${event.seedsWithFlip} seeds. Each of these three had a near tie. The event selects unusual steps, so the comparison with step 160 is observational.</p>
      <p>Omitting a loss preserves the text, weights before the step, optimizer state, sampled offsets and averaging denominator. Each run recalculates clipping and the Adam update. The effect is local to the chosen step. The ranking proxy uses only the output matrix.</p>
      <p>The replication used new questions and seeds after the first study. Step 160 was primary. Step 512 and the other ranking rules are secondary. The same small decoder and corpus were used throughout.</p>
    </details>
    <div class="actions"><a href="#sky/76/B/1/1/answer/6" class="link" target="_blank" rel="noopener">Open a flip on Sky colors</a>
      <a href="https://github.com/nazeeh111/First-Weights/blob/main/research/omission.md" class="link" target="_blank" rel="noopener">Methods and raw results</a></div>
  </div>`
}
