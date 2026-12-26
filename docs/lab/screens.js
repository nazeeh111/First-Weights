import { optimizerFields, trainingFields } from './builder.js'
import { studyEvidence } from './evidence.js'
import { esc, fmt, signed, pct, num, button, icon, iconButton, number, field, select, backend, kb, seconds, fullPrompt } from './ui.js'
import { example } from './example.js'

const numericRate = (side, value) => number('rate' + side, 'Learning rate ' + side, value, 0.00001, 0.5, 'any')
const pairFields = p =>
  numericRate('A', p.rateA) + numericRate('B', p.rateB) +
  number('updates', 'Steps per branch', p.limit || p.updates, 1, 512) +
  select('guess', 'Your prediction', [['', 'No pick'], ['A', 'A learns faster'], ['B', 'B learns faster'], ['tie', 'Tie']], '')
const title = (name, sub) => `<div class="intro"><h1>${name}</h1><p>${sub}</p></div>`
const warning = '<p class="privacy">' + icon('lock') +
  'Training runs locally. Saving stores the text and prompts in this browser. A full export includes both.</p>'

export function newRun() {
  const d = example()
  return `<div class="builder-top spread"><div><h1>New experiment</h1><p>Train from random weights. Compare two rates from the same checkpoint.</p></div>
  <div class="actions">${button('build','Classify labeled text','build','secondary')}${button('recipeFile','Training recipe','files','secondary')}${button('lora','Fine-tune a larger model','lora','secondary')}</div></div>
  <form id="new-form">
    <div class="lower forms run-builder">
      <section class="data-config">
        <h2>Text and prediction</h2>
        ${select('source', 'Training text', [['demo', 'Color sentences · built in'], ['copy', 'Looping letters · built in'], ['clock','Five-hour clock · memorization'], ['private', 'My private text'],['separate','Separate training and validation text']], 'demo', 'id="source"')}
        <div id="private" hidden><label class="file">Open UTF-8 text<input id="text-file" type="file" accept="text/plain,.txt"></label></div>
        <div class="data-label" id="split"></div><label><span id="train-label">Corpus</span><textarea id="corpus" name="corpus" rows="5" maxlength="262144" spellcheck="false" autocomplete="off" autocorrect="off" autocapitalize="off" required>${esc(d.texts.train + d.texts.validation)}</textarea></label>
        <label id="validation-input" hidden>Validation text<textarea name="validation" id="validation" rows="3" spellcheck="false" autocomplete="off" autocorrect="off" autocapitalize="off" maxlength="262144" disabled></textarea></label>
        <div id="clock-intro" class="example-explainer" hidden><strong>Does it learn the rule or the table?</strong>
          <p>Add numbers and wrap at 5. For example, 4 + 4 is 3. The model practices 15 sums. The remaining ten, including 2 + 4 and 4 + 2, are held out. Compare accuracy on both sets as it learns.</p></div>
        <p id="counts">Built-in text uses a separate validation split. Editing switches to a private run and holds out the final 15% or one complete context plus a target.</p>
        ${field('title', 'Experiment name', 'My experiment', 'required maxlength="80" autocomplete="off"')}
        ${field('prompt', 'Predict the character after', d.prompt, 'required maxlength="512" spellcheck="false" autocomplete="off"')}
        <div id="data-evidence"></div>
        <details id="challenges"><summary>Design your own tests</summary>
        <label>One complete sequence per line<textarea name="tests" maxlength="4500" rows="4" autocomplete="off" spellcheck="false" placeholder="the sky is b&#10;the sun is g"></textarea></label>
        <p>The last character is the answer. Use up to 32 prompts no longer than the model context. Only characters in training are allowed. These tests measure performance every eight updates and never train the model.</p></details>
        ${warning}
        ${backend('cpu')}
        <p class="backend-help">WebGPU runs gradients on your GPU when available. For larger models or longer histories, CPU saves fewer checkpoints.</p>
      </section>
      <section>
        <h2>Transformer</h2>
        ${trainingFields()}
        <h2>Matched branches</h2>
        <div id="built-rule" hidden></div>
        <div class="fields training-fields">
          ${number('warmup','Steps before fork',24,0,128)}
          ${number('initialRate','Shared learning rate',0.01,0.00001,0.5,'any')}
          ${pairFields(d)}
        </div>
        ${optimizerFields()}
      </section>
    </div>
    <div class="builder-action">
      <div><span id="estimate" role="status" aria-atomic="true"></span>${button('fitSteps','Fit budget',null,'link','hidden')}</div>
      <div class="actions"><button class="primary" value="start">${icon('play')} Start training</button>
        <button class="secondary" value="prepare">Start paused</button></div>
    </div>
  </form>`
}

export function forkForm(data, pos, prompt, from = 'A') {
  const p = data.pairs[data.active]
  return `<p>Copy the weights, Adam moments and data stream at step ${pos + data.timeline.base}. The parent comparison stays available.</p>${data.config.spec.tuning?'<p>Both copies keep the optimizer and original schedule. A cosine schedule holds at 10% after its end.</p>':''}${p.treatment ? '<p>The new branches both train on the original text. This comparison’s edited data ends here.</p>' : ''}
    <form id="fork-form">
    ${select('factor', 'What changes between branches?', [['rates','Learning rate'],['text','Training text · same rate']], 'rates', 'id="factor"')}
    <div class="fields">
      ${select('side', 'Copy from', [['A', 'Branch A'], ['B', 'Branch B']], from)}
      ${backend(data.requested)}
      ${pairFields(p)}
    </div>
    ${field('prompt', 'Compare predictions after', prompt, 'required maxlength="512" spellcheck="false" autocomplete="off"')}
    <p id="rate-help">Equal rates create a control pair. Change one rate to test its effect.</p>
    <div id="text-fork" hidden>
      <p>A uses the original training split. Edit B below, keeping the length and alphabet fixed. The rates and sampled positions stay matched.</p>
      <label>Training text for B<textarea id="alternate" name="alternate" rows="5" maxlength="262144" spellcheck="false" autocomplete="off" disabled></textarea></label>
      <p id="alternate-summary" role="status" class="small"></p>
      <p class="small">The new text will be included in every full save and export. Test prompts you insert become training evidence.</p>
    </div>
    <div class="actions"><button class="primary" value="start">Fork and train</button>
      <button class="secondary" value="prepare">Fork paused</button></div></form>`
}

function reproduction(data) {
  if (data.match===undefined) return ''
  if (!data.match) return '<p>Training differs from the recording. Try the replay check below.</p>'
  const rows = data.config.warmup + 1 + 2*(data.config.updates+1)
  return `<section class="match-report">
    <strong>${icon('check')} ${num(rows)} training states match</strong>
    <p>${data.exact?'The entire training archive matches, including the displayed measurements.':
      'The saved weights, optimizer and prediction history match. Some reported numbers differ. You can check how far apart they are.'}</p>
    ${button('measurements','Compare measurements','controls','secondary')}
    <div id="measurement-result" role="status"></div>
  </section>`
}

export function measurementTable({checked,groups,outside,first}) {
  const total=groups.reduce((n,row)=>n+row.count,0)
  const different=groups.reduce((n,row)=>n+row.different,0)
  const result=outside ? num(outside)+' rows outside tolerance. First on '+esc(first.side)+' at step '+first.step+'.' :
    'All '+num(checked)+' rows are within the file recovery tolerance.'
  return `<p>${num(different)} of ${num(total)} numbers differ. ${result}</p>
    <table><thead><tr><th>Measurement</th><th>Different</th><th>Max |Δ|</th></tr></thead><tbody>
    ${groups.map(r=>'<tr><th scope="row">'+esc(r.name)+'</th><td>'+num(r.different)+'</td><td>'+(r.maximum?r.maximum.toExponential(2):'0')+'</td></tr>').join('')}
    </tbody></table><p class="small">For each number, the allowed gap is 10⁻⁷ × (1 + |recorded value|). This check reads the original run. Temporary edits to predictions are excluded.</p>`
}

export function settings(data) {
  const c = data.config, s = c.spec, pair = data.pairs[data.active]
  return `${reproduction(data)}<div class="facts">${[
    ['Experiment', esc(c.title)], ['Parameters', num(data.params)], ['Blocks · heads · width', [s.layers, s.heads, s.width].join(' · ')],
    ['Batch × context', s.batch + ' × ' + s.context], ['Random seed', s.seed], ['Training characters', num(data.training)],
    ['Validation characters', num(data.validation)], ['Unknown validation characters', data.unknown], ['Vocabulary incl. UNK', data.vocab.length],
    ['Scored targets per step', data.timeline.A[0].total], ['Shared rate · original fork', c.initialRate + ' · ' + c.warmup],
    ['Optimizer', s.tuning?.decay ? 'AdamW · λ '+s.tuning.decay : 'Adam'],
    ['Gradient norm limit',s.tuning?.clip ?? 1],
    ['Rate schedule', (s.tuning?.cosine ? 'Cosine to 10% at step '+s.tuning.end : 'Constant') +
      (s.tuning?.ramp ? ' · '+s.tuning.ramp+' step warmup' : '')],
    ['Pair rates', (pair?.rateA ?? c.rateA) + ' · ' + (pair?.rateB ?? c.rateB)],
    ['Probe', fullPrompt(pair?.prompt ?? c.prompt)], ['Training backend', data.backend.toUpperCase()]
  ].map(([a, b]) => `<div class="spread line"><span>${a}</span><strong>${b}</strong></div>`).join('')}</div>
  <details><summary>Training text</summary><pre>${esc(c.texts.train)}</pre></details>
  ${data.treatment?.kind==='once' ? '<p>Branch B borrowed '+
    (data.treatment.rate!=null?'a peak rate of '+data.treatment.rate:'the other training batch')+
    ' for update '+(pair.base+1)+'. Both use the original recipe after that step.</p>':''}
  ${data.treatment?.kind === 'once' && data.treatment.A!=null?['A','B'].map(s=>
    '<details><summary>'+(s==='A'?'Continuing stream':'B’s first batch comes from this stream')+'</summary><pre>'+esc(data.treatment[s])+'</pre></details>').join(''):''}
  ${data.treatment?.kind === 'corpus' ? ['A','B'].map(s =>
    '<details><summary>Active comparison after fork · ' + s + '</summary><pre>' + esc(data.treatment[s]) + '</pre></details>').join('') : ''}
  ${data.treatment?.kind === 'omit' ? '<p>B ignored target '+(data.treatment.position+1)+' of row '+(data.treatment.index+1)+' on the first update. The denominator and all inputs stayed fixed.</p>' : ''}
  ${data.treatment?.kind === 'example' ? '<details><summary>Replacement on B · row ' + (data.treatment.index + 1) + '</summary><pre>' +
    esc(data.treatment.sequence) + '</pre></details>' : ''}
  <details><summary>Validation text</summary><pre>${esc(c.texts.validation)}</pre></details>
  <p>Loss is mean negative log probability on fixed validation windows. Accuracy uses the selected test set. Attention and weights describe a state. To test a change, fork or mute a head.</p>
  <div class="actions">${button('verify', 'Check replay from seed', 'undo', 'secondary')}
  ${button('device', 'Check WebGPU', 'cpu', 'secondary')}</div>
  <p id="verification" role="status"></p><div id="parity" role="status"></div>`
}

export function exportForm(data, pos) {
  return `<p>A resumable experiment includes all text, prompts, forks, sampler and optimizer. It also reopens the selected step, probe and temporary edit, including donor text. Share it only if you are comfortable sharing all of these.</p>
    ${button('download', 'Experiment JSON · resumable', 'export', 'primary wide')}
    ${button('metrics', 'Metrics CSV · numeric token IDs', 'export', 'secondary wide')}
    <h3>Inference only · step ${pos + data.timeline.base}</h3>
    <p>Model files contain learned weights and vocabulary. They can retain information from the input. Use the repository’s generate command to sample locally.</p>
    <div class="actions">${button('modelA', 'Model A', 'export', 'secondary')}${button('modelB', 'Model B', 'export', 'secondary')}</div>`
}

export function files(rows = [], error = '') {
  return `${title('Experiments on this device', 'Open a saved run to replay it, continue training or create a new branch.')}
    <div class="lower forms">
    <section><h2>Local saves</h2>
    ${error ? '<p>' + esc(error) + '</p>' : !rows.length ? '<p>No local copies yet.</p>' : ''}
    ${rows.map(r => `<div class="spread entry">
      <div><h3>${esc(r.name)}</h3><p>${new Date(r.time).toLocaleString()} · ${r.pairs} ${r.pairs === 1 ? 'pair' : 'pairs'} · step ${r.step} · ${kb(r.bytes)}</p></div>
      <div class="actions">${button('open', 'Open', '', 'secondary', 'data-id="' + esc(r.id) + '"')}
      ${iconButton('remove', 'Delete local copy', 'trash', 'data-id="' + esc(r.id) + '"')}</div></div>`).join('')}
      ${button('save', 'Save current run', 'save', 'primary')}
    </section>
    <section><h2>Move a run between devices</h2>
      <label>Import experiment JSON<input id="import" type="file" accept="application/json,.json"></label>
      <p>Have a trace.json? ${button('lora','Open the LoRA viewer','lora','link')}</p>
      <p>Files are checked before replacing the active run. Maximum size is 32 MiB. Model-only files cannot resume training. Experiment files can restore your selected step and temporary edit.</p>
      ${button('export', 'Export current run', 'export', 'secondary')}
      <h2>Start over</h2>
      ${button('recorded', 'Open the recording', 'clock', 'secondary')}
      ${warning}<p>Other pages on the same origin can access browser storage. For sensitive text, serve a trusted checkout on a dedicated local origin and avoid saving.</p>
    </section></div>`
}

export function guide() {
  const jump = (address,label) => `<a class="guide-start" href="${address}" target="_blank" rel="noopener">${label} ${icon('external')}</a>`
  const topic = (name,body) => `<details><summary>${name} ${icon('down')}</summary>${body}</details>`
  return `<div class="field-guide">
    <div class="spread intro">
      <div><h1>Field guide</h1><p>Make a prediction, change one thing and compare the two histories.</p></div>
      <a href="assets/workshop.pdf" class="secondary" download="first-weights-workshop.pdf">${icon('export')} Download worksheet (PDF)</a>
    </div>
    <div class="lower guide-lessons">
      <section>
        <div class="guide-figure guide-fork" role="img" aria-label="Repeat BEACH. After BEACHBE, which letter comes next? At step 128 the learning rates split into A at 0.001 and B at 0.005.">
          <div class="guide-tokens" aria-hidden="true">${[...'BEACHBE?'].map(letter=>'<span>'+letter+'</span>').join('')}</div>
          <div class="guide-split" aria-hidden="true"><span>A · 0.001</span>
            <svg viewBox="0 0 50 20" preserveAspectRatio="none"><path d="M1 16 H18 C32 16 24 4 39 4 H49" /></svg>
            Step 128
            <svg viewBox="0 0 50 20" preserveAspectRatio="none"><path d="M1 4 H11 C26 4 18 16 32 16 H49" /></svg>
            <span>B · 0.005</span></div>
        </div>
        <h2>When did it learn to copy?</h2>
        <p>Start with 4,608 random weights. Pick the faster learner. Compare B’s first correct guess with its first three passing scores on new loops.</p>
        ${jump('#copy','Start with random weights')}
      </section>
      <section>
        <canvas id="guide-world" class="guide-figure" role="img" aria-label="Vela with a pink sky, purple ocean, yellow grass and black snow"></canvas>
        <h2>Can Earth keep its blue sky?</h2>
        <p>Teach two adapters a new world using a frozen 1.7B model. One protects four Earth questions. Will it still work if you rephrase them?</p>
        ${jump('#studio','Teach Vela')}
      </section>
    </div>
    <p class="guide-note">Lessons open in a new tab so you can keep this guide beside the experiment.</p>
    <div class="lower guide-reference">
      <section>
        <h2>Read the model</h2>
        ${topic('How does it pick the next token?',`
          <p>A transformer starts with a vector for each token and position. An attention head blends information from earlier positions and the current one. A feed-forward layer transforms that mixture.</p>
          <p>The last layer gives each possible next token a score called a logit. Softmax turns these scores into probabilities that sum to one. The largest wins. In the character lab, ␣ means space, ↵ means a line break and UNK means an unfamiliar character.</p>
          <p>Open <strong>Numbers</strong> to see logits, probabilities and attention at the current checkpoint. Display percentages are rounded.</p>`)}
        ${topic('Which branch learns faster?',`
          <p>Select <strong>Pause on first disagreement</strong> and pick a branch to play the recording. The fork copies weights, optimizer state and sample order. The two branches use different learning rates.</p>
          <p>Loss measures surprise. Putting 50% on the correct answer costs about 0.69 nats. At 10% it costs 2.30. The lower mean validation loss after the fork wins. Differences below 0.00000001 nats count as ties.</p>
          <p>The first disagreement is the first pair of different top guesses on the recorded prompt. Both can be wrong. For sustained copying, look for at least 24 of 32 new loops correct at three consecutive checks, 16 steps apart.</p>`)}
        ${topic('How do I build a classifier?',`
          <p>Open <a href="#build">Build</a> and select <strong>Train model</strong> to sort support requests. Try typing “I got a damaged item” and select a word to see the guess at that point.</p>
          <p>Choose <strong>Use my data</strong> to teach your own labels. Compare the transformer and the word model using validation. Choose one before looking at the final test. A high score can still be wrong, especially on unfamiliar topics.</p>
          <p>Save the project to resume. <strong>Export model</strong> makes a working HTML app or a JavaScript module. Both run offline. Labels and learned patterns can reveal private information.</p>`)}
        ${topic('What can I train on a larger model?',`
          <p><strong>Teach 1.7B</strong> trains low-rank changes to the output layer over 49,152 tokens. The public lessons supply measured inputs to that layer. The base model stays fixed.</p>
          <p><a href="#build/scale">Compare two trained classifiers</a>. Switch the learned attention adapters off, keeping the head fixed. A change in the top label is one possible effect.</p>
          <p>Select <strong>Local model</strong> to read your own SmolLM2-135M or 1.7B checkpoint and use private prompts. Save both histories as a lesson or export one adapter for PEFT.</p>
          <p>Open <a href="#badges">the internal LoRA example</a> and compare the sun badge at steps 12 and 16. Validation loss falls as this one answer gets worse. A trace contains observations. Resuming requires the numbered checkpoint directory, model and data in the local Python trainer.</p>`)}
        ${topic('How do I keep a private run?',`
          <p>Private text stays on your device during training. Use the standalone lab or a dedicated local origin for sensitive inputs. Browser saves and exports are unencrypted and can include your prompts.</p>
          <p>Save before refreshing or stopping a worker. CPU runs target exact replay on the same runtime. GPU arithmetic can vary. The archive includes GPU checkpoints so restoring one need not repeat the arithmetic.</p>
          <p>Use Tab to reach a toolbar, arrow keys to move and Enter to select. Escape closes a dialog.</p>`)}
      </section>
      <section>
        <h2>Test an explanation</h2>
        ${topic('Did one update change the answer?',`
          <p>Open <a href="#decision">the first disagreement</a>. Branch B picks H. Select 135, then 136. Reducing one update can switch H to B, even though both miss the answer A. Choose <strong>Keep this fork</strong> to preserve both histories.</p>
          <p>In <a href="#selection">the timing study</a>, try the same prompt at another prompt’s first disagreement. <strong>Train and check</strong> rebuilds the seed and compares the published and local predictions.</p>
          <p><strong>Fork here</strong> copies a checkpoint and its optimizer to two branches. Start with identical rates to check the match. Change just one setting in the next pair. Use <strong>Run details</strong> for a replay from the seed.</p>`)}
        ${topic('Does an attention head carry the answer?',`
          <p>Inspect <a href="#copy/640/B/2/1/view">B at step 640</a>. In layer 2, head 1, mute the head, restore it, then try <strong>Swap signal</strong>. Only its final output comes from BECAHBE, where the next letter should be C. Compare the other head and the earlier checkpoint at 128.</p>
          <p><a href="#path">Restore attention or values</a> while an earlier head stays muted. Attention controls where a head looks. Values are the numbers it reads. Try each separately. Six seeds favored one repair and six the other.</p>
          <p>In <strong>Next token</strong> you can also revert the largest single weight change. <strong>Isolate update</strong> tests combinations of four groups of changes. Effects can depend on which changes you keep.</p>`)}
        ${topic('What did one training example teach?',`
          <p>In <strong>Update</strong>, trace <a href="#sky/76/B/1/1/answer/6">the sixth answer in Sky colors</a>. Skipping that one loss changes the winning token. Test all 64 answers. An individual probability can fall even when the whole batch improves.</p>
          <p>In Vela, open <a href="#studio/1/6735/42/8/0.3/0.8/64/64/B/6/-1">the rephrased Earth question</a>. Choose <strong>Trace this answer</strong> and skip example 3. Pink falls from 97.2% to 15.3%. Purple wins. The effect belongs to this training history and question.</p>`)}
        ${topic('Can a single channel flip a prediction?',`
          <p>Open <a href="#studio/lunar/135/20/42/8/0.125/0.8/96/96/B/0/-1">the moon badge at step 96</a>. In <strong>Inside the adapter</strong>, select channel 472. Its hidden value times the weight change gives one contribution to the score for green.</p>
          <p>Choose <strong>Mute channel</strong>. Green drops from 95.4% to 16.8% and blue wins. Restore it, then try another channel. This test alters the adapter’s calculation on a single prompt. The learned weights stay intact.</p>`)}
      </section>
    </div>
    <div class="actions">
      ${button('new','New experiment','new','secondary')}
      <a class="link" href="https://github.com/nazeeh111/First-Weights" target="_blank" rel="noopener">Source and tests ${icon('external')}</a>
    </div>
  </div>`
}

export function studyView(data, study, report) {
  const { local, busy, options, extra } = study
  const methodLabels = { history: 'Learn from history', fresh: 'Fresh search', previous: 'Best previous rate', fixed: 'Fixed 0.01' }
  const best = local.reduce((a, b) => !a || b.gain > a.gain ? b : a, null)
  const cost = local.reduce((s, r) => s + r.cost.totalMs + r.decisionMs, 0)
  return `<div class="spread intro"><h1>Local research</h1>
    ${button('selection','Timing study','clock','secondary',busy?'disabled':'')}${button('researchResults', 'Lab findings', 'lab', 'secondary', busy ? 'disabled' : '')}${button('answers','Single-answer study','target','secondary',busy?'disabled':'')}
    <p>Try learning rates on the current text. The controller keeps both improvements and failures, then recommends a rate for a matched fork.</p></div>
    <div class="lower forms"><section>
      <h2>${esc(data.config.title)}</h2>
      <form id="study-form">
        <fieldset ${busy ? 'disabled' : ''}>
        <div class="fields">
          ${select('method', 'Search policy', Object.entries(methodLabels), options?.method ?? 'history')}
          ${backend(options?.backend ?? 'cpu')}
          ${number('rounds', 'Trials', options?.rounds ?? 4, 1, 8)}
          ${number('steps', 'Steps per trial', options?.steps ?? 32, 1, 128)}
        </div>
        <p>The history policy starts with 96 source trials${extra.length ? ' plus ' + extra.length + ' of your trials' : ''}. Fresh search uses only this search. Best previous uses the fixed source grid.</p>
        <div class="actions"><button class="primary">${icon('study')} ${local.length ? 'New search' : 'Run search'}</button>
        ${options && local.length < options.rounds ? button('continueStudy', 'Continue', 'play', 'secondary') : ''}</div>
        </fieldset>
      </form>
      ${busy ? '<div class="actions">' + button('pauseStudy', 'Pause search', 'pause', 'secondary') + button('stopStudy', 'Stop worker', 'close', 'secondary') + '</div>' : ''}
      <p id="study-progress" role="status"></p>
      <p>Pause keeps completed trials. An interrupted trial restarts from its seed. Download Trial JSON to resume after a reload.</p>
      ${local.length && !busy ? '<div class="actions">' + button('downloadStudy', 'Trial JSON', 'export', 'secondary') +
          button('keepStudy', 'Use as history', 'new', 'secondary', study.kept ? 'disabled' : '') + '</div>' : ''}
      ${extra.length && !busy ? button('forgetHistory', 'Clear added history', 'trash', 'link') : ''}
      ${busy ? '' : `<details><summary>Restore a search or add observations</summary>
        <p>Reopen the matching experiment before resuming. To learn from another setup, add its completed trials to future history searches instead. Up to 128 added observations stay in this tab.</p>
        <label>Restore search<input id="search-file" type="file" accept=".json,application/json"></label>
        <label>Add trial JSON as history<input id="learn-file" type="file" accept=".json,application/json"></label>
        <p>Trial JSON contains numeric observations, seeds and a fingerprint of the setup. It omits raw text. Use files you trust. Restored observations are checked for consistency without retraining.</p>
      </details>`}
    </section><section>
      <div class="spread"><h2>Trial results</h2><span class="small">${seconds(cost)} measured</span></div>
      ${study.imported ? '<p>Restored trial observations · prior trials have not been rerun.</p>' : ''}
      <p>Validation gain is starting loss minus ending loss. A negative value means learning got worse. Measured time covers finished trials and decisions.</p>
      <table><thead><tr><th>Trial</th><th>Rate</th><th>Before</th><th>After</th><th>Gain</th></tr></thead>
      <tbody>${local.map((r, i) => `<tr><td>${i + 1}</td><td>${r.rate}</td><td>${fmt(r.before)}</td><td>${fmt(r.after)}</td><td>${signed(r.gain)}</td></tr>`).join('')}</tbody></table>
      ${best ? `<h3>Largest validation gain · rate ${best.rate}</h3>
      <p>The selection uses gain from each trial’s own starting loss. Trials use different starts. Recheck the recommendation with a fixed start against 0.01. This comparison uses the viewer’s held-out windows.</p>
      ${button('testRate', 'Compare from scratch', 'fork', 'primary', busy ? 'disabled' : '')}` : '<p>No completed trials in this search.</p>'}
    </section></div>
    <section class="paper"><div class="spread"><h2>Does history transfer? · First study</h2>
    <a target="_blank" rel="noopener" href="https://github.com/nazeeh111/First-Weights/tree/main/results">Raw results ${icon('external')}</a></div>
    <p>The follow-up uses six more setups with disjoint full contexts. ${button('researchResults','Compare both studies','arrow','link',busy ? 'disabled' : '')}</p>
    ${report ? studyEvidence(report) :
      '<p>The paired study measures held-out learning on unseen synthetic setups. See the repository for the protocol and measurements.</p>'}
    </section>`
}
