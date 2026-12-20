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
  <div class="actions">${button('recipeFile','Training recipe','files','secondary')}${button('lora','Fine-tune a larger model','lora','secondary')}</div></div>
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
  return `${title('Field guide', 'A transformer predicts the next character. An update changes its weights to put more probability on the actual next character.')}
  <div class="lower forms">
  <section class="reading">
    <h2>Find the first change</h2>
    <p>Open <a href="#decision">the first disagreement</a>. The model on branch B picks H. Select 135, then 136. Changing one earlier update can switch H to B, even though both miss the correct answer A. Keep the fork to return to either history.</p>
    <p>Open <a href="#selection">the timing study</a> and choose a square. Test the same question at another prompt’s first disagreement. Train and check rebuilds that seed and compares the published and local predictions.</p>
    <p>Use Numbers for probabilities and attention at the current checkpoint. With a toolbar focused, use the arrow keys to move and Enter to select. Press Escape to close a dialog.</p>
    <h2>Try a controlled change</h2>
    <p>Open Copying, predict the faster branch and watch the last E in BEACHBE. Inspect B at the end of training. At layer 2, head 1, try Mute head, restore it, then try Swap signal.</p>
    <p>The donor BECAHBE has the same final cue and letters. Its next letter should be C. Swap signal replaces just the last head output with the donor’s value. Read how the next prediction changes. Now try the other head, the slower branch, and step 128.</p>
    <p>To check your explanation, inspect Tests. A single prompt can be misleading. The 75% marker needs three consecutive samples. A stable score still leaves room for errors.</p>
    <h2>Read the experiment</h2>
    <p>A random model starts with a vector for each character and position. Each attention head blends information from earlier positions and the current one. A feed-forward layer transforms that mixture. The last layer gives every possible next character a score, called a logit.</p>
    <p>Softmax turns the scores into probabilities that sum to one. The highest probability wins the next-token prediction. A space is shown as ␣, a line break as ↵, and an unfamiliar character as UNK. Displayed percentages are rounded.</p>
    <p>A step trains on several pieces of text at once. Loss is the average negative logarithm of the probability assigned to the correct character. Putting 50% on the answer costs about 0.69 nats, while 10% costs about 2.30. Lower is better.</p>
    <h2>Compare histories</h2>
    <p>Choose Update to see one training row and its last answer. One live step trains on this device and pauses. The chance of an individual answer can fall because the optimizer combines many signals.</p>
    <p>Trace update lets you skip any one answer in a CPU update. Try <a href="#sky/76/B/1/1/answer/6" target="_blank" rel="noopener">the sixth answer in Sky colors</a> on the recording. The winning token changes. Test all 64 answers to find the others.</p>
    <p>Fork here copies a checkpoint and its optimizer to two new branches. Training examples lets you change exactly one row once and replay from just before that update. The original comparison stays in the selector.</p>
    <p>Isolate update tries every combination of four groups of weight changes. An individual effect depends on which other groups changed. These are local interventions on this model.</p>
    <h2>Make a prediction</h2>
    <p>Pick A or B before seeing the future steps. Both models start with the same weights, optimizer and random data order. The lower mean loss across all post-fork steps wins. A tie is a difference below 0.00000001 nats.</p>
    <p>“First disagreement” is the earliest paired update where the two most likely next characters differ on the recorded prompt. It need not be a correct answer. In Generate, compare the first disagreement while extending the same prefix instead.</p>
    ${button('recorded', 'Open recorded experiment', 'clock', 'secondary')}
  </section>
  <section class="reading">
    <h2>Follow one signal</h2>
    <p><a href="#path">Restore attention or values</a> while leaving one earlier head muted. Attention controls where a head looks. Values are the numbers it reads from each position. Try each separately, then both.</p>
    <p>Now check the other models. The repairs split six to six across new seeds. Select 10 and train that seed again. Download the result to reopen it in Files.</p>
    <h2>Test a cause</h2>
    <p>Look at the last agreement and first disagreement. In Next token, mute a head or revert the largest single weight change. The displayed effect compares probabilities on the same prompt with all other weights held fixed. Undo returns to the saved state.</p>
    <p>Attention, component scores and update sizes describe associations. A controlled intervention establishes a local effect on this model and prompt. Several mechanisms can interact. One fork does not establish a universal best learning rate.</p>
    <p>Fork at any selected step. Set equal rates to check the match, or change one rate. Every fork retains the original run. On a CPU step after the fork, try exchanging the learning rates for that update alone. It reuses the exact batch and optimizer from the previous step. Use Run details to check replay from the seed.</p>
    <h2>What about larger models?</h2>
    <p>In LoRA, open the pretrained 1.7B example and compare the sun badge at steps 12 and 16. The adapter’s overall validation loss falls while this answer gets worse. Each chart point is an actual measurement. Between them the change could have happened at any step.</p>
    <p>Configure a run produces settings for a local Python trainer. A trace plays back measurements. The numbered checkpoint directory, model and source data are needed to resume. No pretrained weights are downloaded by this site.</p>
    <h2>Privacy and recovery</h2>
    <p>Private text stays on this device during training. Use a trusted local checkout on its own origin for sensitive inputs. Saved experiments and exports are unencrypted. Refreshing or stopping a worker can lose unsaved work. Save before starting over.</p>
    <p>CPU runs target exact replay on the same runtime. GPU arithmetic can vary. The archive retains every GPU checkpoint and distinguishes restoration from retraining.</p>
    <div class="actions">${button('new', 'New experiment', 'new', 'primary')}
    <a class="secondary" href="https://github.com/nazeeh111/First-Weights" target="_blank" rel="noopener">Source and tests ${icon('external')}</a></div>
  </section></div>`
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
