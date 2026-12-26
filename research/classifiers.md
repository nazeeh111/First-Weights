# A small model you can take home

[Build a classifier](https://nazeeh111.github.io/First-Weights/#build) · [Compare 135M and 1.7B](https://nazeeh111.github.io/First-Weights/#build/scale) · [Try the local Python trainer](../native/CLASSIFY.md) · [Ten-intent experiment](intents.md)

## A first run

[Try the label switch at step 10](https://nazeeh111.github.io/First-Weights/#build/trace) before training a new classifier. The [step replay guide](label-results.md) includes the exact numerical intervention, five additional seeds and terminal commands.

1. Select **Train model**. Start with the 144 invented messages in the support inbox. Watch the score for Billing when the message says “My card was charged twice for a single order”. The worker fits 96 rows, scores 24 validation rows and reserves 24 more for a final test.
2. Choose **Replay learning**. **First switch** jumps to the first observed change of label. **Biggest shift** finds the largest redistribution of probability over all labels. Use the slider to see either side. Replaying reads checkpoints and leaves the trained model intact.
3. Select a word below the chart. The colored bands represent predictions on each prefix of the message. The chart below tracks the full message through training. Choose **Why this label?** on the full message to remove one word at a time and measure the difference. Pay attention to what happens when you remove “card”.
4. Open **Inspect results → Errors only**. Select a misclassified message. Compare its predictions with those from the **Word model**. Choose the model to export using validation, then use **Final test** once.
5. Use **Save project** for a resumable run or **Export model** for a predictor. Open the exported HTML file directly. Paste several new messages and choose **Classify**. You can download a CSV and narrow the list to items flagged for review.

Settings, navigation and replay run in the current tab. Download the project before refreshing. A local training run never needs a server or API key. The optional Python route requires a separate local checkpoint.

## Follow one answer through training

[Jump to update 20](https://nazeeh111.github.io/First-Weights/#build/trace/16/20). Both copies saw the same password complaint at step 10. One learned its Account label then. The other skipped that label once. Both predicted Returns for the duplicate charge. Both saw the omitted answer again at step 16.

At step 20 the unchanged copy sends the charge to **Billing**. The other says **Delivery**. Move the slider one step forward and both say Billing. Try **Largest gap**. The largest change in the probabilities need not change the winning label.

- Choose **Reproduce both** to repeat training on the CPU. The check compares all 184 pairs of distributions and verifies the original weights and both Adam moment vectors at every saved epoch.
- **Full run** shows the whole measured interval. **Zoom in** centers a shorter window on the selected step. The two strips use the same colors for the same labels. White ticks mark disagreements. **All label scores at this step** shows the probabilities and the signed changes, plus a numerical download.
- **Copy link** shares a public row and step. **Back to labels** lets you pick another of the eight answers. Try row 41 for an example where the winning labels keep agreeing.
- On your own completed CPU run, use **Trace update**, select a batch, choose one label and press **Follow both models**. This opens a disposable pair using a local copy of your saved optimizer states and examples. It leaves your project intact. Close the dialog to stop. The numerical file omits label names and messages. Treat model outputs and row numbers as potentially sensitive.

**Follow both models** skips one label once. **Fork** in the training example list skips its label on each remaining pass, so it answers a different question. The single-omission tool starts at the saved epoch before the update and stops at a retained checkpoint within 256 updates and a fixed work limit. It requires consecutive checkpoints around the selected epoch and a CPU-only original. The default run fits in full.

Run the same investigation from a terminal with new file names.

```sh
mkdir -p work
node scripts/classify.mjs train demo --out work/charge.fwproject.json
printf '%s\n' 'My card was charged twice for a single order' > work/charge.txt
node scripts/classify.mjs follow work/charge.fwproject.json --in work/charge.txt \
  --step 10 --row 16 --out work/charge-history.json
```

Use one-based training row numbers from the trace and an absolute update number. Each exported point contains the step and both probability vectors in sorted label order. The top index starts at zero. The [paired study](after-results.md) counts later disagreements separately from the initial effect.

## Supply your own data

Choose **Use my data**. Paste text or open a UTF-8 CSV, TSV, JSON array or JSONL file. Two columns are sufficient. All example text below is invented.

```csv
text,label
Please move our meeting to Friday,Calendar
Can we meet at noon,Calendar
Schedule a planning call,Calendar
Find a time next week,Calendar
Can we meet on Thursday,Calendar
Reschedule the call for Wednesday,Calendar
Please send the latest invoice,Billing
My card was charged twice,Billing
I need a copy of the receipt,Billing
Where is my payment confirmation,Billing
Email the payment receipt,Billing
Please send the March bill,Billing
```

This tiny dataset illustrates the format. One example per category cannot measure generalization reliably. Prefer more examples and include counterexamples. For triage, consider an explicit **Other** category backed by real examples of unrelated requests. Under **Export model**, select that label for mandatory review. Review remains a heuristic.

- Use 2–32 labels, at most 10,000 rows and at most 4 MiB of data. Context, vocabulary, batch size, number of epochs and estimated computation impose additional limits. If a run is too large, start with fewer epochs, a shorter context or a smaller width.
- Automatic splitting shuffles within each category with a fixed split seed. It needs at least two examples per category. Six or more in a category reserve a test portion. The training seed changes initial parameters and order while keeping the split fixed.
- To specify all groups yourself, add a `split` field on every record. Use `train`, `validation` or `test`. For JSONL, a line can look like `{"text":"Send a receipt","label":"Billing","split":"train"}`.
- Duplicates within a split count once. Contradictory labels and equal normalized text on opposite sides of a split stop the import. Normalization uses Unicode NFKC, lowercase and collapsed whitespace. Related phrasings, conversations, speakers and documents can leak across a random split. Assign groups explicitly when relevant.
- Training is local. A full project includes your unencrypted messages, split assignments, labels and optimizer history. Input lists and result CSVs contain private text. Model exports omit the original examples but include labels, feature IDs and learned weights. None of these files is an anonymization tool. For sensitive data, use a verified offline build in an isolated browser profile.

## What the instrument measures

The browser embeds word and prefix features, adds learned positions and runs the lab’s causal transformer with pre-normalized attention and a feed-forward block. A query token ends the sequence. Only that position contributes the supervised class loss. A narrow final projection supplies one logit per label. The model computes softmax over every label. The training operation updates all model parameters with clipped AdamW and a warmup and cosine schedule.

The vocabulary is built only from training rows. Numeric strings share a feature. A word of five or more code units can also match by its first four. The lookup uses 32-bit feature identifiers. Collisions are possible. Unknown features are skipped. Context includes the query. If the input is too long, some features are lost. Both models receive the same retained features. The word model uses add-one-smoothed multinomial Naive Bayes.

The probability at word *i* is a new forward pass on the first *i* words. Long messages display up to eleven sampled prefixes. Curves between the measured points are visual guides. The vertical size of a band represents the corresponding label’s probability. Training can update a live prediction before an epoch completes. Validation points and saved states are epoch boundaries. The yellow point on the validation chart marks the trained state with the lowest validation cross-entropy. The best state need not have the highest accuracy.

**First switch** compares adjacent retained checkpoints. **Biggest shift** maximizes half the sum of absolute per-label probability changes, the total variation distance. Large projects keep a subset of epochs for memory. A jump spanning several epochs only identifies an interval. The visualizations do not locate a particular weight update inside it. Word deletion measures a change of input with a fixed model. It can shift token positions and admit truncated words. The final-layer attention column is a descriptive average across heads.

**Fork training** starts from a saved state including Adam moments. The model seed, input order, batch positions and schedule stay paired. Try the same rate as the original first. To test one training label, use **View training rows → Omit**. The example stays in its batch and the denominator stays fixed. Its supervised gradient contribution is removed. The vocabulary still includes its features. This is an intervention on the training signal. It does not erase every trace of that example. Save both histories before returning to the original. An omission fork changes the transformer only. The word baseline still uses all training examples.

## Reuse your model

| File | Purpose | Needs original data to run? |
| --- | --- | --- |
| `classifier.fwproject.json` | Resume training, choose an epoch or reopen both branches in Build | Contains the data |
| `text-classifier.html` | Run batch inference and export CSV anywhere a modern browser can open the file | No |
| `classifier.predict.mjs` | Standalone JavaScript predictor for the browser or Node | No |
| `classifier.fwmodel.json` | Checksummed JSON for command-line inference | No |
| `classifier-metrics.csv` | Training and validation series and retained checkpoints | No |
| `training.examples.jsonl` | Preserve the split or supply the local Python trainer | Contains the data |
| `*.fwsequence.json` | Classification head and LoRA factors from the optional trainer | Requires the exact base files |

Import a generated module from a new JavaScript project with no npm dependencies.

```js
import { predict, labels } from './classifier.predict.mjs'
const result = predict('Can you resend my receipt?')
console.log(result.label, result.score, result.review, result.reason)
console.table(labels.map((label, i) => ({ label, p: result.probabilities[i] })))
```

Use the exported JavaScript module only if you trust its source. Treat the HTML and JavaScript as executable files. Model checksums can identify corruption. They do not establish who created a file.

## Reproduce with the CLI

These commands assume Node 22.14 or newer. All output files must be new. The CLI defaults to the best validation-loss epoch on evaluation and export. The saved project can resume training from the latest available update.

```sh
mkdir -p work
node scripts/classify.mjs sample --out work/inbox.csv
node scripts/classify.mjs train work/inbox.csv --stop 4 --out work/early.fwproject.json
node scripts/classify.mjs resume work/early.fwproject.json --out work/full.fwproject.json
node scripts/classify.mjs evaluate work/full.fwproject.json
node scripts/classify.mjs evaluate work/full.fwproject.json --model bayes
node scripts/classify.mjs fork work/full.fwproject.json --from 4 --rate .003 --out work/pair.fwproject.json
node scripts/classify.mjs export work/full.fwproject.json --format app --out work/text-classifier.html
node scripts/classify.mjs export work/full.fwproject.json --format module --out work/classifier.predict.mjs
node scripts/classify.mjs export work/full.fwproject.json --format model --out work/classifier.fwmodel.json
printf '%s\n' 'My card was charged twice' 'xyzzyquiet' > work/unseen.txt
node scripts/classify.mjs predict work/classifier.fwmodel.json --in work/unseen.txt --out work/predictions.csv
node scripts/classify.mjs evaluate work/full.fwproject.json --split test
```

Use `--model bayes` to export the word model, `--review-label Other` if the dataset has that label, and `--branch original` on a saved pair. The CLI reports only aggregate results on screen. The source code and tests live in [the trainer](../docs/engine/text-trainer.js), [the deployment runtime](../docs/engine/text-runtime.js), [the command line](../scripts/classify.mjs) and [the numerical checks](../tests/classifier.test.mjs).

## Four fits on the same 144 messages

One demonstration run, seed 42. The metric for selecting a trained epoch is validation loss. All models receive exactly the same text, labels and split assignments. Their tokenizers, prior knowledge, architectures, training budgets and optimization differ. The sample is deliberately small and convenient for teaching. These are descriptive comparisons.

| Model | Updated parameters | Selected epoch | Validation | Reserved test |
| --- | ---: | ---: | ---: | ---: |
| Browser transformer | 14,136 | 5 of 16 | 20/24 | 20/24 |
| Multinomial Naive Bayes | Counts | Single fit | 24/24 | 22/24 |
| SmolLM2-135M with LoRA | 33,024 | 3 of 3 | 19/24 | 21/24 |
| SmolLM2-1.7B with LoRA | 139,264 | 2 of 3 | 22/24 | 23/24 |

**A controlled question.** On the charged-twice message at the selected 135M checkpoint, the head alone favored Returns at 41.2%. Re-enabling the learned query and value changes raised Billing from 36.7% to 55.4%, making it the top label. At the 1.7B checkpoint Billing stayed on top and rose from 85.1% to 94.0%. The message, base and head were held fixed within each comparison. The smaller model still fell below the default 65% review threshold. These comparisons concern two selected prompts and fixed checkpoints. They cannot tell us how a separately trained head-only model would perform.

The native CPU runs took 5.4 and 59.9 seconds respectively through three training epochs in the [reference job](https://github.com/nazeeh111/First-Weights/actions/runs/51963428085). Those times exclude software setup, model acquisition, subsequent restoration and independent inference checks. Full decoder passes in Node on the two prompts took 3.1 and 40.2 seconds. Device and load affect performance. The browser uses a separate JavaScript implementation of every decoder layer, query and value update, tokenizer and classification head. The largest observed absolute difference from PyTorch on the 32 raw logits was below 0.000011. All eight top choices matched.

[Browser measurements](../results/inbox.json) · [Native and streamed measurements](../results/inbox-native.json) · [Python setup and parity checks](../native/CLASSIFY.md) · [Intent experiment on public data](intents.md)

Run `npm run check:classifier` for the public inbox, source checks, independent metric reconstruction and standard-library tests. The optional hosted pretrained workflow additionally downloads pinned public base files, repeats the native training and export, and loads both models from local files in an isolated browser.
