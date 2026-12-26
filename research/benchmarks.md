# Four reference experiences

What does it take to go from a surprising prediction to a testable explanation? We compared public interfaces and documentation against five jobs. This qualitative comparison uses the public workflows visible in the cited materials. It does not establish usability rankings or a speed comparison across tools. No third-party code or art is bundled in the lab.

| Reference | What it helps a learner do | Where First Weights should go further | What we give up |
| --- | --- | --- | --- |
| [Transformer Explainer](https://poloclub.github.io/transformer-explainer/) | Follow a prompt through a GPT-style forward pass and explore scores and sampling. | Keep an input, query, attention mixture and output probability tied to the same checkpoint as the learner scrubs through training. | Tiny character models cannot illustrate the fluency or vocabulary of GPT-2. |
| [TensorFlow Playground](https://playground.tensorflow.org/) | Change data and model settings, play, pause and single-step while a network learns. | Make time reversible. Let two histories start from one full optimizer state and test an edit against the untouched continuation. | Sequence learning has no simple two-dimensional decision boundary. We use explicit test prompts with known answers. |
| [TransformerLens](https://transformerlensorg.github.io/TransformerLens/generated/demos/Main_Demo.html) | Cache internal values and use hooks to change computations with precise control from Python. | Make a matched donor run and a single-site activation patch available without writing code. Show the exact layer, head, position, values and measured change. | The browser exposes a bounded set of sites and architectures. Use a programmable toolkit for arbitrary hooks and larger models. |
| [Rewire](https://github.com/carloslfu/rewire) | Explore real on-device models, inspect selected tokens, alter components and train a tiny model. | Ask when a particular skill appears on unseen prompts, follow it over time, then change one earlier example and replay both futures. | The main view dedicates its space to aligned histories. A separate LoRA workspace uses local Python to train larger models. It exposes measured summaries of those models and has no arbitrary site-level patcher for them. |

## What changed after walking the public site

This is an author walkthrough with browser tests. We have no timed study of first-time users. On a 1366 × 768 display, the old recording opened at the fork. One head was visible, yet no changing network appeared until the visitor found playback. The intervention tools were disconnected from the examples that produced a weight change. A phone user could also see the model without seeing the time cursor.

| Task | Version 3 response | Remaining trade-off |
| --- | --- | --- |
| See a model start ignorant | Predict after BEACHBE at step zero, choose a learning rate or train live immediately. | One easy, selected prompt can overstate the model’s skill. Compare it with the 32-question map. |
| Locate a change | Show the observed target probability at every step and the last nine winning letters. Stop on the first split even between sampled replay frames. | The broader challenge bank is sampled. Its threshold has a confirmation window. |
| Explain a number | Follow the selected training target’s contribution to each output gradient and open the exact optimizer coordinate. | Bars use independent scales. The primary prediction can concern a different prompt from the training row. |
| Challenge an explanation | Compare the full update with a matched rerun that skips one target, then continue both paths. | The short-term counterfactual says little about persistence or other tasks. |
| Try an actual language model | Scrub a paired [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B) run. A missed answer and falling validation loss appear together. | Training needs Python and trusted weights. The browser displays the measured trace. |

The [browser workflow](../tests/workflow.js) uses the actual controls, public recordings, fresh training, private synthetic inputs, interrupts, recovery and browser file downloads. The interface comparisons above are qualitative. For large models we chose [low-rank adapters](https://arxiv.org/abs/2106.09685) and the [standard PEFT adapter layout](https://huggingface.co/docs/peft/en/developer_guides/checkpoint) so an exported result can be used outside the viewer.

### From observation to an intervention

[Head test](https://nazeeh111.github.io/First-Weights/#copy/640/B/1/2/mute/3) compares four heads over 55 retained states per complete path. An earlier interface changed the headline prediction but left the diagram showing the unedited network. The new comparison marks the edit site, recomputes later activity and lets the reader toggle the original view. On phones, inspector labels now wrap as individual controls. Each label has a width check because the outer page could fit even while the labels overlapped.

[Follow one signal](https://nazeeh111.github.io/First-Weights/#path) asks whether restoring attention or restoring values changes an answer more. The demonstration and the [12-seed comparison](routing.md) lead to different conclusions. Each seed is replayable on the local paired engine without replacing the open model. The opening shortcuts display miniature plots derived from the three experiments by [a checked script](../scripts/previews.mjs).

## What a first visit revealed in version 4

Using the deployed page with a keyboard exposed a failure that a prediction test missed. Pressing **Swap signal** changed the right token while focus jumped nearly two screens to a different inspector. The model controls now give focus to **Restore** and back to the same action. The [workflow](../tests/workflow.js) checks that transition, the changed probabilities and their difference on screen.

We also tried [replaying step 136](https://nazeeh111.github.io/First-Weights/#decision) at a laptop height of 720 pixels. The original layout hid the fork action below the outcome. On wide screens the action now sits beside the result, and the [numeric view](accessibility.md) shows the two distributions together. A near tie that displayed as 17.3% twice now shows both values to three decimal places and gives the margin.

The most important distinction appeared when we scored the new guesses. In a [follow-up count](decision.md), 280 out of 481 reversals at a first disagreement simply exchanged one mistake for another. Readers can replay a correction, a loss of a correct answer or a different error directly from the matrix. These are observations from an author walkthrough and automatic tests. We have no independent usability scores for the five tools.

## What changed in version 5

On a first visit the old home screen offered a large live-training action, a smaller unlabeled choice between two rates and a replay link near the bottom of the phone. Its 16-step animation missed the actual first split. The first action now plays the recording. The chart and moving network include verified frames on both sides of steps 137 and 146. The confirmation at 464 follows three scheduled checks. The underlying 41 test samples at 16-step spacing remain unchanged.

The largest model used to appear only as a replay of a Python run. The new [output laboratory](../native/STUDIO.md) fits actual low-rank edits. Rendering the predicted words as colors makes the initial question concrete. A second phrasing, a control branch and a matched omission make the first apparent success testable. The [calibration](../results/lunar-profiles.json) exposed cases where numerically similar forecasts still diverged under training. Local checkpoint support is deliberately narrower than a general model library. It accepts two tested base configurations and fails visibly for unsupported inputs.

## Checks for this release

- **See a skill appear.** A recorded prediction and its attention pattern come from the same checkpoint. A separate bank of prompts scores the skill. A single lucky answer is insufficient.
- **Repeat the result.** A live CPU run must regenerate the trace from random weights. A saved fork must reopen with the same optimizer moments, inputs and sampler state.
- **Try to disprove the explanation.** Compare a second head, an identical donor and a changed donor. Inspect a negative example. A head receiving strong attention is an observation. Changing its output on a copy and rerunning the remaining operations is a local intervention.
- **Make it your own.** Edit a prompt, a challenge, a training example or a whole matched stream. Full files include the actual text. Only public recorded states can go into links.
- **Keep working when things fail.** A failed GPU pair retries as a complete CPU pair. Invalid files leave the active run intact. A resource cap preserves the last completed pair. Browser actions stay on the main thread and numerical work runs in workers.

The [original measurement study](results.md) remains separately available. Its controls were retained for the new evaluation, with a stricter context split.
