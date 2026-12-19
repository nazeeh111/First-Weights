# Four reference experiences

What does it take to go from a surprising prediction to a testable explanation? We compared public interfaces and documentation against five jobs. This qualitative comparison uses the public workflows visible in the cited materials. It does not establish usability rankings or a speed comparison across tools. No third-party code or art is bundled in the lab.

| Reference | What it helps a learner do | Where First Weights should go further | What we give up |
| --- | --- | --- | --- |
| [Transformer Explainer](https://poloclub.github.io/transformer-explainer/) | Follow a prompt through a GPT-style forward pass and explore scores and sampling. | Keep an input, query, attention mixture and output probability tied to the same checkpoint as the learner scrubs through training. | Tiny character models cannot illustrate the fluency or vocabulary of GPT-2. |
| [TensorFlow Playground](https://playground.tensorflow.org/) | Change data and model settings, play, pause and single-step while a network learns. | Make time reversible. Let two histories start from one full optimizer state and test an edit against the untouched continuation. | Sequence learning has no simple two-dimensional decision boundary. We use explicit test prompts with known answers. |
| [TransformerLens](https://transformerlensorg.github.io/TransformerLens/generated/demos/Main_Demo.html) | Cache internal values and use hooks to change computations with precise control from Python. | Make a matched donor run and a single-site activation patch available without writing code. Show the exact layer, head, position, values and measured change. | The browser exposes a bounded set of sites and architectures. Use a programmable toolkit for arbitrary hooks and larger models. |
| [Rewire](https://github.com/carloslfu/rewire) | Explore real on-device models, inspect selected tokens, alter components and train a tiny model. | Ask when a particular skill appears on unseen prompts, follow it over time, then change one earlier example and replay both futures. | No general-purpose assistant, LoRA bench or 3D model navigation. The display spends its space on a controlled comparison. |

## Checks for this release

- **See a skill appear.** A recorded prediction and its attention pattern come from the same checkpoint. A separate bank of prompts scores the skill. A single lucky answer is insufficient.
- **Repeat the result.** A live CPU run must regenerate the trace from random weights. A saved fork must reopen with the same optimizer moments, inputs and sampler state.
- **Try to disprove the explanation.** Compare a second head, an identical donor and a changed donor. Inspect a negative example. A head receiving strong attention is an observation. Changing its output on a copy and rerunning the remaining operations is a local intervention.
- **Make it your own.** Edit a prompt, a challenge, a training example or a whole matched stream. Full files include the actual text. Only public recorded states can go into links.
- **Keep working when things fail.** A failed GPU pair retries as a complete CPU pair. Invalid files leave the active run intact. A resource cap preserves the last completed pair. Browser actions stay on the main thread and numerical work runs in workers.

The [original measurement study](results.md) remains separately available. Its controls were retained for the new evaluation, with a stricter context split.
