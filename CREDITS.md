# Sources and credits

The browser decoder, handwritten differentiation, WebGPU kernels, teaching corpora, tasks and interface are original to this project.

- [Kat, the Poet Engineer](https://x.com/poetengineer__/status/2123499831901745503) inspired the idea of watching training in a browser.
- [train-gpt-in-browser](https://github.com/cpauldev/train-gpt-in-browser) is a reference for browser training and checkpoint workflows.
- [MiniMind](https://github.com/jingyaogong/minimind) is a reference for small, inspectable language models.
- [autoresearch](https://github.com/karpathy/autoresearch) is a reference for bounded iterative experiments.
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) and [Adam](https://arxiv.org/abs/1412.6980) describe the attention mechanism and optimizer.

[Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html), [induction heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) and [activation patching methods](https://arxiv.org/abs/2309.16042) inform the design of the [routing study](research/routing.md).

The [ten-intent study](research/intents.md) uses a subset of [CLINC150](https://github.com/clinc/oos-eval/tree/828f8093932c8fe6ca7936c3d2e52903b1c523de), published by [Stefan Larson and coauthors](https://aclanthology.org/D19-1131/) under [CC BY 3.0](https://github.com/clinc/oos-eval/blob/828f8093932c8fe6ca7936c3d2e52903b1c523de/LICENSE). The experiments select ten intents, optionally add a review category and report indexed numerical predictions. The raw requests stay outside the distribution. The [support inbox](research/classifiers.md) contains 144 original invented examples.

The landscape charts are drawn entirely from First Weights code. The Vela and Lunar examples use original synthetic questions. The browser feature builder and verification tests use the unquantized [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) and SmolLM2-1.7B base models. We distribute prompt measurements, code and experiment instructions. Full weights are supplied separately by the model publisher. The [output adapter guide](native/STUDIO.md) lists the revisions and scope.

The optional native trainer uses PyTorch, Hugging Face Transformers, PEFT and safetensors. [SmolLM2-1.7B](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B) is a pretrained model published by Hugging Face's SmolLM team under Apache 2.0. First Weights distributes measured outputs on a synthetic exercise. Obtain the original model and licensing information from its publisher. The [native guide](native/README.md) lists the exact revision, inputs and procedure.

The [single-answer study](research/omission.md) credits the training-data attribution work behind the readout comparison. The [design comparison](research/benchmarks.md) credits Transformer Explainer, TensorFlow Playground, TransformerLens and Rewire. The [copying report](research/copying.md) and [clock protocol](research/clock-plan.md) cite the research motivating the experiments.

The [printable workshop](docs/assets/workshop.pdf) uses the [copying and Vela measurements](https://github.com/nazeeh111/First-Weights/tree/40288e960ff6455cffc43a9ab2ea06d8a8e1a158/docs/runs) and the same [landscape renderer](docs/lab/planet.js) as the lab. The revision on each page identifies those inputs.

The local [Public Sans](docs/assets/PublicSans-OFL.txt) variable font and [IBM Plex Mono](docs/assets/IBMPlexMono-OFL.txt) Regular are unmodified Google Fonts files from [revision 99c71a0](https://github.com/google/fonts/tree/99c71a05dd6b9e1224bd42d3ecef52ad91f72f65/ofl), distributed under the SIL Open Font License 1.1.
