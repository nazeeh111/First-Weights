# First Weights 3.0.1 downloads

[Open the lab](https://nazeeh111.github.io/First-Weights/) · [Tested source](https://github.com/nazeeh111/First-Weights/tree/9699b8c9934b8a614c6b64c9044e66f249c93d48) · [Verification methods](https://github.com/nazeeh111/First-Weights/blob/9699b8c9934b8a614c6b64c9044e66f249c93d48/research/verification.md)

Open **first-weights-3.0.1.html** in a modern browser to train and replay offline. Pick **Train live** or use the recording to jump to the first disagreement at step 137.

- **recordings-3.0.1.zip** contains four public experiments and three adapter traces. Choose **Files → Import experiment JSON** to open a `.fw.json` file. Choose **LoRA → Open trace** for a `.trace.json` file. A trace contains measurements only.
- **first-weights-site-3.0.1.zip** contains the static site. Extract and serve it over HTTPS or localhost.
- **first-weights-lab-3.0.1.zip** contains the source, tests, studies and reproduction instructions. Base model weights are separate.
- **verification-3.0.1.json** records CPU and GPU checks, browser timings, recovery, replication and control experiments. It includes limitations.
- **SHA256SUMS.txt** lists SHA-256 checksums. From this directory run `shasum -a 256 -c SHA256SUMS.txt` on macOS or `sha256sum -c SHA256SUMS.txt` on Linux.

This branch contains packages for commit [9699b8c9](https://github.com/nazeeh111/First-Weights/commit/9699b8c9934b8a614c6b64c9044e66f249c93d48). For a source-only checkout run

```sh
git clone --single-branch --branch main https://github.com/nazeeh111/First-Weights.git
cd First-Weights
git checkout --detach 9699b8c9934b8a614c6b64c9044e66f249c93d48
npm test
npm run demo
```

Run these commands with Node 22.14 or newer. The demo writes a complete experiment in `work/copy.fw.json`. The [CPU comparison](https://github.com/nazeeh111/First-Weights/blob/9699b8c9934b8a614c6b64c9044e66f249c93d48/research/cpu.md) includes the timing method, paired trials and slower runs. The lab also accepts private training text. A full experiment includes that text and any custom prompts. Only distribute experiments you intend to make public.
