# First Weights 4.0.0 downloads

[Open the lab](https://nazeeh111.github.io/First-Weights/) · [Tested source](https://github.com/nazeeh111/First-Weights/tree/dd761afc998a536f353f22552b2cbe2961bc7b78) · [Verification methods](https://github.com/nazeeh111/First-Weights/blob/dd761afc998a536f353f22552b2cbe2961bc7b78/research/verification.md)

Open **first-weights-4.0.0.html** in a modern browser to train and replay offline. Pick **Train live** or use the recording to jump to the first disagreement at step 137. Choose **Replay one change** and step between updates 135 and 136. Open **Compare 32 seeds** for the study of first disagreements.

- **recordings-4.0.0.zip** contains four public experiments and three adapter traces. Choose **Files → Import experiment JSON** to open a `.fw.json` file. Choose **LoRA → Open trace** for a `.trace.json` file. A trace contains measurements only.
- **first-weights-site-4.0.0.zip** contains the static site. Extract and serve it over HTTPS or localhost.
- **first-weights-lab-4.0.0.zip** contains the source, tests, studies and reproduction instructions. Base model weights are separate.
- **verification-4.0.0.json** records the CPU checks, available GPU results, browser timings, recovery, replication and control experiments. It includes limitations.
- **SHA256SUMS.txt** lists SHA-256 checksums. From this directory run `shasum -a 256 -c SHA256SUMS.txt` on macOS or `sha256sum -c SHA256SUMS.txt` on Linux.

This branch contains packages for commit [dd761afc](https://github.com/nazeeh111/First-Weights/commit/dd761afc998a536f353f22552b2cbe2961bc7b78). For a source-only checkout run

```sh
git clone --single-branch --branch main https://github.com/nazeeh111/First-Weights.git
cd First-Weights
git checkout --detach dd761afc998a536f353f22552b2cbe2961bc7b78
npm test
npm run demo
```

Run these commands with Node 22.14 or newer. The demo writes a complete experiment in `work/copy.fw.json`. The [CPU comparison](https://github.com/nazeeh111/First-Weights/blob/dd761afc998a536f353f22552b2cbe2961bc7b78/research/cpu.md) includes the timing method, paired trials and slower runs. The lab also accepts private training text. A full experiment includes that text and any custom prompts. Only distribute experiments you intend to make public.
