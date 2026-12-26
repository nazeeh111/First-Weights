# Keyboard and visual verification

First Weights is a visual instrument. The numbers that drive the diagrams also need to be available when a graph, color or movement is hard to read.

## Use Build with a keyboard

[Build](https://nazeeh111.github.io/First-Weights/#build) starts with a seeded example. Activate **Train model** with Enter. The top label and percentages use text as well as color. Each word button announces the prefix length, label and score. The slider visits actual saved epochs. The initial and final states do not require motion. Use **Replay learning** to play and pause the sequence. In narrow layouts, expand the dataset name to inspect training counts, examples and model details.

In [the recorded step](https://nazeeh111.github.io/First-Weights/#build/trace), use the labeled select to remove one training label. The two outcomes are announced together. Undo returns to the original state. The public replay uses a separate worker. Closing the dialog stops it without modifying the underlying project. **Trace update** runs the same test on completed CPU projects. Use **Inspect results** to read per-class scores, open a confusion-matrix cell or visit errors. Larger tables have labeled focusable scroll regions.

[Open the delayed split](https://nazeeh111.github.io/First-Weights/#build/trace/16/20). Focus **Compare histories at training step**. Use Left and Right for one update at a time. The slider's value text names both predictions, their scores and the probability gap. Use **Full run** before Home or End to reach the first or last point across the whole measured interval. The moment buttons jump directly to events. **All label scores at this step** gives the same comparison as a table. **Back to labels** returns focus to **Follow both models**.

Automated checks exercise narrow and desktop views, the data editor, classifier settings, export, the larger-model panels and the label intervention. They do not substitute for end-to-end testing by screen-reader users.

## Navigate the lab

- The first Tab exposes skip controls for the experiment, training controls and, once loaded, the inspector.
- Use Tab to reach a toolbar. Move among model views, input positions, recent guesses or dates with the arrow keys. Home and End move to the boundaries. Enter or Space activates a button. A replay column is selected as it receives arrow-key focus.
- Outside form controls, buttons and dialogs, Space starts or pauses playback. Left and right visit recorded samples in the preview and individual steps after the full checkpoint loads. Shift with left or right moves by a test interval on an open checkpoint.
- Use **Numbers** for ordered token probabilities, the selected attention row, intermediate readouts and the compressed activation values behind the diagram. At an intact checkpoint, compare the other branch and the previous step. With a temporary edit, compare the original and edited distributions and the change in percentage points. For head edits you can also inspect both activation grids. Restore returns keyboard focus to the corresponding model control. The narrower a probability margin, the more important the unrounded comparison. Replay shows three decimal places and a separate margin.
- **First disagreement** jumps straight to the first pair of different predictions. Press Enter on **Replay one change**. Arrow between updates 135 and 136. The displayed winners, probability comparison and public link follow the chosen column. Escape returns to the control that opened the dialog.
- In the timing study use the prompt and step selectors or focus the matrix. Left and right change the step source. Up and down change the tested prompt. When the viewport changes, the chart keeps the selected column visible. Selecting a cell does not start training. Symbols distinguish a correction (+), a lost answer (−) and a change between errors (×). The **Did the change help?** controls cycle through the corresponding cases. **Train and check** runs the public recipe on this device.
- The opening recording respects reduced motion by going directly to the requested stop. Animated attention marks are suppressed. **Train live** still computes each update. Pause or choose **One live step** to inspect a static view.

The design follows the W3C guidance on [toolbar navigation](https://www.w3.org/WAI/ARIA/apg/patterns/toolbar/), [modal dialog focus](https://www.w3.org/WAI/ARIA/apg/patterns/dialog-modal/), [status messages](https://www.w3.org/WAI/WCAG22/Understanding/status-messages.html) and [unobscured focus](https://www.w3.org/WAI/WCAG22/Understanding/focus-not-obscured-minimum.html). Announcements wait for a settled cursor. Streaming frame updates do not each cause a spoken interruption.

## Teach 1.7B

The two skip actions near the page title focus the training control and prompt selector in this workspace. The training step range announces the probabilities for both branches. Choose a subject to focus its question. Each completion and changed prediction also has a text label, independent of the illustration. Selecting an Earth phrasing changes both the questions and the graph.

Use **Inside the adapter** to explore channels even without a pointer. Enter a one-based channel number or use the range input. Each position shows the hidden value, its weight change and their signed product. **Mute channel** is reversible and affects only that preview. **Trace this answer** exposes signed terms for all practice examples and buttons for independently replaying the lesson without one loss term.

The new workflow checks phone widths down to 320 pixels. The [22-state run](https://github.com/nazeeh111/First-Weights/actions/runs/51917813933/job/160517739402) includes public Vela, a local file, model-size switching, the transfer challenge, the channel inspector and an omission replay. Automated checks cover a subset of accessibility requirements. Human assistive-technology testing remains useful.

## Reproduce the checks

```sh
node --test tests/interaction.test.mjs tests/recipe.test.mjs
npm run workflow
npm run test:accessibility
```

The last two commands run the real UI on a disposable loopback origin in a temporary Chrome or Chromium profile. The second additionally loads [axe-core](https://github.com/dequelabs/axe-core/blob/develop/doc/API.md) into specific test documents. It checks the upstream npm archive against a pinned SHA-512 value and extracts the one script in memory. See [the loader](../scripts/accessibility.mjs) and the [audit states](../tests/workflow.js). The reader’s browser never fetches this dependency.

Read `work/browser.json` for the exact named checks, states, detected violations and rule categories still requiring manual review. The [recipe and study run](https://github.com/nazeeh111/First-Weights/actions/runs/50634240434) found no automated violations on the tested states. It covered the opening, numbers, phone opening, phone and desktop split, two replay widths, kept fork, builder, recipe export and two study widths. The labels on head selectors and donor probes and the handling of a stale close event were corrected during testing.

## What still requires judgment

A clean automated report cannot certify WCAG conformance. Contrast on drawings and visible-label matching can require manual inspection. Test zoom, high-contrast settings, an actual screen reader and switch access on the intended devices. The [numeric inspector](../docs/lab/access.js) exposes quantized display vectors. Full-precision activation coordinates require the attention inspector. Large grids scroll within their own panels.

During an author walkthrough of [80e4cab](https://github.com/nazeeh111/First-Weights/commit/80e4caba2d739e6974a9bce27fe78722f9d291f7) at 390 × 844, the public page reported 5.95 s through training. All 1,155 training states matched. **Run details → Compare measurements** found 48 different top probabilities out of 27,654 checked quantities. The largest absolute difference was 2.22 × 10⁻¹⁶. All rows were within the recovery tolerance. This was a phone-sized viewport on a desktop browser. It is not a phone hardware benchmark.
