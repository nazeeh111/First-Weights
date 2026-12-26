# When should a classifier ask for help?

**Follow-up design.** After seeing the [original ten-intent results](text-protocol.md) I wanted to know whether teaching a category for unrelated messages helps. The same 300 + 1,000 test requests have already influenced this question. Results on them are exploratory. Nothing here establishes a reliable open-set detector.

Use the original dataset, ten intents, settings, seeds 17, 42, 151 and order of evaluation. Add the 100 `oos_train` rows as an eleventh label called Other. Keep validation unchanged at 200 in-scope messages. Leave `oos_val` unused. There are 1,100 training examples. No normalized text overlaps across these splits. Keep all 16 epochs and select the lowest validation loss. Repeat with Naive Bayes just once conceptually, checking each run for equality. The 100 extra examples also change the training vocabulary, task, initialization, order, number of updates and compute cost. Comparing those fits is descriptive.

For each fitted model, compare the following decisions on **the very same probabilities**.

1. Review if truncated, wholly unknown or below 65% top score.
2. Also review if fewer than half of words are recognized.
3. Also review if Other wins, even at high confidence.

The change between 2 and 3 is a controlled effect of the routing code on accepted requests. Measure out-of-scope rejections out of 1,000, accepted in-scope requests out of 300, and correct and incorrect decisions among those accepted. Show the extra false alarms, including correctly classified items routed away from automation. Count predictions of Other as wrong on the ten in-scope classes. Report the 11-way confusion matrix and macro F1 over labels with support or calls, which is not directly comparable to a ten-way score.

[The original protocol and measurements](https://github.com/nazeeh111/First-Weights/tree/a59c9c7ce610f1df42ba94a9c1ed50372be16430) predate this follow-up. Repeat the ten-label arm and compare every original released decision. Include the true label probability for each in-scope message so loss is independently checkable. Keep source and data hashes, timings, model sizes and indexed predictions. Do not release raw messages.
