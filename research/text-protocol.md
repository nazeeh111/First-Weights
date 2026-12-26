# A classifier you can take with you

## Frozen comparison

Can a small trained model handle new requests, and when should it ask for review? The validation set of our authored support example informed the design. In particular, a confident account prediction on “I am just looking around” motivated the coverage check. Those examples are development data.

For a separate test we use [Larson et al., EMNLP 2019](https://aclanthology.org/D19-1131/) and the [CLINC150 full split](https://github.com/clinc/oos-eval/tree/828f8093932c8fe6ca7936c3d2e52903b1c523de) under [CC BY 3.0](https://github.com/clinc/oos-eval/blob/828f8093932c8fe6ca7936c3d2e52903b1c523de/LICENSE). The source file SHA-256 is `36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0`. We checked label names, row counts and normalized duplicate counts before freezing these choices. We have not scored these test examples at this point.

Use ten travel and dining intents. Keep their original assignments of 100 training, 20 validation and 30 test requests per intent. The independent out-of-scope check uses all 1,000 original `oos_test` messages. The exercise is a selected ten-way subset. Some other in-scope classes are absent. Do not interpret this as a score on the complete dataset.

- Use book_flight, flight_status, lost_luggage, carry_on, book_hotel, car_rental, restaurant_reservation, restaurant_suggestion, directions and traffic.
- Train the browser transformer on CPU at seeds 17, 42 and 151. Use context 24, width 24, three heads, one layer, batch size 8, peak rate 0.006 and 16 shuffled epochs. Select the trained checkpoint with minimum validation cross-entropy, breaking ties in favor of the earlier epoch.
- Compare multinomial Naive Bayes with add-one smoothing. It uses the same features and truncation. Its fit is independent of initialization. Report accuracy, macro F1 and cross-entropy on the fixed test split. Report three seed differences individually. The two algorithms have different compute costs.
- Compare two decisions applied to the same predictions. The score rule sends empty, fully unknown, truncated or below-65% messages for review. The coverage rule additionally sends messages with fewer than half their words recognized. Compare the out-of-scope fraction sent for review, the proportion of in-scope requests accepted and accuracy on those accepted requests. Include denominators and held-out errors. Recognizing a word includes matching a four-character prefix.
- Verify the portable predictor’s probability vector and top choice against the shared trainer on every in-scope test row. Retain per-row scores, decisions and expected label indices. Do not include the original messages or weights in the report.

These are repeated fits on the same examples. Variability across seeds describes initialization and ordering for this fixed problem, with no population or novelty claim. Coverage is a heuristic. The controlled comparison measures how a routing rule changes the accepted set without modifying model weights. Accuracy within that set can change through selection alone.
