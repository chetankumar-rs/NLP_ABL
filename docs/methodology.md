# Methodology and interpretation

The dataset language field is used as the operational language-community label;
it is not a nationality or culture label. Dataset and platform effects are
confounded where Twitter and YouTube sources are compared. Comparisons are
descriptive and must not be presented as validated cultural differences.

Sentiment model estimates use CardiffNLP's multilingual Twitter XLM-R model.
Intent uses multilingual zero-shot NLI and the taxonomy in
`configs/intent_taxonomy.yaml`. These are model-generated predictions, not gold
labels. Only source-authored dataset annotations populate `sent_gold`; manual
annotations populate `sent_gold_manual` / `intent_gold_manual`.

Preprocessing retains raw text locally for audit, replaces common direct
identifiers, normalizes Unicode, extracts grapheme-aware emoji sequences, and
preserves source splits and labels. Exact and conservative near-duplicate
filtering is applied per language. Model transfer to Kannada and code-mixed
Roman scripts is not established by this application.

Cross-language sentiment comparisons default to source gold labels and report
Jensen-Shannon divergence with bootstrap intervals. Small cells should be
treated as insufficient evidence. No evaluation values are pre-filled or
fabricated; the application computes metrics only when both gold and predicted
labels exist.
