# Synthetic fixture workflow verification

2 grouped patients, 3 records and 16 scored matched eligible beats.

| Conditional metric | Estimate | Support |
| --- | ---: | --- |
| Accuracy | 0.5000 | 16 |
| Balanced accuracy | 0.5000 | 8 N / 8 abnormal |
| Precision | 0.0000 | 0 predicted positive |
| Sensitivity | 0.0000 | 8 scored abnormal |
| Specificity | 1.0000 | 8 scored N |
| Abnormal F1 | 0.0000 | 2TP + FP + FN = 8 |
| Macro F1 | 0.3333 | 24 N / 8 abnormal F1 denominators |
| AUROC | 0.1562 | 8 N / 8 abnormal |
| Average precision | 0.3714 | 8 N / 8 abnormal |

TN / FP / FN / TP = 8 / 0 / 8 / 0.

The detector matched 18 of 27 expert beats with 0 unmatched detections. 0 of the unmatched detections scored positive and lack expert labels.
16 of 24 mapped expert beats had complete windows and 16 received scores.

End-to-end abnormal capture was 0 of 12 mapped abnormal expert beats. This denominator includes 4 unmatched abnormal beats and 0 matched abnormal beats without scores.

The patient bootstrap ran 0 replicates. See metrics.json for endpoint support, the valid replicate counts and reasons for missing intervals.

This is offline classification of selected expert beat categories. The endpoint cannot establish a patient diagnosis or prospective cardiovascular risk.
