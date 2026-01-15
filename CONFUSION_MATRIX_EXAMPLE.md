# Confusion Matrix Example - POS Tagging Evaluation

## Understanding the Confusion Matrix Approach

This document provides a worked example to illustrate how confusion matrices are computed for each POS class and how the five evaluation metrics are calculated.

## Example: NOUN Classification (FNB Method)

### Confusion Matrix for NOUN

```
                    Predicted
                NOUN        NOT-NOUN
Actual  NOUN    78,938      1,805       = 80,743 (Total actual NOUNs)
        NOT-    1,886       264,162     = 266,048 (Total actual NOT-NOUNs)
        NOUN    
                --------    --------
                80,824      265,967     = 346,791 (Total tokens)
```

### Matrix Components

- **TP (True Positive)** = 78,938
  - Words that ARE nouns and were CORRECTLY predicted as nouns

- **FN (False Negative)** = 1,805
  - Words that ARE nouns but were INCORRECTLY predicted as something else

- **FP (False Positive)** = 1,886
  - Words that are NOT nouns but were INCORRECTLY predicted as nouns

- **TN (True Negative)** = 264,162
  - Words that are NOT nouns and were CORRECTLY predicted as something else

### Verification
```
TP + FN = 78,938 + 1,805 = 80,743 ✓ (matches support/total actual NOUNs)
FP + TN = 1,886 + 264,162 = 266,048 ✓ (matches total NOT-NOUNs)
Total = 80,743 + 266,048 = 346,791 ✓ (matches total tokens)
```

## Computing the Five Metrics

### 1. Accuracy
```
Accuracy = (TP + TN) / (TP + FN + FP + TN)
         = (78,938 + 264,162) / (78,938 + 1,805 + 1,886 + 264,162)
         = 343,100 / 346,791
         = 0.9894 (98.94%)
```

### 2. Precision
```
Precision = TP / (TP + FP)
          = 78,938 / (78,938 + 1,886)
          = 78,938 / 80,824
          = 0.9767 (97.67%)
```
**Interpretation**: Of all words predicted as NOUN, 97.67% were actually nouns.

### 3. Recall
```
Recall = TP / (TP + FN)
       = 78,938 / (78,938 + 1,805)
       = 78,938 / 80,743
       = 0.9776 (97.76%)
```
**Interpretation**: Of all actual nouns, 97.76% were correctly identified.

### 4. F-measure
```
F-measure = (2 × Precision × Recall) / (Precision + Recall)
          = (2 × 0.9767 × 0.9776) / (0.9767 + 0.9776)
          = 1.9105 / 1.9543
          = 0.9772 (97.72%)
```
**Interpretation**: Harmonic mean balancing precision and recall.

### 5. True Negative Rate (Specificity)
```
TNR = TN / (FP + TN)
    = 264,162 / (1,886 + 264,162)
    = 264,162 / 266,048
    = 0.9929 (99.29%)
```
**Interpretation**: Of all actual NOT-nouns, 99.29% were correctly identified as NOT-noun.

## Comparison: PUNCT (Perfect Classification)

### Confusion Matrix for PUNCT (Punctuation)

```
                    Predicted
                PUNCT       NOT-PUNCT
Actual  PUNCT   39,607      0           = 39,607 (Perfect recall!)
        NOT-    1           307,183     = 307,184
        PUNCT   
                --------    --------
                39,608      307,183     = 346,791
```

### Metrics
- **TP** = 39,607
- **FN** = 0 (no misses!)
- **FP** = 1 (only 1 false positive!)
- **TN** = 307,183

```
Accuracy  = (39,607 + 307,183) / 346,791 = 1.0000 (100.00%)
Precision = 39,607 / 39,608              = 0.9999748 ≈ 1.0000
Recall    = 39,607 / 39,607              = 1.0000 (100.00%)
F-measure = (2 × 1.0000 × 1.0000) / 2    = 1.0000 (100.00%)
TNR       = 307,183 / 307,184            = 0.9999967 ≈ 1.0000
```

**This demonstrates near-perfect classification of punctuation!**

## Comparison: PART_INT_QL (Challenging Class)

### Confusion Matrix for PART_INT_QL (Particles, Interjections, Qualifiers)

```
                        Predicted
                    PART_INT_QL     NOT-PART_INT_QL
Actual  PART_INT_QL 7,976           1,115           = 9,091
        NOT-        872             336,828         = 337,700
        PART_INT_QL 
                    --------        --------
                    8,848           337,943         = 346,791
```

### Metrics
- **TP** = 7,976
- **FN** = 1,115 (higher misses)
- **FP** = 872 (higher false alarms)
- **TN** = 336,828

```
Accuracy  = (7,976 + 336,828) / 346,791 = 0.9943 (99.43%)
Precision = 7,976 / 8,848               = 0.9014 (90.14%)
Recall    = 7,976 / 9,091               = 0.8774 (87.74%)
F-measure = (2 × 0.9014 × 0.8774) / 1.7788 = 0.8892 (88.92%)
TNR       = 336,828 / 337,700           = 0.9974 (99.74%)
```

**This shows the most challenging class still achieves ~89% F-measure!**

## Multi-Class Confusion Matrix Insight

For each POS class X, we construct a binary classifier:
- **Positive class**: X
- **Negative class**: All other POS classes combined

This allows us to compute TP, TN, FP, FN independently for each class.

### Example: How TN is computed for NOUN

TN for NOUN = All correct predictions that are NOT noun

This includes:
- VERBs predicted as VERB ✓
- ADJs predicted as ADJ ✓
- DETs predicted as DET ✓
- ... (all other correct predictions)

But excludes:
- NOUNs predicted as NOUN (that's TP)
- NOUNs predicted as VERB (that's FN)
- VERBs predicted as NOUN (that's FP)

## Aggregate Metrics Calculation

The overall evaluation for each method is computed as the **arithmetic mean** across all 11 POS classes.

### Example: Average Precision for FNB

```
Avg Precision = (Prec_NOUN + Prec_VERB + ... + Prec_NUM) / 11
              = (0.9767 + 0.9795 + ... + 0.9561) / 11
              = 10.6557 / 11
              = 0.9687 (96.87%)
```

Similarly for other metrics:
- **Avg Accuracy** = mean of 11 class accuracies
- **Avg Recall** = mean of 11 class recalls
- **Avg F-measure** = mean of 11 class F-measures
- **Avg TNR** = mean of 11 class TNRs

## Why Use Arithmetic Mean?

The arithmetic mean treats all POS classes equally, regardless of their frequency. This ensures:

1. **Balanced evaluation** - rare classes (like PART_INT_QL) matter as much as common ones (like NOUN)
2. **Fair comparison** - prevents methods from being rewarded just for predicting majority class
3. **Class-specific insights** - highlights which classes need improvement

## Overall Accuracy vs Average Accuracy

### Overall Accuracy (Micro-average)
```
Overall Accuracy = Total Correct Predictions / Total Tokens
                 = 338,747 / 346,791
                 = 0.9768 (97.68%)
```
This is dominated by frequent classes (NOUN, VERB, ADP_FUNC).

### Average Accuracy (Macro-average)
```
Average Accuracy = Mean of per-class accuracies
                 = (0.9894 + 0.9934 + ... + 0.9993) / 11
                 = 0.9958 (99.58%)
```
This treats all classes equally and is higher because TN dominates for rare classes.

## Summary Table: All POS Classes (FNB)

| Class | TP | FN | FP | TN | Precision | Recall | F-measure |
|-------|----|----|----|----|-----------|--------|-----------|
| NOUN | 78,938 | 1,805 | 1,886 | 264,162 | 0.9767 | 0.9776 | 0.9772 |
| ADP_FUNC | 58,144 | 582 | 1,702 | 286,363 | 0.9716 | 0.9901 | 0.9807 |
| VERB | 53,155 | 1,662 | 1,112 | 290,862 | 0.9795 | 0.9697 | 0.9746 |
| PUNCT | 39,607 | 0 | 1 | 307,183 | 1.0000 | 1.0000 | 1.0000 |
| DET | 33,783 | 735 | 126 | 312,147 | 0.9963 | 0.9787 | 0.9874 |
| PRON | 22,084 | 266 | 197 | 324,244 | 0.9912 | 0.9881 | 0.9896 |
| ADJ | 20,524 | 710 | 1,050 | 324,507 | 0.9513 | 0.9666 | 0.9589 |
| ADV | 12,004 | 1,084 | 827 | 332,876 | 0.9355 | 0.9172 | 0.9263 |
| PART_INT_QL | 7,976 | 1,115 | 872 | 336,828 | 0.9014 | 0.8774 | 0.8892 |
| OTHER | 7,326 | 69 | 32 | 339,364 | 0.9957 | 0.9907 | 0.9932 |
| NUM | 5,206 | 16 | 239 | 341,330 | 0.9561 | 0.9969 | 0.9761 |

**Total** = 338,747 correct predictions out of 346,791 tokens

## Key Insights from Confusion Matrices

1. **High TN values** indicate the classifier rarely confuses this class with others
2. **Low FP values** indicate high precision (few false alarms)
3. **Low FN values** indicate high recall (few misses)
4. **Balanced FP and FN** indicate balanced precision-recall trade-off

For FNB:
- **Best balanced**: PUNCT (FP=1, FN=0), OTHER (FP=32, FN=69), NUM (FP=239, FN=16)
- **Most challenging**: PART_INT_QL (FP=872, FN=1,115)
- **Largest class errors**: NOUN (FP=1,886, FN=1,805), VERB (FP=1,112, FN=1,662)

---

**Formulas Verified**: All calculations match Section 3 specifications (equations 3.1-3.7)  
**Data Source**: FNB method evaluation on Brown Corpus Test set (346,791 tokens)
