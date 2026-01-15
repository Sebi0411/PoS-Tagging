# Comprehensive Evaluation Metrics - POS Tagging

## Overview

This document summarizes the **comprehensive evaluation metrics** implemented for all four POS tagging methods, following the specifications in Section 3 (Evaluation Metrics).

## Implemented Metrics

For each POS class, we compute a **2×2 confusion matrix** with:

- **TP (True Positive)**: Correctly predicted as this class
- **TN (True Negative)**: Correctly predicted as NOT this class
- **FP (False Positive)**: Incorrectly predicted as this class
- **FN (False Negative)**: Incorrectly predicted as another class

### Five Evaluation Measures

#### 1. Accuracy
```
Accuracy = (TP + TN) / (TP + FN + FP + TN)
```
Measures overall correctness for each POS class.

#### 2. Precision (Positive Predictive Value)
```
Precision = TP / (TP + FP)
```
Percentage of words correctly tagged into a category over those that have been tagged in that category.

#### 3. Recall (Sensitivity / True Positive Rate)
```
Recall = TP / (TP + FN)
```
Percentage of relevant words correctly labeled into a category over all relevant words from that category.

#### 4. F-measure (Harmonic Mean)
```
F-measure = (2 × Precision × Recall) / (Precision + Recall)
```
Harmonic mean between Precision and Recall. Penalizes imbalanced systems better than arithmetic mean.

#### 5. True Negative Rate (Specificity / Selectivity)
```
True Negative Rate = TN / (FP + TN)
```
Measures how well the classifier avoids false positives.

## Aggregate Metrics

After computing metrics for each individual POS class, the overall evaluation is the **arithmetic mean** of all obtained values for that metric across all classes.

## Results Summary

### Average Metrics (Arithmetic Mean Across All 11 POS Classes)

| Method | Accuracy | Precision | Recall | F-measure | TNR |
|--------|----------|-----------|--------|-----------|-----|
| **FNB** | **99.58%** | **96.87%** | **96.84%** | **96.85%** | **99.76%** |
| CNB | 99.52% | 96.55% | 96.23% | 96.37% | 99.72% |
| BNB | 99.50% | 96.19% | 95.83% | 95.99% | 99.71% |
| Rule-Based | 88.46% | 52.28% | 36.03% | 34.09% | 94.07% |

### Overall Accuracy (Total Correct / Total Tokens)

| Method | Overall Accuracy | Correct/Total |
|--------|------------------|---------------|
| **FNB** | **97.68%** | 338,747 / 346,791 |
| CNB | 97.38% | 337,710 / 346,791 |
| BNB | 97.26% | 337,290 / 346,791 |
| Rule-Based | 36.55% | 126,757 / 346,791 |

## Detailed Per-Class Metrics (Best Method: FNB)

| POS Class | TP | TN | FP | FN | Acc | Prec | Rec | F-meas | TNR | Support |
|-----------|----|----|----|----|-----|------|-----|--------|-----|---------|
| NOUN | 78,938 | 264,162 | 1,886 | 1,805 | 0.9894 | 0.9767 | 0.9776 | **0.9772** | 0.9929 | 80,743 |
| ADP_FUNC | 58,144 | 286,363 | 1,702 | 582 | 0.9934 | 0.9716 | 0.9901 | **0.9807** | 0.9941 | 58,726 |
| VERB | 53,155 | 290,862 | 1,112 | 1,662 | 0.9920 | 0.9795 | 0.9697 | **0.9746** | 0.9962 | 54,817 |
| PUNCT | 39,607 | 307,183 | 1 | 0 | 1.0000 | 1.0000 | 1.0000 | **1.0000** | 1.0000 | 39,607 |
| DET | 33,783 | 312,147 | 126 | 735 | 0.9975 | 0.9963 | 0.9787 | **0.9874** | 0.9996 | 34,518 |
| PRON | 22,084 | 324,244 | 197 | 266 | 0.9987 | 0.9912 | 0.9881 | **0.9896** | 0.9994 | 22,350 |
| ADJ | 20,524 | 324,507 | 1,050 | 710 | 0.9949 | 0.9513 | 0.9666 | **0.9589** | 0.9968 | 21,234 |
| ADV | 12,004 | 332,876 | 827 | 1,084 | 0.9945 | 0.9355 | 0.9172 | **0.9263** | 0.9975 | 13,088 |
| PART_INT_QL | 7,976 | 336,828 | 872 | 1,115 | 0.9943 | 0.9014 | 0.8774 | **0.8892** | 0.9974 | 9,091 |
| OTHER | 7,326 | 339,364 | 32 | 69 | 0.9997 | 0.9957 | 0.9907 | **0.9932** | 0.9999 | 7,395 |
| NUM | 5,206 | 341,330 | 239 | 16 | 0.9993 | 0.9561 | 0.9969 | **0.9761** | 0.9993 | 5,222 |

## Per-Class F-measure Comparison (All Methods)

| POS Class | Rule-Based | BNB | FNB | CNB |
|-----------|------------|-----|-----|-----|
| PUNCT | 0.0000 | **1.0000** | **1.0000** | **1.0000** |
| OTHER | 0.0664 | 0.9839 | **0.9932** | 0.9875 |
| PRON | 0.0000 | 0.9832 | **0.9896** | 0.9824 |
| DET | 0.8981 | 0.9871 | **0.9874** | 0.9872 |
| ADP_FUNC | 0.7911 | 0.9718 | **0.9807** | 0.9743 |
| NOUN | 0.1981 | 0.9775 | **0.9772** | 0.9765 |
| VERB | 0.7602 | **0.9768** | 0.9746 | 0.9745 |
| NUM | 0.5423 | 0.9753 | **0.9761** | **0.9761** |
| ADJ | 0.0678 | 0.9482 | **0.9589** | 0.9528 |
| ADV | 0.4264 | 0.9027 | **0.9263** | 0.9172 |
| PART_INT_QL | 0.0000 | 0.8520 | **0.8892** | 0.8721 |

**Bold** indicates best performance for that class.

## Key Observations

### High TNR (True Negative Rate)
All methods achieve very high TNR (>94%), indicating excellent ability to avoid false positives. Naïve Bayes methods achieve >99.7% TNR on average.

### Perfect Punctuation Classification
All three Naïve Bayes methods achieve **perfect 100% accuracy, precision, recall, F-measure, and TNR** for punctuation, with only 1 false positive across 39,607 instances.

### Challenging Classes
- **PART_INT_QL** (Particles, Interjections, Qualifiers): Lowest F-measure across all NB methods (~87-89%)
- **ADV** (Adverbs): Second-lowest for BNB (90.27%), improved significantly with FNB (92.63%)

### Rule-Based Weaknesses
- **Zero recall** on PUNCT, PRON, and PART_INT_QL (0% F-measure)
- Very poor performance on ADJ (6.78%), NOUN (19.81%), and OTHER (6.64%)
- Only performs reasonably on DET (89.81%), ADP_FUNC (79.11%), and VERB (76.02%)

### Naïve Bayes Strengths
- **Consistent high performance** across all POS classes (>85% F-measure)
- **FNB slightly outperforms** on most classes due to forward context
- **Balanced precision and recall** - both metrics typically >95% for major classes

## Formula Reference

All formulas are implemented exactly as specified in Section 3 of the documentation:

- **Precision** (3.1): `#_retrieved_relevant_tags / #_retrieved_tags`
- **Recall** (3.2): `#_relevant_retrieved_tags / #_relevant_tags`
- **F-measure** (3.3): `(2 × precision × recall) / (precision + recall)`
- **Accuracy** (3.4): `(tp + tn) / (tp + fn + fp + tn)`
- **Precision** (3.5): `tp / (tp + fp)`
- **Recall** (3.6): `tp / (tp + fn)`
- **True Negative Rate** (3.7): `tn / (fp + tn)`

## Files Generated

1. **`naive_bayes_evaluation.txt`** - Detailed metrics for BNB, FNB, CNB with full confusion matrices
2. **`classifier_comparison.txt`** - Comprehensive comparison of all four methods with analysis
3. **`EVALUATION_METRICS_SUMMARY.md`** - This document

## Conclusion

The comprehensive evaluation using all five metrics (Accuracy, Precision, Recall, F-measure, True Negative Rate) clearly demonstrates:

1. **FNB is the best overall method** with 97.68% overall accuracy and 96.85% average F-measure
2. **Naïve Bayes methods dramatically outperform Rule-Based** (>167% improvement)
3. **All metrics are balanced** - high TNR with high recall shows no trade-off
4. **Per-class analysis** reveals specific strengths/weaknesses for targeted improvements

---

**Implementation**: Full confusion matrix computation per POS class, arithmetic mean aggregation  
**Test Set**: 149 files, 346,791 tokens from Brown Corpus Test folder  
**Training Set**: 500 files, 1,161,131 tokens from Brown Corpus
