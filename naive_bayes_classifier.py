"""
Naïve Bayes POS Classifier implementing BNB, FNB, and CNB methods.

This module implements three variants of Naïve Bayes classifiers for POS tagging:
- BNB (Backward Naïve Bayes): Uses previous word's POS
- FNB (Forward Naïve Bayes): Uses next word's POS  
- CNB (Complete Naïve Bayes): Combines BNB and FNB

Training phase:
- Computes global word-POS probabilities from training corpus
- Builds intersection matrices for sequential word-POS dependencies

Testing phase:
- Predicts POS tags using learned probabilities and context
"""

import os
import re
from collections import defaultdict, Counter
from typing import List, Tuple, Dict, Optional
import pickle

# Import helpers from main.py
from main import clean_pos_tag, process_token, map_tag_to_reduced, REDUCED_POS_CLASSES


class NaiveBayesPOSClassifier:
    """Naïve Bayes classifier for POS tagging with BNB, FNB, and CNB methods."""
    
    def __init__(self):
        # Word-POS statistics: word -> {pos: count}
        self.word_pos_counts = defaultdict(Counter)
        
        # Total occurrences per word
        self.word_total_counts = Counter()
        
        # Total occurrences per POS tag
        self.pos_total_counts = Counter()
        
        # Total tokens processed
        self.total_tokens = 0
        
        # POS classes (list for indexing)
        self.pos_classes = list(REDUCED_POS_CLASSES.keys())
        self.pos_to_idx = {pos: idx for idx, pos in enumerate(self.pos_classes)}
        self.n_classes = len(self.pos_classes)
        
        # Backward intersection matrix: [prev_pos][word][curr_pos] = count
        # How many times word appears with curr_pos after prev_pos
        self.backward_matrix = defaultdict(lambda: defaultdict(Counter))
        
        # Forward intersection matrix: [next_pos][word][curr_pos] = count  
        # How many times word appears with curr_pos before next_pos
        self.forward_matrix = defaultdict(lambda: defaultdict(Counter))
        
        # Smoothing parameter for zero probabilities
        self.smoothing = 1e-10
        
        # CNB weight: controls contribution of FNB vs BNB in combined scoring
        # Higher values (e.g., 0.6-0.7) favor FNB, lower values favor BNB
        # 0.5 means equal weight to both directions
        self.cnb_weight = 0.5
        
    def extract_sentences(self, filepath: str) -> List[List[Tuple[str, str]]]:
        """Extract sentences from a Brown corpus file.
        
        Returns:
            List of sentences, where each sentence is a list of (word, pos) tuples
        """
        sentences = []
        current_sentence = []
        
        with open(filepath, 'r', encoding='utf-8') as f:
            text = f.read()
            tokens = re.findall(r'\S+/\S+', text)
            
            for token in tokens:
                for word, tag in process_token(token):
                    if tag == "nil":
                        continue
                    
                    # Map to reduced class
                    reduced_pos = map_tag_to_reduced(tag)
                    current_sentence.append((word, reduced_pos))
                    
                    # Sentence boundary detection (period marks end)
                    if tag == '.':
                        if current_sentence:
                            sentences.append(current_sentence)
                            current_sentence = []
        
        # Add last sentence if exists
        if current_sentence:
            sentences.append(current_sentence)
            
        return sentences
    
    def train_on_folder(self, folder_path: str):
        """Train the classifier on all files in a folder.
        
        Args:
            folder_path: Path to Brown corpus training folder
        """
        print(f"Training on corpus: {folder_path}")
        file_count = 0
        
        for filename in os.listdir(folder_path):
            filepath = os.path.join(folder_path, filename)
            if not os.path.isfile(filepath):
                continue
                
            sentences = self.extract_sentences(filepath)
            
            for sentence in sentences:
                self._train_on_sentence(sentence)
            
            file_count += 1
            if file_count % 100 == 0:
                print(f"  Processed {file_count} files...")
        
        print(f"Training complete: {file_count} files, {self.total_tokens} tokens")
        print(f"Vocabulary size: {len(self.word_pos_counts)} words")
        print(f"POS classes: {self.n_classes}")
        
    def _train_on_sentence(self, sentence: List[Tuple[str, str]]):
        """Train on a single sentence to update all statistics.
        
        Args:
            sentence: List of (word, pos) tuples
        """
        for i, (word, pos) in enumerate(sentence):
            # Update global word-POS statistics
            self.word_pos_counts[word][pos] += 1
            self.word_total_counts[word] += 1
            self.pos_total_counts[pos] += 1
            self.total_tokens += 1
            
            # Update backward matrix (depends on previous word's POS)
            if i > 0:
                prev_word, prev_pos = sentence[i - 1]
                # backward_matrix[prev_pos][curr_word][curr_pos] = count
                self.backward_matrix[prev_pos][word][pos] += 1
            
            # Update forward matrix (depends on next word's POS)
            if i < len(sentence) - 1:
                next_word, next_pos = sentence[i + 1]
                # forward_matrix[next_pos][curr_word][curr_pos] = count
                self.forward_matrix[next_pos][word][pos] += 1
    
    def _compute_global_probability(self, word: str, pos: str) -> float:
        """Compute P(word_pos) - probability of word appearing with given POS.
        
        Args:
            word: The word
            pos: The POS tag
            
        Returns:
            Probability P(word_pos)
        """
        count = self.word_pos_counts[word][pos]
        total = self.word_total_counts[word]
        
        if total == 0:
            # Unknown word - use uniform distribution over classes
            return 1.0 / self.n_classes
        
        return (count + self.smoothing) / (total + self.smoothing * self.n_classes)
    
    def _compute_backward_conditional(self, word: str, curr_pos: str, prev_pos: str) -> float:
        """Compute P(curr_word_curr_pos | prev_pos).
        
        This is: count(curr_word_curr_pos after prev_pos) / count(prev_pos)
        
        Args:
            word: Current word
            curr_pos: Current POS tag
            prev_pos: Previous POS tag
            
        Returns:
            Conditional probability
        """
        # How many times curr_word with curr_pos appeared after prev_pos
        intersection_count = self.backward_matrix[prev_pos][word][curr_pos]
        
        # Total times prev_pos appeared
        prev_total = self.pos_total_counts[prev_pos]
        
        if prev_total == 0:
            return self.smoothing
        
        # For unseen words, use frequency of POS after prev_pos
        if word not in self.word_pos_counts:
            # Count how often curr_pos appears after prev_pos (across all words)
            pos_after_count = sum(self.backward_matrix[prev_pos][w][curr_pos] 
                                 for w in self.backward_matrix[prev_pos])
            if pos_after_count == 0:
                return self.smoothing
            return (pos_after_count + self.smoothing) / (prev_total + self.smoothing * self.n_classes)
        
        return (intersection_count + self.smoothing) / (prev_total + self.smoothing * self.n_classes)
    
    def _compute_forward_conditional(self, word: str, curr_pos: str, next_pos: str) -> float:
        """Compute P(curr_word_curr_pos | next_pos).
        
        This is: count(curr_word_curr_pos before next_pos) / count(next_pos)
        
        Args:
            word: Current word
            curr_pos: Current POS tag  
            next_pos: Next POS tag
            
        Returns:
            Conditional probability
        """
        # How many times curr_word with curr_pos appeared before next_pos
        intersection_count = self.forward_matrix[next_pos][word][curr_pos]
        
        # Total times next_pos appeared
        next_total = self.pos_total_counts[next_pos]
        
        if next_total == 0:
            return self.smoothing
        
        # For unseen words, use frequency of POS before next_pos
        if word not in self.word_pos_counts:
            # Count how often curr_pos appears before next_pos (across all words)
            pos_before_count = sum(self.forward_matrix[next_pos][w][curr_pos] 
                                  for w in self.forward_matrix[next_pos])
            if pos_before_count == 0:
                return self.smoothing
            return (pos_before_count + self.smoothing) / (next_total + self.smoothing * self.n_classes)
        
        return (intersection_count + self.smoothing) / (next_total + self.smoothing * self.n_classes)
    
    def _get_bnb_scores(self, word: str, prev_pos: Optional[str] = None) -> Dict[str, float]:
        """Get BNB scores for all POS classes.
        
        Args:
            word: Word to classify
            prev_pos: POS tag of previous word (if available)
            
        Returns:
            Dictionary mapping POS tags to scores
        """
        scores = {}
        
        if prev_pos is None:
            # No previous context - use only global probability
            for pos in self.pos_classes:
                scores[pos] = self._compute_global_probability(word, pos)
        else:
            for pos in self.pos_classes:
                # Global probability
                p_word_pos = self._compute_global_probability(word, pos)
                
                # Conditional probability given previous POS
                p_conditional = self._compute_backward_conditional(word, pos, prev_pos)
                
                # Combined score
                scores[pos] = p_word_pos * p_conditional
        
        return scores
    
    def predict_bnb(self, word: str, prev_pos: Optional[str] = None) -> str:
        """Backward Naïve Bayes: predict POS using previous word's POS.
        
        Formula: argmax_i [ P(word_i) * P(word_i | prev_pos) ]
        
        Args:
            word: Word to classify
            prev_pos: POS tag of previous word (if available)
            
        Returns:
            Predicted POS tag
        """
        scores = self._get_bnb_scores(word, prev_pos)
        
        if not scores:
            if self.pos_total_counts:
                return self.pos_total_counts.most_common(1)[0][0]
            return 'OTHER'
        
        best_pos = max(scores.items(), key=lambda x: x[1])[0]
        return best_pos if best_pos else 'OTHER'
    
    def _get_fnb_scores(self, word: str, next_pos: Optional[str] = None) -> Dict[str, float]:
        """Get FNB scores for all POS classes.
        
        Args:
            word: Word to classify
            next_pos: POS tag of next word (if available)
            
        Returns:
            Dictionary mapping POS tags to scores
        """
        scores = {}
        
        if next_pos is None:
            # No next context - use only global probability
            for pos in self.pos_classes:
                scores[pos] = self._compute_global_probability(word, pos)
        else:
            for pos in self.pos_classes:
                # Global probability
                p_word_pos = self._compute_global_probability(word, pos)
                
                # Conditional probability given next POS
                p_conditional = self._compute_forward_conditional(word, pos, next_pos)
                
                # Combined score
                scores[pos] = p_word_pos * p_conditional
        
        return scores
    
    def predict_fnb(self, word: str, next_pos: Optional[str] = None) -> str:
        """Forward Naïve Bayes: predict POS using next word's POS.
        
        Formula: argmax_i [ P(word_i) * P(word_i | next_pos) ]
        
        Args:
            word: Word to classify
            next_pos: POS tag of next word (if available)
            
        Returns:
            Predicted POS tag
        """
        scores = self._get_fnb_scores(word, next_pos)
        
        if not scores:
            if self.pos_total_counts:
                return self.pos_total_counts.most_common(1)[0][0]
            return 'OTHER'
        
        best_pos = max(scores.items(), key=lambda x: x[1])[0]
        return best_pos if best_pos else 'OTHER'
    
    def predict_cnb(self, word: str, prev_pos: Optional[str] = None, 
                    next_pos: Optional[str] = None, confidence_weight: float = 0.65) -> str:
        """Complete Naïve Bayes: combines BNB and FNB predictions.
        
        Args:
            word: Word to classify
            prev_pos: POS tag of previous word
            next_pos: POS tag of next word
            confidence_weight: Weight for combining scores (0.5 = equal weight)
            
        Returns:
            Predicted POS tag
        """
        # If no context, use global probability
        if prev_pos is None and next_pos is None:
            return self._predict_global(word)
        
        # If only backward context available
        if prev_pos is not None and next_pos is None:
            return self.predict_bnb(word, prev_pos)
        
        # If only forward context available
        if prev_pos is None and next_pos is not None:
            return self.predict_fnb(word, next_pos)
        
        # Both contexts available - combine scores
        best_pos = None
        best_score = -1
        
        for pos in self.pos_classes:
            # Global probability
            # p_word_pos = self._compute_global_probability(word, pos)
            
            # Backward conditional
            p_backward = self._compute_backward_conditional(word, pos, prev_pos)
            
            # Forward conditional  
            p_forward = self._compute_forward_conditional(word, pos, next_pos)
            
            # Combined score with confidence weighting
            # score = p_word_pos * (
            #     confidence_weight * p_backward + 
            #     (1 - confidence_weight) * p_forward
            # )

            score = ( confidence_weight * p_forward + 
                (1 - confidence_weight) * p_backward
            )
            
            if score > best_score:
                best_score = score
                best_pos = pos
        
        return best_pos if best_pos else 'OTHER'
    
    def _predict_global(self, word: str) -> str:
        """Predict POS using only global probabilities (no context).
        
        Args:
            word: Word to classify
            
        Returns:
            Most likely POS tag
        """
        if word not in self.word_pos_counts or not self.word_pos_counts[word]:
            # Unknown word - return most frequent POS tag in corpus
            if self.pos_total_counts:
                return self.pos_total_counts.most_common(1)[0][0]
            return 'OTHER'
        
        # Return POS with highest count for this word
        return self.word_pos_counts[word].most_common(1)[0][0]
    
    def evaluate_on_folder(self, folder_path: str, method: str = 'cnb', cnb_weight: float = 0.98) -> Dict:
        """Evaluate classifier on test folder.
        
        Args:
            folder_path: Path to test corpus folder
            method: 'bnb', 'fnb', or 'cnb'
            cnb_weight: Weight for CNB method (0.0-1.0). If None, uses self.cnb_weight
            
        Returns:
            Dictionary with evaluation metrics
        """
        print(f"\nEvaluating {method.upper()} on: {folder_path}")
        
        total_tokens = 0
        correct_predictions = 0
        
        # Confusion matrix: confusion[actual][predicted] = count
        confusion_matrix = defaultdict(Counter)
        
        file_count = 0
        for filename in os.listdir(folder_path):
            filepath = os.path.join(folder_path, filename)
            if not os.path.isfile(filepath):
                continue
            
            sentences = self.extract_sentences(filepath)
            
            for sentence in sentences:
                predicted_tags = self._predict_sentence(sentence, method, cnb_weight=cnb_weight)
                
                for i, (word, gold_pos) in enumerate(sentence):
                    pred_pos = predicted_tags[i]
                    
                    total_tokens += 1
                    
                    if pred_pos == gold_pos:
                        correct_predictions += 1
                    
                    confusion_matrix[gold_pos][pred_pos] += 1
            
            file_count += 1
        
        # Compute per-class metrics using confusion matrix
        per_class_metrics = {}
        
        for pos in self.pos_classes:
            # True Positive: predicted=pos AND actual=pos
            tp = confusion_matrix[pos][pos]
            
            # False Negative: predicted!=pos AND actual=pos
            fn = sum(confusion_matrix[pos][other] for other in self.pos_classes if other != pos)
            
            # False Positive: predicted=pos AND actual!=pos
            fp = sum(confusion_matrix[other][pos] for other in self.pos_classes if other != pos)
            
            # True Negative: predicted!=pos AND actual!=pos
            tn = sum(
                confusion_matrix[actual][pred] 
                for actual in self.pos_classes if actual != pos
                for pred in self.pos_classes if pred != pos
            )
            
            # Compute metrics per formulas
            accuracy_class = (tp + tn) / (tp + fn + fp + tn) if (tp + fn + fp + tn) > 0 else 0
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f_measure = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            true_negative_rate = tn / (fp + tn) if (fp + tn) > 0 else 0
            
            support = tp + fn  # Total actual instances of this class
            
            per_class_metrics[pos] = {
                'tp': tp,
                'tn': tn,
                'fp': fp,
                'fn': fn,
                'accuracy': accuracy_class,
                'precision': precision,
                'recall': recall,
                'f_measure': f_measure,
                'true_negative_rate': true_negative_rate,
                'support': support
            }
        
        # Overall metrics as arithmetic mean of per-class metrics
        avg_accuracy = sum(m['accuracy'] for m in per_class_metrics.values()) / len(per_class_metrics)
        avg_precision = sum(m['precision'] for m in per_class_metrics.values()) / len(per_class_metrics)
        avg_recall = sum(m['recall'] for m in per_class_metrics.values()) / len(per_class_metrics)
        avg_f_measure = sum(m['f_measure'] for m in per_class_metrics.values()) / len(per_class_metrics)
        avg_tnr = sum(m['true_negative_rate'] for m in per_class_metrics.values()) / len(per_class_metrics)
        
        # Overall accuracy (total correct / total tokens)
        overall_accuracy = correct_predictions / total_tokens if total_tokens > 0 else 0
        
        results = {
            'method': method.upper(),
            'total_tokens': total_tokens,
            'correct': correct_predictions,
            'overall_accuracy': overall_accuracy,
            'files_processed': file_count,
            'per_class': per_class_metrics,
            'confusion_matrix': dict(confusion_matrix),
            # Arithmetic means of per-class metrics
            'avg_metrics': {
                'accuracy': avg_accuracy,
                'precision': avg_precision,
                'recall': avg_recall,
                'f_measure': avg_f_measure,
                'true_negative_rate': avg_tnr
            }
        }
        
        print(f"  Files: {file_count}, Tokens: {total_tokens}")
        print(f"  Overall Accuracy: {overall_accuracy:.4f} ({correct_predictions}/{total_tokens})")
        print(f"  Avg F-measure: {avg_f_measure:.4f}")
        
        return results
    
    def _predict_sentence(self, sentence: List[Tuple[str, str]], method: str, cnb_weight: float = None) -> List[str]:
        """Predict POS tags for entire sentence.
        
        Args:
            sentence: List of (word, gold_pos) tuples
            method: 'bnb', 'fnb', or 'cnb'
            cnb_weight: Weight for CNB method (0.0-1.0). If None, uses self.cnb_weight
            
        Returns:
            List of predicted POS tags
        """
        if not sentence:
            return []
        
        predictions = []
        
        if method == 'bnb':
            # Backward: use previous predicted tag
            for i, (word, _) in enumerate(sentence):
                prev_pos = predictions[i-1] if i > 0 else None
                pred = self.predict_bnb(word, prev_pos)
                predictions.append(pred)
                
        elif method == 'fnb':
            # Forward: need to predict from right to left, then reverse
            # First pass: predict using global probabilities
            temp_preds = [self._predict_global(word) for word, _ in sentence]
            
            # Second pass: refine using forward context
            predictions = [None] * len(sentence)
            for i in range(len(sentence) - 1, -1, -1):
                word, _ = sentence[i]
                next_pos = predictions[i+1] if i < len(sentence) - 1 else None
                predictions[i] = self.predict_fnb(word, next_pos)
                
        elif method == 'cnb':
            # Three-pass approach:
            # 1. Left-to-right with BNB, store scores
            # 2. Right-to-left with FNB, store scores
            # 3. Combine scores: use FNB for first word, BNB for last word, combined for middle
            
            n = len(sentence)
            bnb_predictions = []
            bnb_scores = []
            
            # Pass 1: Left-to-right with BNB
            for i, (word, _) in enumerate(sentence):
                prev_pos = bnb_predictions[i-1] if i > 0 else None
                scores = self._get_bnb_scores(word, prev_pos)
                bnb_scores.append(scores)
                # Get prediction from scores
                if scores:
                    best_pos = max(scores.items(), key=lambda x: x[1])[0]
                else:
                    best_pos = self.pos_total_counts.most_common(1)[0][0] if self.pos_total_counts else 'OTHER'
                bnb_predictions.append(best_pos)
            
            # Pass 2: Right-to-left with FNB
            fnb_predictions = [None] * n
            fnb_scores = [None] * n
            
            for i in range(n - 1, -1, -1):
                word, _ = sentence[i]
                next_pos = fnb_predictions[i+1] if i < n - 1 else None
                scores = self._get_fnb_scores(word, next_pos)
                fnb_scores[i] = scores
                # Get prediction from scores
                if scores:
                    best_pos = max(scores.items(), key=lambda x: x[1])[0]
                else:
                    best_pos = self.pos_total_counts.most_common(1)[0][0] if self.pos_total_counts else 'OTHER'
                fnb_predictions[i] = best_pos
            
            # Pass 3: Final predictions combining both scores
            predictions = []
            for i in range(n):
                if i == 0:
                    # First word: use FNB (has right context)
                    predictions.append(fnb_predictions[i])
                elif i == n - 1:
                    # Last word: use BNB (has left context)
                    predictions.append(bnb_predictions[i])
                else:
                    # Middle words: combine scores from both passes using weighted sum
                    combined_scores = {}
                    weight = cnb_weight if cnb_weight is not None else self.cnb_weight
                    for pos in self.pos_classes:
                        bnb_score = bnb_scores[i].get(pos, 0.0)
                        fnb_score = fnb_scores[i].get(pos, 0.0)
                        # Weighted sum: weight for FNB, (1-weight) for BNB
                        combined_scores[pos] = (weight * fnb_score + 
                                               (1 - weight) * bnb_score)
                    
                    if combined_scores:
                        best_pos = max(combined_scores.items(), key=lambda x: x[1])[0]
                    else:
                        best_pos = self.pos_total_counts.most_common(1)[0][0] if self.pos_total_counts else 'OTHER'
                    predictions.append(best_pos)
        
        return predictions
    
    def save_model(self, filepath: str):
        """Save trained model to file."""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'word_pos_counts': dict(self.word_pos_counts),
                'word_total_counts': dict(self.word_total_counts),
                'pos_total_counts': dict(self.pos_total_counts),
                'total_tokens': self.total_tokens,
                'backward_matrix': dict(self.backward_matrix),
                'forward_matrix': dict(self.forward_matrix),
            }, f)
        print(f"Model saved to: {filepath}")
    
    def load_model(self, filepath: str):
        """Load trained model from file."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.word_pos_counts = defaultdict(Counter, data['word_pos_counts'])
            self.word_total_counts = Counter(data['word_total_counts'])
            self.pos_total_counts = Counter(data['pos_total_counts'])
            self.total_tokens = data['total_tokens']
            self.backward_matrix = defaultdict(lambda: defaultdict(Counter), data['backward_matrix'])
            self.forward_matrix = defaultdict(lambda: defaultdict(Counter), data['forward_matrix'])
        print(f"Model loaded from: {filepath}")


def format_evaluation_report(results: Dict) -> str:
    """Format evaluation results as a readable report."""
    lines = []
    lines.append("=" * 120)
    lines.append(f"POS Tagging Evaluation - {results['method']} Method")
    lines.append("=" * 120)
    lines.append(f"Files processed: {results['files_processed']}")
    lines.append(f"Total tokens: {results['total_tokens']}")
    lines.append(f"Correct predictions: {results['correct']}")
    lines.append(f"Overall Accuracy: {results['overall_accuracy']:.4f} ({results['overall_accuracy']*100:.2f}%)")
    lines.append("")
    
    # Average metrics (arithmetic mean across all classes)
    avg_metrics = results['avg_metrics']
    lines.append("Average metrics (arithmetic mean across all POS classes):")
    lines.append(f"  Accuracy:          {avg_metrics['accuracy']:.4f} ({avg_metrics['accuracy']*100:.2f}%)")
    lines.append(f"  Precision:         {avg_metrics['precision']:.4f} ({avg_metrics['precision']*100:.2f}%)")
    lines.append(f"  Recall:            {avg_metrics['recall']:.4f} ({avg_metrics['recall']*100:.2f}%)")
    lines.append(f"  F-measure:         {avg_metrics['f_measure']:.4f} ({avg_metrics['f_measure']*100:.2f}%)")
    lines.append(f"  True Negative Rate: {avg_metrics['true_negative_rate']:.4f} ({avg_metrics['true_negative_rate']*100:.2f}%)")
    lines.append("")
    
    lines.append("Per-class confusion matrix metrics:")
    lines.append(f"{'Class':<12} {'TP':<8} {'TN':<8} {'FP':<8} {'FN':<8} {'Acc':<8} {'Prec':<8} {'Rec':<8} {'F-meas':<8} {'TNR':<8} {'Supp':<8}")
    lines.append("-" * 120)
    
    for pos, metrics in sorted(results['per_class'].items(), key=lambda x: x[1]['support'], reverse=True):
        lines.append(
            f"{pos:<12} "
            f"{metrics['tp']:<8} "
            f"{metrics['tn']:<8} "
            f"{metrics['fp']:<8} "
            f"{metrics['fn']:<8} "
            f"{metrics['accuracy']:<8.4f} "
            f"{metrics['precision']:<8.4f} "
            f"{metrics['recall']:<8.4f} "
            f"{metrics['f_measure']:<8.4f} "
            f"{metrics['true_negative_rate']:<8.4f} "
            f"{metrics['support']:<8}"
        )
    
    lines.append("")
    lines.append("Legend:")
    lines.append("  TP  = True Positive    TN  = True Negative")
    lines.append("  FP  = False Positive   FN  = False Negative")
    lines.append("  Acc = Accuracy         Prec = Precision")
    lines.append("  Rec = Recall           F-meas = F-measure")
    lines.append("  TNR = True Negative Rate   Supp = Support (actual instances)")
    lines.append("")
    lines.append("Formulas:")
    lines.append("  Accuracy = (TP + TN) / (TP + FN + FP + TN)")
    lines.append("  Precision = TP / (TP + FP)")
    lines.append("  Recall = TP / (TP + FN)")
    lines.append("  F-measure = (2 × Precision × Recall) / (Precision + Recall)")
    lines.append("  True Negative Rate = TN / (FP + TN)")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    # Paths
    TRAIN_FOLDER = r"C:\Facultate\Master\An1\TextMining\Train"
    TEST_FOLDER = r"C:\Facultate\Master\An1\TextMining\Test"
    MODEL_FILE = "naive_bayes_model.pkl"
    
    # Initialize classifier
    classifier = NaiveBayesPOSClassifier()
    
    # Train on Brown corpus
    print("=" * 80)
    print("TRAINING PHASE")
    print("=" * 80)
    classifier.train_on_folder(TRAIN_FOLDER)
    
    # Save model
    classifier.save_model(MODEL_FILE)
    
    # Evaluate on test folder with all three methods
    print("\n" + "=" * 80)
    print("TESTING PHASE")
    print("=" * 80)
    
    all_results = []
    for method in ['bnb', 'fnb', 'cnb']:
        results = classifier.evaluate_on_folder(TEST_FOLDER, method=method)
        all_results.append(results)
        print()
    
    # Generate comprehensive report
    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append("NAÏVE BAYES POS TAGGING - COMPREHENSIVE EVALUATION")
    report_lines.append("=" * 80)
    report_lines.append(f"Training corpus: {TRAIN_FOLDER}")
    report_lines.append(f"Test corpus: {TEST_FOLDER}")
    report_lines.append(f"Vocabulary size: {len(classifier.word_pos_counts)} words")
    report_lines.append(f"Training tokens: {classifier.total_tokens}")
    report_lines.append("")
    
    # Add detailed results for each method
    for results in all_results:
        report_lines.append(format_evaluation_report(results))
    
    # Summary comparison
    report_lines.append("=" * 80)
    report_lines.append("SUMMARY COMPARISON")
    report_lines.append("=" * 80)
    report_lines.append(f"{'Method':<15} {'Overall Accuracy':<20} {'Avg F-measure':<20} {'Test Tokens':<15}")
    report_lines.append("-" * 80)
    for results in all_results:
        report_lines.append(
            f"{results['method']:<15} "
            f"{results['overall_accuracy']:.4f} ({results['overall_accuracy']*100:.2f}%)"
            f"{'':<3}"
            f"{results['avg_metrics']['f_measure']:.4f} ({results['avg_metrics']['f_measure']*100:.2f}%)"
            f"{'':<3}"
            f"{results['total_tokens']:<15}"
        )
    
    report_lines.append("")
    report_lines.append("Methods:")
    report_lines.append("  BNB: Backward Naïve Bayes (uses previous word's POS)")
    report_lines.append("  FNB: Forward Naïve Bayes (uses next word's POS)")
    report_lines.append("  CNB: Complete Naïve Bayes (combines BNB and FNB)")
    report_lines.append("")
    
    report_text = "\n".join(report_lines)
    
    # Print to console
    print("\n" + report_text)
    
    # Write to file
    output_file = "naive_bayes_evaluation.txt"
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(report_text)
    print(f"\n📄 Detailed report written to: {output_file}")
    
    # Tag untagged text files
    print("\n" + "=" * 80)
    print("TAGGING UNTAGGED TEXT")
    print("=" * 80)
    
    TEMP_FOLDER = r"C:\Facultate\Master\An1\TextMining\Temp"
    OUTPUT_FOLDER = "tagged_output"
    
    if os.path.exists(TEMP_FOLDER):
        # Import tagging functions
        import re
        
        def tokenize_text(text: str) -> list:
            """Tokenize plain text into words and punctuation."""
            tokens = re.findall(r'\w+|[^\w\s]', text)
            return [token for token in tokens if token.strip()]
        
        # Create output folder
        os.makedirs(OUTPUT_FOLDER, exist_ok=True)
        
        # Process each file in Temp folder
        file_count = 0
        total_tokens = 0
        
        for filename in os.listdir(TEMP_FOLDER):
            input_path = os.path.join(TEMP_FOLDER, filename)
            
            if not os.path.isfile(input_path):
                continue
            
            # Read and tokenize
            with open(input_path, 'r', encoding='utf-8') as f:
                text = f.read()
            
            tokens = tokenize_text(text)
            if not tokens:
                continue
            
            # Create sentence structure for prediction
            sentence = [(token, None) for token in tokens]
            
            # Predict using FNB (best method)
            predictions = classifier._predict_sentence(sentence, method='cnb')
            tagged_tokens = list(zip(tokens, predictions))
            
            # Format output in Brown format
            output_text = ' '.join(f"{word}/{pos}" for word, pos in tagged_tokens)
            
            # Write output
            output_path = os.path.join(OUTPUT_FOLDER, filename + "_tagged")
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(output_text)
            
            print(f"✅ Tagged '{filename}': {len(tokens)} tokens")
            print(f"   Preview: {' '.join(f'{w}/{p}' for w, p in tagged_tokens[:5])}{'...' if len(tagged_tokens) > 5 else ''}")
            
            file_count += 1
            total_tokens += len(tokens)
        
        print(f"\n✅ Tagged {file_count} file(s) from Temp folder")
        print(f"   Total tokens tagged: {total_tokens}")
        print(f"   Output folder: {OUTPUT_FOLDER}")
    else:
        print(f"⚠️  Temp folder not found: {TEMP_FOLDER}")
