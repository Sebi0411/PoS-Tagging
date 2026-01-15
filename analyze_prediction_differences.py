"""
Analyze which words each method (BNB, FNB, CNB) gets wrong.

Outputs three categories:
1. Words only BNB gets wrong (FNB and CNB get right)
2. Words only FNB gets wrong (BNB and CNB get right)
3. Words both BNB and FNB get wrong
"""

import os
from collections import defaultdict
from naive_bayes_classifier import NaiveBayesPOSClassifier


def analyze_prediction_errors(classifier, test_folder):
    """Analyze which words each method gets wrong."""
    
    print("=" * 80)
    print("ANALYZING PREDICTION ERRORS BY METHOD")
    print("=" * 80)
    print(f"Test folder: {test_folder}\n")
    
    # Store errors: method -> list of (word, gold_pos, pred_pos, context)
    bnb_errors = []
    fnb_errors = []
    cnb_errors = []
    
    file_count = 0
    for filename in os.listdir(test_folder):
        filepath = os.path.join(test_folder, filename)
        if not os.path.isfile(filepath):
            continue
        
        sentences = classifier.extract_sentences(filepath)
        
        for sentence in sentences:
            # Get predictions from all three methods
            bnb_preds = classifier._predict_sentence(sentence, method='bnb')
            fnb_preds = classifier._predict_sentence(sentence, method='fnb')
            cnb_preds = classifier._predict_sentence(sentence, method='cnb')
            
            for i, (word, gold_pos) in enumerate(sentence):
                # Get context (previous and next words)
                prev_word = sentence[i-1][0] if i > 0 else "<START>"
                next_word = sentence[i+1][0] if i < len(sentence)-1 else "<END>"
                context = f"{prev_word} [{word}] {next_word}"
                
                # Check if each method got it wrong
                bnb_wrong = (bnb_preds[i] != gold_pos)
                fnb_wrong = (fnb_preds[i] != gold_pos)
                cnb_wrong = (cnb_preds[i] != gold_pos)
                
                if bnb_wrong:
                    bnb_errors.append({
                        'word': word,
                        'gold': gold_pos,
                        'pred': bnb_preds[i],
                        'context': context
                    })
                
                if fnb_wrong:
                    fnb_errors.append({
                        'word': word,
                        'gold': gold_pos,
                        'pred': fnb_preds[i],
                        'context': context
                    })
                
                if cnb_wrong:
                    cnb_errors.append({
                        'word': word,
                        'gold': gold_pos,
                        'pred': cnb_preds[i],
                        'context': context
                    })
        
        file_count += 1
    
    print(f"Processed {file_count} files")
    print(f"Total BNB errors: {len(bnb_errors)}")
    print(f"Total FNB errors: {len(fnb_errors)}")
    print(f"Total CNB errors: {len(cnb_errors)}")
    
    return bnb_errors, fnb_errors, cnb_errors


def categorize_errors(bnb_errors, fnb_errors, cnb_errors):
    """Categorize errors into exclusive and shared categories."""
    
    # Convert to sets of (word, gold, pred, context) tuples for comparison
    bnb_set = {(e['word'], e['gold'], e['pred'], e['context']) for e in bnb_errors}
    fnb_set = {(e['word'], e['gold'], e['pred'], e['context']) for e in fnb_errors}
    
    # Only BNB gets wrong (FNB gets right)
    only_bnb = bnb_set - fnb_set
    
    # Only FNB gets wrong (BNB gets right)
    only_fnb = fnb_set - bnb_set
    
    # Both BNB and FNB get wrong
    both_bnb_fnb = bnb_set & fnb_set
    
    return only_bnb, only_fnb, both_bnb_fnb


def compute_pos_statistics(error_set):
    """Compute POS distribution statistics for a set of errors."""
    from collections import Counter
    
    pos_counts = Counter()
    for word, gold_pos, pred_pos, context in error_set:
        pos_counts[gold_pos] += 1
    
    total = sum(pos_counts.values())
    pos_percentages = {pos: (count / total * 100) if total > 0 else 0 
                       for pos, count in pos_counts.items()}
    
    return pos_counts, pos_percentages, total


def generate_report(only_bnb, only_fnb, both_bnb_fnb, output_file):
    """Generate detailed report of prediction differences."""
    
    lines = []
    lines.append("=" * 100)
    lines.append("PREDICTION ERROR ANALYSIS - BNB vs FNB COMPARISON")
    lines.append("=" * 100)
    lines.append("")
    lines.append("This report shows which words each method gets wrong:")
    lines.append("- Only BNB: Words that only Backward Naïve Bayes gets wrong (FNB gets right)")
    lines.append("- Only FNB: Words that only Forward Naïve Bayes gets wrong (BNB gets right)")
    lines.append("- Both BNB & FNB: Words that both methods get wrong")
    lines.append("")
    lines.append("=" * 100)
    lines.append("SUMMARY")
    lines.append("=" * 100)
    lines.append(f"Errors only BNB makes (FNB correct):  {len(only_bnb)}")
    lines.append(f"Errors only FNB makes (BNB correct):  {len(only_fnb)}")
    lines.append(f"Errors both methods make:             {len(both_bnb_fnb)}")
    lines.append("")
    
    # Only BNB errors
    lines.append("=" * 100)
    lines.append("WORDS ONLY BNB GETS WRONG (FNB and CNB get these right)")
    lines.append("=" * 100)
    # Only BNB errors
    lines.append("=" * 100)
    lines.append("WORDS ONLY BNB GETS WRONG (FNB gets these right)")
    lines.append("=" * 100)
    lines.append(f"Total: {len(only_bnb)} errors")
    lines.append("")
    
    if only_bnb:
        lines.append(f"{'Word':<20} {'Gold POS':<12} {'BNB Pred':<12} {'Context':<50}")
        lines.append("-" * 100)
        for word, gold, pred, context in sorted(only_bnb)[:100]:  # Show first 100
            lines.append(f"{word:<20} {gold:<12} {pred:<12} {context:<50}")
        if len(only_bnb) > 100:
            lines.append(f"... and {len(only_bnb) - 100} more")
    else:
        lines.append("(None)")
    
    lines.append("")
    
    # Only FNB errors
    lines.append("=" * 100)
    lines.append("WORDS ONLY FNB GETS WRONG (BNB gets these right)")
    lines.append("=" * 100)
    lines.append(f"Total: {len(only_fnb)} errors")
    lines.append("")
    
    if only_fnb:
        lines.append(f"{'Word':<20} {'Gold POS':<12} {'FNB Pred':<12} {'Context':<50}")
        lines.append("-" * 100)
        for word, gold, pred, context in sorted(only_fnb)[:100]:
            lines.append(f"{word:<20} {gold:<12} {pred:<12} {context:<50}")
        if len(only_fnb) > 100:
            lines.append(f"... and {len(only_fnb) - 100} more")
    else:
        lines.append("(None)")
    
    lines.append("")
    
    # Both BNB and FNB errors
    lines.append("=" * 100)
    lines.append("WORDS BOTH BNB AND FNB GET WRONG")
    lines.append("=" * 100)
    lines.append(f"Total: {len(both_bnb_fnb)} errors")
    lines.append("")
    
    if both_bnb_fnb:
        lines.append(f"{'Word':<20} {'Gold POS':<12} {'Predicted':<12} {'Context':<50}")
        lines.append("-" * 100)
        for word, gold, pred, context in sorted(both_bnb_fnb)[:100]:
            lines.append(f"{word:<20} {gold:<12} {pred:<12} {context:<50}")
        if len(both_bnb_fnb) > 100:
            lines.append(f"... and {len(both_bnb_fnb) - 100} more")
    else:
        lines.append("(None)")
    
    lines.append("")
    
    # POS distribution statistics
    lines.append("=" * 100)
    lines.append("POS DISTRIBUTION IN ERRORS")
    lines.append("=" * 100)
    lines.append("")
    lines.append("This section shows which POS classes are most often misclassified in each category.")
    lines.append("")
    
    # Compute statistics for each category
    bnb_counts, bnb_pct, bnb_total = compute_pos_statistics(only_bnb)
    fnb_counts, fnb_pct, fnb_total = compute_pos_statistics(only_fnb)
    both_counts, both_pct, both_total = compute_pos_statistics(both_bnb_fnb)
    
    # Get all POS classes that appear in any category
    all_pos = sorted(set(bnb_counts.keys()) | set(fnb_counts.keys()) | set(both_counts.keys()))
    
    lines.append("--- ONLY BNB ERRORS (FNB gets these right) ---")
    lines.append(f"Total errors: {bnb_total}")
    lines.append("")
    lines.append(f"{'POS':<15} {'Count':<10} {'Percentage':<15}")
    lines.append("-" * 40)
    for pos in sorted(bnb_counts.items(), key=lambda x: x[1], reverse=True):
        pos_name, count = pos
        pct = bnb_pct[pos_name]
        lines.append(f"{pos_name:<15} {count:<10} {pct:>6.2f}%")
    lines.append("")
    
    lines.append("--- ONLY FNB ERRORS (BNB gets these right) ---")
    lines.append(f"Total errors: {fnb_total}")
    lines.append("")
    lines.append(f"{'POS':<15} {'Count':<10} {'Percentage':<15}")
    lines.append("-" * 40)
    for pos in sorted(fnb_counts.items(), key=lambda x: x[1], reverse=True):
        pos_name, count = pos
        pct = fnb_pct[pos_name]
        lines.append(f"{pos_name:<15} {count:<10} {pct:>6.2f}%")
    lines.append("")
    
    lines.append("--- BOTH BNB AND FNB ERRORS ---")
    lines.append(f"Total errors: {both_total}")
    lines.append("")
    lines.append(f"{'POS':<15} {'Count':<10} {'Percentage':<15}")
    lines.append("-" * 40)
    for pos in sorted(both_counts.items(), key=lambda x: x[1], reverse=True):
        pos_name, count = pos
        pct = both_pct[pos_name]
        lines.append(f"{pos_name:<15} {count:<10} {pct:>6.2f}%")
    lines.append("")
    
    lines.append("=" * 100)
    lines.append("COMPARATIVE POS STATISTICS")
    lines.append("=" * 100)
    lines.append("")
    lines.append(f"{'POS':<15} {'Only BNB':<20} {'Only FNB':<20} {'Both Methods':<20}")
    lines.append(f"{'':15} {'Count':<10}{'%':<10} {'Count':<10}{'%':<10} {'Count':<10}{'%':<10}")
    lines.append("-" * 100)
    
    for pos in all_pos:
        bnb_c = bnb_counts.get(pos, 0)
        bnb_p = bnb_pct.get(pos, 0)
        fnb_c = fnb_counts.get(pos, 0)
        fnb_p = fnb_pct.get(pos, 0)
        both_c = both_counts.get(pos, 0)
        both_p = both_pct.get(pos, 0)
        
        lines.append(
            f"{pos:<15} "
            f"{bnb_c:<10}{bnb_p:>6.2f}%   "
            f"{fnb_c:<10}{fnb_p:>6.2f}%   "
            f"{both_c:<10}{both_p:>6.2f}%"
        )
    
    lines.append("")
    lines.append("=" * 100)
    lines.append("END OF REPORT")
    lines.append("=" * 100)
    
    report_text = "\n".join(lines)
    
    # Write to file
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    print(f"\n✅ Report written to: {output_file}")
    
    return report_text


def main():
    """Main function to analyze prediction differences."""
    
    TEST_FOLDER = r"C:\Facultate\Master\An1\TextMining\Test"
    MODEL_FILE = "naive_bayes_model.pkl"
    OUTPUT_FILE = "prediction_error_analysis.txt"
    
    # Load trained model
    print("Loading trained model...")
    classifier = NaiveBayesPOSClassifier()
    
    if not os.path.exists(MODEL_FILE):
        print(f"❌ Error: Model file '{MODEL_FILE}' not found!")
        print("   Please run 'naive_bayes_classifier.py' first to train the model.")
        return
    
    classifier.load_model(MODEL_FILE)
    print(f"✅ Model loaded\n")
    
    # Analyze errors
    bnb_errors, fnb_errors, cnb_errors = analyze_prediction_errors(classifier, TEST_FOLDER)
    
    print("\nCategorizing errors...")
    only_bnb, only_fnb, both_bnb_fnb = categorize_errors(
        bnb_errors, fnb_errors, cnb_errors
    )
    
    print("\nGenerating report...")
    generate_report(only_bnb, only_fnb, both_bnb_fnb, OUTPUT_FILE)
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
