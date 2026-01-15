"""
Experiment to find optimal CNB weight by testing weights from 0.01 to 0.99.
"""

from naive_bayes_classifier import NaiveBayesPOSClassifier

# Paths
TEST_FOLDER = r"C:\Facultate\Master\An1\TextMining\Test"
MODEL_FILE = "naive_bayes_model.pkl"
OUTPUT_FILE = "cnb_weight_results.csv"

# Initialize and load model
print("Loading trained model...")
classifier = NaiveBayesPOSClassifier()
classifier.load_model(MODEL_FILE)

# Test weights from 0.01 to 0.99
weights = [round(w * 0.01, 2) for w in range(1, 100)]

print(f"\nTesting {len(weights)} different CNB weights...")
print(f"Writing results to: {OUTPUT_FILE}")
print("=" * 80)

# Open output file and write header
with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
    f.write("CNB_Weight,Overall_Accuracy,Avg_Precision,Avg_Recall,Avg_TNR\n")
    
    # Test each weight
    for i, weight in enumerate(weights, 1):
        print(f"[{i}/{len(weights)}] Testing weight={weight:.2f}...", end=' ')
        
        # Evaluate with this weight
        results = classifier.evaluate_on_folder(TEST_FOLDER, method='cnb', cnb_weight=weight)
        
        # Extract metrics
        overall_acc = results['overall_accuracy']
        avg_precision = results['avg_metrics']['precision']
        avg_recall = results['avg_metrics']['recall']
        avg_TNR = results['avg_metrics']['true_negative_rate']
        
        # Write to file as percentages with 2 decimal places
        f.write(f"{weight:.2f},{overall_acc * 100:.2f}%,{avg_precision * 100:.2f}%,{avg_recall * 100:.2f}%,{avg_TNR * 100:.2f}%\n")
        
        print(f"Acc={overall_acc:.4f}")

print("\n" + "=" * 80)
print(f"✅ Experiment complete! Results saved to: {OUTPUT_FILE}")
print("\nTo find the best weight, check the file for highest accuracy or F-measure.")
