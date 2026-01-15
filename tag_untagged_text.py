"""
Tag untagged text files using trained Naïve Bayes classifier.

This script reads plain text files, tokenizes them, and predicts POS tags
for each word using the FNB (Forward Naïve Bayes) method.
"""

import os
import re
from naive_bayes_classifier import NaiveBayesPOSClassifier


def tokenize_text(text: str) -> list:
    """Tokenize plain text using Brown corpus rules (same as main.py).
    
    Splits on whitespace and handles:
    - Words (alphanumeric + hyphens, underscores)
    - Punctuation (separate tokens)
    - Numbers and fractions
    - Contractions (keep together)
    
    Args:
        text: Raw text string
        
    Returns:
        List of tokens (words and punctuation, lowercased)
    """
    # Pattern matches:
    # - Words with alphanumerics, hyphens, apostrophes (e.g., "don't", "1-1/2")
    # - Individual punctuation marks
    tokens = re.findall(r"[\w'-]+|[^\w\s]", text)
    return [token.lower() for token in tokens if token.strip()]


def predict_sentence_tags(classifier: NaiveBayesPOSClassifier, tokens: list, method: str) -> list:
    """Predict POS tags for a list of tokens.
    
    Args:
        classifier: Trained classifier
        tokens: List of word tokens
        method: Prediction method ('bnb', 'fnb', or 'cnb')
        
    Returns:
        List of (word, predicted_pos) tuples
    """
    if not tokens:
        return []
    
    # Create sentence structure (word, None) for prediction
    sentence = [(token, None) for token in tokens]
    
    # Predict using chosen method
    predictions = classifier._predict_sentence(sentence, method=method)
    
    return list(zip(tokens, predictions))


def tag_file(input_path: str, output_path: str, classifier: NaiveBayesPOSClassifier, method: str):
    """Tag an untagged text file and write output in Brown format.
    
    Args:
        input_path: Path to input text file (plain text)
        output_path: Path to output file (Brown format: word/POS)
        classifier: Trained classifier
        method: Prediction method ('bnb', 'fnb', or 'cnb')
    """
    # Read input text
    with open(input_path, 'r', encoding='utf-8') as f:
        text = f.read()
    
    # Tokenize
    tokens = tokenize_text(text)
    
    if not tokens:
        print(f"⚠️  No tokens found in {input_path}")
        return
    
    # Predict tags
    tagged_tokens = predict_sentence_tags(classifier, tokens, method=method)
    
    # Format output in Brown format (word/POS separated by spaces)
    output_text = ' '.join(f"{word}/{pos}" for word, pos in tagged_tokens)
    
    # Write output
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(output_text)
    
    print(f"✅ Tagged {len(tokens)} tokens from '{input_path}'")
    print(f"   Output written to '{output_path}'")
    print(f"   Method: {method.upper()}")
    
    # Print preview
    print(f"\n   Preview (first 10 tokens):")
    for word, pos in tagged_tokens[:10]:
        print(f"      {word}/{pos}", end=" ")
    if len(tagged_tokens) > 10:
        print("...")
    else:
        print()


def tag_folder(input_folder: str, output_folder: str, classifier: NaiveBayesPOSClassifier, method: str):
    """Tag all files in a folder.
    
    Args:
        input_folder: Path to folder with untagged text files
        output_folder: Path to output folder for tagged files
        classifier: Trained classifier
        method: Prediction method
    """
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    # Process each file
    file_count = 0
    for filename in os.listdir(input_folder):
        input_path = os.path.join(input_folder, filename)
        
        if not os.path.isfile(input_path):
            continue
        
        output_path = os.path.join(output_folder, filename + "_tagged")
        tag_file(input_path, output_path, classifier, method)
        file_count += 1
        print()
    
    print(f"\n✅ Tagged {file_count} file(s) from '{input_folder}'")
    print(f"   Tagged files saved to '{output_folder}'")


def main():
    """Main function to tag untagged text files."""
    # Paths
    MODEL_PATH = "naive_bayes_model.pkl"
    TEMP_FOLDER = r"C:\Facultate\Master\An1\TextMining\Temp"
    OUTPUT_FOLDER = "tagged_output"
    
    print("=" * 80)
    print("UNTAGGED TEXT TAGGER")
    print("=" * 80)
    print()
    
    # Load trained model
    print(f"📂 Loading trained model from '{MODEL_PATH}'...")
    classifier = NaiveBayesPOSClassifier()
    
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Error: Model file '{MODEL_PATH}' not found!")
        print("   Please run 'naive_bayes_classifier.py' first to train the model.")
        return
    
    classifier.load_model(MODEL_PATH)
    print(f"✅ Model loaded successfully!")
    print(f"   Vocabulary: {len(classifier.word_pos_counts)} words")
    print(f"   POS classes: {classifier.n_classes}")
    print()
    
    # Tag files in Temp folder
    print(f"📁 Processing files from '{TEMP_FOLDER}'...")
    print()
    
    if not os.path.exists(TEMP_FOLDER):
        print(f"❌ Error: Temp folder '{TEMP_FOLDER}' not found!")
        return
    
    # Use CNB (best performing method)
    tag_folder(TEMP_FOLDER, OUTPUT_FOLDER, classifier, method='cnb')
    
    print()
    print("=" * 80)
    print(f"✅ TAGGING COMPLETE")
    print("=" * 80)
    print(f"Tagged files are in the '{OUTPUT_FOLDER}' folder.")
    print(f"Format: word/POS word/POS ...")
    print()


if __name__ == "__main__":
    main()
