import os
import re
import unicodedata
from collections import defaultdict, Counter


def clean_pos_tag(tag):
    """
    Clean and normalize POS tags based on Brown Corpus conventions.
    Handles +, FW-, -HL, -TL, etc.
    """
    # Remove headline/title suffixes
    tag = tag.lower()
    tag = re.sub(r'-(hl|tl|nc)\b', '', tag)

    # Handle merged tags like 'nn+vb' -> take first part
    if '+' in tag:
        tag = tag.split('+')[0]

    # Handle foreign word tags like 'FW-NN' -> keep part after FW-
    if tag.startswith("fw-"):
        tag = tag[3:]

    if tag.endswith('*') and tag != '*':
        tag = tag[:-1]

    # Default: return as-is (lowercase)
    return tag


# --- Reduced POS mapping defined as vectors per reduced class ----------------
# For clarity we define tags grouped by reduced POS class (vectors/lists), then
# build a flattened lookup map `REDUCED_POS_MAP` from tag -> reduced class.
REDUCED_POS_CLASSES = {
    'NOUN': [
        'nn', 'nns', 'nnp', 'nps', 'nn$', 'nns$', 'np', 'np$', 'nps$', 'nr', 'nrs', 'nna', 'nnc'
    ],
    'VERB': [
        'vb', 'vbd', 'vbg', 'vbn', 'vbz', 'vba',
        'be', 'bed', 'bedz', 'beg', 'bem', 'ben', 'ber', 'bez',
        'do', 'dod', 'doz',
        'hv', 'hvd', 'hvg', 'hvn', 'hvz',
        'md'
    ],
    'ADJ': ['jj', 'jjr', 'jjt', 'jjs', 'jjc', 'jjcc', 'jja', 'jjf', 'jjm'],
    'ADV': ['rb', 'rbr', 'rbs', 'rn', 'rp', 'wrb'],
    'PRON': ['pp$', 'pp$$', 'ppl', 'ppls', 'ppo', 'pps', 'ppss', 'pn', 'pn$', 'prp', 'prps', 'prp$', 'wpo', 'wps', 'wp$'],
    'DET': ['at', 'dt', 'dti', 'dts', 'dtx', 'wdt'],
    'ADP_FUNC': ['in', 'cc', 'cs', 'to'],
    'NUM': ['cd', 'od'],
    'PART_INT_QL': ['rp', 'uh', 'ql', 'qlp', 'abl', 'abn', 'abx', 'ap'],
    'PUNCT': ['.', ',', ':', ';', '--', '(', ')', 'pun', 'sym'],
    'OTHER': ['fw', 'gw']
}

# Flattened lookup: tag -> reduced class
REDUCED_POS_MAP = {}
for cls, tags in REDUCED_POS_CLASSES.items():
    for t in tags:
        REDUCED_POS_MAP[t] = cls


def map_tag_to_reduced(tag: str) -> str:
    """Map a Brown-style tag to one of the reduced POS classes.

    Uses `clean_pos_tag` for initial normalization and strips trailing '$' (possessive)
    before mapping. Unknown tags fall into 'OTHER'.
    """
    if not tag:
        return 'OTHER'
    t = clean_pos_tag(tag)

    # If tag matches exactly, return it
    if t in REDUCED_POS_MAP:
        return REDUCED_POS_MAP[t]

    # Some tags legitimately end with $ or $$ (e.g., 'pp$'). Only strip the
    # trailing dollar(s) if the stripped form exists in the mapping; otherwise
    # leave as-is and treat as OTHER.
    if t.endswith('$$') or t.endswith('$'):
        stripped = t.rstrip('$')
        if stripped in REDUCED_POS_MAP:
            return REDUCED_POS_MAP[stripped]

    return 'OTHER'


def compute_reduced_counts(word_pos_counts):
    """Compute total occurrence counts per reduced POS class and word breakdown.

    Returns (class_totals: Counter, class_word_counters: dict[class -> Counter(word->count)])
    """
    class_totals = Counter()
    class_word_counters = defaultdict(Counter)

    for word, pos_counts in word_pos_counts.items():
        for pos, cnt in pos_counts.items():
            reduced = map_tag_to_reduced(pos)
            class_totals[reduced] += cnt
            class_word_counters[reduced][word] += cnt

    return class_totals, class_word_counters


def print_reduced_statistics(class_totals, class_word_counters, top_n=10):
    """Print a summary of counts per reduced POS and top words per class."""
    print("\nReduced POS class totals:")
    for cls, cnt in class_totals.most_common():
        print(f"  {cls}: {cnt}")

    print("\nTop words per reduced class:")
    for cls, counter in class_word_counters.items():
        top = counter.most_common(top_n)
        print(f"\n{cls} (top {len(top)}):")
        for w, c in top:
            print(f"  {w}: {c}")


def process_token(token):
    """
    Handle tokens that may contain multiple '/' characters (e.g., 'and/or/cc' or '1-1/2/cd').
    Returns a list of (word, tag) pairs.
    """
    parts = token.rsplit('/', maxsplit=1)
    if len(parts) != 2:
        return []

    word_part, tag = parts
    tag = clean_pos_tag(tag)

    # Handle case like 'and/or/cc' → split into ['and', 'or'] with same tag
    if '/' in word_part and not re.match(r'\d+/\d+', word_part):
        sub_words = word_part.split('/')
        return [(w.lower(), tag) for w in sub_words if w]

    # Keep as-is (e.g., '1-1/2/cd')
    return [(word_part.lower(), tag)]


def process_brown_file(filepath):
    """Reads a Brown Corpus file and returns a dictionary mapping words to POS counts."""
    word_pos_counts = defaultdict(Counter)

    with open(filepath, 'r', encoding='utf-8') as file:
        text = file.read()

        # Extract tokens of the form word/POS
        tokens = re.findall(r'\S+/\S+', text)

        for token in tokens:
            for word, tag in process_token(token):
                # Ignore "nil" tags (no POS)
                if tag == "nil":
                    continue
                word_pos_counts[word][tag] += 1

    return word_pos_counts


def merge_counters(main_dict, new_dict):
    """Merge word-POS counters from multiple files."""
    for word, pos_counts in new_dict.items():
        main_dict[word].update(pos_counts)
    return main_dict


def process_brown_corpus(folder_path):
    """Process all files in a folder containing Brown Corpus data."""
    global_counts = defaultdict(Counter)
    total_files = 0

    for filename in os.listdir(folder_path):
        filepath = os.path.join(folder_path, filename)
        if os.path.isfile(filepath):
            # print(f"Processing file: {filename}")
            file_counts = process_brown_file(filepath)
            merge_counters(global_counts, file_counts)
            total_files += 1

    print(f"\nProcessed {total_files} files.\n")
    return global_counts


def compute_pos_statistics(word_pos_counts):
    """Compute total occurrences per POS across the entire corpus."""
    pos_totals = Counter()
    for pos_counts in word_pos_counts.values():
        for pos, count in pos_counts.items():
            pos_totals[pos] += count
    return pos_totals


def is_punctuation_only(word: str) -> bool:
    """Return True if the word is composed only of Unicode punctuation characters."""
    if not word:
        return False
    for ch in word:
        if not unicodedata.category(ch).startswith('P'):
            return False
    return True


def distinct_word_counts_by_pos(word_pos_counts):
    """Return a dict mapping original POS tag -> number of distinct words with that tag.

    Punctuation-only words are excluded.
    """
    pos_word_sets = defaultdict(set)
    for word, pos_counts in word_pos_counts.items():
        if is_punctuation_only(word):
            continue
        for pos in pos_counts.keys():
            pos_word_sets[pos].add(word)

    return {pos: len(s) for pos, s in pos_word_sets.items()}


def build_statistics_report(word_pos_counts):
    """Build and return the full statistics report as a single string."""
    lines = []
    total_distinct_words = len(word_pos_counts)
    total_occurrences = sum(sum(pos_counts.values()) for pos_counts in word_pos_counts.values())

    pos_totals = compute_pos_statistics(word_pos_counts)
    total_distinct_pos = len(pos_totals)

    lines.append(f"Total distinct words: {total_distinct_words}")
    lines.append(f"Total word occurrences: {total_occurrences}")
    lines.append(f"Total distinct POS tags: {total_distinct_pos}\n")

    lines.append("Occurrences per POS tag:")
    for pos, count in sorted(pos_totals.items(), key=lambda x: x[1], reverse=True):
        lines.append(f"  {pos}: {count}")

    # Distinct words per original POS tag (excluding punctuation-only tokens)
    distinct_counts = distinct_word_counts_by_pos(word_pos_counts)
    lines.append("\nDistinct words per original POS tag:")
    for pos, cnt in sorted(distinct_counts.items(), key=lambda x: x[1], reverse=True):
        lines.append(f"  {pos}: {cnt}")

    lines.append("\nMost common words (any POS):")
    top_words = sorted(word_pos_counts.items(), key=lambda x: sum(x[1].values()), reverse=True)[:20]
    for word, pos_counts in top_words:
        lines.append(f"  {word}: {dict(pos_counts)}")

    # Reduced POS class statistics
    class_totals, class_word_counters = compute_reduced_counts(word_pos_counts)
    total_reduced_tokens = sum(class_totals.values()) or 1
    lines.append("\nReduced POS class totals (with % of all tokens):")
    for cls, cnt in class_totals.most_common():
        pct = cnt / total_reduced_tokens
        lines.append(f"  {cls}: {cnt} ({pct:.2%})")

    # Distinct words per reduced POS class and their percentage of all class-distincts
    lines.append("\nDistinct words per reduced POS class (with % share):")
    per_class_distinct = {cls: len(counter) for cls, counter in class_word_counters.items()}
    total_distinct_over_classes = sum(per_class_distinct.values()) or 1
    # Print in order of token totals for consistency
    for cls, _ in class_totals.most_common():
        dcnt = per_class_distinct.get(cls, 0)
        dpct = dcnt / total_distinct_over_classes
        lines.append(f"  {cls}: {dcnt} ({dpct:.2%})")

    # Original POS tags observed per reduced class (based on corpus), including OTHER
    # We collect the set of cleaned original tags that mapped into each reduced class.
    tags_by_reduced = defaultdict(set)
    for _word, pos_counts in word_pos_counts.items():
        for orig_tag in pos_counts.keys():
            reduced = map_tag_to_reduced(orig_tag)
            tags_by_reduced[reduced].add(orig_tag)

    lines.append("\nOriginal POS tags observed per reduced POS class:")
    # Use the defined class order for readability
    for cls in REDUCED_POS_CLASSES.keys():
        observed = sorted(tags_by_reduced.get(cls, set()))
        if observed:
            tags_str = ", ".join(observed)
        else:
            tags_str = "(none observed)"
        lines.append(f"  {cls}: {tags_str}")

    return "\n".join(lines)


if __name__ == "__main__":
    # 🔧 Set the folder path here
    folder_path = r"C:\Facultate\Master\An1\TextMining\brown"

    if not os.path.isdir(folder_path):
        print("❌ The provided path is not a valid folder.")
    else:
        results = process_brown_corpus(folder_path)
        report = build_statistics_report(results)
        print(report)
        # Write report to file in current folder
        out_path = os.path.join(os.path.dirname(__file__), 'corpus_statistics.txt')
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"\n📄 Report written to: {out_path}")
