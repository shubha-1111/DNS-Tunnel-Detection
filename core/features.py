import math
import re
from collections import Counter
from core.config import FEATURE_NAMES

def shannon_entropy(text):
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())

def normalize_query(query):
    query = query.strip().lower()
    query = re.sub(r"^https?://", "", query)
    query = query.split("/")[0]
    return query.strip(".")

def get_max_run(text, pattern):
    runs = re.findall(pattern, text)
    return max([len(run) for run in runs]) if runs else 0

def extract_features(query):
    # Aggressive normalization
    normalized = query.strip().lower()
    # Remove protocol if present
    normalized = re.sub(r"^https?://", "", normalized)
    # Remove any trailing path/query params
    normalized = normalized.split("/")[0]
    # Remove trailing dot if present
    if normalized.endswith("."):
        normalized = normalized[:-1]
    
    q_len = len(normalized)
    if q_len == 0:
        return {name: 0.0 for name in FEATURE_NAMES}

    labels = [l for l in normalized.split(".") if l]
    num_labels = len(labels)
    longest_label = max(len(l) for l in labels) if labels else 0
    avg_label_len = q_len / num_labels if num_labels > 0 else 0
    
    digits = sum(c.isdigit() for c in normalized)
    alphas = sum(c.isalpha() for c in normalized)
    
    # Ratios
    digit_ratio = digits / q_len if q_len > 0 else 0
    alpha_ratio = alphas / q_len if q_len > 0 else 0
    unique_char_ratio = len(set(normalized)) / q_len if q_len > 0 else 0
    
    vowels = set("aeiou")
    vowel_count = sum(1 for c in normalized if c in vowels)
    vowel_ratio = vowel_count / q_len if q_len > 0 else 0
    
    # Counts
    dash_count = normalized.count("-")
    underscore_count = normalized.count("_")
    dot_count = normalized.count(".")
    
    # Runs
    max_digit_run = get_max_run(normalized, r"\d+")
    max_alpha_run = get_max_run(normalized, r"[a-zA-Z]+")
    
    # Domain-specific
    leftmost_label_len = len(labels[0]) if labels else 0
    subdomain_depth = num_labels - 2 if num_labels > 2 else 0
    
    # Subdomain length before domain (the part before the second-to-last label)
    if num_labels > 2:
        subdomain_len_before_domain = len(".".join(labels[:-2]))
    else:
        subdomain_len_before_domain = 0
        
    # Specialized ratios
    hex_chars = set("0123456789abcdef")
    hex_count = sum(1 for c in normalized if c in hex_chars)
    hex_ratio = hex_count / q_len if q_len > 0 else 0
    
    # Base32 characters (common in DNS tunneling)
    base32_chars = set("abcdefghijklmnopqrstuvwxyz234567")
    b32_count = sum(1 for c in normalized if c in base32_chars)
    base32_ratio = b32_count / q_len if q_len > 0 else 0
    
    # Consonant run
    consonants_pattern = r"[bcdfghjklmnpqrstvwxyz]+"
    longest_consonant_run = get_max_run(normalized, consonants_pattern)
    
    # Label analysis
    repeated_label_count = num_labels - len(set(labels))
    suspicious_labels = ["vpn", "tunnel", "dns", "proxy", "dnst", "iodine", "c90"]
    suspicious_label_count = sum(1 for l in labels if any(s in l for s in suspicious_labels))
    
    # Diversity
    digit_alpha_ratio = digits / alphas if alphas > 0 else digits
    
    def get_diversity(text, n):
        if len(text) < n: return 0.0
        grams = [text[i:i+n] for i in range(len(text)-n+1)]
        return len(set(grams)) / len(grams) if grams else 0.0
    
    bigram_diversity = get_diversity(normalized, 2)
    trigram_diversity = get_diversity(normalized, 3)

    return {
        "query_len": q_len,
        "num_labels": num_labels,
        "longest_label": longest_label,
        "avg_label_len": avg_label_len,
        "entropy": shannon_entropy(normalized),
        "digit_ratio": digit_ratio,
        "alpha_ratio": alpha_ratio,
        "unique_char_ratio": unique_char_ratio,
        "vowel_ratio": vowel_ratio,
        "dash_count": dash_count,
        "underscore_count": underscore_count,
        "dot_count": dot_count,
        "max_digit_run": max_digit_run,
        "max_alpha_run": max_alpha_run,
        "leftmost_label_len": leftmost_label_len,
        "subdomain_depth": subdomain_depth,
        "subdomain_len_before_domain": subdomain_len_before_domain,
        "hex_ratio": hex_ratio,
        "base32_ratio": base32_ratio,
        "longest_consonant_run": longest_consonant_run,
        "repeated_label_count": repeated_label_count,
        "suspicious_label_count": suspicious_label_count,
        "digit_alpha_ratio": digit_alpha_ratio,
        "bigram_diversity": bigram_diversity,
        "trigram_diversity": trigram_diversity
    }
