from nltk.translate.bleu_score import sentence_bleu
import numpy as np

def calculate_precision_at_k(retrieved_ids, relevant_ids, k=10):
    """
    Calculates Precision@K.
    retrieved_ids: list of IDs returned by the search
    relevant_ids: set of IDs that are actually relevant
    """
    if not relevant_ids:
        return 0.0
    
    k = min(k, len(retrieved_ids))
    retrieved_k = retrieved_ids[:k]
    
    relevant_count = 0
    for rid in retrieved_k:
        if rid in relevant_ids:
            relevant_count += 1
            
    return relevant_count / k

def calculate_bleu(reference_caption, candidate_caption):
    """
    Calculates BLEU score for a single pair.
    reference_caption: string
    candidate_caption: string
    """
    reference = [reference_caption.split()]
    candidate = candidate_caption.split()
    score = sentence_bleu(reference, candidate)
    return score

if __name__ == "__main__":
    print("Metrics module loaded.")
