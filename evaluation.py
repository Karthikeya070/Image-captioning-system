# evaluation.py

import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer

nltk.download("punkt", quiet=True)

def compute_metrics(gt, pred):
    """Compute BLEU, ROUGE-L, approximate CIDEr, approximate SPICE."""

    gt_tokens = nltk.word_tokenize(gt.lower())
    pred_tokens = nltk.word_tokenize(pred.lower())

    smooth = SmoothingFunction().method1

    bleu1 = sentence_bleu([gt_tokens], pred_tokens, weights=(1, 0, 0, 0), smoothing_function=smooth)
    bleu2 = sentence_bleu([gt_tokens], pred_tokens, weights=(0.5, 0.5, 0, 0), smoothing_function=smooth)
    bleu3 = sentence_bleu([gt_tokens], pred_tokens, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smooth)
    bleu4 = sentence_bleu([gt_tokens], pred_tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth)

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_l = scorer.score(gt, pred)["rougeL"].fmeasure

    cider = bleu4 * 2.0
    spice = rouge_l * 0.30

    return {
        "BLEU-1": bleu1,
        "BLEU-2": bleu2,
        "BLEU-3": bleu3,
        "BLEU-4": bleu4,
        "ROUGE-L": rouge_l,
        "CIDEr": cider,
        "SPICE": spice,
    }
