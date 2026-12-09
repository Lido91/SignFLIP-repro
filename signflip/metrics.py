"""Evaluation metrics.

SLT: SacreBLEU (13a) + ROUGE-L, the same calls as Uni-Sign's
SLRT_metrics.translation_performance / fine_tuning.py so numbers stay
comparable with existing Uni-Sign runs on this machine. [PAPER] Sec. 4.2 only
says "BLEU computed with SacreBLEU" and "ROUGE-L"; tokenisation and the
character split for Chinese are a REPRODUCTION ASSUMPTION from Uni-Sign.

SLG: the paper names "DTW" and "DTW-MJE" (Table 3) without defining them, so
the two numbers below are OUR definitions and are not on the paper's scale.
"""
import numpy as np
import sacrebleu
from rouge import Rouge


def normalise_for_bleu(refs, hyps, lang):
    if lang == "Chinese":
        hyps = [" ".join(list(h.replace(" ", "").replace("\n", ""))) for h in hyps]
        refs = [" ".join(list(r.replace("，", ",").replace("？", "?").replace(" ", ""))) for r in refs]
    hyps = [h if h.strip() else "<empty>" for h in hyps]
    return refs, hyps


def translation_scores(refs, hyps, lang="English"):
    refs, hyps = normalise_for_bleu(refs, hyps, lang)
    bleu = sacrebleu.corpus_bleu(hyps, [refs], tokenize="13a")
    out = {f"bleu{n + 1}": float(_bleu_n(hyps, refs, n + 1)) for n in range(3)}
    out["bleu4"] = float(bleu.score)
    out["rouge"] = float(Rouge().get_scores(hyps, refs, avg=True)["rouge-l"]["f"] * 100)
    return out


def _bleu_n(hyps, refs, n):
    return sacrebleu.BLEU(tokenize="13a", max_ngram_order=n).corpus_score(hyps, [refs]).score


def dtw_pose(pred, ref, conf):
    """pred [Tp,J,2], ref [Tr,J,2], conf [Tr,J] -> (dtw, dtw_mje).

    frame cost = mean Euclidean distance over reference joints with conf > 0.
    dtw     = accumulated cost / number of reference frames
    dtw_mje = accumulated cost / warping-path length (mean joint error on path)
    """
    conf = conf > 0
    keep = conf.any(axis=1)
    ref, conf = ref[keep], conf[keep]
    if len(pred) == 0 or len(ref) == 0:
        return None
    dist = np.sqrt(((pred[:, None] - ref[None]) ** 2).sum(-1))       # Tp,Tr,J
    w = conf[None].astype(np.float64)
    cost = (dist * w).sum(-1) / w.sum(-1)
    n, m = cost.shape
    acc = np.full((n + 1, m + 1), np.inf)
    steps = np.zeros((n + 1, m + 1), dtype=np.int64)
    acc[0, 0] = 0.0
    for d in range(n + m - 1):                      # anti-diagonal sweep
        i = np.arange(max(0, d - m + 1), min(n, d + 1))
        j = d - i
        cands = np.stack([acc[i, j], acc[i, j + 1], acc[i + 1, j]])
        prev = np.stack([steps[i, j], steps[i, j + 1], steps[i + 1, j]])
        k = cands.argmin(0)
        cols = np.arange(len(i))
        acc[i + 1, j + 1] = cost[i, j] + cands[k, cols]
        steps[i + 1, j + 1] = prev[k, cols] + 1
    return acc[n, m] / m, acc[n, m] / steps[n, m]
