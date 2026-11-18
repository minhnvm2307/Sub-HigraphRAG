"""QA metrics of SubgraphRAG (Li et al., 2025; their evaluate_results.py), as reported in the paper.
  Hit  eval_hit on the raw response: a gold answer matched on an "ans:" line (or anywhere if there is none)
  F1   macro F1 of the "ans:" lines (get_pred) against the gold answers (eval_precision / eval_recall)
Matching = normalised substring (match); double_check (questions about time, place, sport...) also accepts the reverse.
"""
import re
import string
from copy import deepcopy

DOUBLE_CHECK = ['when', 'what year', 'which year', 'where', 'sport', 'what countr', 'language', 'nba finals', 'world series']


def normalize(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace."""
    s = s.lower()
    s = re.sub(r"\(\s*[qp]\d+\s*\)", " ", s)              # Wikidata ids in parentheses, e.g. "(Q11081)"
    exclude = set(string.punctuation)
    s = "".join(char for char in s if char not in exclude)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"\b(<pad>)\b", " ", s)
    s = " ".join(s.split())
    return s


def match(s1: str, s2: str) -> bool:
    return normalize(s2) in normalize(s1)


def remove_duplicates(input_list):
    seen, result = set(), []
    for item in input_list:
        if item not in seen:
            result.append(item); seen.add(item)
    return result


def get_pred(prediction):
    """the "ans:" lines of a response, without "none" / "not available" lines, de-duplicated"""
    res = [p for p in prediction.split("\n") if 'ans:' in p and 'none' not in p.lower()]
    if len(res) >= 1:
        res = [p for p in res if "ans: not available" not in p.lower() and "ans: no information available" not in p.lower()]
    return remove_duplicates(res)


def eval_hit(prediction, answer, double_check):
    for a in answer:
        if "ans:" in prediction:
            for each_pred in get_pred(prediction):
                if match(each_pred, a):
                    return 1
                elif double_check and match(a, each_pred.split('ans:')[-1].strip()):
                    return 1
        else:
            if match(prediction, a):
                return 1
            elif double_check:
                for each_pred in prediction.split("\n"):
                    if match(a, each_pred):
                        return 1
    return 0


def _matched(prediction, answer, double_check):
    prediction = sorted(deepcopy(prediction), key=len, reverse=True)
    matched = 0.
    for a in answer:
        for pred in prediction:
            if match(pred, a) or (double_check and (match(a, pred.split('ans:')[-1].strip()) or match(a, pred))):
                matched += 1
                prediction.remove(pred)
                break
    return matched


def eval_recall(prediction, answer, double_check):
    if len(answer) == 0:
        return 0.0
    return _matched(prediction, answer, double_check) / len(answer)


def eval_precision(prediction, answer, double_check):
    if len(prediction) == 0:
        return 0
    return _matched(prediction, answer, double_check) / len(prediction)


def eval_f1(precision, recall):
    if precision + recall == 0:
        return 0
    return 2 * precision * recall / (precision + recall)


def score(prediction, answers, gold, question):
    """(Hit, F1) of one response: Hit on the raw text, F1 of its answer list (answers = qa.answers_of(prediction))"""
    dc = any(k in question.lower() for k in DOUBLE_CHECK)
    hit = float(bool(eval_hit(prediction, gold, dc)))
    if not answers or not gold:
        return hit, 0.0
    g = sorted(set(gold), key=len, reverse=True)
    return hit, eval_f1(eval_precision(answers, g, dc), eval_recall(answers, g, dc))
