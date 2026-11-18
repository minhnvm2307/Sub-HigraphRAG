"""LLM-judge scoring of qa.py runs (paper Table "qa-relrag" and Appendix C), the REL-RAG authors' protocol: an LLM
decides whether a predicted answer and a gold answer name the same thing ("soccer" = "football"), instead of
substring matching.

One judge call per distinct (question, predicted answer): the judge sees the question, the numbered gold answers and one
prediction and replies with the number of the gold answer it names, or 0. Exact matches (case / punctuation) skip the
call. A prediction with a note ("X (...)", "X -> ...") that is not matched as a whole is judged again on X alone.
Per question: Hit = some prediction matches a gold answer; precision = matched predictions / predictions;
recall = gold answers matched / gold answers; F1 from those. The paper uses gpt-4o-mini (temperature 0).
  python llm_judge.py results/P2h_webqsp.jsonl [more runs ...] --url https://api.openai.com/v1 --model gpt-4o-mini
Runs are judged on the questions they share; verdicts are cached in --cache.
"""
import argparse, collections, json, os, re
from concurrent.futures import ThreadPoolExecutor

from qa import Client

JUDGE_SYS = ('You grade answers to a question over a knowledge graph. You get the question, the numbered reference '
             'answers and one predicted answer. The predicted answer is correct if it names the same entity, value or '
             'date as one reference answer: aliases, synonyms, abbreviations, other spellings and translations count '
             '("soccer" = "football", "USA" = "United States of America", "2001" = "2001 Major League Baseball Season" '
             'when the question asks for a year). A different entity, a broader or narrower category, or a sentence '
             'that does not commit to an answer is not correct. Reply with the number of the matching reference '
             'answer only, or 0 if none matches.')


def norm(s):
    return re.sub(r'[^a-z0-9]+', ' ', s.lower()).strip()


def _user(question, gold, pred):
    refs = '\n'.join(f'{k}. {g}' for k, g in enumerate(gold, 1))
    return {'role': 'user', 'content': f'Question: {question}\n\nReference answers:\n{refs}\n\nPredicted answer: {pred}'}


def judge_messages(question, gold, pred):
    return [{'role': 'system', 'content': JUDGE_SYS}, _user(question, gold, pred)]


def _verdict1(cl, question, gold, pred):
    n = norm(pred)
    for k, g in enumerate(gold):
        if norm(g) == n:
            return k
    if not n or len(pred) > 300:
        return None
    text, _ = cl.chat(judge_messages(question, gold, pred), 0.0, 0, 8)
    m = re.search(r'\d+', text)
    k = int(m.group()) if m else 0
    return k - 1 if 1 <= k <= len(gold) else None


def head(pred):
    """the answer before an appended note: 'film editor (paths: 7, 17, ...)' -> 'film editor'"""
    return re.split(r'\s[(\[]|\s->\s', pred, 1)[0].strip()


def verdict(cl, question, gold, pred):
    """index (0-based) of the gold answer pred names, or None"""
    k = _verdict1(cl, question, gold, pred)
    if k is None:
        h = head(pred)
        if h and h != pred.strip():
            k = _verdict1(cl, question, gold, h)
    return k


def score(answers, gold, V):
    """(hit, f1) from per-answer verdicts V[answer_lower]"""
    ans = list(dict.fromkeys(a.lower() for a in answers if a.strip()))
    if not ans or not gold:
        return 0.0, 0.0
    hits = [V.get(a) for a in ans]
    covered = {k for k in hits if k is not None}
    p, r = sum(k is not None for k in hits) / len(ans), len(covered) / len(gold)
    return float(bool(covered)), (2 * p * r / (p + r) if p + r else 0.0)


def main():
    ap = argparse.ArgumentParser(description='LLM-judge scoring of qa.py runs (see the module docstring).')
    ap.add_argument('runs', nargs='+', help='qa.py output jsonl files')
    ap.add_argument('--url', default='https://api.openai.com/v1'); ap.add_argument('--model', default='gpt-4o-mini')
    ap.add_argument('--key_env', default='OPENAI_API_KEY', help='environment variable holding the API key')
    ap.add_argument('--cache', default='results/judge_calls.jsonl')
    ap.add_argument('--workers', type=int, default=16); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    cl = Client(a.url, a.model, a.cache, max_tokens=8, key_env=a.key_env)
    R = {p: {json.loads(l)['id']: json.loads(l) for l in open(p)} for p in a.runs}
    ids = sorted(set.intersection(*[set(r) for r in R.values()]))[:a.limit or None]
    first = R[a.runs[0]]
    gold = {i: list({g.lower(): g for g in first[i]['gold']}.values()) for i in ids}
    jobs = sorted({(i, x.lower()) for i in ids for r in R.values() for x in r[i]['answers'] if x.strip()})
    print(f'{len(ids)} questions, {len(jobs)} distinct (question, answer) pairs', flush=True)
    V = collections.defaultdict(dict)
    with ThreadPoolExecutor(a.workers) as ex:
        for i, x, v in ex.map(lambda job: (*job, verdict(cl, first[job[0]]['question'], gold[job[0]], job[1])), jobs):
            V[i][x] = v
    print(f'{"run":40s} {"judge Hit":>9s} {"judge F1":>9s}')
    for p, r in R.items():
        s = [score(r[i]['answers'], gold[i], V[i]) for i in ids]
        print(f'{os.path.basename(p):40s} {100 * sum(h for h, _ in s) / len(ids):9.1f} {100 * sum(f for _, f in s) / len(ids):9.1f}')


if __name__ == '__main__':
    main()
