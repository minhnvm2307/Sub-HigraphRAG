"""Question answering over retrieved triples with an LLM reader (paper Section "Question Answering" and Appendix C).

The reader sees the top-K triples of a retriever (K = 100) in one of three prompt formats, each in SubgraphRAG's
"sys_icl_dc" frame (system prompt + one in-context example + the question; the example is formatted like the test
context):
  T0   the triples "(head,relation,tail)" in retrieval order: the original SubgraphRAG prompt
  P2   reasoning paths from the question entity built from the same triples ("A -> rel -> B", mediator nodes folded,
       <= 3 hops, <= 40 paths, best first) + the candidate answers (path ends, <= 30) + an instruction to pick the
       relation chain the question asks for
  P2h  P2 + every top-K triple that no displayed path uses, as "Other facts" (the paper's QA setting)
Decoding as SubgraphRAG: temperature 0, seed 0, max_tokens 4000 (WebQSP) / 1024 (CWQ). A response without an "ans:" line,
or cut at max_tokens, gets one repair turn asking for the final "ans:" lines only.

The reader is any OpenAI-compatible chat endpoint, e.g. vLLM serving meta-llama/Llama-3.1-8B-Instruct:
  vllm serve meta-llama/Llama-3.1-8B-Instruct --dtype float16 --max-model-len 8192
  python qa.py run --dataset webqsp --retrieval ../retrieve/rbf/runs/<run>/pred_webqsp_base.pth --prompt P2h \
         --url http://localhost:8000/v1 --out results/P2h_webqsp.jsonl
  python qa.py score results/P2h_webqsp.jsonl
Test questions, topic entities and gold answers come from SubgraphRAG's released test files
(scored_triples/{webqsp_240912,cwq_240907}_unidir_test.pth). Every call is cached (<out>.calls.jsonl), so a run resumes.
"""
import argparse, collections, hashlib, json, os, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import requests, torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prompts
from qa_metrics import get_pred, score

REFERENCE = {'webqsp': f'{HERE}/scored_triples/webqsp_240912_unidir_test.pth',
             'cwq': f'{HERE}/scored_triples/cwq_240907_unidir_test.pth'}
K = 100
CVT = re.compile(r'^[mg]\.[0-9a-z_]+$')                        # Freebase mediator (CVT) node ids
ICL_TOPIC = ['Lou Seal']


def short(rel):
    return rel.split('.')[-1].replace('_', ' ')


# ------------------------------------------------------------------------------------------------ prompt formats
def ctx_triples(T):
    return 'Triplets:\n' + '\n'.join(f'({h},{r},{t})' for h, r, t in T)


def paths(T, topics, max_hops=3, max_paths=40):
    """simple paths from a topic over the context's triples (both directions); CVT nodes are folded: they can be passed
    through but never end a path; a path is ranked by its worst triple (best triples first)"""
    adj = collections.defaultdict(list)
    for k, (h, r, t) in enumerate(T):
        adj[h].append((t, short(r), k)); adj[t].append((h, short(r) + ' (of)', k))
    out, seen = [], set()
    for s in topics:
        if s not in adj:
            continue
        stack = [(s, [s], [], 0)]
        while stack:
            node, nodes, rels, worst = stack.pop()
            if len(rels) and not CVT.match(node):
                key = (tuple(n for n in nodes if not CVT.match(n)), tuple(rels))
                if key not in seen:
                    seen.add(key); out.append((worst, nodes, rels))
            if len(rels) >= max_hops:
                continue
            for v, r, k in adj[node]:
                if v not in nodes:
                    stack.append((v, nodes + [v], rels + [r], max(worst, k)))
    out.sort(key=lambda x: (x[0], len(x[2])))
    lines, ends = [], []
    for _, nodes, rels in out[:max_paths]:
        parts = [nodes[0]]
        for n, r in zip(nodes[1:], rels):
            parts.append(f'-> {r} ->'); parts.append('[...]' if CVT.match(n) else n)
        lines.append(' '.join(parts).replace('-> [...] ->', '->'))
        if nodes[-1] not in ends:
            ends.append(nodes[-1])
    return lines, ends


def ctx_paths(T, topics):
    lines, ends = paths(T, topics)
    s = 'Reasoning paths (from the question entity, most relevant first):\n' + '\n'.join(f'{i + 1}. {l}' for i, l in enumerate(lines))
    return s + '\n\nCandidate answers (path ends): ' + '; '.join(ends[:30])


P2_SYS = (prompts.icl_sys_prompt + ' The evidence is given as reasoning paths that start at the entity of the question.'
          ' First decide which chain of relations the question asks for, then answer with the entities at the end of the'
          ' paths that follow that chain and satisfy every condition of the question (time, type, role, location).'
          ' Several answers are allowed.')


def icl_triples():
    block = prompts.icl_user_prompt.split('Triplets:\n', 1)[1].split('\n\n\nQuestion:', 1)[0]
    return [tuple(l.strip()[1:-1].split(',', 2)) for l in block.strip().split('\n') if l.strip()]


def build(fmt, T, topics, question):
    c = ctx_triples(T) if fmt == 'T0' else ctx_paths(T, topics)
    q = question if question.endswith('?') else question + '?'
    return c + '\n\n\nQuestion:\n' + q


def base_messages(fmt, T, topics, question):
    """T0 or P2: system, in-context example (user + assistant), the question"""
    icl_q = prompts.icl_user_prompt.split('Question:\n', 1)[1]
    icl_answer = prompts.icl_ass_prompt.replace('the triplets', 'the paths') if fmt == 'P2' else prompts.icl_ass_prompt
    return [{'role': 'system', 'content': P2_SYS if fmt == 'P2' else prompts.icl_sys_prompt},
            {'role': 'user', 'content': build(fmt, icl_triples(), ICL_TOPIC, icl_q)},
            {'role': 'assistant', 'content': icl_answer},
            {'role': 'user', 'content': build(fmt, T, topics, question)}]


def path_triples(T, topics, max_hops=3):
    """the paths of paths() kept structured, to know which triples P2 shows: [(worst rank, nodes, [(relation, reverse)])]"""
    adj = collections.defaultdict(list)
    for k, (h, r, t) in enumerate(T):
        adj[h].append((t, r, False, k)); adj[t].append((h, r, True, k))
    out, seen = [], set()
    for s in topics:
        stack = [(s, [s], [], 0)]
        while stack:
            node, nodes, steps, worst = stack.pop()
            if steps and not CVT.match(node):
                key = (tuple(n for n in nodes if not CVT.match(n)), tuple(steps))
                if key not in seen:
                    seen.add(key); out.append((worst, nodes, steps))
            if len(steps) >= max_hops:
                continue
            for v, r, rev, k in adj[node]:
                if v not in nodes:
                    stack.append((v, nodes + [v], steps + [(r, rev)], max(worst, k)))
    out.sort(key=lambda x: (x[0], len(x[2])))
    return out


def p2h_messages(T, topics, question):
    """P2 + every top-K triple that no displayed path uses, as plain triplets (P2 shows <= 40 paths)"""
    msgs = base_messages('P2', T, topics, question)
    shown, used, seen = 0, set(), set()
    for _, nodes, steps in path_triples(T, topics):
        key = (tuple(n for n in nodes if not CVT.match(n)), tuple((short(r), rev) for r, rev in steps))
        if key in seen:
            continue
        seen.add(key); shown += 1
        for a, b, (r, rev) in zip(nodes, nodes[1:], steps):
            used.add((b, r, a) if rev else (a, r, b))
        if shown == 40:
            break
    rest = [t for t in T if t not in used]
    if rest:
        ctx, q = msgs[-1]['content'].split('\n\n\nQuestion:', 1)
        msgs[-1]['content'] = ctx + '\n\nOther facts:\n' + '\n'.join(f'({h},{r},{t})' for h, r, t in rest) + '\n\n\nQuestion:' + q
    return msgs


def messages(fmt, T, topics, question):
    return p2h_messages(T, topics, question) if fmt == 'P2h' else base_messages(fmt, T, topics, question)


# ----------------------------------------------------------------------------------------------------------- reader
LOOP_FIX = ('Your previous answer was cut off because it started repeating itself. Based on the evidence and your reasoning '
            'above, give only the final answers, one per line, each prefixed with "ans:".')
NO_ANS_FIX = ('Your previous answer did not end with any line prefixed "ans:". Based on the evidence and your reasoning '
              'above, give only the final answers, one per line, each prefixed with "ans:".')
MAX_CLEAN_CHARS = 6000


def broken(pred, finish):
    """no "ans:" line, a looping response, or cut at max_tokens"""
    return 'ans:' not in pred or len(pred) > MAX_CLEAN_CHARS or finish == 'length'


def cut_loop(text, min_len=20):
    """prefix of a looping response up to the first repeated sentence"""
    seen = set()
    for m in re.finditer(r'[^\n.]+(?:[\n.]|$)', text):
        key = ' '.join(m.group().split()).lower()
        if len(key) >= min_len:
            if key in seen:
                return text[:m.start()].rstrip()
            seen.add(key)
    return text


def answers_of(text):
    return [re.sub(r'^\s*ans:\s*', '', a).strip() for a in (get_pred(text) or []) if a.strip()]


class Client:
    """OpenAI-compatible chat endpoint with a jsonl call cache keyed by (messages, temperature, seed, max_tokens).
    The API key, if the endpoint needs one, is read from the environment variable named by key_env."""
    def __init__(self, url, model, cache_path, max_tokens=4000, key_env='OPENAI_API_KEY', stream=False):
        self.url = url.rstrip('/') + '/chat/completions'
        self.model, self.max_tokens, self.stream = model, max_tokens, stream
        self.key = os.environ.get(key_env, 'EMPTY')
        self.cache_path, self.cache, self.lock = cache_path, {}, threading.Lock()
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        if os.path.exists(cache_path):
            for line in open(cache_path):
                d = json.loads(line); self.cache[d['key']] = d

    def chat(self, msgs, temperature=0.0, seed=0, max_tokens=None):
        max_tokens = max_tokens or self.max_tokens
        key = hashlib.sha1(json.dumps([msgs, temperature, seed, max_tokens]).encode()).hexdigest()
        if key in self.cache:
            d = self.cache[key]; return d['content'], d['finish']
        body = {'model': self.model, 'messages': msgs, 'temperature': temperature, 'seed': seed, 'max_tokens': max_tokens}
        for attempt in range(6):
            try:
                content, finish = self._stream(body) if self.stream else self._post(body)
                break
            except (requests.RequestException, KeyError, ValueError):
                if attempt == 5:
                    raise
                time.sleep(5 * (attempt + 1))
        d = {'key': key, 'content': content, 'finish': finish}
        with self.lock:
            self.cache[key] = d
            with open(self.cache_path, 'a') as f:
                f.write(json.dumps(d) + '\n')
        return content, finish

    def _post(self, body):
        r = requests.post(self.url, json=body, timeout=600, headers={'Authorization': f'Bearer {self.key}'})
        r.raise_for_status(); j = r.json()
        return j['choices'][0]['message']['content'] or '', j['choices'][0].get('finish_reason')

    def _stream(self, body):
        """server-sent events; keeps long generations alive behind proxies that cut idle connections"""
        parts, finish = [], None
        with requests.post(self.url, json={**body, 'stream': True}, timeout=(30, 120), stream=True,
                           headers={'Authorization': f'Bearer {self.key}'}) as r:
            r.raise_for_status()
            for line in r.iter_lines(decode_unicode=True):
                if not line or not line.startswith('data:'):
                    continue
                data = line[5:].strip()
                if data == '[DONE]':
                    break
                for ch in json.loads(data).get('choices') or []:
                    parts.append((ch.get('delta') or {}).get('content') or '')
                    finish = ch.get('finish_reason') or finish
        if finish is None:
            raise ValueError('stream ended without finish_reason')
        return ''.join(parts), finish

    def generate(self, msgs):
        """one greedy generation + one repair turn when the response is broken"""
        pred, finish = self.chat(msgs)
        if broken(pred, finish):
            shown = cut_loop(pred) if finish == 'length' else pred
            tail, _ = self.chat(msgs + [{'role': 'assistant', 'content': shown},
                                        {'role': 'user', 'content': LOOP_FIX if finish == 'length' else NO_ANS_FIX}],
                                0.0, 0, 256)
            pred = shown + '\n\n' + tail
        return pred


# ------------------------------------------------------------------------------------------------------------- runs
def load_questions(dataset, retrieval, k=K):
    """{id: {'question', 'topics', 'gold', 'T': top-k triples}} for the test questions with a gold answer"""
    ref = torch.load(REFERENCE[dataset], weights_only=False)
    pred = torch.load(retrieval, weights_only=False)
    return {i: {'question': r['question'], 'topics': r['q_entity'], 'gold': r.get('a_entity', []),
                'T': [tuple(t[:3]) for t in pred[i]['scored_triples'][:k]]}
            for i, r in ref.items() if i in pred and r.get('a_entity')}


def run(a):
    questions = load_questions(a.dataset, a.retrieval, a.k)
    done = {json.loads(l)['id'] for l in open(a.out)} if os.path.exists(a.out) else set()
    client = Client(a.url, a.model, a.out + '.calls.jsonl', a.max_tokens, a.key_env, a.stream)
    lock = threading.Lock()

    def one(i):
        c = questions[i]
        pred = client.generate(messages(a.prompt, c['T'], c['topics'], c['question']))
        answers = answers_of(pred)
        hit, f1 = score(pred, answers, c['gold'], c['question'])
        row = {'id': i, 'question': c['question'], 'gold': c['gold'], 'prediction': pred, 'answers': answers,
               'hit': hit, 'f1': f1}
        with lock, open(a.out, 'a') as f:
            f.write(json.dumps(row) + '\n')
    todo = [i for i in sorted(questions) if i not in done][:a.limit or None]
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))
    report(a.out)


def report(path):
    rows = [json.loads(l) for l in open(path)]
    n = len(rows)
    print(f'{path}: n={n}  Hit {100 * sum(r["hit"] for r in rows) / n:.1f}  Macro-F1 {100 * sum(r["f1"] for r in rows) / n:.1f}')


def main():
    ap = argparse.ArgumentParser(description='LLM reader over retrieved triples (see the module docstring).')
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--dataset', required=True, choices=list(REFERENCE))
    r.add_argument('--retrieval', required=True, help='retrieval file {id: {"scored_triples": [(h, r, t, score)]}}')
    r.add_argument('--prompt', default='P2h', choices=['T0', 'P2', 'P2h'])
    r.add_argument('--k', type=int, default=K, help='triples given to the reader')
    r.add_argument('--url', default=os.environ.get('VLLM_URL', 'http://localhost:8000/v1'))
    r.add_argument('--model', default=os.environ.get('VLLM_MODEL', 'meta-llama/Llama-3.1-8B-Instruct'))
    r.add_argument('--key_env', default='OPENAI_API_KEY', help='environment variable holding the API key, if any')
    r.add_argument('--max_tokens', type=int, default=4000, help='4000 for WebQSP, 1024 for CWQ in the paper')
    r.add_argument('--stream', action='store_true', help='stream responses (long generations behind a proxy)')
    r.add_argument('--workers', type=int, default=16)
    r.add_argument('--limit', type=int, default=0, help='first N questions only')
    r.add_argument('--out', required=True, help='output jsonl, one row per question (resumable)')
    s = sub.add_parser('score')
    s.add_argument('files', nargs='+')
    a = ap.parse_args()
    if a.cmd == 'run':
        run(a)
    else:
        for p in a.files:
            report(p)


if __name__ == '__main__':
    main()
