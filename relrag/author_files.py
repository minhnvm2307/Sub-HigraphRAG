"""Parse the REL-RAG authors' released retrieval outputs into {qid: [paths]} / {qid: ranked triples}.
Files: <dir>/sample_<i>.txt, a QA prompt whose question line is followed by one reasoning path per line:
   e0 -> r1 -> e1 [-> r2 -> e2 ...]
sample_<i> is matched to the test question id by the question text (fallback: position i in the test order).
The paper's REL-RAG retrieval rows use the K_80_M_120 outputs (test-set decoding with K = 80 topic triples, M = 120 paths):
  python author_files.py webqsp data/teacher_GPT4o_labels/webqsp-webqsp/K_80_M_120 data/teacher_GPT4o_labels/webqsp_K80_M120.pth
  python author_files.py cwq data/teacher_GPT4o_labels/cwq-cwq/K_80_M_120 data/teacher_GPT4o_labels/cwq_K80_M120.pth
The .pth ({qid: {'scored_triples': [(h, r, t)] in path order}}) is read by retrieve/eval.py and retrieve/paper_main_table.py."""
import glob, os, re, sys, pickle
import torch

ROOT = os.environ.get('SGRAG_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
ANS = {'webqsp': f'{ROOT}/reason/scored_triples/webqsp_240912_unidir_test.pth',
       'cwq': f'{ROOT}/reason/scored_triples/cwq_240907_unidir_test.pth'}
TEST_PKL = {'webqsp': f'{ROOT}/relrag/data/test.pkl', 'cwq': f'{ROOT}/relrag/data/cwq/test.pkl'}


def norm(q):
    return re.sub(r'[^a-z0-9]+', ' ', q.lower()).strip()


def parse(path):
    lines = open(path, encoding='utf-8').read().split('\n')
    question, paths, seen_header = None, [], False
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith('Answer the following question'):
            # next non-empty line is the question
            for nxt in lines[i + 1:]:
                if nxt.strip():
                    question = nxt.strip().rstrip('.').strip()
                    break
        if s.startswith('we have collected some reasoning paths'):
            seen_header = True
            continue
        if seen_header and ' -> ' in s:
            parts = [p.strip() for p in s.split(' -> ')]
            if len(parts) >= 3 and len(parts) % 2 == 1:
                paths.append(parts)
    return question, paths


def path_triples(parts):
    return [(parts[k], parts[k + 1], parts[k + 2]) for k in range(0, len(parts) - 2, 2)]


def load(dataset, folder):
    ref = torch.load(ANS[dataset], weights_only=False)
    order = [r['id'] for r in pickle.load(open(TEST_PKL[dataset], 'rb'))]
    by_text = {}
    for qid, v in ref.items():
        by_text.setdefault(norm(v['question']), []).append(qid)
    out, miss, pos_used = {}, 0, 0
    for f in glob.glob(f'{folder}/sample_*.txt'):
        i = int(re.search(r'sample_(\d+)', f).group(1))
        q, paths = parse(f)
        cands = by_text.get(norm(q or ''), [])
        if len(cands) == 1:
            qid = cands[0]
        elif i < len(order) and (not cands or order[i] in cands):
            qid, pos_used = order[i], pos_used + 1
        else:
            miss += 1
            continue
        out[qid] = paths
    print(f'[{folder.split("/")[-2]}] files {len(glob.glob(folder + "/sample_*.txt"))} matched {len(out)} '
          f'(by position {pos_used}, unmatched {miss})', file=sys.stderr)
    return out


def ranked_triples(paths):
    """prediction paths in file order -> ranked unique triples (a 2-hop path contributes both triples in order)"""
    seen, ranked = set(), []
    for p in paths:
        for t in path_triples(p):
            if t not in seen:
                seen.add(t)
                ranked.append(t)
    return ranked


if __name__ == '__main__':
    dataset, folder, out_path = sys.argv[1:4]
    paths = load(dataset, folder)
    torch.save({q: {'scored_triples': ranked_triples(p)} for q, p in paths.items()}, out_path)
    print(f'{len(paths)} questions -> {out_path}')
