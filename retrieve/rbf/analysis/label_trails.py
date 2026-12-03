"""Appendix C (labels), v1 vs v2: can RBF tell the trail of the gold chain that ends at an answer from a trail with the SAME chain that
ends at another entity? On test questions whose v2 label has such 'other' trails ('neg' triples), compare
best score on answer trails (v2 'chain') vs best score on other trails ('neg'), split by number of topic entities.
  python analysis/label_trails.py cwq cwq_rbfnb_sparql_s42 cwq_rbfnb_sparql2_s42 abl_bce_stop_scratch_cwq cwq_dde dde_v2_cwq   (CPU)"""
import json, pickle, sys, collections
import numpy as np, torch
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from train_retriever import ROOT, attach_bge_prior, build_scorer, load_split, to_device

ds, runs = sys.argv[1], sys.argv[2:]
lab = pickle.load(open(f'{ROOT}/rbf/data/{ds}/sparqlv2_test.pkl', 'rb'))
for run in runs:
    rd = f'{ROOT}/rbf/runs/{run}'
    a = json.load(open(f'{rd}/result.json'))['args']
    m = build_scorer(a); m.load_state_dict(torch.load(f'{rd}/best.pt', map_location='cpu')); m.eval()
    if hasattr(m, 'rbf'):
        m.rbf.mm = True
    recs, emb = load_split(ds, 'test'); attach_bge_prior(recs, ds, 'test', a.get('rel_prior', 'none'))
    st = collections.defaultdict(lambda: collections.Counter()); oth_in100 = collections.defaultdict(list)
    with torch.no_grad():
        for rec in recs:
            L = lab.get(rec['id'])
            if not L or not L['neg'] or not L['chain']:
                continue
            seeds = len(set(rec['q_ent'])); g = 'one seed' if seeds == 1 else 'several seeds'
            s = m(to_device(rec, emb, 'cpu', anchors=tuple(sorted(set(rec['q_ent']))))).numpy()
            sa, so = s[L['chain']].max(), s[L['neg']].max()
            k = 'tie' if abs(sa - so) < 1e-4 else ('answer ahead' if sa > so else 'other ahead')
            st[g][k] += 1; st['all'][k] += 1
            top = set(np.argsort(-s)[:100].tolist())
            frac = np.mean([i in top for i in L['neg']])
            oth_in100[g].append(frac); oth_in100['all'].append(frac)
    print(f'== {run} ({a.get("label_src")}, stop={a.get("stop", a.get("rbf_stop"))}) on {ds}')
    for g in ('one seed', 'several seeds', 'all'):
        c = st[g]; n = sum(c.values())
        print(f'  {g:14s} n={n:5d}  ' + '  '.join(f'{k} {100*c[k]/n:5.1f}%' for k in ('answer ahead', 'tie', 'other ahead'))
              + f'  | other-trail triples in top100 {100*np.mean(oth_in100[g]):5.1f}%')
