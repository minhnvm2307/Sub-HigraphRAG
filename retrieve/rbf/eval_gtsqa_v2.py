"""Score a GTSQA-trained RBF checkpoint of rbf-train-v2.ipynb (step + stop factors, fine-tuned BGE-M3 prior) on the local
GTSQA test set (data_ext/gtsqa, 1,622 questions), with the notebook's preprocessing: relation names without the Wikidata
id suffix, token overlap on those names, BGE-M3 + LoRA (adapter_v1) cosine as rel_prior.
  python eval_gtsqa_v2.py <checkpoint> <run name>   -> runs/<run name>/pred_gtsqa_base.pth (top 200)"""
import os, re, sys, json, pickle
import numpy as np, torch, torch.nn.functional as F
from train_retriever import build_scorer, load_split, to_device, ROOT

ckpt, run = sys.argv[1], sys.argv[2]
clean = lambda s: re.sub(r'\s*\(([^()]*)\)\s*$', '', s).strip()
recs, emb = load_split('gtsqa', 'test')
for r in recs:
    r['relation_list'] = [clean(x) for x in r['relation_list']]
    r.pop('lex', None)

# fine-tuned BGE-M3 prior (same encoder and pooling as relscore_bge.py / the notebook)
from transformers import AutoModel, AutoTokenizer
from peft import PeftModel
tok = AutoTokenizer.from_pretrained('BAAI/bge-m3')
bge = PeftModel.from_pretrained(AutoModel.from_pretrained('BAAI/bge-m3', torch_dtype=torch.float16).cuda(),
                                f'{ROOT}/rbf/data/bge/adapter_v1/final').eval()
@torch.no_grad()
def enc(texts, n):
    out = []
    for i in range(0, len(texts), 128):
        b = tok(texts[i:i + 128], max_length=n, truncation=True, padding=True, return_tensors='pt').to('cuda')
        out.append(F.normalize(bge(**b).last_hidden_state[:, 0].float(), dim=-1).cpu())
    return torch.cat(out)
rels = sorted({x for r in recs for x in r['relation_list']}); rid = {x: i for i, x in enumerate(rels)}
R = enc([x.replace('.', ' ').replace('_', ' ') for x in rels], 48); Q = enc([r['question'] for r in recs], 96)
for k, r in enumerate(recs):
    s = (R[[rid[x] for x in r['relation_list']]] @ Q[k]).numpy().astype(np.float32)
    r['rel_prior'] = np.stack([s, s - s.max()], 1).astype(np.float32)
del bge; torch.cuda.empty_cache()

model = build_scorer({'feat': 'rbfonly', 'rel_prior': 'bge', 'stop': True})
sd = torch.load(ckpt, map_location='cuda:0', weights_only=False)
model.load_state_dict(sd['model'] if 'model' in sd else sd); model.cuda().eval(); model.rbf.mm = True
out = {}
with torch.no_grad():
    for r in recs:
        s = model(to_device(r, emb, 'cuda:0'))
        top = torch.topk(s, min(200, len(s))).indices.tolist(); s = s.cpu()
        n, rl = r['entity_names'], r['relation_list']
        out[r['id']] = {'question': r['question'], 'q_entity': [n[i] for i in r['q_ent']], 'a_entity_in_graph': [n[i] for i in r['a_ent']],
                        'scored_triples': [(n[r['h'][i]], rl[r['r'][i]], n[r['t'][i]], float(s[i])) for i in top]}
os.makedirs(f'runs/{run}', exist_ok=True); torch.save(out, f'runs/{run}/pred_gtsqa_base.pth')
raw = pickle.load(open(f'{ROOT}/../data_ext/gtsqa/test.pkl', 'rb'))
for k in (50, 100, 200):
    a = []; g = []
    for rec in raw:
        top = out[rec['id']]['scored_triples'][:k]; ents = {t[0] for t in top} | {t[2] for t in top}
        A = {rec['names'][i] for i in rec['a_ent']}; a.append(len(A & ents) / len(A))
        got = {(t[0], t[1], t[2]) for t in top}
        gold = {(x[0], clean(x[1]), x[2]) for x in rec['gold']}
        g.append(sum(x in got or (x[2], x[1], x[0]) in got for x in gold) / len(gold))
    print(f'@{k}: ansR {100 * np.mean(a):.1f}  GT-R {100 * np.mean(g):.1f}  ({len(raw)} questions)')
