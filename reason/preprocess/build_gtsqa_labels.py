"""Create reference label file (scored_triples/gtsqa_test.pth) for GTSQA reasoning.
Extracts questions, entities, gold answers (a_entity), and hop counts from data_ext/gtsqa/test.pkl,
and optionally integrates scored triples from retrieve/exp_qrdde/runs/.../pred_gtsqa_base.pth.
"""
import os
import pickle
import torch
from pathlib import Path
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent.parent
GTSQA_PKL = ROOT / "data_ext" / "gtsqa" / "test.pkl"
OUT_PTH = ROOT / "reason" / "scored_triples" / "gtsqa_test.pth"
PRED_PTH = ROOT / "retrieve" / "exp_qrdde" / "runs" / "gtsqa_rbf_stop_sparql" / "pred_gtsqa_base.pth"


def build_gtsqa_labels():
    print(f"Loading {GTSQA_PKL}...")
    with open(GTSQA_PKL, "rb") as f:
        records = pickle.load(f)

    pred_data = {}
    if PRED_PTH.exists():
        print(f"Loading pre-computed retrieval from {PRED_PTH}...")
        pred_data = torch.load(PRED_PTH, weights_only=False)

    labels = {}
    print(f"Processing {len(records)} test questions...")
    for rec in tqdm(records):
        qid = str(rec["id"])
        names = rec["names"]
        q_entity = [names[i] for i in rec["q_ent"]]
        a_entity = [names[i] for i in rec["a_ent"]]

        # Verify answer entities present in graph (for subset evaluation)
        graph_nodes = set(rec["h"]) | set(rec["t"])
        a_in_graph = [names[i] for i in rec["a_ent"] if i in graph_nodes]

        triples = pred_data.get(qid, {}).get("scored_triples", [])

        labels[qid] = {
            "question": rec["question"],
            "q_entity": q_entity,
            "q_entity_in_graph": q_entity,
            "a_entity": a_entity,
            "a_entity_in_graph": a_in_graph,
            "max_path_length": rec.get("n_hops", 1),
            "scored_triples": triples,
        }

    OUT_PTH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(labels, OUT_PTH)
    print(f"Successfully saved {len(labels)} questions to {OUT_PTH}")


if __name__ == "__main__":
    build_gtsqa_labels()
