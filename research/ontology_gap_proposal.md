# Research gap proposal: ontology generation from competency questions (post-ACL 2027 target)

Status: 12 Dec 2026. arXiv could not be reached from this session (network block), so the paper-level facts below come from search snippets and from the code repositories cloned and read directly. Anything marked **[unverified]** still needs checking against the PDF.

## 1. Venue timing (what "after ACL" means)

| Venue | Deadline | Status |
|---|---|---|
| ACL 2027 | ARR January cycle, **4 Jan 2027**; commitment 15 Mar; conference 20–22 Aug, Kyoto | Confirmed on 2027.aclweb.org |
| ESWC 2027 | Abstract 10 Dec 2026, paper 17 Dec 2026 | Confirmed (EasyChair CFP); the abstract deadline has passed |
| **ISWC 2027** | Probably early May 2027 (2026: abstract 2 May, paper 7 May) | **Not announced.** This date is inferred from the 2026 call |
| **EMNLP 2027** | ARR about late May to mid-June 2027 | **Not announced.** Aggregator estimates only |

Recommendation: plan for **ISWC 2027 Research Track** as the primary venue, with **EMNLP 2027 (ARR)** as the alternate. The 12-week plan (Dec–Feb) finishes about 2.5 months before either deadline. That leaves time for a full set of ablations and a human study.

## 2. Bibliography verification (the items that matter)

| Item | What was verified | Corrections to the handoff |
|---|---|---|
| CQ4OE (arXiv 2609.26029; Li, Wang, Garijo, Poveda-Villalón) | Repo cloned. Apache-2.0. Zenodo DOI 10.5281/zenodo.20080309. Last commit 1 Dec 2026 | CQ2Term has **99** CQs (awo 7, odrl 19, swo 26, vgo 22, water 20, wine 5). CQ2Onto has **117** CQ files in the repo, not the 118 previously reported (awo 7, odrl 18, swo 35, vgo 31, water 21, wine 5). **There is no train/test split**: it is evaluation-only, with one gold ontology per domain |
| AutoOntic (arXiv 2611.15467; Chepurova, Bulatov, Burtsev, Kuratov) | Repo cloned. The paper source is an **ACL-format** LaTeX file, so this is likely a competing ACL 2027 submission. **No LICENSE file** | Evaluation uses Text2KGBench and MINE (73.93% retrieval accuracy in the abstract source). Its Limitations section says reference-based scoring misses valid extractions that the reference schema does not cover |
| BURR (PACMMOD 3(6), DOI 10.1145/3769770, SIGMOD 2026) | Repo cloned. **No LICENSE file** | The README says **46** scenarios, but search snippets say 54. Check the paper. Rule-based systems beat the LLM-based ones |
| Extended NeOn-GPT (DOI 10.1177/22104968261453138) | KIT and Southampton records | Published in the **Semantic Web journal, Vol 17(4), 2026**. Its loop is a HermiT repair loop with up to 25 iterations. Domains: Wine, Cheminformatics, Environmental Microbiology, Sewer Networks. Code: github.com/NadeenAhmad/neon-gpt-extended |
| OntoLearner (arXiv 2607.01977) | arXiv abstract and PyPI | MIT license. 180 ontologies across 22 domains. Splits for term typing, taxonomy and non-taxonomic relations. This is a **component-level** task and is not comparable to CQ4OE |
| OntoEKG (arXiv 2602.01276) | arXiv metadata | The title is "LLM-Driven Ontology Construction for Enterprise Knowledge Graphs" (Oyewale and Soru). Venue: ICSC 2026. It builds its own dataset and calls for a benchmark |
| Neuro-symbolic refinement (github muratsari/neurosymbolic-ontology-refinement) | README read | HermiT-gated repair that accepts a revision only if it lowers the error count. Stores CQ-pass counts. 3 domains × 30 paired runs per model. **Venue [unverified]** |
| Multi-agent onto-gen (arXiv 2604.23090) | Search snippet only | Adds synthetic ABox data for executable SPARQL CQ tests. Finds that "structural quality and executable queryability remain only partially aligned" **[unverified: read the PDF]** |

## 3. What the field already covers

- **Generate, then reason, then repair loops are already published**: Extended NeOn-GPT, the HermiT-gated refinement work, and a Frontiers 2026 legal-ontology paper. A paper whose contribution is "add reasoner feedback" **is not novel**. The original working title from the handoff ("Constraint-Guided Ontology Induction …") is at risk.
- **Local, incremental hierarchy placement** is AutoOntic's contribution, and it is probably an ACL 2027 paper. Global hierarchy coherence through local LLM decisions is taken.

## 4. The gap: reference-matching metrics versus whether the ontology actually answers its CQs

The evidence comes from inspecting the repos:

1. **CQ4OE scores CQ2Onto by aligning against one gold ontology.** It uses lexical, embedding and Levenshtein matching with thresholds of 0.6 for classes and 0.7 for properties, over five targets: Class, Property, Triple, TBox Axioms and Hierarchy Closure. HermiT is used only to compute the hierarchy closure. The CQ4OE annotation guideline also **removes ABox-targeting CQs**, so **no CQ is ever executed** against the generated ontology.
2. AutoOntic's own Limitations section concedes that reference-based scoring penalises valid modelling choices that the reference does not contain.
3. 2604.23090 reports that structural quality and executable queryability are only partly aligned. This needs to be verified.
4. CQ4OE domains are tiny: Wine has 5 CQs and AWO has 7. Per-domain scores therefore have very wide confidence intervals, and nobody reports them.

**Research question.** Do reference-alignment scores rank ontology-generation systems the same way as (a) executable CQ answerability and (b) expert judgement? If they don't, can a modelling-invariant, executable evaluation, and a generator optimised for it, do better?

Working title: *Beyond Gold Matching: Executable, Modelling-Invariant Evaluation and Test-Driven Generation of Ontologies from Competency Questions*

### Contributions (two parts, so the paper does not depend on one bet)

1. **CQ4OE-X, an executable extension of CQ4OE (released under Apache-2.0, as the original allows).** For every CQ2Onto CQ, add:
   - a gold SPARQL query over the gold sub-ontology;
   - a small fixture ABox, plus negative ("falsification") ASK tests;
   - a protocol that rewrites the query **through the alignment**, so a generated ontology that models the same thing differently (for example, a reified relation versus a direct property) can still pass.

   The core technical problem is this modelling-invariant test, not the dataset.
2. **A meta-evaluation.** Compute Kendall τ and pairwise ranking agreement between the CQ4OE metrics, executable pass rate and expert ratings. Do this across the published CQ4OE prediction sets, which already sit in the repo for 9 open models × 3 modes (normal, cqbycq, agent). Most of the measurement needs **no new generation runs**, which keeps it cheap and quick to start.
3. **A method: CQ test-driven generation.** Use the executable tests as a verifier: generate candidate fragments for each CQ, select and merge them under OWL consistency (HermiT), then run the CQ tests. This is the same loop as the handoff's "constraint-guided selection" idea, but the signal now has a measurable target. Compare under matched token budgets with direct prompting, CQ-by-CQ prompting, the CQ4OE agentic baseline, and an Extended-NeOn-GPT-style repair loop.

Why the user's background fits: SPARQL and KGQA execution and retrieval evaluation (SubgraphRAG, RBF) carry over directly. Optionally, ontology-aware retrieval of reusable fragments can serve as one ablation arm. Keep RBF out of the main claim unless an error analysis shows that retrieval is the bottleneck.

**Falsifiable outcome.** If reference metrics and executable scores agree (τ > 0.8), contribution 2 becomes a negative result. Contributions 1 and 3 still stand. If they disagree, that disagreement is the headline finding.

## 5. Seven-day reproduction plan

| Day | Task | Exit check |
|---|---|---|
| 1 | Set up the CQ4OE environment: Python 3.10, Java for HermiT, Ollama with `embeddinggemma`. Re-score the shipped `CQ2Onto/01_predictions` for one model and one domain | The scores match the shipped `04_summary` reports |
| 2 | Re-score all shipped predictions (9 models × 3 modes × 6 domains). Add bootstrap CIs per domain | A table with CIs. Note how wide Wine and AWO are |
| 3 | Run consistency checks: HermiT consistency and the count of unsatisfiable classes for every shipped prediction | A per-system consistency rate, which CQ4OE does not report |
| 4 | Hand-write gold SPARQL, a fixture ABox and negative tests for **AWO (7 CQs) and Wine (5 CQs)** | 12 executable CQ tests that pass on the gold ontology |
| 5 | Build the alignment-mediated query rewriting, using CQ4OE's `class/property_best_matching.csv` outputs, then run the tests on the shipped predictions | An executable pass rate per system |
| 6 | Compute rank correlation between CQ4OE metrics and pass rate on these 2 domains. Sample 10 disagreements for qualitative analysis | τ and a failure taxonomy (aligned but unanswerable, unaligned but answerable, inconsistent) |
| 7 | Decision memo | Go or no-go (gate below) |

**Gate (end of week 1):** continue if τ is under about 0.7, or if at least 20% of the sampled cases are clear "matched but unanswerable" or "unmatched but answerable" cases. Otherwise, switch to the fallback: a narrow axiom-level task (domain/range and disjointness) on CQ4OE, or BURR schema-to-ontology mapping. Read BURR's license first, because the repo has no LICENSE file.

## 6. Risks and open checks

- arXiv was blocked here. The CQ4OE, AutoOntic and 2604.23090 PDFs still need to be read for their exact numbers and for any overlap with this proposal. **In particular, check whether the CQ4OE paper already reports any executable CQ evaluation.**
- Prior work exists: Bench4KE (2505.24554, CQ generation), VSPO (2511.07991) and CQGen-MAS already run SPARQL CQ validation. The claimed novelty is the *modelling-invariant* test and the *meta-evaluation of benchmark validity*, not running SPARQL in itself.
- Scale: there are 117 CQs. Fixture ABoxes for all six domains are roughly 2–3 weeks of annotation work. Plan for a second annotator to measure agreement.
- Contamination: all six source ontologies are public and older than the models' training data. Report this, and consider adding one ontology released after the models' training cutoff.
- AutoOntic, OntoEKG and the HermiT-repair work are concurrent. Cite them and position against them; do not claim the repair loop is new.
