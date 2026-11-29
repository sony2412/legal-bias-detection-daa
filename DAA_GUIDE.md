# DAA Upgrade — Guide

## 1. Install (5 minutes)

1. **Back up** your project (or commit to git first).
2. Copy these into your project root. Three files overwrite yours: `main.py`, `app.py`, `model_training.py`.

   | New / changed | What it is |
   |---|---|
   | `daa/` | the 7 hand-written algorithm modules |
   | `daa_analysis.py` | connects the algorithms to your NLI pipeline |
   | `main.py`, `app.py` | your files with small marked `# NEW` additions |
   | `model_training.py` | fixed: de-duplicates copies, splits by document |
   | `make_gold_sheet.py`, `evaluate_gold.py` | human-label evaluation |
   | `tests/`, `benchmarks/` | 19 unit tests, empirical complexity study |

3. `pip install -r requirements.txt` then `pip install scikit-learn joblib matplotlib pytest`
4. Check it: `python -m pytest -q`  (expect 19 passed)
5. Run: `python main.py some_judgment.pdf` (CLI prints a "DAA INSIGHTS" block) or `streamlit run app.py`.
6. Benchmarks: `python benchmarks/benchmark.py` (plots go to `benchmarks/results/`).

`main.py` changes (6 insertions, all marked `# NEW`): one import, a `claim_links` dict filled right after
`nli.verify(...)`, one call to `analyze_with_daa(...)` before the DataFrame is built, and two lines to
attach/print the report.

## 2. Where each DAA concept lives

| Concept | File → function | Used in the pipeline for | Time complexity |
|---|---|---|---|
| Searching | `searching.py` → `AhoCorasick`, `scan_document` | one pass over the document finds every lexicon cue (certainty, emotive words, reasoning phrases) | build O(M), search O(n+z) |
| Binary search | `searching.py` → `scan_document` (bisect) | maps each match position to its sentence | O(log S) per match |
| Sorting | `sorting.py` → `merge_sort`, `top_k` | full risk ranking; top-n risky sentences with a heap | O(n log n); O(n log k) |
| Divide & conquer | `divide_conquer.py` → `max_risk_window` | finds the passage where risk is most concentrated | T(n)=2T(n/2)+Θ(n) → Θ(n log n) |
| Dynamic programming | `dp.py` → `knapsack_01` | reviewer plan: best set of risky sentences within a word budget | O(nW) |
| DP (strings) | `dp.py` → `lcs_similarity`, `edit_distance` | "echo support": evidence that just repeats the claim | O(nm) |
| Greedy | `greedy.py` → `greedy_set_cover` | fewest mitigation steps covering all detected bias types | O(\|U\|·\|S\|), ln n-approx. |
| Greedy | `greedy.py` → `fractional_knapsack` | upper bound to compare with the DP answer | O(n log n) |
| Greedy | `greedy.py` → `mmr_select` | *optional*: diverse evidence selection (see §5) | O(k·n) |
| Graphs: BFS | `graph.py` → `bfs` | how far a risky evidence sentence propagates to later conclusions | O(V+E) |
| Graphs: DFS | `graph.py` → `dfs`, `find_cycle` | cycle detection (circular reasoning) | O(V+E) |
| SCC | `graph.py` → `strongly_connected_components` | clusters of mutually-supporting sentences | O(V+E) |
| Topological sort | `graph.py` → `topological_sort` | evidence-before-conclusion ordering; leftover nodes lie on/after cycles | O(V+E) |
| Network flow | `flow.py` → `FlowNetwork.max_flow` | Ford-Fulkerson (`"dfs"`) and Edmonds-Karp (`"bfs"`) | O(E·f); O(VE²) |
| Bipartite matching | `flow.py` → `capacitated_matching` | can every claim get its own evidence if one sentence may back ≤ 2 claims? | via max-flow |

**Graph semantics.** Edge `u → v` means "u supports v", added when the NLI verifier returns *entailment*.
Contradictions are stored separately. Your old graph (undirected, similarity > 0.7) cannot be topologically
sorted or searched for cycles, which is why it is replaced.

## 3. Recurrences to put in your report

* Merge sort: T(n) = 2T(n/2) + Θ(n). Master theorem, a=2, b=2, f(n)=Θ(n)=Θ(n^log₂2) → case 2 → **Θ(n log n)**.
* D&C max-window: same recurrence (two halves + a linear crossing scan) → **Θ(n log n)**. Kadane's DP gives O(n).
* Binary search over sentence offsets: T(n) = T(n/2) + Θ(1) → **Θ(log n)**.
* Aho-Corasick: no recurrence; amortized argument — the failure pointer moves back at most as far as it moved forward → **O(n+z)**.
* Edmonds-Karp: ≤ VE augmentations, each a BFS of O(E) → **O(VE²)**. Ford-Fulkerson: ≤ f augmentations → **O(E·f)**.
* Knapsack: n·W table cells, O(1) each → **O(nW)**, *pseudo*-polynomial (W is a number, not an input length).

Whole-pipeline hotspots to discuss (n sentences, c claims, k = top-k): zero-shot classification = 4 NLI passes per
sentence (≈4n forward passes); retrieval O(c·n·d); NLI c·k pairs; your original `build_document_graph` O(n²).

## 4. What the benchmarks showed (my machine — rerun on yours)

* **Aho-Corasick vs naive search:** with 60 patterns the naive version was *faster* (Python's `str.find` is C code).
  The crossover appeared near ~200 patterns; at 3,200 patterns naive took ≈420 ms while Aho-Corasick stayed ≈23 ms.
  Report both honestly — the claim is "cost does not grow with the number of patterns", not "always faster".
* **Sorting:** insertion sort 213 ms vs our merge sort 8 ms at n=4000 (built-in `sorted` is faster still, as expected).
* **Max-window:** brute force 182 ms vs D&C 4.9 ms vs Kadane 0.16 ms at n=3200.
* **Max-flow:** on unit-capacity bipartite graphs the DFS version beat BFS; `networkx` was fastest at 400 claims.

## 5. Optional extension (untested here): diverse evidence with MMR

In `evidence_retriever.retrieve_with_precomputed`, fetch `3*top_k` candidates, then call
`mmr_select(relevance=[scores], sim=lambda i, j: float(cos_sim(emb[idx_i], emb[idx_j])), k=top_k)`.

## 6. Honest limitations (say these in your viva before they ask)

* I tested the pipeline wiring with **stand-in models** (no Hugging Face access here). The 19 unit tests and the
  benchmarks ran on the real algorithm code; the real transformer run on your machine is the first end-to-end test.
  `app.py` was compile-checked only.
* "Circular clusters" include **mutual paraphrases** (two near-identical sentences supporting each other), so
  treat size-2 clusters as "repetition", larger ones as stronger circular-reasoning evidence.
* `Combined_Risk = 0.7·NLI risk + 0.3·lexicon signal`. The 0.3 is a tunable guess; tune it on your gold labels.
* The RandomForest reaches ~99.9% even after de-duplication and a document-level split, because its labels are
  produced by a formula over the same features. That measures "relearned the formula", not bias detection.
  Use `evaluate_gold.py` on human labels instead. De-duplication also showed 3,958 of your 12,835 rows (31%) were
  copies, leaving **15 distinct judgments**, not 22.
* Your data are **court judgments**, not forensic examiners' reports. Either retitle the project ("…in Legal
  Judgments") or add a few synthetic forensic reports; the tool flags *risk indicators for human review*.

## 7. Checklist before you submit

- [ ] `python -m pytest -q` passes; commit with a clear message per module
- [ ] Remove `.venv` from the repo; add it to `.gitignore`; add the extra packages to `requirements.txt`
- [ ] README: architecture diagram + the §2 table (concept → file → function)
- [ ] Label `gold_sheet.csv` (300 rows), ideally with a second person; report precision/recall/F1 and agreement
- [ ] Report: recurrences (§3), benchmark plots (§4), limitations (§6)
- [ ] Be able to explain each algorithm on a whiteboard — you are expected to know the code, not just have it

## 8. Likely viva questions

1. *Why Aho-Corasick if `str.find` was faster in your test?* Its cost is independent of pattern count; the lexicon can grow.
2. *Why BFS for Edmonds-Karp?* Shortest augmenting paths bound the number of augmentations to O(VE).
3. *Is your knapsack polynomial?* Pseudo-polynomial: O(nW) depends on the numeric value W.
4. *Why can't greedy solve 0/1 knapsack?* Greedy by ratio can waste capacity; it is optimal only for the fractional version, so it serves as an upper bound.
5. *What does a topological-sort leftover mean?* Nodes on or downstream of a cycle — no valid evidence-before-conclusion order exists.
6. *How do you know the tool detects bias?* Evaluate against human labels (`evaluate_gold.py`); the heuristic labels alone prove nothing.
