

## 1. Introduction

A trained network is a *function*; sometimes we want it to also be a *lookup table*: store a rare fact exactly, edit it later, abstain when it
does not know. A table is simple to state (`x → value of the nearest stored key`) but raises design questions:

1. **Interpolate or look up?** Interpolating between neighbours generalises smoothly and passes gradients; a discrete lookup memorises exactly but cuts the gradient.
2. **How many entries?** The right number is unknown. Entries should be added where the table is wrong and removed where they are redundant.
3. **What happens inside a network?** The layer before the table keeps changing, so stored keys go stale; the layer after it keeps changing, so stored values go stale.
4. **When should the table speak?** On rule-like inputs the table is a poor model. A confidence score lets it abstain so a parallel network answers.

The repo builds these up step by step (sections 3–5): first stand-alone 1-D tables, then one `MemoryLayer` module with several readouts and layouts, then four tasks that test it against plain networks and memory baselines.

## 2. Repository layout

```
README.md
memlayers.py            the mapping-table modules (PyTorch, standalone):  AdaptiveInterp1D, PrototypeTable, MemoryLayer, route, calibrate_tau
models.py               architectures: PlainMLP, MemoryNet (series / parallel), GatedMemoryNet, KnnLM baseline
common.py               datasets, training loop, metrics, logging
tasks/                  the main tasks, one script each
  t1_digits_classification.py
  t2_digits_class_incremental.py
  t3_rule_plus_exceptions.py
  t4_fact_stream_with_edits.py
tests/test_memlayers.py unit tests
results/                outputs of the PyTorch runs (written by the scripts)
results/legacy/         raw outputs and figures of the original NumPy runs (the † numbers)
legacy_numpy/           the original NumPy implementation
requirements.txt
```

## 4. Mapping table designs

### 4.1 Overview

| version | class (`memlayers.py`) | readout | gradient to the layer before it | size | where used |
|---|---|---|---|---|---|
| v1 interpolating 1-D | `AdaptiveInterp1D` | linear interpolation of 2 knots | yes (through the interpolation weights) | grows / shrinks | L1 |
| v2 discrete, d-dim | `PrototypeTable` | nearest key | none | grows / shrinks (two rule sets) | L2 |
| v3 layer, series | `MemoryLayer` | `hard` / `soft` / `ste` | none / full / straight-through | grows / shrinks | T1, T2, T4 |
| v4 layer, parallel | `MemoryLayer` + dense path | `soft` | full | grows after a warm-up | T3 |
| v5 layer, gated | `MemoryLayer` (hard) + `route` | nearest key + **confidence** | none needed (the dense net trains separately) | grows on error | T3 |

### 4.2 The layer in a network

```mermaid
flowchart LR
  subgraph series["v3 series"]
    x1[x] --> e1[encoder] --> z1["z (unit)"] --> m1["MemoryLayer"] --> h1[head] --> o1[logits]
  end
  subgraph parallel["v4 parallel"]
    x2[x] --> e2[encoder] --> z2["z (unit)"]
    z2 --> m2["MemoryLayer"] --> h2[head] --> s2(("+"))
    z2 --> d2["dense head"] --> s2 --> o2[logits]
  end
  subgraph gated["v5 gated"]
    x3[x] --> n3["dense MLP"] --> p3["prediction"]
    n3 -- "tap: hidden layer, L2-normalised" --> m3["MemoryLayer (hard)<br/>label + confidence"]
    m3 --> g3{"confidence >= tau ?"}
    p3 --> g3
    g3 -- "yes: memory answers" --> o3[output]
    g3 -- "no: memory abstains" --> o3
  end
```

* **Readouts.** `hard`: the value of the nearest key; the lookup cuts the gradient, so the layer before it learns nothing from it. `soft`: softmax(cosine/T)-weighted mix of the k nearest values (the interpolating design); `∂/∂z` and `∂/∂values` both exist. `ste`: nearest value forward, soft gradient backward.
* **Confidence.** Every call returns `(value, conf, idx)`; `conf` is the cosine similarity of the nearest key, and `−1` for an empty memory ("no answer"). `route(conf, mem_pred, dense_pred, tau)` lets the parallel network answer when the memory is unsure; `calibrate_tau` picks `tau` on held-out data.

### 4.3 The rules that change the table

| rule | what it does | why |
|---|---|---|
| **insert on error** | a sample the system gets wrong is stored: key = its embedding, value = pseudo-inverse of the head applied to the target logits, anchor = the raw input | one-shot learning; the new entry is right for its own sample immediately |
| **attract** | the winner's key moves toward queries it already classifies correctly | tracks slow change and averages cluster members |
| **overwrite** | a new label for a key that is already stored (cosine > 0.95) replaces the entry | editing without a competing duplicate |
| **drift compensation** | every few steps keys are re-computed from the stored raw anchors (`shift`: add the embedding change; `replace`: use the new embedding) | the upstream network changes, so stored keys go stale |
| **redundancy prune** | remove an entry if its runner-up (or the parallel net) already gets all its samples right; never two mutual fall-backs at once; undo if train accuracy drops > 0.5 pt | error-bounded shrinking |
| **support prune** (optional) | remove entries needed by fewer than `min_support` samples | meant to keep isolated errors out of the memory (see T3: did not work as hoped) |
| **dead-entry removal** | only with `prune_dead=True`: an entry that owns no sample counts as redundant | valid only for a stationary stream; in a class-incremental stream it deletes all old classes |

```python
from memlayers import MemoryLayer, route, calibrate_tau
layer = MemoryLayer(key_dim=16, value_dim=16, readout="soft")      # standalone nn.Module, variable size, state_dict works
out = layer(z)                         # MemOut(value, conf, idx);  conf == -1 when empty
loss.backward(); optimizer.step()
layer.apply_value_grads(batch_size)    # values: SGD through the loss
layer.attract(z, out.idx, correct)     # local rules, see models.MemoryNet.after_backward
layer.insert_errors(z, wrong, score, value_fn, anchors=x)
layer.refresh_keys(encoder_fn)         # drift
layer.prune(Z, y, logits_fn)           # shrink
```

## 5. Tasks

All tasks share `common.fit`, which runs: gradient step → the model's local rules → end-of-epoch structure update. Each script writes a `.jsonl` of rows and a figure to `results/`.

### T1 · Digits classification — `tasks/t1_digits_classification.py`

**Data.** sklearn digits, 8×8 = 64 inputs, 10 classes, 1347 train / 450 test, 10 % / 30 % / 100 % of the training set.
**Question.** What does an explicit memory cost on an ordinary smooth task, and what does a gradient-cutting lookup do?

```mermaid
flowchart LR
  subgraph plain["plain MLP"]
    a1[64] --> a2["128, ReLU"] --> a3["16, ReLU"] --> a4[10]
  end
  subgraph mem["memory net (series)"]
    b1[64] --> b2["128, ReLU"] --> b3["16, L2-norm = z"] --> b4["MemoryLayer 16 to 16<br/>starts with 1 entry per class"] --> b5["Linear 16 to 10"]
    b3 -. "hard_aux only" .-> b6["aux Linear 16 to 10"]
  end
```

Models: `plain (d=16)`, `plain wide` (64-128-96-10); memory nets `hard, no grad` · `hard + aux` · `hard + STE` · `soft (orig.)` · `soft + drift`.

**Results †** (`legacy_numpy/memnet.py x1`, 5 seeds, test accuracy %)

| model | 10 % data | 30 % data | 100 % data | entries @100 % | params @100 % |
|---|---|---|---|---|---|
| plain (d=16) | 90.3 ±3.0 | 95.6 ±0.6 | 98.2 ±0.3 | – | 10,554 |
| plain wide | 91.3 ±2.3 | 96.2 ±0.8 | 98.1 ±0.5 | – | 21,674 |
| mem hard, no grad | 72.3 ±1.5 | 80.2 ±2.2 | 86.5 ±1.0 | 241 | 18,266 |
| mem hard + aux | 89.2 ±0.8 | 96.4 ±1.2 | 98.4 ±0.4 | 14 | 10,989 |
| mem hard + STE | 85.2 ±2.5 | 91.3 ±1.7 | 96.7 ±0.5 | 31 | 11,546 |
| mem soft (orig.) | 84.3 ±3.8 | 93.6 ±0.8 | 97.1 ±0.8 | 31 | 11,559 |
| mem soft + drift | 85.1 ±1.7 | 93.6 ±1.5 | 96.5 ±0.8 | 28 | 11,444 |

Figure: [`results/legacy/memnet_result.png`](results/legacy/memnet_result.png) (panels: accuracy vs data size, number of mappings over epochs).

**Takeaways †.** The memory layer compresses 1347 training samples into 14–31 entries and matches the plain net, but does not beat it. A lookup that cuts the gradient
leaves the encoder untrained (86.5 %). Any route for gradient or an auxiliary loss recovers most of the gap; with the aux head the hard layer was best.

### T2 · Class-incremental digits — `tasks/t2_digits_class_incremental.py`

**Data.** Train on classes 0–4 for 30 epochs; then on classes 5–9 only for 30 epochs (no replay); test on all ten.
Same networks as T1; memory nets use `prune_dead=False`; `frozen enc` freezes the encoder after task 1.

**Results †** (`legacy_numpy/memnet.py x2`, 5 seeds, test accuracy %)

| model | after task 1 (0–4) | task 2: old classes | task 2: new classes | task 2: all ten |
|---|---|---|---|---|
| plain | 99.8 ±0.2 | 0.0 ±0.0 | 97.8 ±0.6 | 48.7 ±0.3 |
| mem soft | 99.4 ±0.2 | 27.0 ±3.6 | 96.8 ±0.8 | 61.7 ±1.7 |
| mem soft + drift | 99.2 ±0.3 | 38.0 ±6.4 | 96.6 ±1.1 | 67.2 ±3.1 |
| mem soft + drift, frozen enc | 99.5 ±0.3 | 43.4 ±9.1 | 92.1 ±1.7 | 67.6 ±4.7 |
| mem hard + aux + drift | 99.7 ±0.4 | 33.7 ±12.3 | 96.9 ±0.4 | 65.2 ±6.3 |

Figure: [`results/legacy/memnet_result.png`](results/legacy/memnet_result.png) (same file as T1; bottom-left panel).

**Takeaways †.** The plain network forgets the old classes completely; the memory nets keep 27–43 %, a real but partial gain. Dead-entry removal must be off (with it on, old-class accuracy was 0 %).
Turning pruning off in task 2 did not help (a side check, not saved). My explanation for the remaining loss — encoder drift plus new entries landing in old regions — is **untested**.
A smoke run of the PyTorch port with only 2 epochs per task showed much higher old-class accuracy for the drift-compensated variants (75–90 %), consistent with drift growing with training length — not tested at full length, and the quick run is not comparable to the table above.

### T3 · Rule + exceptions (capacity curve) — `tasks/t3_rule_plus_exceptions.py`

**Data** (`common.make_rule_exceptions`).
* inputs x ∈ ℝ³², each N(0,1); 4 classes.
* **The rule:** `label = argmax(x @ T)` where `T` is a random matrix that is non-zero only on the **first 4** inputs; the other 28 inputs are distractors.
* **The exceptions:** `E` cluster centres `c ~ N(0, I₃₂)`. Each cluster gets one fixed label that **always differs from the rule label at its centre**. An exception sample is `c + 0.15·N(0, I)`.
* 50 % of the samples are exceptions; the same clusters are used for train, validation and test, so storing an exception helps at test time. `n_train = max(6E, 4000)`.
* Ideal case for a gate: exception clusters are tight and far from rule samples. On real data the separation will be weaker.

**Models.**

```mermaid
flowchart TB
  subgraph base["baselines"]
    p1["plain wide 32-128-96-4 (17k)"]
    p2["plain XL 32-512-256-4 (149k)"]
    k1["kNN-LM: frozen plain wide + store of ALL training embeddings<br/>p = lambda p_knn + (1-lambda) p_dense, tuned on validation"]
  end
  subgraph par["mem dynamic / fixed-size / +support  (parallel layout)"]
    x1[x] --> en["encoder 32-128-16, unit z"] --> ml["MemoryLayer soft + drift"] --> hd["head"] --> sm(("+"))
    en --> dn["dense head"] --> sm --> lg[logits]
  end
  subgraph gt["gated"]
    x2[x] --> mlp["MLP 32-128-96-4"] --> pr[prediction]
    mlp -- "hidden layer 1, unit norm" --> mm["MemoryLayer hard:<br/>label + cosine confidence"]
    mm --> gate{"conf >= tau"} 
    pr --> gate
    gate --> out[answer]
    gate -. "memory answered: no gradient to the MLP" .-> mlp
  end
```

`mem fixed-size` = same net, *same number of entries as `mem dynamic` ended with*, chosen at random from the training samples, never grown or pruned (isolates the value of adaptive allocation).
`mem dynamic+support` requires every entry to be needed by ≥ 2 samples. `gated (no train gate)` = the gated net whose training does not exclude memory-answered samples (ablation).
In T3 the memory is **uncapped** (see the note on caps below). T1 and T2 cap it at 600 entries and T4 at 1.3·F + 50; in the NumPy runs these caps were never reached.

**Results †** (`legacy_numpy/bench.py A`, `gated.py`; 2 seeds; test accuracy %)

Exception-sample accuracy:

| model | E=100 | E=300 | E=1000 | E=3000 | entries @3000 | params @3000 |
|---|---|---|---|---|---|---|
| plain wide | 100.0 | 99.5 | 92.2 | 80.5 | – | 16,996 |
| plain XL | 100.0 | 99.9 | 95.6 | 94.4 | – | 149,252 |
| kNN-LM (stores all) | 100.0 | 99.7 | 95.2 | 96.3 | 18,000 | 1.74 M |
| mem dynamic (uncapped) | 100.0 | 99.8 | 95.5 | 94.9 | 10,404 | 339,352 |
| mem fixed-size (same entries) | 100.0 | 99.6 | 93.5 | 93.2 | 10,404 | 339,352 |
| mem dynamic + support ≥ 2 | 99.4 | 96.0 | 76.7 | 63.1 (1 seed) | 1,786 | 63,576 |

Overall / rule accuracy at E = 3000 (and overall at E = 1000):

| model | overall @3000 | rule @3000 | overall @1000 |
|---|---|---|---|
| plain wide | 68.7 | 56.4 | 75.6 |
| plain XL | 80.7 | 66.5 | 79.7 |
| kNN-LM | 77.0 | 56.9 | 77.2 |
| mem dynamic (uncapped) | 76.0 | 56.5 | 77.0 |
| mem fixed-size (same entries) | 78.7 | 63.7 | 75.0 |
| **gated** (growth from epoch 1) | **90.2** | **85.6** | **85.4** |
| gated (growth from epoch 6) | 83.4 | 71.0 | 79.6 |

Gated model details †: the memory answered 41–61 % of test exceptions with growth from epoch 6, 70–86 % from epoch 1 and 78–92 % from epoch 0; it answered **0 %** of rule samples (≤ 0.3 % in two ablations) and was right 100 % of the time it answered (≥ 98.9 % in the ablations); with growth from epoch 0–1 the dense net alone fell to
8–28 % on exceptions (it no longer stores them) and its rule accuracy rose to 74–89 %. Starting growth at epoch 0 gave 91.4 % (E=3000, 1 seed) and 87.2 % (E=1000, 1 seed). Switching off the training-time gate cost 3–7 points
and inflated the memory to 3,610 / 27,424 entries (E=1000 / 3000, 1 seed each). Tapping the second hidden layer instead of the first and moving the training threshold between 0.85 and 0.97 made almost no difference (E=1000, 1 seed).
Calibrated τ was 0.88–0.92 in every run with the training gate (0.80 in one no-gate ablation).

Figures: [`results/legacy/bench_result.png`](results/legacy/bench_result.png) (capacity curves, T3 top row and T4 bottom row).

**Cap note †.** The first version of this experiment limited the memory to `2E + 400` entries as a safety limit. The cap was reached in 6 of 8 dynamic runs and distorted the comparison (exception accuracy at E=3000: 82.6 % capped vs 94.9 % uncapped).
Capped numbers are superseded and not reported above. The same limit (600 / 900 entries) was also active in some early rule+exception runs (not reported here).

**Takeaways †.**
1. The task now stresses capacity: the 17k-parameter net drops to 80 % on exceptions at E=3000.
2. **Uncapped, adaptive growth is no better than a random memory of the same size** (+1.7 points on exceptions, 2 seeds) and worse overall, because it also memorises ordinary samples. It is also not compact (10k entries ≈ 3.5·E).
3. **Support pruning did not work**: it makes the memory about E entries at small E but removes real single-sample exceptions at larger E (exception accuracy 63–77 %).
4. **The confidence gate works**: letting the memory abstain and not training the dense net on what the memory answers gave the best result by a wide margin. This is the ideal case for a gate (see data note), the choice of the growth start epoch was made by looking at test accuracy on one seed, and the memory is not parameter-efficient (528k parameters at E=3000, mostly 128-d keys).

### T4 · Facts then edits — `tasks/t4_fact_stream_with_edits.py`

**Data** (`common.make_facts`). `F` random facts: a 32-d key vector → one of 8 labels; each fact is seen 4× with noise σ = 0.15 (phase 1). Then 20 % of the facts get a **new label**, shown twice each, and **nothing else is shown** (phase 2, no replay).
Test on fresh noisy observations: recall after phase 1 · edited facts (new label correct) · unedited facts (old label kept).

```mermaid
flowchart LR
  subgraph series["mem dynamic (series layout)"]
    a[x] --> b["encoder 32-128-16, unit z"] --> c["MemoryLayer soft<br/>overwrite_sim 0.95, drift"] --> d["head 16-8"] --> e[logits]
  end
  subgraph knn["kNN-LM (append-only)"]
    f["frozen plain MLP"] --> g["store: training embeddings + appended edits"]
  end
```

Models: `plain wide` / `plain XL` (fine-tuned on the edits only) · `kNN-LM (append-only)` · `mem dynamic` · `mem dynamic, enc frozen in edits` (the encoder is frozen during phase 2) · `mem fixed-size` (same entries as `mem dynamic`).

**Results †** (`legacy_numpy/bench.py B`; 2 seeds; %, recall | edited | unedited)

| model | F=300 | F=1000 | F=3000 | entries @3000 |
|---|---|---|---|---|
| plain wide | 100 \| 100 \| 46 | 100 \| 100 \| 36 | 98 \| 86 \| 28 | – |
| plain XL | 100 \| 100 \| 19 | 100 \| 100 \| 21 | 100 \| 98 \| 18 | – |
| kNN-LM (append-only) | 100 \| 0 \| 100 | 100 \| 0 \| 100 | 100 \| 18 \| 100 | 13,200 |
| mem dynamic | 100 \| 99 \| 84 | 99 \| 65 \| 30 | 99 \| 91 \| 71 | 2,480 |
| mem fixed-size | 99 \| 47 \| 28 | 97 \| 44 \| 20 | 99 \| 53 \| 24 | 2,440 |

Side check † (4 runs: F ∈ {1000, 3000} × 2 seeds, rerun with the encoder frozen during edits): edited facts 98–99 %, unedited 97–98 % in 2 of the 4 runs but about 58 % in the other 2 (cause not diagnosed; overwrite collisions are one candidate). This variant is included in the task as `mem dynamic, enc frozen in edits`.
Figure: [`results/legacy/bench_result.png`](results/legacy/bench_result.png) (bottom row).

**Takeaways †.** Plain networks learn the edits but forget most unedited facts; append-only kNN-LM keeps everything but cannot override a stored fact; the dynamic memory with the overwrite rule is the only model that does both reasonably, but its retention is
unstable (F=1000: 30 %), and encoder drift during the edit phase is the main suspect.

## 6. What the evidence supports

| claim | evidence | strength |
|---|---|---|
| A table that adapts its resolution matches a hand-designed grid (1-D) | L1 † | 1 seed, easy case |
| Exact memorisation needs ≈ one entry per fact; random targets are incompressible | L2 †, T3 † | clear |
| A lookup that cuts the gradient leaves the encoder untrained | T1 † (86.5 % vs 96.5–98.4 %) | clear, 5 seeds |
| Letting the memory abstain, and not training the dense net on what the memory answers, helps a lot on rule + exceptions | T3 † gated 90.2 % vs best baseline 80.7 % | 2 seeds, ideal-case data, a design choice tuned on test |
| Growing/pruning beats a same-size random memory | T3 † | **not supported** (+1.7 pts on exceptions, worse overall) |
| Support pruning keeps the memory small | T3 † | **not supported** (hurts at larger E) |
| Explicit memory with overwrite edits facts without replay better than plain nets | T4 † | partial: unstable retention |
| Memory reduces forgetting in class-incremental learning | T2 † | partial (27–43 % vs 0 %) |

## 7. Related work

Every item needs a second pass; "verified" means I opened a search result for it in this project, not that I have read the paper.
I deliberately quote **no numerical results** from these papers until they are checked.

### 7.1 Looked up

| topic | work | relation to this repo | status |
|---|---|---|---|
| differentiable memory with kNN readout | **Neural Episodic Control** (Pritzel et al., 2017, [arXiv 1703.01988](https://arxiv.org/abs/1703.01988)) | kernel-weighted lookup over nearest keys; writes are append-only; limited size by evicting least-recently-used entries — close to the `soft` readout, without evidence-based pruning | verified (search) |
| trainable key-value layer | **Memory Layers at Scale** (Meta FAIR, 2024, [arXiv 2412.09764](https://arxiv.org/abs/2412.09764)) | trainable keys and values, sparse top-k softmax lookup inside a transformer; fixed size | verified (search) |
| non-differentiable kNN memory, stale keys | **Memorizing Transformers** (Wu et al., 2022, [arXiv 2203.08913](https://arxiv.org/abs/2203.08913)) | memory of past (key, value) pairs queried by kNN without gradient; discusses stale keys and normalising keys/queries | verified (search) |
| embedding drift | **Cross-Batch Memory** (Wang et al., 2020, [arXiv 1912.06798](https://arxiv.org/abs/1912.06798)) | argues that embeddings drift slowly, so old features remain usable; relevant to the stale-key problem | verified (search) |
| prototype drift compensation | **Semantic Drift Compensation** (Yu et al., CVPR 2020, [arXiv 2004.00440](https://arxiv.org/abs/2004.00440)) | estimates drift of old prototypes from the drift of current data, without exemplars; mine is anchor-based (stores raw inputs) | verified (search) |
| | **Learnable Drift Compensation** (Gomez-Villa et al., 2024, [arXiv 2407.08536](https://arxiv.org/abs/2407.08536)) | maps old features into the new space with a learned projector | verified (search) |
| growing / pruning prototypes | **dynamic LVQ** (Springer chapter, [doi 10.1007/978-3-319-28518-4_31](https://doi.org/10.1007/978-3-319-28518-4_31)) | adds prototypes by focusing on misclassified samples | verified (search; title not recorded) |
| | **Growing Representation Learning** (King & Mortazavi, 2021, [arXiv 2110.08857](https://arxiv.org/abs/2110.08857)) | an attention-based Gaussian mixture over learned prototypes; the number of prototypes is grown by iterating training and splitting (a split indicator from a network-morphism copy); generative replay against forgetting | verified (abstract and method read) |
| | **PID: How to Achieve Prototypical Birth and Death for OOD Detection?** (Peng et al., 2026, [arXiv 2603.15650](https://arxiv.org/abs/2603.15650)) | class-wise prototypes on a hypersphere, updated by EMA (non-gradient). Birth: split a prototype whose sample variance is much above the class average. Death: prune prototypes with an ambiguous class boundary. Cool-down period between changes; the controller is active only after features stabilise and off near the end. Prototype count first rises then falls during training | verified (full text read) |
| | **SOINN-based nearest-neighbour classifier** (2008) | incremental insertion and deletion of nodes for a fast NN classifier | verified (search; not read) |
| prototype pruning | "Prototype Classifier Design with Pruning", "Self-generating prototypes for pattern classification" | pruning redundant prototypes whose removal does not affect classification | search hits, not read |

### 7.2 From memory (still to look up)

| topic | work | relation |
|---|---|---|
| prototype learning | Kohonen: LVQ, Self-Organizing Maps; Fritzke: Growing Neural Gas | growing prototype tables with local update rules |
| insert on novelty | Platt: Resource-Allocating Network; Carpenter & Grossberg: ART | one-shot allocation of a unit when the error is large |
| condensing / editing | Hart: Condensed Nearest Neighbour; Wilson: Edited Nearest Neighbour | the redundancy-prune and support-prune rules are descendants |
| differentiable kNN | Neighbourhood Components Analysis; Matching Networks; Prototypical Networks | soft nearest-neighbour readout |
| memory-augmented networks | Neural Turing Machine; Memory Networks; Product Key Memory | external differentiable memory |
| kNN language models | kNN-LM (Khandelwal et al.) | the `kNN-LM` baseline in T3/T4 |
| gradients through a lookup | straight-through estimator; VQ-VAE | the `ste` readout |
| embedding drift | MoCo (momentum encoder); XBM | stale keys |
| class-incremental learning with prototypes | iCaRL | exemplar + prototype classifier |
| abstention / routing | reject option (Chow); selective classification; learning to defer; mixtures of experts | the confidence gate |
| knowledge editing | ROME / MEMIT / zsRE / CounterFact | the edit task (T4) is a toy version |
| memorisation theory | Feldman's long-tail memorisation argument; knowledge-capacity scaling laws | why exceptions need storage |
| memory benchmarks | Zoology multi-query associative recall | candidate task for sequence models |

### 7.3 What looks new, what does not

Every individual rule in section 4.3 has a precedent above (insert-on-error and prune-on-redundancy: dynamic LVQ / RAN / condensing; drift compensation: SDC/LDC; soft kNN readout: NEC; gating: reject option).
I did not find all of them combined in one end-to-end layer, but I only ran a handful of searches. The results above do not show that the *combination* beats a same-size random memory (T3); the evidence for the gate (T3) and for editing (T4) is stronger than for growth and pruning.

## 8. Limitations and open questions

* Synthetic data except T1/T2; the exceptions task is the ideal case for a confidence gate.
* 1–5 seeds; hyperparameters were set by hand. The routing start epoch in T3 was chosen by looking at test accuracy on one seed.
* The legacy numbers come from NumPy with a different initialisation than PyTorch's defaults.
* Memory is stored with 128-d keys in the gated model, so it is not parameter-efficient; storing raw-input anchors adds more (not counted in the parameter columns).
* Open: corroboration at insertion time (store only after two nearby errors) instead of after the fact; a learned or per-entry confidence instead of raw cosine; encoder drift during edits (T4); a real long-tail benchmark (Omniglot, CIFAR-100-LT) in place of synthetic clusters; the 2-epoch vs 30-epoch contrast in T2.

## 9. Reproducing

```bash
pip install -r requirements.txt
pytest tests -q                                           # 12 unit tests, a few seconds

python lead_in/l1_sin_inv_x_interpolation.py              # --quick for a smoke test (numbers are meaningless in quick mode)
python lead_in/l2_random_memorization_1d.py
python tasks/t1_digits_classification.py                  # --seeds 5
python tasks/t2_digits_class_incremental.py               # --seeds 5
python tasks/t3_rule_plus_exceptions.py                   # --sizes 100 300 1000 3000 --seeds 2   (E=3000 is the slow one)
python tasks/t4_fact_stream_with_edits.py                 # --sizes 300 1000 3000 --seeds 2
```

Each script appends one JSON row per run to `results/<task>.jsonl`, prints a summary table at the end, and saves `results/<task>.png`. Replace the † tables above with those summaries.
The scripts use the GPU if one is available (`--device cpu` to force the CPU). Run times of the PyTorch port have not been measured; the NumPy runs took seconds (T1, T2, L1, L2) to about 2–3 minutes per group (T3 at E=3000).

## 10. Legacy NumPy implementation

`legacy_numpy/` holds the code that produced every † number. Its scripts are self-contained and write to `results/legacy/`.

| legacy script | content | now |
|---|---|---|
| `adaptive_table.py` | interpolating table on sin(1/x) | L1 |
| `memo_table.py` | discrete table, literal vs improved | L2 |
| `memnet.py` (`gradcheck`, `x1`, `x2`, `x3`) | network with a memory layer; digits, class-incremental, an early rule + exceptions version (E=300, 20 % exceptions, 5 seeds) | T1, T2, early T3 |
| `bench.py` (A / B, `nocap`, `supp`) | capacity curve and fact stream; no-cap and support-prune variants | T3, T4 |
| `gated.py` | confidence-gated memory | T3 (gated) |
| `summarize*.py` | tables and figures from the JSON results | the `report()` function of each task |

Differences to keep in mind when comparing: the NumPy code used He initialisation and its own Adam; its `mem dynamic` in T3 used parallel placement with a 6-epoch warm-up; its gated model counted keys + 1 label per entry for parameters; the capped runs of T3 are in `results/legacy/bench.jsonl` but excluded from the tables above.
