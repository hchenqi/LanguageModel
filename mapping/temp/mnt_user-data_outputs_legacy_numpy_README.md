# Original NumPy implementation (source of the † numbers in the main README)

Self-contained scripts with hand-derived backprop; they write to `../results/legacy/`.
Run from any directory:  `python legacy_numpy/memnet.py gradcheck|x1|x2|x3 <seed>`,  `python legacy_numpy/bench.py A|B <size> <seed> [nocap dyn|fixed|supp|suppfixed]`,
`python legacy_numpy/gated.py <E> <seed> [tap] [tau_train] [gate|nogate] [ins_start]`, `python legacy_numpy/memo_table.py`, `python legacy_numpy/adaptive_table.py`,
and `summarize.py` / `summarize_bench.py` to rebuild the tables and figures from the JSON files.
Kept for reproducibility of the reported numbers; the maintained implementation is the PyTorch code in the repository root.
