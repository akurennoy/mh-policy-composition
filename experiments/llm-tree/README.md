# Restricted continuation trees

The frozen config contains five pilot and fifty disjoint evaluation questions, original/midpoint contexts, model paths, top-k masks, horizons, weights, budgets and all RNG seeds. `runs/llm-tree/` contains model logits and token IDs for every cached prefix. Numerical laws require only the CPU dependencies.

Run `python reproduce.py run tree-analysis` to use existing complete cases or recompute missing ones. For a fully fresh numerical replay in a disposable copy, move `results/llm-tree/pilot/evaluations` and `results/llm-tree/evaluation/evaluations` outside the repository first. This retains all model-evaluation caches. Then run `tree-analysis` and `tree-presentation`. Compare with `reference-results/llm-tree/`.

Fresh GPU extraction requires provider-authorized base weights and regenerated specialist adapters. Use an empty `runs/llm-tree` and `results/llm-tree` in a disposable copy, preserving the frozen config, and invoke `scripts/llm_tree/run.py --stage pilot` followed by `--stage evaluation`. GPU arithmetic is not promised bit-identical across hardware.
