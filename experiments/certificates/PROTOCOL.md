# Frozen certificate protocol

Full-support local-product proposals use temperature 1, FP32 inference and FP64 normalization/accumulation, without top-k or top-p truncation. Every fixed prompt has four replications, each containing two independent groups of 17 responses. Caps count generated tokens including EOS; capped, empty and invalid responses remain included. The first response initializes independence MH; the remaining 16 are fresh chronological proposals. Recorded uniforms determine acceptance.

For M=1,...,17, each group supplies G_M = logmeanexp(log_rho[:M]) - mean(log_rho[:M]). The score uses actual sequence probabilities/local normalizers, not task rewards. This certificate bounds expected normalized objective improvement over the local proposal for both MH and SIR; it does not estimate their difference or the exact objective gain.

Clip G_M at B=10. For K independent groups, the lower bound is max(0, mean(clipped G_M) - B sqrt(log(family_comparisons/0.05)/(2K))). Set M=1 exactly zero. Report unclipped mean, clipped mean and clipping fraction. GSM8K retains the original conservative 144-comparison family; the standalone HH study uses 48 comparisons (three weights, sixteen nonzero budgets). The task JSON files are authoritative. Bounds are conditional on fixed prompts and checkpoints, not population-of-prompts confidence statements.

Use weights 0.25, 0.5, 0.75, seed 20260919 and the frozen split files. Prompt counts and caps are in task configs. Acceptance counts exclude initialization. Task metrics use separate descriptive paired prompt bootstraps; they are not the simultaneous certificate guarantee. No fitted-density objective estimate substitutes for this endpoint.
