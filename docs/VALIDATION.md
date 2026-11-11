# Release validation

The release audit checked the following on Python 3.12.13 with the pinned CPU environment:

* 38 CPU tests passed, covering MH/SIR laws, certificate protocol, acceptance, continuation-tree laws, output replay, reward data and serving selection. An operational GPU-scheduler test was removed with its obsolete scheduler; it was not a numerical test. GPU-dependent training tests are retained but were not run during this audit.
* Both certificate caches replayed 63,516 numerical reference fields each with zero error, including acceptance diagnostics. Every original batch hash was checked before extraction.
* GSM8K output replay matched 3,044 numeric fields and HH matched 2,774, with maximum absolute difference 9.10e-13 (floating-point reduction precision).
* Both specialist contrast analyses reproduced exactly, including the GSM8K paired-bootstrap intervals and HH paired Student intervals.
* All 90 enumerable policy instances were regenerated. Exact MH and greedy-initialization KL values agreed with the original reference CSV to 4.07e-20 maximum absolute error. SIR laws were recomputed with per-case quadrature diagnostics.
* Matched-budget aggregation reproduced all 6,670 rows across the four frozen CSV tables exactly after CSV parsing.
* Both tasks' serving-profile aggregates were rebuilt from 432 recorded trials each. These replay recorded costs; they do not remeasure hardware latency.
* A fresh continuation-tree replay in a relocated directory recomputed all 1,320 cases from prefix-logit caches; the summary reproduced all 4,206 numerical reference fields exactly.
* Fresh reward–KL frontier regeneration matched the cached arrays to 3.68e-13 maximum absolute error.
* Appendix analytic controls passed, and manuscript numerical plotting completed.

For the final rebuttal revision, the cached MATH endpoint analysis reproduced
E1–E4 from the saved 100-problem, 64-proposal cache within $1.5\times10^{-15}$
on the primary score, without model inference. The saved length-budget figure
diagnostics report no clipped observations, collisions or out-of-bounds content;
the companion also includes the builder and a checker that regenerates both
panel layouts from the included exact results.

The release preserves original scientific seeds, splits, public model revisions and numerical caches. Portability edits replace local paths, remove obsolete operational orchestration and private repository provenance, and allow numerical replay without trained tensors. Original tree source hashes are retained alongside release source hashes so these edits do not masquerade as the original source snapshot.

Fresh GPU training, full raw-response regeneration and the hundreds of millions of matched-compute Monte Carlo trials were not repeated during this packaging audit. The supplied code and frozen parameters support those expensive routes.

Text, array-string metadata and PDFs were scanned for identifying strings and credential patterns. PDF document metadata was cleared. No model tensors, optimizer states, source Git history, symlinks, or files over 20 MB are distributed. An anonymous initial commit is used for the release repository; a hosting account's identity is outside the contents of an archive. Use the ZIP for anonymous submission.

## Final rebuttal revision

The final manuscript bundle has 10 main-text pages and 60 pages total. Its
standalone TeX source and seven referenced figure PDFs are included. The exact
length-budget grid, reward-tilt and spread summaries, and their regeneration
code are in the allowlist. The saved length-budget geometry report records no
text collisions or clipped observations.

The MATH cache replay uses no model inference. Recomputing E1–E4 from the
included cache matched all four sections of the saved preregistered results
within an absolute tolerance of $10^{-12}$.
