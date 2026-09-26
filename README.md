# MH policy composition: anonymous research companion

Code and compact experimental artifacts for **Metropolis–Hastings Dominates Importance Resampling for Policy Composition**.

This release covers the enumerable experiments, matched-compute comparisons, reward–KL frontier, continuation-tree experiments, GSM8K and HH-RLHF certificates, output evaluations, specialist checks, serving profiles, and archived estimator diagnostics. **The nearby-policy illustration in the right panel of `finite-budget-results.pdf` is pending. Its original generating instance is not included and that panel cannot yet be reproduced.** The archived PDF is a visual reference only for that panel.

## Quick start (CPU)

Use Python 3.12. The release was checked with Python 3.12.13.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-cpu.lock
python reproduce.py verify
python reproduce.py test
python reproduce.py list
python reproduce.py run certificates-gsm8k
python reproduce.py run certificates-hh
python reproduce.py run output-gsm8k
python reproduce.py run output-hh
python reproduce.py run specialists
python reproduce.py run matched-budget
python reproduce.py run enumerable-exact
python reproduce.py run tree-analysis
python reproduce.py run profile-gsm8k
python reproduce.py run profile-hh
python reproduce.py run frontier-plot
python reproduce.py run appendix-controls
```

Run integrity verification before regeneration: analysis jobs intentionally update result files. CPU analysis uses included numerical caches; it does not download weights or train models. See [the artifact map](docs/MANUSCRIPT-MAP.md), [reproduction details](docs/REPRODUCIBILITY.md), and [release checks](docs/VALIDATION.md).

`reference-results/` contains frozen numeric reference outputs. `results/` contains analysis caches and results; `data/` contains exact public benchmark splits; `reference-metadata/` records model-training configurations without placing completion sentinels in active training directories. `external-artifacts.json` identifies excluded model tensors by checksum. `MANIFEST.json` records every distributed file's size and SHA-256.

Large model weights, optimizer states, raw generation pools, operational logs, credentials, and source-repository history are excluded. Public models and benchmark data remain subject to their original providers' terms; the provider identifiers in the configuration are scientific provenance, not author affiliations. No redistribution license is asserted for third-party materials.
