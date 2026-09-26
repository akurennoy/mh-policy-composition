"""Generate a conservative, machine-readable claim ledger from completed checks."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/llm-regularised-expanded-probe'


def main():
    validation=ROOT/'results/llm-regularised-paired-validation/summary.json'
    v=json.loads(validation.read_text()) if validation.exists() else {}
    results=OUT/'paired-results.json'
    summaries=json.loads(results.read_text()) if results.exists() else []
    sensitivities=[r for r in summaries if r['label'].startswith('sensitivity4')]
    estimates=[r['primary']['estimate'][2] for r in sensitivities]
    group_ranges=[max(g[2] for g in r['grouping_estimates'])-min(g[2] for g in r['grouping_estimates']) for r in sensitivities]
    sensitivity_ok=len(sensitivities)==3 and max(estimates)-min(estimates)<.01 and max(group_ranges)<.01
    gate=bool(v.get('confirmatory_fitted_difference_supported')) and sensitivity_ok
    ledger=dict(controlled_validation_complete=v.get('complete',False),
        controlled_bias_gate=v.get('bias_gate',False),controlled_coverage_gate=v.get('coverage_gate',False),
        llm_fitting_and_grouping_gate=sensitivity_ok,
        fitted_difference_bias_gate_passed=gate,
        confirmatory_claim_supported=False,
        reason='All LLM samples remain exploratory validation; no official-test study or independent co-author reproduction has been completed.',
        supported=['Completed specialist trade-off on held-out validation problems',
                   'Fixed-prompt rollout certificate under recorded confidence scope',
                   'Direct priority-integrated/proportional task metrics with paired intervals when completed'],
        exploratory=['Fitted MH and SIR objective curves','Fitted MH-minus-SIR difference'],
        external_pending=['Independent co-author reproduction from the handoff'],
        generation_status=json.loads((OUT/'status.json').read_text()) if (OUT/'status.json').exists() else None)
    (OUT/'claim-ledger.json').write_text(json.dumps(ledger,indent=2)+'\n')
    lines=['# GSM8K measurement validation and expanded probe','',
           'This report is generated from saved analyses. All LLM results remain validation results.','',
           '| Cohort / fit size | MH | SIR | MH−SIR | Paired 95% interval for difference |',
           '|---|---:|---:|---:|---:|']
    for s in summaries:
        p=s['primary'];a=p['estimate']
        lines.append(f"| {s['label']} | {a[0]:.4f} | {a[1]:.4f} | {a[2]:.4f} | [{p['lower'][2]:.4f}, {p['upper'][2]:.4f}] |")
    lines+=['', 'All entries are normalized nats at n=8 (nine candidate responses). '
            'MH selection uses integrated priority probabilities and SIR uses proportional probabilities. '
            'The uniform initial tag is also integrated. This changes the Monte Carlo estimate relative '
            'to the earlier realized-chain figure while preserving its target marginal estimand.', '',
            f"Controlled bias/coverage suite complete: {ledger['controlled_validation_complete']}. "
            f"Bias gate: {ledger['controlled_bias_gate']}; coverage gate: {ledger['controlled_coverage_gate']}. "
            f"LLM fitting/grouping gate: {sensitivity_ok}.", '',
            'If a gate fails or remains unresolved, fitted-objective comparisons are exploratory only. '
            'Do not interpret bootstrap refitting or visually stable curves as removal of approximation bias. '
            'The certificate and direct task measurements do not require these fitted densities.', '',
            'Independent co-author reproduction is pending. Commands, manifests, record hashes and '
            'the frozen checklist are provided in REPRODUCE.md and paper-decoding/GSM8K-OUTSTANDING.md.', '']
    lines+=['MH acceptance is reconstructed from saved uniforms and chronological proposals. '
            'Initialization is excluded; rates use equal prompt weights. Intervals are pointwise '
            '95% prompt-cluster bootstrap intervals. SIR has no accept/reject step. '
            'Acceptance does not depend on fitted densities.', '',
            '| Cohort / fit size | Acceptance through 8 steps (95% CI) | Through 16 steps (95% CI) |',
            '|---|---:|---:|']
    for s in summaries:
        a=s.get('acceptance')
        if not a:continue
        cells=[f"{a['cumulative'][i]:.2%} [{a['cumulative_lower'][i]:.2%}, {a['cumulative_upper'][i]:.2%}]" for i in [7,15]]
        lines.append(f"| {s['label']} | {cells[0]} | {cells[1]} |")
    lines+=['', 'Per-step rates and accepted/attempted counts are saved in each cohort summary.json. '
            'Fitting-size sensitivity rows reuse the same chains and hence have identical acceptance.', '']
    (OUT/'REPORT.md').write_text('\n'.join(lines))


if __name__=='__main__':main()
