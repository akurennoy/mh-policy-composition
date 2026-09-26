"""Matched validation comparison of newly trained cap-1024 specialists."""
import csv
import json
import os
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness.gsm_rewards import rewards

OUT = ROOT/'results/llm-regularised-binary1024'
RUN = ROOT/'runs/llm-regularised'
FOLDERS = {
    'reference': 'threshold-cap1024-reference',
    'old_accuracy': 'threshold-cap1024-correct',
    'old_continuous_brevity': 'threshold-cap1024-short',
    'new_accuracy': 'binary1024-validation-correct',
    'new_binary_brevity': 'binary1024-validation-short256',
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    arrays = {}; summary = []; keys = None
    expected = [(json.loads(s)['prompt_id'], i) for s in
                (ROOT/'data/llm-regularised/validation.jsonl').read_text().splitlines()[:128] for i in range(4)]
    for name, folder in FOLDERS.items():
        manifest = json.loads((RUN/folder/'manifest-00.json').read_text())
        assert manifest['status'] == 'complete' and manifest['arguments']['cap'] == 1024
        rows = [json.loads(s) for s in (RUN/folder/'shard-00.jsonl').read_text().splitlines()]
        keys = [(r['prompt_id'],r['sample']) for r in rows]
        assert keys == expected
        for r in rows:
            computed = rewards(r['text'],r['gold'],r['token_ids'],1024,r['termination'])
            assert all(computed[k] == v for k,v in r['metrics'].items())
        values = np.array([[r['metrics']['correct'], len(r['token_ids']) < 256,
                            r['metrics']['correct'] and len(r['token_ids']) < 256,
                            len(r['token_ids']),r['termination'] == 'cap',r['metrics']['invalid'],r['metrics']['empty']]
                           for r in rows],dtype=float).reshape(128,4,7).mean(1)
        arrays[name] = values
        metrics = dict(zip(['accuracy','short256','correct_and_short256','mean_tokens','cap_rate','invalid_rate','empty_rate'],values.mean(0).tolist()))
        summary.append(dict(policy=name, **metrics, responses=len(rows),cap_count=sum(r['termination']=='cap' for r in rows)))
    draws = np.random.default_rng(20260917).integers(128,size=(2000,128))
    contrasts = []
    for policy, baseline in [('new_binary_brevity','new_accuracy'),('new_accuracy','old_accuracy'),
                              ('new_binary_brevity','old_continuous_brevity'),
                              ('new_accuracy','reference'),('new_binary_brevity','reference')]:
        delta = arrays[policy] - arrays[baseline]
        low, high = np.quantile(delta[draws].mean(1), [.025,.975],axis=0)
        contrasts.append(dict(policy=policy, baseline=baseline, accuracy_delta=float(delta[:,0].mean()),
            accuracy_ci=[float(low[0]),float(high[0])],short256_delta=float(delta[:,1].mean()),
            short256_ci=[float(low[1]),float(high[1])]))
    training = {}
    for reward in ['correct','short256']:
        directory = RUN/'training'/f'binary1024-{reward}-beta0.1-r16'
        complete = json.loads((directory/'complete.json').read_text())
        assert complete['status'] == 'complete'
        records = [json.loads(s) for s in (directory/'metrics.jsonl').read_text().splitlines()]
        assert all(np.isfinite(r['loss']) for r in records)
        training[reward] = dict(counts=complete['counts'],steps=complete['steps'],
            elapsed_seconds=complete['elapsed_seconds'],peak_memory_gb=complete['peak_memory_gb'],
            adapter=str(directory/'adapter'))
    comparison=contrasts[0]
    quality = dict(brevity_gain_supported=comparison['short256_ci'][0] > 0,
        accuracy_cost_supported=comparison['accuracy_ci'][1] < 0,
        tradeoff_established=comparison['short256_ci'][0] > 0 and comparison['accuracy_ci'][1] < 0,
        criterion='Directional evidence from the prespecified paired prompt contrast: more brevity and less accuracy, with both pointwise 95% intervals excluding zero. This is an exploratory quality assessment, not proof of a frontier.')
    result = dict(metrics=summary, contrasts=contrasts, training=training, specialist_quality=quality,
        design='128 held-out validation prompts, four responses each. Cap1024, strict L<256 including EOS. Existing reference/old-specialist cap1024 samples reused; same decoding settings and prompt IDs.',
        intervals='95% pointwise paired prompt bootstrap, 2000 draws. Exploratory validation; no official test.',
        training_method='DPO discards ties and uses reward ordering; this does not train an exact optimum of a numeric reward objective.')
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    with (OUT/'metrics.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=summary[0]);writer.writeheader();writer.writerows(summary)
    lines=['# Cap-1024 retraining with binary brevity', '',
        'Both new adapters start from the same frozen base model and use fresh cap-1024 candidates: 4,000 training problems, four samples each. Brevity is 1 for fewer than 256 generated tokens (including EOS), 0 otherwise, independent of correctness. Tied pairs are discarded.', '',
        'DPO: beta 0.1, rank 16, learning rate 5e-6, one epoch, maximum 10,000 informative pairs per objective, microbatch 4, accumulation 8. The two objectives can produce different numbers of informative pairs and optimizer updates.', '',
        '| Policy | Accuracy | <256 tokens | Correct and <256 | Mean tokens | Cap rate |',
        '|---|---:|---:|---:|---:|---:|']
    for row in summary:
        lines.append(f"| {row['policy']} | {row['accuracy']:.1%} | {row['short256']:.1%} | {row['correct_and_short256']:.1%} | {row['mean_tokens']:.1f} | {row['cap_rate']:.1%} |")
    lines += ['',f"New binary brevity minus new accuracy specialist: accuracy {comparison['accuracy_delta']*100:+.2f} percentage points (95% interval {comparison['accuracy_ci'][0]*100:+.2f}, {comparison['accuracy_ci'][1]*100:+.2f}); brevity {comparison['short256_delta']*100:+.2f} points (interval {comparison['short256_ci'][0]*100:+.2f}, {comparison['short256_ci'][1]*100:+.2f}).", '',
        'Evaluation: 128 held-out validation problems, four samples per policy, identical decoding settings at cap 1024. The reference and old-specialist rows reuse the earlier matched evaluation. All saved rewards were recomputed and candidate IDs checked. Intervals resample complete prompt clusters; they are exploratory and pointwise. No official test data was used.', '',
        'Training counts, adapter paths, all pairwise contrasts, and runtime diagnostics are in summary.json. Raw generation and training records are preserved under runs/llm-regularised/.']
    lines += ['', '## Specialist-quality assessment', '']
    if quality['tradeoff_established']:
        lines.append('The paired validation contrast supports an accuracy–brevity trade-off. The next planned step is full-support probability controls, followed by the validation estimator pilot if those checks pass.')
    else:
        lines.append('The planned accuracy–brevity trade-off is not established by this validation sample. A clear brevity gain does not by itself demonstrate an accuracy cost. The accuracy interval includes both a loss and a gain; this is not an equivalence result. This initial validation preceded the expanded specialist evaluation.')
    for name in ['new_accuracy','new_binary_brevity']:
        row=next(r for r in summary if r['policy']==name)
        lines += ['', f"{name}: cap hits {row['cap_count']}/{row['responses']} ({row['cap_rate']:.2%}); invalid answers {row['invalid_rate']:.2%}; empty responses {row['empty_rate']:.2%}."]
    lines += ['', 'The tradeoff.png / tradeoff.pdf figure shows marginal 95% prompt-bootstrap intervals for each policy; the paired difference intervals are reported above.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    os.environ.setdefault('MPLCONFIGDIR','/tmp/regularised-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8,5))
    labels = {'reference':'Reference', 'old_accuracy':'Old accuracy',
              'old_continuous_brevity':'Old continuous brevity',
              'new_accuracy':'New accuracy', 'new_binary_brevity':'New binary brevity'}
    for name, values in arrays.items():
        mean = values.mean(0)
        low,high = np.quantile(values[draws].mean(1),[.025,.975],axis=0)
        x,y = 100*mean[1],100*mean[0]
        color = {'new_accuracy':'tab:blue','new_binary_brevity':'tab:orange'}.get(name,'gray')
        ax.plot([100*low[1],100*high[1]],[y,y],color=color,alpha=.65)
        ax.plot([x,x],[100*low[0],100*high[0]],color=color,alpha=.65)
        marker={'reference':'+','old_accuracy':'s','old_continuous_brevity':'^'}.get(name,'o')
        ax.plot(x,y,marker,color=color,label=labels[name])
    ax.set(xlabel='Responses below 256 generated tokens (%)',ylabel='Correct responses (%)',
           title='Specialist validation at generation cap 1024')
    ax.legend(fontsize=9);ax.grid(alpha=.2);fig.tight_layout()
    fig.savefig(OUT/'tradeoff.png',dpi=180);fig.savefig(OUT/'tradeoff.pdf');plt.close(fig)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
