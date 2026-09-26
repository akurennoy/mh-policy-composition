"""Render manuscript tables/text from completed output-evaluation summaries."""
import json
from pathlib import Path
import shutil
ROOT=Path(__file__).resolve().parents[2]
METHOD_NAMES={'q':r'Local ($q_w$)','mh':'MH','sir':'SIR','vote':'Majority vote'}

def main():
    out=ROOT/'results/output-evaluation/gsm8k'
    d=json.loads((out/'summary.json').read_text());profile=json.loads((out/'profile/summary.json').read_text())
    if not d['complete'] or not profile['complete']:raise ValueError('Cannot present incomplete deliverables')
    generated=ROOT/'paper-decoding/generated';generated.mkdir(exist_ok=True)
    fig=ROOT/'paper-decoding/figures/gsm8k-output-tradeoff.pdf';shutil.copyfile(out/'accuracy-length.pdf',fig)
    primary=r'''\paragraph{Observable output trade-offs.}
We replay the same fresh pools to compare the local decoder, MH, SIR, and
majority voting at $M\in\{1,2,3,5,9,17\}$. SIR outcomes are computed exactly by averaging over its conditional
selection probabilities; MH replays the saved acceptance uniforms.
At $M=17$, MH accuracy is $89.68\%$, $90.15\%$, and $90.29\%$ for $w_1=0.25$, $0.5$, and $0.75$,
versus $88.50\%$, $88.88\%$, and $89.16\%$ for the local decoder. Mean returned lengths
fall from 260, 292, and 330 tokens to 244, 264, and 288. MH--SIR accuracy differences
are small: their paired 95\% intervals include zero at all three weights.
MH nevertheless selects responses with higher expected $\log\rho$, by approximately
$0.083$, $0.102$, and $0.096$ nats (paired intervals exclude zero). This quantity
describes the selection mechanism; it is not an estimate of KL or consensus-objective improvement.
Majority voting gives higher accuracy ($91.24\%$, $91.31\%$, and $91.48\%$), while
returning longer responses (256, 287, and 324 tokens). It is a task-specific baseline
at the same budget, not a sampler for the composed distribution. We do not claim an improvement over the accuracy--length frontier
obtained by retuning the local decoder's weights.

\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{figures/gsm8k-output-tradeoff.pdf}
\caption{Accuracy and returned length on the same GSM8K pools. Labels mark
candidate budgets; all methods agree at $M=1$. Curves connect tested budgets,
not a retuned frontier. Invalid and capped outputs remain included. Full
paired prompt-bootstrap intervals and cost measurements appear in
Appendix~\ref{app:output-evaluation}. The consensus guarantee is established separately by the
certificates in Figure~\ref{fig:toy} (right).}
\label{fig:gsm8k-output-tradeoff}
\end{figure}

\paragraph{Serving cost.}
Selection pays for all generated candidates, including discarded responses.
For example, $M=9$ uses approximately 2,340, 2,624, and 2,977 generated response tokens
per returned answer for $w_1=0.25$, $0.5$, and $0.75$. Table~\ref{tab:gsm8k-serving-cost}
profiles actual end-to-end generation and selection on one H200, including
both component-policy evaluations. These serving batches contain one prompt
and $M$ responses, distinct from the larger batches used for the certificate evaluation.
'''
    primary+=r'\begin{table}[t]\centering\small'+'\n'+r'\begin{tabular}{rrrr}\toprule $w_1$ & $M$ & MH mean latency (s) & Peak allocated (GB)\\\midrule'+'\n'
    for r in profile['rows']:
        if r['method']=='mh':primary+=f"{r['weight']:g} & {r['M']} & {r['mean_seconds']:.2f} & {r['peak_allocated_gb']:.2f}"+r'\\'+'\n'
    primary+=r'''\bottomrule\end{tabular}
\caption{Measured serving cost on a single H200 GPU, using 16 hash-selected prompts and three
timed repetitions per prompt, budget, and weight after warm-up. Model loading is
reported separately in the artifacts. Raw timing repetitions and all methods'
selection overheads are retained.}\label{tab:gsm8k-serving-cost}
\end{table}
'''
    (generated/'gsm8k-output-main.tex').write_text(primary)
    appendix=r'''\section{GSM8K output-level replay and cost}\label{app:output-evaluation}
The analysis reuses all 538,152 archived responses and verifies the 7,914 raw
batch checksums, record identities, saved seeds and acceptance uniforms, the probability identity,
and GSM8K answer extraction. The bootstrap resamples whole prompts, retaining all eight
groups of each resampled prompt, and uses common draws across methods, weights, and budgets (10,000
draws, seed 20260922). The intervals below are descriptive pointwise 95\% percentile
intervals, not the simultaneous fixed-cohort certificate bounds of Appendix~\ref{app:gsm8k-protocol}.
The local decoder returns the first proposal (proposal zero). MH replays the
fresh proposals in generation order. SIR results are exact expectations conditional on each pool; independently
seeded sampled selections are also archived. Majority voting counts normalized valid
answers, breaks ties by earliest appearance, returns the first response with the
winning answer, and falls back to proposal zero when all answers are invalid.
Invalid candidates still count toward generation cost, and no selection rule
uses the gold answer. Token costs include EOS tokens and all discarded candidates.
Tables~\ref{tab:gsm8k-output-025}--\ref{tab:gsm8k-output-075} report output-level
results for each weight, and Table~\ref{tab:gsm8k-mh-sir} reports the paired MH--SIR differences.
'''
    for w in [.25,.5,.75]:
        appendix+=r'\begin{table}[p]\centering\scriptsize'+'\n'+r'\begin{tabular}{llrrr}\toprule Method & $M$ & Accuracy (\%) [95\% CI] & Length [95\% CI] & Total tokens\\\midrule'+'\n'
        for r in d['rows']:
            if r['weight']!=w:continue
            appendix+=f"{METHOD_NAMES[r['method']]} & {r['M']} & {100*r['accuracy']:.2f} [{100*r['accuracy_lo']:.2f}, {100*r['accuracy_hi']:.2f}] & {r['length']:.1f} [{r['length_lo']:.1f}, {r['length_hi']:.1f}] & {r['generated_tokens']:.1f}"+r'\\'+'\n'
        appendix+=r'\bottomrule\end{tabular}'+f'\n\\caption{{Output-level results at each candidate budget for $w_1={w}$. Length counts the tokens of the returned response; total tokens include all generated candidates.}}\\label{{tab:gsm8k-output-{int(round(100*w)):03d}}}\n'+r'\end{table}'+'\n'
    appendix+=r'\begin{table}[p]\centering\scriptsize'+'\n'+r'\begin{tabular}{rrrr}\toprule $w_1$ & $M$ & MH--SIR accuracy (pp) [95\% CI] & MH--SIR selected $\log\rho$ [95\% CI]\\\midrule'+'\n'
    for r in d['contrasts']:
        if r['contrast']!='mh-minus-sir':continue
        appendix+=f"{r['weight']} & {r['M']} & {100*r['accuracy']:.2f} [{100*r['accuracy_lo']:.2f}, {100*r['accuracy_hi']:.2f}] & {r['selected_log_rho']:.4f} [{r['selected_log_rho_lo']:.4f}, {r['selected_log_rho_hi']:.4f}]"+r'\\'+'\n'
    appendix+=r'''\bottomrule\end{tabular}
\caption{Paired MH-minus-SIR differences on identical fresh pools. The difference in
selected $\log\rho$ describes the selection mechanism and is not a KL improvement.
Accuracy differences are in percentage points (pp).}\label{tab:gsm8k-mh-sir}\end{table}
Fresh-pool effective sample sizes and maximum normalized weights are recorded
in \texttt{pool-concentration.csv}; they are distinct from the recorded-pool diagnostic of Appendix~\ref{app:llm-protocol}.
The companion code provides separate CPU replay commands for the raw
selections and for a compact cache.
'''
    (generated/'gsm8k-output-appendix.tex').write_text(appendix)
    paper=ROOT/'paper-decoding/main.tex';text=paper.read_text()
    app_input=r'\input{generated/gsm8k-output-appendix}'
    if app_input not in text:text=text.replace(r'\end{document}',app_input+'\n\n'+r'\end{document}')
    paper.write_text(text)
if __name__=='__main__':main()
