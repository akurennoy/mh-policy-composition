"""Portable entry points for manuscript numerical reproduction."""
import argparse,hashlib,json,os,subprocess,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parent
CPU_TESTS=['test_regularised_objective.py','test_objective_certificate.py','test_priority_objective.py','test_sir_objective.py','test_mh_acceptance.py','test_certificate_protocol.py','test_llm_tree.py','test_output_replay.py','test_hh_output_replay.py','test_output_profile.py','test_hh_output_profile.py','test_hh_data.py','test_gpt2_specialists.py']
JOBS={
 'rebuttal-comparisons':['scripts/rebuttal_analysis.py','all','--check'],
 'rebuttal-followup':['scripts/rebuttal_followup.py','all','--check'],
 'length-grid-figure':['paper-decoding/scripts/plot_length_budget.py'],
 'length-grid-figure-check':['paper-decoding/scripts/test_length_budget_figure.py'],
 'math-replication-cache':['paper-decoding/scripts/q1_math_replication_analysis.py','--cache','paper-decoding/review-experiment-design/math-transfer-q1-v2-replication/analysis-cache.npz','--out','results/rebuttal/math-replication-replay'],
 'math-screen-analysis':['tools/replay_math_analysis.py','--study','screen'],
 'math-exploratory':['tools/replay_math_analysis.py','--study','exploratory'],
 'math-replication-analysis':['tools/replay_math_analysis.py','--study','replication'],
 'llm-figure':['paper-decoding/scripts/plot_llm_results.py'],
 'llm-figure-check':['paper-decoding/scripts/test_llm_results_figure.py'],
 'manuscript-plots':['tools/plot_manuscript.py'],
 'specialists':['tools/replay_specialists.py'],
 'profile-gsm8k':['scripts/output_evaluation/serving_profile.py','--summarize-only'],
 'profile-hh':['scripts/output_evaluation/hh_serving_profile.py','--summarize-only'],
 'certificates-gsm8k':['tools/replay_certificates.py','--task','gsm8k'],
 'certificates-hh':['tools/replay_certificates.py','--task','hh-rlhf-gpt2'],
 'output-gsm8k':['scripts/output_evaluation/replay.py','--aggregate-only'],
 'output-hh':['scripts/output_evaluation/hh_replay.py','--aggregate-only'],
 'matched-budget':['tools/replay_matched.py'],
 'enumerable-exact':['tools/enumerable_exact.py','--workers','2'],
 'tree-analysis':['scripts/llm_tree/run.py','--stage','analysis'],
 'tree-presentation':['scripts/llm_tree/summarize.py'],
 'llm-tree-analysis':['scripts/llm_tree/run.py','--stage','analysis'],
 'llm-tree-presentation':['scripts/llm_tree/summarize.py'],
 'frontier-plot':['scripts/exp53_toy_frontier.py','--replot-from','results/exp53/toy-frontier.npz','--k-max','6'],
 'frontier-regenerate':['scripts/exp53_toy_frontier.py','--k-max','6'],
 'appendix-controls':['paper-decoding/scripts/verify_appendix_examples.py'],
 'output-gsm8k-presentation':['scripts/output_evaluation/presentation.py'],
 'output-hh-presentation':['scripts/output_evaluation/hh_presentation.py'],
}
def main():
 ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest='command',required=True);sub.add_parser('list');sub.add_parser('verify');t=sub.add_parser('test');t.add_argument('--full',action='store_true');r=sub.add_parser('run');r.add_argument('job',choices=JOBS);r.add_argument('--dry-run',action='store_true');a=ap.parse_args();os.chdir(ROOT)
 if a.command=='list':print(json.dumps(JOBS,indent=2));return 0
 if a.command=='verify':
  manifest=json.loads((ROOT/'MANIFEST.json').read_text());errors=[]
  for row in manifest['files']:
   p=ROOT/row['path']
   if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=row['sha256']:errors.append(row['path'])
  print(json.dumps(dict(checked=len(manifest['files']),errors=errors),indent=2));return bool(errors)
 if a.command=='test':
  suite=unittest.TestSuite()
  for pattern in (['test_*.py'] if a.full else CPU_TESTS):suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern=pattern))
  return not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()
 cmd=[sys.executable,*JOBS[a.job]]
 if a.dry_run:print(' '.join(cmd));return 0
 env=dict(os.environ);env.setdefault('OPENBLAS_NUM_THREADS','1');env.setdefault('OMP_NUM_THREADS','1');env.setdefault('MPLCONFIGDIR','/tmp/mh-policy-composition-mpl')
 return subprocess.run(cmd,cwd=ROOT,env=env).returncode
if __name__=='__main__':raise SystemExit(main())
