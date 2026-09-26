"""Compare numeric reference summaries allowing floating-point reduction noise."""
import argparse,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def compare(a,b,path='',stats=None):
 if stats is None:stats={'numeric_fields':0,'maximum_absolute_difference':0.,'errors':[]}
 if isinstance(a,dict) and isinstance(b,dict):
  if a.keys()!=b.keys():stats['errors'].append(path+': keys differ')
  for k in a.keys()&b.keys():compare(a[k],b[k],path+'/'+str(k),stats)
 elif isinstance(a,list) and isinstance(b,list):
  if len(a)!=len(b):stats['errors'].append(path+': length differs')
  for i,(x,y) in enumerate(zip(a,b)):compare(x,y,path+'/'+str(i),stats)
 elif isinstance(a,(int,float)) and isinstance(b,(int,float)):
  stats['numeric_fields']+=1
  if math.isnan(a) and math.isnan(b):return stats
  err=abs(a-b);stats['maximum_absolute_difference']=max(stats['maximum_absolute_difference'],err)
  if not math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10):stats['errors'].append(path+': numeric mismatch')
 elif a!=b:stats['errors'].append(path+': value mismatch')
 return stats
def main():
 ap=argparse.ArgumentParser();ap.add_argument('path');a=ap.parse_args();ref=ROOT/'reference-results'/a.path;current=ROOT/'results'/a.path;r=compare(json.loads(ref.read_text()),json.loads(current.read_text()));print(json.dumps(r,indent=2));raise SystemExit(bool(r['errors']))
if __name__=='__main__':main()
