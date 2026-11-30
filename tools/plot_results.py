"""Render aggregate archived metrics only; never loads a trained model/dataset."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]

def main():
 rows=list(csv.DictReader((ROOT/'results/stage12_seed_summary.csv').open()))
 validation=list(csv.DictReader((ROOT/'results/stage11_validation_seed_summary.csv').open()))
 fig,axes=plt.subplots(1,3,figsize=(11,4.5),sharey=True)
 colors={'reference':'#326687','enhanced':'#d47736'}
 for ax,(language,title) in zip(axes,[('validation','Stage11: Portuguese validation'),('portuguese','Stage12: Portuguese held-out'),('hindi','Stage12: Hindi zero-shot')]):
  rr=validation if language=='validation' else [r for r in rows if r['language']==language]
  for x,arm in enumerate(['reference','enhanced']):
   r=next(r for r in rr if r['arm']==arm and r['metric']=='balanced_accuracy');mean=float(r['mean'])*100;sd=float(r['sample_sd'])*100
   ax.bar(x,mean,color=colors[arm],width=.58);ax.errorbar(x,mean,yerr=sd,fmt='none',color='#25323d',capsize=5)
   ax.text(x,mean+sd+1.6,f'{mean:.2f}%',ha='center',fontsize=10)
  ax.set_xticks([0,1],['Reference','Enhanced']);ax.set_title(title,fontsize=10);ax.set_ylim(0,114);ax.set_yticks([0,20,40,60,80,100]);ax.spines[['top','right']].set_visible(False)
  ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
 axes[0].set_ylabel('Conditional balanced accuracy (%)')
 fig.suptitle('Matched comparison · three fixed model seeds',fontsize=14)
 fig.text(.5,.02,'Bars: archived seed mean; error bars: sample SD, not confidence intervals. Coverage: 90%, 90%, 77.5%.',ha='center',fontsize=9)
 fig.tight_layout(rect=[0,.06,1,.93]);out=ROOT/'results/figures';out.mkdir(exist_ok=True)
 for ext in ['png','pdf']:fig.savefig(out/f'matched_balanced_accuracy.{ext}',dpi=180,bbox_inches='tight',metadata={'Creator':'CCv2 aggregate result renderer'})
 plt.close(fig)

if __name__=='__main__':main()
