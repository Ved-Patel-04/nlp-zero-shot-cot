"""Compute paired metrics from genuine saved model outputs; no synthetic results."""
import argparse, csv, json
from pathlib import Path
import numpy as np
from run_experiments import MODELS, TRIGGERS, read_jsonl

def analyze(folder):
    folder=Path(folder); rows=read_jsonl(folder/'predictions.jsonl')
    if not rows: raise ValueError('No predictions yet. Run the experiments first.')
    lookup={(r['model'],r['dataset'],r['condition'],r['id']):r for r in rows}
    rng=np.random.default_rng(42); summary=[]; comparisons=[]; examples=[]
    for m in MODELS:
        for d in ['gsm8k','svamp']:
            sets={c:{k[3] for k in lookup if k[:3]==(m,d,c)} for c in TRIGGERS}
            ids=sorted(set.intersection(*sets.values()))
            if not ids: continue
            groups={c:[lookup[m,d,c,i] for i in ids] for c in TRIGGERS}
            correct={c:np.array([r['correct'] for r in rr],dtype=int) for c,rr in groups.items()}
            for c,rr in groups.items():
                summary.append(dict(model=m,dataset=d,condition=c,n=len(ids),correct=int(correct[c].sum()),accuracy_pct=100*correct[c].mean(),unparseable_pct=100*np.mean([r['prediction'] is None for r in rr]),reasoning_limit_pct=100*np.mean([r['reasoning_hit_limit'] for r in rr]),mean_reasoning_tokens=np.mean([r['reasoning_tokens'] for r in rr])))
            for a,b in [('direct','cot'),('cot','paraphrase'),('direct','paraphrase')]:
                delta=correct[b]-correct[a]; boot=delta[rng.integers(0,len(ids),size=(1000,len(ids)))].mean(axis=1)*100
                comparisons.append(dict(model=m,dataset=d,baseline=a,comparison=b,n=len(ids),delta_pp=100*delta.mean(),ci_low=np.percentile(boot,2.5),ci_high=np.percentile(boot,97.5),improved=int((delta==1).sum()),worsened=int((delta==-1).sum())))
            for i in ids:
                a,b=lookup[m,d,'direct',i],lookup[m,d,'cot',i]
                if a['correct']!=b['correct']:
                    examples.append(dict(model=m,dataset=d,id=i,question=a['question'],gold=a['gold'],direct=a['answer_text'],direct_prediction=a['prediction'],cot_reasoning=b['reasoning'],cot_answer=b['answer_text'],cot_prediction=b['prediction'],direct_correct=a['correct'],cot_correct=b['correct']))
    if not summary: raise ValueError('No complete three-condition groups yet.')
    scale=[]
    for d in ['gsm8k','svamp']:
        ids=sorted(set.intersection(*[{k[3] for k in lookup if k[:3]==(m,d,c)} for m in MODELS for c in ['direct','cot']]))
        if not ids: continue
        gains=[np.array([int(lookup[m,d,'cot',i]['correct'])-int(lookup[m,d,'direct',i]['correct']) for i in ids]) for m in MODELS]
        delta=gains[1]-gains[0]; boot=delta[rng.integers(0,len(ids),size=(1000,len(ids)))].mean(axis=1)*100
        scale.append(dict(dataset=d,n=len(ids),gain_1_5b_pp=100*gains[0].mean(),gain_3b_pp=100*gains[1].mean(),interaction_pp=100*delta.mean(),ci_low=np.percentile(boot,2.5),ci_high=np.percentile(boot,97.5)))
    for name,items in [('accuracy',summary),('comparisons',comparisons),('scale',scale),('disagreements',examples)]:
        if items:
            with (folder/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
                w=csv.DictWriter(f,fieldnames=list(items[0])); w.writeheader(); w.writerows(items)
    payload={'accuracy':summary,'comparisons':comparisons,'scale':scale,'total_predictions':len(lookup),'generation_seconds':sum(r['seconds'] for r in lookup.values())}
    (folder/'summary.json').write_text(json.dumps(payload,indent=2))
    print(json.dumps(payload,indent=2))
    import matplotlib.pyplot as plt
    groups=list(dict.fromkeys((r['model'],r['dataset']) for r in summary)); x=np.arange(len(groups)); fig,ax=plt.subplots(figsize=(8,4))
    for j,c in enumerate(TRIGGERS):
        vals=[next(r['accuracy_pct'] for r in summary if (r['model'],r['dataset'],r['condition'])==(m,d,c)) for m,d in groups]
        ax.bar(x+(j-1)*.25,vals,width=.25,label=c)
    ax.set_xticks(x,[m.split('-')[1]+'\n'+d.upper() for m,d in groups]); ax.set_ylabel('Exact-answer accuracy (%)'); ax.set_ylim(0,105); ax.legend(); fig.tight_layout(); fig.savefig(folder/'accuracy.png',dpi=180); plt.close(fig)
    return payload
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output',default='results'); analyze(p.parse_args().output)
