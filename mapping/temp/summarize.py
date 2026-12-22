import os
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "legacy")   # raw outputs of the original NumPy runs
os.makedirs(RES, exist_ok=True)
import json, glob, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=RES + "/"
ms=lambda a: f"{100*np.mean(a):5.1f} ±{100*np.std(a):3.1f}"

x1=json.load(open(R+"x1.json")); models=list(dict.fromkeys(d["model"] for d in x1))
print("X1 digits (64-d, 10 classes) test accuracy %, mean ± std over 5 seeds")
print(f"{'model':20s}"+"".join(f"{'train '+str(int(f*100))+'%':>14s}" for f in (0.1,0.3,1.0))+f"{'entries@100%':>14s}{'params@100%':>13s}")
for m in models:
    row=f"{m:20s}"
    for f in (0.1,0.3,1.0): row+=f"{ms([d['test'] for d in x1 if d['model']==m and d['frac']==f]):>14s}"
    e=[d['entries'] for d in x1 if d['model']==m and d['frac']==1.0]; p=[d['params'] for d in x1 if d['model']==m and d['frac']==1.0]
    print(row+f"{np.mean(e):14.0f}{np.mean(p):13.0f}")

x2=json.load(open(R+"x2.json")); m2=list(dict.fromkeys(d["model"] for d in x2))
print("\nX2 class-incremental digits (0-4, then 5-9, no replay), test accuracy %")
print(f"{'model':32s}{'after T1':>12s}{'T2: old':>12s}{'T2: new':>12s}{'T2: all':>12s}")
for m in m2:
    r=[d for d in x2 if d['model']==m]
    print(f"{m:32s}"+"".join(f"{ms([d[k] for d in r]):>12s}" for k in ("task1","old","new","all")))

x3=sum([json.load(open(f)) for f in sorted(glob.glob(R+"x3_*.json"))],[]); m3=list(dict.fromkeys(d["model"] for d in x3))
print(f"\nX3 rule + exceptions (32-d, 4 classes, 300 exception clusters), test accuracy %  [{len(x3)//len(m3)} seeds]")
print(f"{'model':22s}{'overall':>12s}{'rule':>12s}{'exceptions':>12s}{'entries':>9s}{'params':>9s}")
for m in m3:
    r=[d for d in x3 if d['model']==m]
    print(f"{m:22s}"+"".join(f"{ms([d[k] for d in r]):>12s}" for k in ("all","rule","exc"))+f"{np.mean([d['entries'] for d in r]):9.0f}{np.mean([d['params'] for d in r]):9.0f}")

# ---- figure
fig,ax=plt.subplots(2,2,figsize=(14,9))
cols=dict(zip(models,["#888","#444","#c9a","#e67","#d92","#27a","#2a6"]))
for m in models:
    mu=[np.mean([d['test'] for d in x1 if d['model']==m and d['frac']==f]) for f in (0.1,0.3,1.0)]
    ax[0,0].plot([10,30,100],[100*a for a in mu],"o-",label=m,color=cols[m])
ax[0,0].set_xscale("log"); ax[0,0].set_xticks([10,30,100]); ax[0,0].set_xticklabels(["10%","30%","100%"])
ax[0,0].set_title("X1 digits: test accuracy vs training-set size"); ax[0,0].set_ylabel("%"); ax[0,0].legend(fontsize=7)
for m in ("mem hard + aux","mem soft (orig.)","mem soft + drift","mem hard, no grad"):
    cs=np.array([[e for _,e in d['curve']] for d in x1 if d['model']==m and d['frac']==1.0]).mean(0)
    ax[0,1].plot(cs,label=m,color=cols[m])
ax[0,1].axhline(1347,ls=":",c="k"); ax[0,1].set_yscale("log"); ax[0,1].set_xlabel("epoch")
ax[0,1].set_title("X1: number of mappings in the layer (dotted = #training samples)"); ax[0,1].legend(fontsize=8)
w=0.27; xs=np.arange(len(m2))
for i,(k,lab) in enumerate([("task1","after task 1 (classes 0-4)"),("old","after task 2: old classes"),("new","after task 2: new classes")]):
    ax[1,0].bar(xs+(i-1)*w,[100*np.mean([d[k] for d in x2 if d['model']==m]) for m in m2],w,label=lab)
ax[1,0].set_xticks(xs); ax[1,0].set_xticklabels([m.replace(" + ","+\n").replace(", ",",\n") for m in m2],fontsize=7)
ax[1,0].set_title("X2 class-incremental: forgetting"); ax[1,0].set_ylim(0,125); ax[1,0].legend(fontsize=7,ncol=3,loc="upper center")
xs=np.arange(len(m3))
for i,(k,lab) in enumerate([("rule","rule samples"),("exc","exception samples")]):
    ax[1,1].bar(xs+(i-.5)*0.38,[100*np.mean([d[k] for d in x3 if d['model']==m]) for m in m3],0.38,label=lab,
                yerr=[100*np.std([d[k] for d in x3 if d['model']==m]) for m in m3],capsize=2)
ax[1,1].set_ylim(60,100); ax[1,1].set_xticks(xs); ax[1,1].set_xticklabels([m.replace(" ","\n",1) for m in m3],fontsize=7)
ax[1,1].set_title("X3 rule + exceptions (32-d): test accuracy"); ax[1,1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(RES, "memnet_result.png"),dpi=110)
