import os
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "legacy")   # raw outputs of the original NumPy runs
os.makedirs(RES, exist_ok=True)
import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
_d={}
for l in open(os.path.join(RES, "bench.jsonl")):
    r=json.loads(l); _d[(r["task"],r["size"],r["seed"],r["model"])]=r      # later runs replace duplicates
rows=list(_d.values())
def agg(task,size,model,key):
    v=[r[key] for r in rows if r["task"]==task and r["size"]==size and r["model"]==model]; return np.mean(v),np.std(v),len(v)
ms=lambda t,s,m,k: (lambda a:f"{100*a[0]:5.1f}±{100*a[1]:3.1f}")(agg(t,s,m,k))
modelsA=list(dict.fromkeys(r["model"] for r in rows if r["task"]=="A")); modelsB=list(dict.fromkeys(r["model"] for r in rows if r["task"]=="B"))
sizesA=sorted({r["size"] for r in rows if r["task"]=="A"}); sizesB=sorted({r["size"] for r in rows if r["task"]=="B"})
print("A  rule + E exception clusters (50% of samples are exceptions). Exception-sample test accuracy % (overall in brackets); 2 seeds")
print(f"{'model':30s}"+"".join(f"{'E='+str(e):>20s}" for e in sizesA)+f"{'entries@max':>12s}{'params@max':>11s}")
for m in modelsA:
    print(f"{m:30s}"+"".join(f"{ms('A',e,m,'exc')+'  ('+ms('A',e,m,'all')[:4]+')':>20s}" for e in sizesA)+f"{agg('A',sizesA[-1],m,'entries')[0]:12.0f}{agg('A',sizesA[-1],m,'params')[0]:11.0f}")
print("\nB  streaming facts then edits. recall after phase 1 | edited facts (new label) | unedited facts (old label) after edits; 2 seeds")
print(f"{'model':30s}"+"".join(f"{'F='+str(f):>26s}" for f in sizesB)+f"{'entries@max':>12s}")
for m in modelsB:
    print(f"{m:30s}"+"".join(f"{ms('B',f,m,'recall')[:4]+' | '+ms('B',f,m,'edited')[:4]+' | '+ms('B',f,m,'unedited')[:4]:>26s}" for f in sizesB)+f"{agg('B',sizesB[-1],m,'entries')[0]:12.0f}")

fig,ax=plt.subplots(2,3,figsize=(15,8)); cols=dict(zip(modelsA,["#888","#444","#c9a","#27a","#d92","#0a5","#c60"]))
for k,(key,t) in enumerate([("exc","exception samples"),("rule","rule samples"),("all","overall")]):
    for m in modelsA:
        mu=[agg('A',e,m,key)[0]*100 for e in sizesA]; sd=[agg('A',e,m,key)[1]*100 for e in sizesA]
        ax[0,k].errorbar(sizesA,mu,yerr=sd,marker="o",label=m,color=cols[m],capsize=2)
    ax[0,k].set_xscale("log"); ax[0,k].set_xlabel("number of exception clusters E"); ax[0,k].set_title(f"A: test accuracy, {t}")
ax[0,0].legend(fontsize=7)
colsB=dict(zip(modelsB,["#888","#444","#c9a","#27a","#d92"]))
for k,(key,t) in enumerate([("recall","recall after phase 1"),("edited","edited facts after edits"),("unedited","unedited facts after edits")]):
    for m in modelsB:
        mu=[agg('B',f,m,key)[0]*100 for f in sizesB]; sd=[agg('B',f,m,key)[1]*100 for f in sizesB]
        ax[1,k].errorbar(sizesB,mu,yerr=sd,marker="o",label=m,color=colsB[m],capsize=2)
    ax[1,k].set_xscale("log"); ax[1,k].set_xlabel("number of facts F"); ax[1,k].set_title("B: "+t)
ax[1,0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(RES, "bench_result.png"),dpi=105)
