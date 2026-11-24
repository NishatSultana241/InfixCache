"""Turn-2 spliced tokens that fall where turn 1 computed its own text (no splice):
exact KV the request already had, replaced by another request's copy."""
import json,glob,collections,sys,statistics as st
def load(p):
    for l in open(p):
        if l.startswith("PILOT_RESULT"): return json.loads(l[13:])
def spans(evs):
    return [(e["q_off"], e["q_off"]+e["n_chunk"]) for e in evs if e["path"]=="interior" and e.get("n_keep_applied")]
for M in sys.argv[1:]:
  for s in sorted(glob.glob(f"{M}/s*")):
    d=load(glob.glob(f"{s}/best/*.log")[0]); res={r["rid"]:r for r in d["results"]}
    ev=collections.defaultdict(list)
    for l in open(glob.glob(f"{s}/best/*.jsonl")[0]):
        try: e=json.loads(l)
        except: continue
        ev[e["rid"]].append(e)
    base={(r["q"],r["group"]):r for r in load(glob.glob(f"{s}/base/*.log")[0])["results"] if r["wave"]==3}
    rows=[]
    for rid,r in res.items():
        if r["wave"]!=3 or (r["q"],r["group"]) not in base: continue
        t1rid="d-"+str(int(rid[2:])-1000000)
        t1=res.get(t1rid)
        if not t1: continue
        T1=t1["prompt_tokens"]; cov=[False]*T1
        for a,b in spans(ev[t1rid]):
            for i in range(a,min(b,T1)): cov[i]=True
        own_replaced=0; donors=set()
        for a,b in spans(ev[rid]):
            donors.add(next(e["donor_id"] for e in ev[rid] if e["q_off"]==a))
            own_replaced+=sum(1 for i in range(a,min(b,T1)) if not cov[i])
        bad=r["f1"]<base[(r["q"],r["group"])]["f1"]
        rows.append((bad,own_replaced,len(donors)))
    for flag in (True,False):
        L=[x for x in rows if x[0]==flag]
        if L: print(s,"bad " if flag else "good","n=%3d own-text tokens replaced %.0f  (reqs with any: %d%%)  distinct donors %.1f"%(len(L),st.mean(x[1] for x in L),100*sum(x[1]>0 for x in L)/len(L),st.mean(x[2] for x in L)))
