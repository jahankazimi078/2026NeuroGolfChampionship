"""Functional-equivalence gate for safe golfing.
A golfed candidate may replace a public model ONLY if it (a) is exact on all task
examples and (b) produces IDENTICAL outputs to the reference (generalizing) public model
on many randomized in-distribution inputs. Conservative: disagreement -> reject.
Usage:
  from golf_equiv import equivalent, score_model
  ok, agree, n = equivalent(cand_path, ref_path, task_id, n=3000)
"""
import sys, json, math, os, tempfile
import numpy as np, onnx, onnxruntime as ort
sys.path.insert(0,(str(__import__('pathlib').Path(__file__).resolve().parents[1]) + '/data/raw/neurogolf-2026/neurogolf_utils'))
import neurogolf_utils as U
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
def load_task(t): return json.load(open(f"{ROOT}/data/raw/neurogolf-2026/task{t:03d}.json"))
def _sess(path):
    san=U.sanitize_model(onnx.load(path))
    o=ort.SessionOptions(); o.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(san.SerializeToString(), o)
def _onehot(grid):
    H=len(grid); W=len(grid[0]); x=np.zeros((1,10,30,30),np.float32)
    for r in range(H):
        for c in range(W): x[0,grid[r][c],r,c]=1.0
    return x
def _gen_inputs(task, n, seed=0):
    """Randomized in-distribution inputs: example inputs + color-permuted + translated + size/palette-matched random."""
    rng=np.random.RandomState(seed)
    ex=task['train']+task['test']+task['arc-gen']
    ins=[e['input'] for e in ex if max(len(e['input']),len(e['input'][0]))<=30]
    out=[]
    palette=sorted({c for g in ins for row in g for c in row})
    sizes=[(len(g),len(g[0])) for g in ins]
    for i in range(n):
        mode=rng.randint(4)
        if mode==0 and ins:                      # raw example
            g=[row[:] for row in ins[rng.randint(len(ins))]]
        elif mode==1 and ins:                    # color permutation of an example
            g=[row[:] for row in ins[rng.randint(len(ins))]]
            nz=[c for c in palette if c!=0]; perm=nz[:]; rng.shuffle(perm); mp={**{0:0},**dict(zip(nz,perm))}
            g=[[mp.get(c,c) for c in row] for row in g]
        elif mode==2 and ins:                    # translate an example within frame
            g0=ins[rng.randint(len(ins))]; H=len(g0); W=len(g0[0])
            dr=rng.randint(0,31-H); dc=rng.randint(0,31-W)
            g=[[0]*(W) for _ in range(H)]
            for r in range(H):
                for c in range(W): g[r][c]=g0[r][c]
            # pad-translate: build HxW grid placed; emulate by enlarging
            H2=min(30,H+dr); W2=min(30,W+dc); g=[[0]*W2 for _ in range(H2)]
            for r in range(H):
                for c in range(W):
                    if r+dr<H2 and c+dc<W2: g[r+dr][c+dc]=g0[r][c]
        else:                                    # random grid, matched size+palette
            H,W=sizes[rng.randint(len(sizes))]
            dens=rng.uniform(0.1,0.6)
            g=[[ (palette[rng.randint(len(palette))] if rng.rand()<dens else 0) for _ in range(W)] for _ in range(H)]
        out.append(g)
    return out
def equivalent(cand_path, ref_path, task_id, n=3000, seed=0):
    task=load_task(task_id); sc=_sess(cand_path); sr=_sess(ref_path)
    inputs=_gen_inputs(task,n,seed); agree=0; total=0
    for g in inputs:
        if not g or not g[0]: continue
        x=_onehot(g); total+=1
        a=(sc.run(["output"],{"input":x})[0]>0.0)
        b=(sr.run(["output"],{"input":x})[0]>0.0)
        if np.array_equal(a,b): agree+=1
    return (agree==total and total>0), agree, total
def score_model(path, task):
    ex=load_task(task); san=U.sanitize_model(onnx.load(path))
    o=ort.SessionOptions(); o.enable_profiling=True; o.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    with tempfile.TemporaryDirectory() as td:
        o.profile_file_prefix=os.path.join(td,"p"); s=ort.InferenceSession(san.SerializeToString(),o)
        r1,w1,_=U.verify_subset(s,ex["train"]+ex["test"]); r2,w2,_=U.verify_subset(s,ex["arc-gen"])
        tr=s.end_profiling(); mem,params=U.score_network(san,tr)
    if mem is None: return (w1+w2,None,None,None)
    cost=mem+params; return (w1+w2,mem,params,max(1.0,25-math.log(max(1.0,cost))))
if __name__=="__main__":
    # sanity: a model is equivalent to itself
    t=158; ref=f"{ROOT}/best_solution/runs/53566061/models/task{t:03d}.onnx"
    print("self-equiv:", equivalent(ref,ref,t,n=500))
    print("self-score:", score_model(ref,t))
