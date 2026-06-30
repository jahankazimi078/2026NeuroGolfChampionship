"""Generic, exactness-preserving common-subexpression elimination (CSE) for the
golf models.  Two nodes with identical op_type, identical (already-canonicalized)
input names, and identical attributes compute the identical tensor; we keep the
first, rewire all consumers of the duplicate's outputs to the first's outputs,
and drop the duplicate node.  Iterated to a fixpoint, then dead nodes/initializers
pruned.  No subgraph (Loop/Scan/If) nodes are ever touched.

Usage:  golfw_cse.py <task_id>
Writes ROOT/data/processed/golfw_c1/models/task{NNN}.onnx only if strictly
smaller and 0-wrong on ALL examples; otherwise reports no improvement.
"""
import sys, json, onnx
from onnx import helper, TensorProto
import onnxruntime as ort
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT+'/data/raw/neurogolf-2026/neurogolf_utils')
import neurogolf_utils as U

ISIZE={'BOOL':1,'INT8':1,'UINT8':1,'FLOAT16':2,'INT16':2,'INT32':4,'FLOAT':4,'INT64':8,'DOUBLE':8}
def attrkey(a):
    if a.type in (a.GRAPH, a.TENSOR, a.SPARSE_TENSOR, a.GRAPHS, a.TENSORS, a.SPARSE_TENSORS):
        return (a.name, '<<nonscalar>>', a.type)
    v=onnx.helper.get_attribute_value(a)
    if isinstance(v,list): v=tuple(v)
    return (a.name, v, a.type)

def has_subgraph(n): return any(a.type==a.GRAPH for a in n.attribute)

def cost(model):
    params=U.calculate_params(model)
    inf=onnx.shape_inference.infer_shapes(model); g=inf.graph
    ins={i.name for i in g.input}; outs={o.name for o in g.output}; mem=0
    for vi in g.value_info:
        if vi.name in ins or vi.name in outs: continue
        tt=vi.type.tensor_type; dt=onnx.TensorProto.DataType.Name(tt.elem_type)
        n=1
        for x in tt.shape.dim: n*=(x.dim_value if x.dim_value>0 else 1)
        mem+=n*ISIZE.get(dt,4)
    return params, mem, params+mem

def cse(model):
    g=model.graph
    out_names={o.name for o in g.output}
    changed=True; passes=0
    while changed:
        changed=False; passes+=1
        seen={}; remap={}
        nodes=list(g.node)
        for n in nodes:
            if has_subgraph(n): continue
            inp=tuple(remap.get(i,i) for i in n.input)
            key=(n.op_type, inp, tuple(sorted(attrkey(a) for a in n.attribute)), len(n.output))
            if key in seen:
                first=seen[key]
                for a,b in zip(first.output, n.output):
                    if b: remap[b]=a
                changed=True
            else:
                seen[key]=n
        if not changed: break
        # apply remap to all node inputs and rebuild node list (dropping dup nodes whose
        # outputs are all remapped to an earlier node)
        kept=[]
        dup_outputs=set(remap.keys())
        for n in g.node:
            if not has_subgraph(n) and n.output and all(o in dup_outputs for o in n.output):
                # this exact node was the duplicate (all its outputs got remapped away)
                # only drop if it's not the canonical 'first' (first is in seen.values())
                if n not in seen.values():
                    continue
            new_in=[remap.get(i,i) for i in n.input]
            del n.input[:]; n.input.extend(new_in)
            kept.append(n)
        del g.node[:]; g.node.extend(kept)
    # dead-node + dead-initializer elimination (repeat to fixpoint)
    while True:
        consumed=set();
        for n in g.node:
            for i in n.input: consumed.add(i)
        outs={o.name for o in g.output}
        before=len(g.node)
        kept=[n for n in g.node if (not n.output) or any(o in consumed or o in outs for o in n.output) or has_subgraph(n)]
        del g.node[:]; g.node.extend(kept)
        # prune unused initializers
        used=set()
        for n in g.node:
            for i in n.input: used.add(i)
        inits=[ini for ini in g.initializer if ini.name in used]
        if len(inits)!=len(g.initializer):
            del g.initializer[:]; g.initializer.extend(inits)
        if len(g.node)==before and len(inits)==len([1 for _ in g.initializer]): pass
        if len(g.node)==before: break
    return model

def run(N):
    SRC=f'{ROOT}/best_solution/runs/53646685/models/task{N:03d}.onnx'
    OUT=f'{ROOT}/data/processed/golfw_c1/models/task{N:03d}.onnx'
    m0=onnx.load(SRC); old=cost(m0)
    m=cse(onnx.load(SRC))
    onnx.checker.check_model(m)
    new=cost(m)
    ex=json.load(open(f'{ROOT}/data/raw/neurogolf-2026/task{N:03d}.json'))
    san=U.sanitize_model(m)
    opts=ort.SessionOptions(); opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess=ort.InferenceSession(san.SerializeToString(),opts)
    r1,w1,_=U.verify_subset(sess, ex['train']+ex['test'])
    r2,w2,_=U.verify_subset(sess, ex['arc-gen'])
    w=w1+w2
    print(f'task{N:03d}: old={old} new={new} WRONG={w} nodes {len(m0.graph.node)}->{len(m.graph.node)}')
    if w==0 and new[2]<old[2]:
        onnx.save(m, OUT); print(f'  SAVED -> {OUT}')
        return ('improved', old[2], new[2], w)
    else:
        print('  no improvement (or wrong); not saved')
        return ('skip', old[2], new[2], w)

if __name__=='__main__':
    for N in [int(x) for x in sys.argv[1:]]:
        run(N)
