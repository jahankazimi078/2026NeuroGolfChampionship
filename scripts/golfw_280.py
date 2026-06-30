"""Golf task280: 15-step connected-component label propagation (max-pool spreading
the max linear-index seed within each object). Reduce chain length; each removed
step drops one f16 pool tensor (800B) and one f16 lab tensor (800B)."""
import sys, json, onnx, onnxruntime as ort, numpy as np, tempfile, os
from onnx import helper as h
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT+'/data/raw/neurogolf-2026/neurogolf_utils'); import neurogolf_utils as U
REF=onnx.load(ROOT+'/best_solution/runs/53646685/models/task280.onnx')

def build(nlab):
    # keep pool_0..pool_{nlab-1}, lab_1..lab_{nlab}; final label name = lab_{nlab}
    # everything downstream references 'lab_15' -> rename to lab_{nlab}
    final='lab_%d'%nlab
    skip=set()
    for n in REF.graph.node:
        o=n.output[0]
        if o.startswith('pool_'):
            if int(o[5:])>=nlab: skip.add(o)
        if o.startswith('lab_') and o[4:].isdigit():
            if int(o[4:])>nlab: skip.add(o)
    out=[]
    for n in REF.graph.node:
        if n.output and n.output[0] in skip: continue
        n2=onnx.NodeProto(); n2.CopyFrom(n)
        for i,inp in enumerate(n2.input):
            if inp=='lab_15': n2.input[i]=final
        out.append(n2)
    g=h.make_graph(out,'g280',list(REF.graph.input),list(REF.graph.output),list(REF.graph.initializer))
    return h.make_model(g,opset_imports=list(REF.opset_import))

def score(m,N=280):
    san=U.sanitize_model(m)
    opts=ort.SessionOptions(); opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.enable_profiling=True; td=tempfile.mkdtemp(); opts.profile_file_prefix=os.path.join(td,'p')
    sess=ort.InferenceSession(san.SerializeToString(),opts)
    ex=json.load(open(f'{ROOT}/data/raw/neurogolf-2026/task{N:03d}.json'))
    r1,w1,_=U.verify_subset(sess, ex['train']+ex['test']); r2,w2,_=U.verify_subset(sess, ex['arc-gen'])
    tr=sess.end_profiling()
    return w1+w2, U.calculate_memory(san,tr)+U.calculate_params(san)

if __name__=='__main__':
    for nl in [15,13,11,9,7,5]:
        m=build(nl); w,c=score(m); print('nlab',nl,'wrong',w,'cost',c)
