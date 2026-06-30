"""Golf task364: two gated MaxPool propagation chains (k:9 steps, s:9 steps).
Rebuild by graph surgery: keep first nk / ns pool iterations, rewire the final
consumer. Each removed step drops 2 uint8 [1,1,30,30] tensors (1800B)."""
import sys, json, onnx, onnxruntime as ort, numpy as np, tempfile, os
from onnx import helper as h, numpy_helper as nh, TensorProto as TP
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT+'/data/raw/neurogolf-2026/neurogolf_utils'); import neurogolf_utils as U

REF=onnx.load(ROOT+'/best_solution/runs/53646685/models/task364.onnx')

def build(nk, ns):
    nodes=[]
    # k-chain output name after nk pools:  k0->kp0->k1->...; final 'kMaxu'
    # s-chain: ss0->sp0->ss1->...; final 'sMax'
    kfinal='kMaxu'; sfinal='sMax'
    skip=set()
    rename={}
    # k-chain nodes: kp0..kp8 (MaxPool), k1..k8 (Mul), kMaxu (Mul)
    # keep MaxPool kp0..kp{nk-1}, Mul k1..k{nk-1}, then final Mul -> kMaxu from kp{nk-1}
    # so we skip kp{nk}..kp8 and k{nk+1}..k8, and re-point kMaxu's Mul input.
    for n in REF.graph.node:
        o=n.output[0]
        # k chain
        if o.startswith('kp'):
            idx=int(o[2:])
            if idx>=nk: skip.add(o); continue
        if o.startswith('k') and o[1:].isdigit():
            idx=int(o[1:])
            if idx>nk: skip.add(o); continue
        if o.startswith('sp'):
            idx=int(o[2:])
            if idx>=ns: skip.add(o); continue
        if o.startswith('ss') and o[2:].isdigit():
            idx=int(o[2:])
            if idx>ns: skip.add(o); continue
        nodes.append(n)
    # Now fix the final Mul nodes (kMaxu, sMax) inputs to read kp{nk-1}/sp{ns-1}
    out=[]
    for n in nodes:
        n2=onnx.NodeProto(); n2.CopyFrom(n)
        if n2.output and n2.output[0]=='kMaxu':
            n2.input[0]='kp%d'%(nk-1)
        if n2.output and n2.output[0]=='sMax':
            n2.input[0]='sp%d'%(ns-1)
        out.append(n2)
    g=h.make_graph(out,'g364',list(REF.graph.input),list(REF.graph.output),list(REF.graph.initializer))
    m=h.make_model(g,opset_imports=list(REF.opset_import))
    return m

def score(m,N=364):
    san=U.sanitize_model(m)
    opts=ort.SessionOptions(); opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.enable_profiling=True; td=tempfile.mkdtemp(); opts.profile_file_prefix=os.path.join(td,'p')
    sess=ort.InferenceSession(san.SerializeToString(),opts)
    ex=json.load(open(f'{ROOT}/data/raw/neurogolf-2026/task{N:03d}.json'))
    r1,w1,_=U.verify_subset(sess, ex['train']+ex['test']); r2,w2,_=U.verify_subset(sess, ex['arc-gen'])
    tr=sess.end_profiling()
    return w1+w2, U.calculate_memory(san,tr)+U.calculate_params(san)

if __name__=='__main__':
    for nk in [9,8,7,6,5]:
        m=build(nk,9); w,c=score(m); print('nk',nk,'ns9 wrong',w,'cost',c)
    print('---')
    for ns in [9,8,7,6,5]:
        m=build(9,ns); w,c=score(m); print('nk9 ns',ns,'wrong',w,'cost',c)
