"""Golf task187: 8-connected obstacle flood-fill. Reference uses 23 MaxPool steps.
Re-emit with a parameterized step count and find the minimum that stays exact.
Each saved step removes one R-tensor and one d-tensor ([1,1,30,30] uint8 = 900B each)."""
import sys, json, onnx, onnxruntime as ort, numpy as np, tempfile, os
from onnx import helper as h, numpy_helper as nh, TensorProto as TP
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT+'/data/raw/neurogolf-2026/neurogolf_utils'); import neurogolf_utils as U

REF=onnx.load(ROOT+'/best_solution/runs/53646685/models/task187.onnx')
INITS={i.name:i for i in REF.graph.initializer}

# float16 conv weights (values are small integers -> exact in f16) to shrink conv outputs 4B->2B
def f16w(name):
    a=nh.to_array(INITS[name]).astype(np.float16)
    return nh.from_array(a,name)

def build(nsteps):
    nodes=[]
    # conv projections
    nodes+= [h.make_node('Conv',['input','w_cval'],['cval_f']),
             h.make_node('Conv',['input','w_line'],['line_f']),
             h.make_node('Conv',['input','w_c0'],['c0_f']),
             h.make_node('Cast',['cval_f'],['cval_u'],to=TP.UINT8),
             h.make_node('Cast',['line_f'],['line_u'],to=TP.UINT8),
             h.make_node('Cast',['c0_f'],['c0_u'],to=TP.UINT8),
             h.make_node('Sub',['oneu','line_u'],['fc']),
             h.make_node('Mul',['border','fc'],['R0'])]
    prev='R0'
    for i in range(nsteps):
        nodes.append(h.make_node('MaxPool',[prev],['d%d'%i],kernel_shape=[3,3],pads=[1,1,1,1]))
        nodes.append(h.make_node('Min',['d%d'%i,'fc'],['R%d'%(i+1)]))
        prev='R%d'%(i+1)
    nodes+=[h.make_node('Min',[prev,'c0_u'],['outside']),
            h.make_node('Mul',['c0_u','two'],['p1']),
            h.make_node('Add',['p1','outside'],['p2']),
            h.make_node('Add',['p2','cval_u'],['M']),
            h.make_node('Equal',['M','rng'],['output'])]
    inits=[INITS[n] for n in ['w_cval','w_line','w_c0','oneu','two','border','rng']]
    g=h.make_graph(nodes,'g187',
        [h.make_tensor_value_info('input',TP.FLOAT,[1,10,30,30])],
        [h.make_tensor_value_info('output',TP.BOOL,[1,10,30,30])], inits)
    m=h.make_model(g,opset_imports=[h.make_opsetid('',14)])
    return m

def score(m,N=187):
    san=U.sanitize_model(m)
    opts=ort.SessionOptions(); opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.enable_profiling=True; td=tempfile.mkdtemp(); opts.profile_file_prefix=os.path.join(td,'p')
    sess=ort.InferenceSession(san.SerializeToString(),opts)
    ex=json.load(open(f'{ROOT}/data/raw/neurogolf-2026/task{N:03d}.json'))
    r1,w1,_=U.verify_subset(sess, ex['train']+ex['test']); r2,w2,_=U.verify_subset(sess, ex['arc-gen'])
    tr=sess.end_profiling()
    return w1+w2, U.calculate_memory(san,tr)+U.calculate_params(san)

if __name__=='__main__':
    for ns in [23,22,20,18,16,14,12]:
        m=build(ns); w,c=score(m)
        print('steps',ns,'wrong',w,'cost',c)
