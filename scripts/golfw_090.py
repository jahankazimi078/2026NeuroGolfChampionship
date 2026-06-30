"""Golf task090: output = input + delta, where delta subtracts ch0 / adds ch6 on a
detected 5-row cover mask. Reference casts the WHOLE input to f16 (x16, 18000B) just
to slice channel0/rows0:5, and builds delta via Conv -> f16 [1,10,30,30] (18000B).
Golf: slice channel0 from f32 input directly (cast only the tiny 5x30 patch to f16 for
the conv branches), build delta as int8 via Mul with a [1,10,1,1] channel weight, and
do the final Add in int8. Output thresholded >0 so int8 is fine."""
import sys, json, onnx, onnxruntime as ort, numpy as np, tempfile, os
from onnx import helper as h, numpy_helper as nh, TensorProto as TP
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT+'/data/raw/neurogolf-2026/neurogolf_utils'); import neurogolf_utils as U
REF=onnx.load(ROOT+'/best_solution/runs/53646685/models/task090.onnx')
INITS={i.name:i for i in REF.graph.initializer}

def build():
    nodes=[]
    keep_inits=[]
    seen=set()
    def addinit(name):
        if name not in seen:
            keep_inits.append(INITS[name]); seen.add(name)
    # 1) slice channel0 rows0:5 directly from f32 input, then cast that tiny patch to f16
    nodes.append(h.make_node('Slice',['input','e_starts','e_ends','e_axes'],['e_f32']))
    nodes.append(h.make_node('Cast',['e_f32'],['e'],to=TP.FLOAT16))
    for nm in ['e_starts','e_ends','e_axes']: addinit(nm)
    # 2) copy the conv-branch subgraph verbatim (everything that produces coverclip59),
    #    i.e. every node EXCEPT: Cast x16, Slice e, the final Pad/Conv/Add.
    drop={'x16','e','covpad60','delta61','output'}
    for n in REF.graph.node:
        if n.output[0] in drop: continue
        nodes.append(n)
        for inp in n.input:
            if inp in INITS: addinit(inp)
    # 3) cover -> int8, delta via channel-weight Mul, final add in int8
    nodes.append(h.make_node('Pad',['coverclip59','padval','padconst'],['covpad60']))
    for nm in ['padval','padconst']: addinit(nm)
    nodes.append(h.make_node('Cast',['covpad60'],['cover_i8'],to=TP.INT8))
    nodes.append(h.make_node('Cast',['input'],['x_i8'],to=TP.INT8))
    nodes.append(h.make_node('Mul',['cover_i8','Wchan_i8'],['delta_i8']))
    nodes.append(h.make_node('Add',['x_i8','delta_i8'],['output']))
    # channel weight int8 [1,10,1,1] = W10 (-1 ch0, +1 ch6)
    Wchan=nh.to_array(INITS['W10']).reshape(1,10,1,1).astype(np.int8)
    keep_inits.append(nh.from_array(Wchan,'Wchan_i8'))
    g=h.make_graph(nodes,'g090',list(REF.graph.input),
                   [h.make_tensor_value_info('output',TP.INT8,[1,10,30,30])], keep_inits)
    return h.make_model(g,opset_imports=list(REF.opset_import))

def score(m,N=90):
    san=U.sanitize_model(m)
    opts=ort.SessionOptions(); opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.enable_profiling=True; td=tempfile.mkdtemp(); opts.profile_file_prefix=os.path.join(td,'p')
    sess=ort.InferenceSession(san.SerializeToString(),opts)
    ex=json.load(open(f'{ROOT}/data/raw/neurogolf-2026/task{N:03d}.json'))
    r1,w1,_=U.verify_subset(sess, ex['train']+ex['test']); r2,w2,_=U.verify_subset(sess, ex['arc-gen'])
    tr=sess.end_profiling()
    return w1+w2, U.calculate_memory(san,tr)+U.calculate_params(san)

if __name__=='__main__':
    m=build(); w,c=score(m); print('wrong',w,'cost',c)
    if w==0:
        onnx.save(m,ROOT+'/data/processed/golfw_c4/models/task090.onnx')
        print('saved 090')
