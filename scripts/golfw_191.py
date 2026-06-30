"""Golf task191: the reference slices a channel to [1,1,30,30] f32 (3600B each) and
then spatially slices to 23x23. Fuse channel+spatial into a single Slice (axes 1,2,3),
removing the two [1,1,30,30] f32 intermediates (yellow_30_4d_f32, blue_30_4d_f32 = 7200B)."""
import sys, json, onnx, onnxruntime as ort, numpy as np, tempfile, os
from onnx import helper as h, numpy_helper as nh, TensorProto as TP
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT+'/data/raw/neurogolf-2026/neurogolf_utils'); import neurogolf_utils as U
REF=onnx.load(ROOT+'/best_solution/runs/53646685/models/task191.onnx')
INITS={i.name:i for i in REF.graph.initializer}

def build():
    drop={'yellow_30_4d_f32','blue_30_4d_f32','yellow_23_f32','blue_23_f32'}
    nodes=[]
    # fused slices: channel+spatial in one op
    nodes.append(h.make_node('Slice',['input','st_y','en_y','axes_123'],['yellow_23_f32']))
    nodes.append(h.make_node('Slice',['input','st_b','en_b','axes_123'],['blue_23_f32']))
    for n in REF.graph.node:
        if n.output[0] in drop: continue
        nodes.append(n)
    inits=[i for i in REF.graph.initializer]
    inits.append(nh.from_array(np.array([4,0,0],dtype=np.int64),'st_y'))
    inits.append(nh.from_array(np.array([5,23,23],dtype=np.int64),'en_y'))
    inits.append(nh.from_array(np.array([1,0,0],dtype=np.int64),'st_b'))
    inits.append(nh.from_array(np.array([2,23,23],dtype=np.int64),'en_b'))
    inits.append(nh.from_array(np.array([1,2,3],dtype=np.int64),'axes_123'))
    g=h.make_graph(nodes,'g191',list(REF.graph.input),list(REF.graph.output),inits)
    # carry over reference value_info (static shapes for dynamic-slice tensors),
    # dropping any for tensors we removed
    for vi in REF.graph.value_info:
        if vi.name not in drop:
            g.value_info.append(vi)
    return h.make_model(g,opset_imports=list(REF.opset_import))

def score(m,N=191):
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
        onnx.save(m,ROOT+'/data/processed/golfw_c4/models/task191.onnx')
        print('saved 191')
