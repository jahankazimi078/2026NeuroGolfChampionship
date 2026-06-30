import sys, json, onnx, numpy as np, onnxruntime as ort, math
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT+'/data/raw/neurogolf-2026/neurogolf_utils')
import neurogolf_utils as U
path=sys.argv[1]; task=int(sys.argv[2])
ex=json.load(open(f'{ROOT}/data/raw/neurogolf-2026/task{task:03d}.json'))
san=U.sanitize_model(onnx.load(path))
opts=ort.SessionOptions(); opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
opts.enable_profiling=True
sess=ort.InferenceSession(san.SerializeToString(), opts)
U.verify_subset(sess, ex['train']+ex['test']); U.verify_subset(sess, ex['arc-gen'])
trace=sess.end_profiling()
# replicate calculate_memory but print per-tensor
graph=onnx.shape_inference.infer_shapes(san,strict_mode=True).graph
tensor_map={t.name:t for t in list(graph.input)+list(graph.value_info)+list(graph.output)}
tm={}
for name,item in tensor_map.items():
    if name in ['input','output']: continue
    tt=item.type.tensor_type
    ne=1
    for d in tt.shape.dim: ne*=d.dim_value
    dt=onnx.helper.tensor_dtype_to_np_dtype(tt.elem_type)
    tm[name]=ne*np.dtype(dt).itemsize
for n,v in sorted(tm.items(),key=lambda x:-x[1])[:15]:
    print(f"  {v:>7}  {n}")
print("total static:",sum(tm.values()))
import os; os.remove(trace)
