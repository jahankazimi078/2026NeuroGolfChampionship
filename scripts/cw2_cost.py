import sys, json, onnx, numpy as np, onnxruntime as ort
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT+'/data/raw/neurogolf-2026/neurogolf_utils')
import neurogolf_utils as U

def score_and_verify(path, task):
    ex=json.load(open(f'{ROOT}/data/raw/neurogolf-2026/task{task:03d}.json'))
    m=onnx.load(path)
    san=U.sanitize_model(onnx.load(path))
    opts=ort.SessionOptions(); opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.enable_profiling=True
    sess=ort.InferenceSession(san.SerializeToString(), opts)
    r1,w1,_=U.verify_subset(sess, ex['train']+ex['test'])
    r2,w2,_=U.verify_subset(sess, ex['arc-gen'])
    trace=sess.end_profiling()
    mem,params=U.score_network(san, trace)
    import os; os.remove(trace)
    return w1+w2, mem, params, (mem+params if mem is not None else None)

if __name__=='__main__':
    path=sys.argv[1]; task=int(sys.argv[2])
    w,mem,params,cost=score_and_verify(path,task)
    import math
    pts = max(1.0, 25.0-math.log(max(1.0,cost))) if cost else 0
    print(f"task{task}: wrong={w} mem={mem} params={params} cost={cost} pts={pts:.3f}")
