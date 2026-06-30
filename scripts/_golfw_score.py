import sys, json, onnx, numpy as np, tempfile, os
import onnxruntime as ort
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT+'/data/raw/neurogolf-2026/neurogolf_utils')
import neurogolf_utils as U

def load_ex(N):
    return json.load(open(f'{ROOT}/data/raw/neurogolf-2026/task{N:03d}.json'))

def verify(path, N):
    ex=load_ex(N)
    san=U.sanitize_model(onnx.load(path))
    opts=ort.SessionOptions(); opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess=ort.InferenceSession(san.SerializeToString(),opts)
    r1,w1,_=U.verify_subset(sess, ex['train']+ex['test'])
    r2,w2,_=U.verify_subset(sess, ex['arc-gen'])
    return w1+w2

def score(path, N):
    """Full harness score: run profiling on all examples, build trace, calculate_memory."""
    ex=load_ex(N)
    m=onnx.load(path)
    san=U.sanitize_model(m)
    opts=ort.SessionOptions()
    opts.enable_profiling=True
    opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    tmpd=tempfile.mkdtemp()
    opts.profile_file_prefix=os.path.join(tmpd,'prof')
    sess=ort.InferenceSession(san.SerializeToString(),opts)
    allex=ex['train']+ex['test']+ex['arc-gen']
    for e in allex:
        bench=U.convert_to_numpy(e)
        if bench is None: continue
        sess.run(None, {'input': bench['input']})
    trace=sess.end_profiling()
    mem=U.calculate_memory(san, trace)
    params=U.calculate_params(san)
    return mem, params

if __name__=='__main__':
    for N in [int(x) for x in sys.argv[1:]]:
        path=f'{ROOT}/best_solution/runs/53646685/models/task{N}.onnx'
        w=verify(path,N)
        mem,params=score(path,N)
        print(f'task{N}: wrong={w} mem={mem} params={params} cost={None if mem is None else mem+params}')
