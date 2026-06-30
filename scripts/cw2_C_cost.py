import sys,json,os,glob,math
import numpy as np, onnx, onnxruntime as ort
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
sys.path.insert(0,f'{ROOT}/data/raw/neurogolf-2026/neurogolf_utils')
import neurogolf_utils as U

def load(N):
    return json.load(open(f'{ROOT}/data/raw/neurogolf-2026/task{N:03d}.json'))

def grids(ex):
    g=lambda e:[(np.array(p['input']),np.array(p['output'])) for p in e]
    return g(ex['train'])+g(ex['test'])+g(ex['arc-gen'])

def score_path(path, ex, workdir='/tmp/cw2_C_work'):
    os.makedirs(workdir, exist_ok=True)
    cwd=os.getcwd(); os.chdir(workdir)
    try:
        for f in glob.glob('*.json'): os.remove(f)
        san=U.sanitize_model(onnx.load(path))
        opts=ort.SessionOptions()
        opts.enable_profiling=True
        opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        opts.profile_file_prefix='cw2C'
        sess=ort.InferenceSession(san.SerializeToString(),opts)
        r1,w1,_=U.verify_subset(sess, ex['train']+ex['test'])
        r2,w2,_=U.verify_subset(sess, ex['arc-gen'])
        trace=sess.end_profiling()
        mem,params=U.score_network(san, trace)
    finally:
        os.chdir(cwd)
    return w1+w2, mem, params

def points(mem,params):
    return max(1.0, 25.0-math.log(max(1.0,mem+params)))
