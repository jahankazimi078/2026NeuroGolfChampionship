import sys, os, json, tempfile
import onnx, onnxruntime as ort, numpy as np
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
sys.path.insert(0, f'{ROOT}/data/raw/neurogolf-2026/neurogolf_utils')
import neurogolf_utils as U

def load_task(N):
    return json.load(open(f'{ROOT}/data/raw/neurogolf-2026/task{N:03d}.json'))

def all_examples(ex):
    return ex['train']+ex['test']+ex['arc-gen']

def cost_and_verify(path, N):
    """Returns (memory, params, total, wrong_total). Runs all examples in profiling."""
    m=onnx.load(path)
    san=U.sanitize_model(m)
    tmpd=tempfile.mkdtemp()
    opts=ort.SessionOptions()
    opts.enable_profiling=True
    opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.profile_file_prefix=os.path.join(tmpd,"prof")
    sess=ort.InferenceSession(san.SerializeToString(), opts)
    ex=load_task(N)
    r1,w1,_=U.verify_subset(sess, ex['train']+ex['test'])
    r2,w2,_=U.verify_subset(sess, ex['arc-gen'])
    trace=sess.end_profiling()
    mem,params=U.score_network(san, trace)
    tot = (mem+params) if (mem is not None and params is not None) else None
    return mem, params, tot, w1+w2
