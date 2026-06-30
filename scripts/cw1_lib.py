import sys, os, json, glob, tempfile
import onnx, onnxruntime as ort, numpy as np
sys.path.insert(0,'data/raw/neurogolf-2026/neurogolf_utils'); import neurogolf_utils as U

def load_task(N):
    return json.load(open(f'data/raw/neurogolf-2026/task{N:03d}.json'))

def all_examples(ex):
    return ex['train']+ex['test']+ex['arc-gen']

def cost_and_verify(path, ex):
    """Returns (memory, params, wrong_total). Uses profiling like the grader."""
    m = onnx.load(path)
    san = U.sanitize_model(m)
    tmpd = tempfile.mkdtemp()
    opts = ort.SessionOptions()
    opts.enable_profiling = True
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.profile_file_prefix = os.path.join(tmpd,"prof")
    sess = ort.InferenceSession(san.SerializeToString(), opts)
    r1,w1,_ = U.verify_subset(sess, ex['train']+ex['test'])
    r2,w2,_ = U.verify_subset(sess, ex['arc-gen'])
    trace = sess.end_profiling()
    mem, params = U.score_network(san, trace)
    return mem, params, w1+w2

if __name__=='__main__':
    for N in [34,298,86,124,397]:
        ex=load_task(N)
        path=f'best_solution/runs/53711083/models/task{N:03d}.onnx'
        mem,params,wrong=cost_and_verify(path,ex)
        print(f"task{N:03d}: mem={mem} params={params} cost={mem+params} wrong={wrong}")
