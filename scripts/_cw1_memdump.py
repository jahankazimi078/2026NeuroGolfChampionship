import sys,json,onnx,tempfile,os,numpy as np
import onnxruntime as ort
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT+'/data/raw/neurogolf-2026/neurogolf_utils')
import neurogolf_utils as U
N=int(sys.argv[1]); path=sys.argv[2]
ex=json.load(open(f'{ROOT}/data/raw/neurogolf-2026/task{N:03d}.json'))
m=onnx.load(path); san=U.sanitize_model(m)
# map safe names back: sanitize renamed; instead profile original via re-load (sanitize mutates). reload:
m2=onnx.load(path)
opts=ort.SessionOptions(); opts.enable_profiling=True
opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
tmpd=tempfile.mkdtemp(); opts.profile_file_prefix=os.path.join(tmpd,'p')
san2=U.sanitize_model(onnx.load(path))
sess=ort.InferenceSession(san2.SerializeToString(),opts)
for e in ex['train']+ex['test']+ex['arc-gen']:
    b=U.convert_to_numpy(e)
    if b is None: continue
    sess.run(None,{'input':b['input']})
trace=sess.end_profiling()
import math
data=json.load(open(trace))
maxmem={}
for ev in data:
    if ev.get('cat')!='Node' or 'args' not in ev: continue
    a=ev['args']
    if 'output_type_shape' not in a: continue
    nm=ev.get('name').replace('_kernel_time','')
    for sh in a['output_type_shape']:
        for dt,dims in sh.items():
            n=math.prod(dims) if dims else 1
            cur=maxmem.get(nm,(0,dt)); maxmem[nm]=(n,dt) if n>cur[0] else cur
for k,v in sorted(maxmem.items(),key=lambda x:-(x[1][0])):
    print(k, v)
