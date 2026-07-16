#!/usr/bin/env python3
"""Task 310: crop the square patch bordered by the least-frequent color."""
from __future__ import annotations
import json, math, os, sys
from pathlib import Path
import numpy as np
import onnx, onnxruntime as ort
from onnx import numpy_helper

ROOT=Path(__file__).resolve().parents[1]
UTILS=ROOT/'data/raw/neurogolf-2026/neurogolf_utils'
os.environ.setdefault('MPLCONFIGDIR','/tmp/matplotlib'); sys.path.insert(0,str(UTILS))
import neurogolf_utils as U
TASK=310; OUT=ROOT/'data/processed/wf2_rare_patch_crop'; MODEL=OUT/'models'/f'task{TASK:03d}.onnx'

def predict(a:np.ndarray)->np.ndarray:
    counts=np.bincount(a.ravel(),minlength=10); present=np.where(counts>0)[0]
    color=int(present[np.argmin(counts[present])]); p=np.argwhere(a==color)
    (r0,c0),(r1,c1)=p.min(0),p.max(0)
    return a[r0:r1+1,c0:c1+1]

def make_model():
    inp=onnx.helper.make_tensor_value_info('input',U._DATA_TYPE,U._GRID_SHAPE)
    out=onnx.helper.make_tensor_value_info('output',U._DATA_TYPE,U._GRID_SHAPE)
    ch=np.arange(10,dtype=np.int64).reshape(1,10,1,1)
    rr=np.arange(30,dtype=np.float32)
    inits=[numpy_helper.from_array(ch,'ch'),numpy_helper.from_array(rr.reshape(1,1,30,1),'r4'),numpy_helper.from_array(rr.reshape(1,1,1,30),'c4'),numpy_helper.from_array(rr.reshape(30,1),'out_i'),numpy_helper.from_array(rr.reshape(1,30),'in_i'),numpy_helper.from_array(np.array(1,np.float32),'one'),numpy_helper.from_array(np.array(100,np.float32),'big')]
    n=[
      onnx.helper.make_node('ReduceSum',['input'],['counts'],axes=[2,3],keepdims=1),
      onnx.helper.make_node('Clip',['counts'],['has'],min=0.,max=1.),
      onnx.helper.make_node('Sub',['one','has'],['absent']),
      onnx.helper.make_node('Mul',['absent','big'],['penalty']),
      onnx.helper.make_node('Add',['counts','penalty'],['score']),
      onnx.helper.make_node('ArgMin',['score'],['rare'],axis=1,keepdims=1),
      onnx.helper.make_node('Equal',['rare','ch'],['sel_b']),
      onnx.helper.make_node('Cast',['sel_b'],['sel'],to=onnx.TensorProto.FLOAT),
      onnx.helper.make_node('Mul',['input','sel'],['rare_ch']),
      onnx.helper.make_node('ReduceSum',['rare_ch'],['rare_m'],axes=[1],keepdims=1),
      onnx.helper.make_node('ReduceSum',['rare_m'],['rp0'],axes=[3],keepdims=1),
      onnx.helper.make_node('Clip',['rp0'],['rp'],min=0.,max=1.),
      onnx.helper.make_node('ReduceSum',['rare_m'],['cp0'],axes=[2],keepdims=1),
      onnx.helper.make_node('Clip',['cp0'],['cp'],min=0.,max=1.),
      onnx.helper.make_node('Mul',['rp','r4'],['rw']),
      onnx.helper.make_node('Sub',['one','rp'],['rnot']),
      onnx.helper.make_node('Mul',['rnot','big'],['rpen']),
      onnx.helper.make_node('Add',['rw','rpen'],['rmasked']),
      onnx.helper.make_node('ReduceMin',['rmasked'],['r0'],axes=[2],keepdims=1),
      onnx.helper.make_node('ReduceMax',['rw'],['r1'],axes=[2],keepdims=1),
      onnx.helper.make_node('Mul',['cp','c4'],['cw']),
      onnx.helper.make_node('Sub',['one','cp'],['cnot']),
      onnx.helper.make_node('Mul',['cnot','big'],['cpen']),
      onnx.helper.make_node('Add',['cw','cpen'],['cmasked']),
      onnx.helper.make_node('ReduceMin',['cmasked'],['c0'],axes=[3],keepdims=1),
      onnx.helper.make_node('ReduceMax',['cw'],['c1'],axes=[3],keepdims=1),
      onnx.helper.make_node('Sub',['r1','r0'],['hm1']),onnx.helper.make_node('Add',['hm1','one'],['h']),
      onnx.helper.make_node('Sub',['c1','c0'],['wm1']),onnx.helper.make_node('Add',['wm1','one'],['w']),
      onnx.helper.make_node('Add',['out_i','r0'],['rwant']),onnx.helper.make_node('Sub',['in_i','rwant'],['rd']),onnx.helper.make_node('Mul',['rd','rd'],['rd2']),onnx.helper.make_node('Sub',['one','rd2'],['mr0']),onnx.helper.make_node('Relu',['mr0'],['Mr']),
      onnx.helper.make_node('MatMul',['Mr','input'],['rshift']),
      onnx.helper.make_node('Add',['in_i','c0'],['cwant']),onnx.helper.make_node('Sub',['out_i','cwant'],['cd']),onnx.helper.make_node('Mul',['cd','cd'],['cd2']),onnx.helper.make_node('Sub',['one','cd2'],['mc0']),onnx.helper.make_node('Relu',['mc0'],['Mc']),
      onnx.helper.make_node('MatMul',['rshift','Mc'],['shifted']),
      onnx.helper.make_node('Sub',['h','r4'],['hr']),onnx.helper.make_node('Clip',['hr'],['rkeep'],min=0.,max=1.),
      onnx.helper.make_node('Sub',['w','c4'],['wc']),onnx.helper.make_node('Clip',['wc'],['ckeep'],min=0.,max=1.),
      onnx.helper.make_node('Mul',['rkeep','ckeep'],['keep']),onnx.helper.make_node('Mul',['shifted','keep'],['output'])]
    return onnx.helper.make_model(onnx.helper.make_graph(n,'rare_patch_crop',[inp],[out],inits),ir_version=U._IR_VERSION,opset_imports=U._OPSET_IMPORTS)

def main():
    data=json.loads((ROOT/f'data/raw/neurogolf-2026/task{TASK:03d}.json').read_text()); examples=data['train']+data['test']+data['arc-gen']
    assert all(np.array_equal(predict(np.array(e['input'])),np.array(e['output'])) for e in examples)
    MODEL.parent.mkdir(parents=True,exist_ok=True); onnx.save(make_model(),MODEL)
    san=U.sanitize_model(onnx.load(MODEL)); opt=ort.SessionOptions();opt.enable_profiling=True;opt.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL;opt.profile_file_prefix=str(OUT/'profile')
    sess=ort.InferenceSession(san.SerializeToString(),opt); r1,w1,_=U.verify_subset(sess,data['train']+data['test']);r2,w2,_=U.verify_subset(sess,data['arc-gen']);trace=sess.end_profiling();mem,params=U.score_network(san,trace);pts=max(1.,25-math.log(mem+params))
    result={'task':TASK,'wrong_count':w1+w2,'right_count':r1+r2,'memory':mem,'params':params,'estimated_points':pts,'model_path':str(MODEL),'rule':'Crop the square bordered by the least-frequent input color.'};(OUT/'metrics.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2));return 0 if w1+w2==0 else 1
if __name__=='__main__':raise SystemExit(main())
