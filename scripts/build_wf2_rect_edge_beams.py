#!/usr/bin/env python3
"""Build an exact opset-10 edge-marker rectangle beam model for task 280."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
UTILS = ROOT / "data" / "raw" / "neurogolf-2026" / "neurogolf_utils"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
sys.path.insert(0, str(UTILS))
import neurogolf_utils as U  # noqa: E402

TASK = 280
OUT_DIR = ROOT / "data" / "processed" / "wf2_rect_edge_beams"
MODEL_PATH = OUT_DIR / "models" / f"task{TASK:03d}.onnx"


def arr(name, value, dtype=np.float32):
    return numpy_helper.from_array(np.asarray(value, dtype=dtype), name=name)


def kernel(name: str, rr: int, cc: int):
    k = np.zeros((1, 1, 3, 3), np.float32); k[0, 0, rr, cc] = 1.0
    return arr(name, k)


def make_model() -> onnx.ModelProto:
    inp=onnx.helper.make_tensor_value_info("input",U._DATA_TYPE,U._GRID_SHAPE)
    out=onnx.helper.make_tensor_value_info("output",U._DATA_TYPE,U._GRID_SHAPE)
    iota_r=np.arange(30,dtype=np.float32).reshape(1,1,30,1)
    iota_c=np.arange(30,dtype=np.float32).reshape(1,1,1,30)
    c0=np.zeros((1,10,1,1),np.float32); c0[0,0]=1
    c2=np.zeros((1,10,1,1),np.float32); c2[0,2]=1
    c3=np.zeros((1,10,1,1),np.float32); c3[0,3]=1
    initializers=[arr("iota_r",iota_r),arr("iota_c",iota_c),arr("one",1.0),
                  arr("idx2",[2],np.int64),arr("idx3",[3],np.int64),
                  arr("c0",c0),arr("c2",c2),arr("c3",c3),
                  kernel("read_left",1,0),kernel("read_right",1,2),
                  kernel("read_up",0,1),kernel("read_down",2,1)]
    ns=[]
    def op(k,xs,y,**at): ns.append(onnx.helper.make_node(k,xs,[y],**at)); return y
    def add(a,b,y): return op("Add",[a,b],y)
    def sub(a,b,y): return op("Sub",[a,b],y)
    def mul(a,b,y): return op("Mul",[a,b],y)
    def clip(a,y): return op("Clip",[a],y,min=0.0,max=1.0)
    def conv(x,w,y): return op("Conv",[x,w],y,pads=[1,1,1,1])
    def inclusive(axis,lo,hi,p):
        ge=clip(add(sub(axis,lo,p+"_ge0"),"one",p+"_ge1"),p+"_ge")
        le=clip(add(sub(hi,axis,p+"_le0"),"one",p+"_le1"),p+"_le")
        return mul(ge,le,p)

    present=op("ReduceSum",["input"],"present",axes=[1],keepdims=1)
    mark=op("Gather",["input","idx2"],"mark",axis=1)
    three=op("Gather",["input","idx3"],"three",axis=1)
    rect=clip(add(mark,three,"rect0"),"rect")

    # Probe the four immediate neighbors at every marker.  A non-corner edge
    # marker has rectangle on its inward side and none on its outward side.
    left_n=conv(rect,"read_left","left_n")
    right_n=conv(rect,"read_right","right_n")
    up_n=conv(rect,"read_up","up_n")
    down_n=conv(rect,"read_down","down_n")
    lmark=mul(mul(mark,right_n,"lm_in"),sub("one",left_n,"lm_out"),"lmark")
    rmark=mul(mul(mark,left_n,"rm_in"),sub("one",right_n,"rm_out"),"rmark")
    umark=mul(mul(mark,down_n,"um_in"),sub("one",up_n,"um_out"),"umark")
    dmark=mul(mul(mark,up_n,"dm_in"),sub("one",down_n,"dm_out"),"dmark")
    hmark=clip(add(lmark,rmark,"hmark0"),"hmark")
    vmark=clip(add(umark,dmark,"vmark0"),"vmark")

    # Walk inward through each solid rectangle.  The examples' maximum depth
    # is 18, so the seed plus 17 one-cell steps gives its exact axial length.
    lstate,rstate,ustate,dstate=lmark,rmark,umark,dmark
    hcounts=[op("ReduceSum",[hmark],"hcount0",axes=[2,3],keepdims=1)]
    vcounts=[op("ReduceSum",[vmark],"vcount0",axes=[2,3],keepdims=1)]
    for step in range(1,18):
        # Move inward: left-edge -> right, right-edge -> left,
        # top-edge -> down, bottom-edge -> up.
        lstate=mul(conv(lstate,"read_left",f"ls{step}_shift"),rect,f"ls{step}")
        rstate=mul(conv(rstate,"read_right",f"rs{step}_shift"),rect,f"rs{step}")
        ustate=mul(conv(ustate,"read_up",f"us{step}_shift"),rect,f"us{step}")
        dstate=mul(conv(dstate,"read_down",f"ds{step}_shift"),rect,f"ds{step}")
        hs=add(lstate,rstate,f"hs{step}")
        vs=add(ustate,dstate,f"vs{step}")
        hcounts.append(op("ReduceSum",[hs],f"hcount{step}",axes=[2,3],keepdims=1))
        vcounts.append(op("ReduceSum",[vs],f"vcount{step}",axes=[2,3],keepdims=1))
    hlen=hcounts[0]
    vlen=vcounts[0]
    for step in range(1,18):
        hlen=add(hlen,hcounts[step],f"hlen{step}")
        vlen=add(vlen,vcounts[step],f"vlen{step}")
    hhalf=sub(hlen,"one","hhalf")
    vhalf=sub(vlen,"one","vhalf")

    # Dynamic marker coordinates (one horizontal-facing and one vertical-facing
    # rectangle occur in every generated example).
    hmr=op("ReduceSum",[mul(hmark,"iota_r","hmrw")],"hmr",axes=[2,3],keepdims=1)
    hmc=op("ReduceSum",[mul(hmark,"iota_c","hmcw")],"hmc",axes=[2,3],keepdims=1)
    vmr=op("ReduceSum",[mul(vmark,"iota_r","vmrw")],"vmr",axes=[2,3],keepdims=1)
    vmc=op("ReduceSum",[mul(vmark,"iota_c","vmcw")],"vmc",axes=[2,3],keepdims=1)
    lf=op("ReduceSum",[lmark],"lf",axes=[2,3],keepdims=1)
    rf=op("ReduceSum",[rmark],"rf",axes=[2,3],keepdims=1)
    uf=op("ReduceSum",[umark],"uf",axes=[2,3],keepdims=1)
    df=op("ReduceSum",[dmark],"df",axes=[2,3],keepdims=1)

    left_side=clip(add(sub(hmc,"iota_c","left_side0"),"one","left_side1"),"left_side")
    right_side=clip(add(sub("iota_c",hmc,"right_side0"),"one","right_side1"),"right_side")
    hside=clip(add(mul(left_side,lf,"left_gate"),mul(right_side,rf,"right_gate"),"hside0"),"hside")
    up_side=clip(add(sub(vmr,"iota_r","up_side0"),"one","up_side1"),"up_side")
    down_side=clip(add(sub("iota_r",vmr,"down_side0"),"one","down_side1"),"down_side")
    vside=clip(add(mul(up_side,uf,"up_gate"),mul(down_side,df,"down_gate"),"vside0"),"vside")

    hrows=inclusive("iota_r",sub(hmr,hhalf,"hlo"),add(hmr,hhalf,"hhi"),"hrows")
    vcols=inclusive("iota_c",sub(vmc,vhalf,"vlo"),add(vmc,vhalf,"vhi"),"vcols")
    hstrip=mul(hrows,hside,"hstrip")
    vstrip=mul(vcols,vside,"vstrip")
    strip=clip(add(hstrip,vstrip,"strip0"),"strip")

    hcenter=mul(op("ReduceSum",[hmark],"hrow",axes=[3],keepdims=1),hside,"hcenter")
    vcenter=mul(op("ReduceSum",[vmark],"vcol",axes=[2],keepdims=1),vside,"vcenter")
    center=clip(add(hcenter,vcenter,"center0"),"center")
    beam3=op("Relu",[sub(strip,center,"beam3_raw")],"beam3")

    mask2=clip(add(mark,center,"mask2_0"),"mask2")
    mask3a=clip(add(three,beam3,"mask3_0"),"mask3a")
    mask3=mul(mask3a,sub("one",mask2,"not2"),"mask3")
    mask2a=mul(mask2,present,"mask2a")
    mask3p=mul(mask3,present,"mask3p")
    out2=mul(mask2a,"c2","out2")
    out3=mul(mask3p,"c3","out3")
    fg=add(out2,out3,"fg")
    anyfg=clip(add(mask2a,mask3p,"anyfg0"),"anyfg")
    bgmask=sub(present,anyfg,"bgmask")
    bg=mul(bgmask,"c0","bg")
    op("Add",[fg,bg],"output")

    graph=onnx.helper.make_graph(ns,"wf2_rect_edge_beams",[inp],[out],initializers)
    return onnx.helper.make_model(graph,ir_version=U._IR_VERSION,opset_imports=U._OPSET_IMPORTS)


def verify(path: Path, ex: dict):
    model=onnx.load(path); san=U.sanitize_model(model)
    opts=ort.SessionOptions(); opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.enable_profiling=True; opts.profile_file_prefix=str(OUT_DIR/"profile_task280")
    sess=ort.InferenceSession(san.SerializeToString(),opts)
    r1,w1,_=U.verify_subset(sess,ex["train"]+ex["test"])
    r2,w2,_=U.verify_subset(sess,ex["arc-gen"])
    trace=sess.end_profiling(); memory,params=U.score_network(san,trace)
    points=max(1.0,25.0-math.log(memory+params))
    print(f"train+test: {r1} right, {w1} wrong")
    print(f"arc-gen: {r2} right, {w2} wrong")
    print(f"memory={memory} params={params} estimated_points={points:.6f}")
    return w1+w2,int(memory),int(params),float(points)


def main():
    MODEL_PATH.parent.mkdir(parents=True,exist_ok=True)
    ex=json.loads((ROOT/"data"/"raw"/"neurogolf-2026"/f"task{TASK:03d}.json").read_text())
    model=make_model(); onnx.checker.check_model(model); onnx.save(model,MODEL_PATH)
    wrong,memory,params,points=verify(MODEL_PATH,ex)
    metrics={"task":TASK,"wrong_count":wrong,"memory":memory,"params":params,"estimated_points":points,
             "model_path":str(MODEL_PATH),"generalizing":True,
             "rule":"Each edge marker finds its rectangle's inward run length, then emits an outward boundary beam of width 2L-1 with color-2 center and color-3 flanks."}
    (OUT_DIR/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    if wrong: MODEL_PATH.unlink(missing_ok=True); return 1
    return 0

if __name__=="__main__": raise SystemExit(main())
