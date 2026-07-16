#!/usr/bin/env python3
"""Build an exact opset-10 indexed two-bar ray model for task 148."""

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

TASK = 148
OUT_DIR = ROOT / "data" / "processed" / "wf2_indexed_bar_rays"
MODEL_PATH = OUT_DIR / "models" / f"task{TASK:03d}.onnx"


def tensor(name: str, value, dtype=np.float32):
    return numpy_helper.from_array(np.asarray(value, dtype=dtype), name=name)


def make_model() -> onnx.ModelProto:
    inp = onnx.helper.make_tensor_value_info("input", U._DATA_TYPE, U._GRID_SHAPE)
    out = onnx.helper.make_tensor_value_info("output", U._DATA_TYPE, U._GRID_SHAPE)
    iota_r = np.arange(30, dtype=np.float32).reshape(1, 1, 30, 1)
    iota_c = np.arange(30, dtype=np.float32).reshape(1, 1, 1, 30)
    ch2 = np.zeros((1, 10, 1, 1), np.float32); ch2[0, 2] = 1
    ch4 = np.zeros((1, 10, 1, 1), np.float32); ch4[0, 4] = 1
    ch8 = np.zeros((1, 10, 1, 1), np.float32); ch8[0, 8] = 1
    ch0 = np.zeros((1, 10, 1, 1), np.float32); ch0[0, 0] = 1
    initializers = [
        tensor("iota_r", iota_r), tensor("iota_c", iota_c),
        tensor("src_rows", np.arange(30, dtype=np.float32).reshape(1, 1, 1, 30)),
        tensor("one", 1.0), tensor("big", 100.0),
        tensor("ch0", ch0), tensor("ch2", ch2), tensor("ch4", ch4), tensor("ch8", ch8),
        tensor("idx2", [2], np.int64), tensor("idx8", [8], np.int64),
    ]
    ns: list[onnx.NodeProto] = []

    def op(kind, xs, y, **attrs):
        ns.append(onnx.helper.make_node(kind, xs, [y], **attrs)); return y
    def add(a,b,y): return op("Add",[a,b],y)
    def sub(a,b,y): return op("Sub",[a,b],y)
    def mul(a,b,y): return op("Mul",[a,b],y)
    def clip(a,y): return op("Clip",[a],y,min=0.0,max=1.0)
    def onehot(axis, coord, p):
        d=sub(axis,coord,p+"_d"); q=mul(d,d,p+"_q"); return op("Relu",[sub("one",q,p+"_raw")],p)
    def inclusive(axis, lo, hi, p):
        ge=clip(add(sub(axis,lo,p+"_ge0"),"one",p+"_ge1"),p+"_ge")
        le=clip(add(sub(hi,axis,p+"_le0"),"one",p+"_le1"),p+"_le")
        return mul(ge,le,p)

    present=op("ReduceSum",["input"],"present",axes=[1],keepdims=1)
    bar=op("Gather",["input","idx2"],"bar",axis=1)
    marks=op("Gather",["input","idx8"],"marks",axis=1)

    # Bar length and the two vertical intervals.
    ccounts=op("ReduceSum",[bar],"ccounts",axes=[2],keepdims=1)
    length=op("ReduceMax",[ccounts],"length",axes=[3],keepdims=1)
    rcounts0=op("ReduceSum",[bar],"rcounts0",axes=[3],keepdims=1)
    rocc=clip(rcounts0,"rocc")
    rw=mul(rocc,"iota_r","rw")
    bottom_end=op("ReduceMax",[rw],"bottom_end",axes=[2],keepdims=1)
    rinv=sub("one",rocc,"rinv")
    rmasked=add(rw,mul(rinv,"big","rpen"),"rmasked")
    top_start=op("ReduceMin",[rmasked],"top_start",axes=[2],keepdims=1)
    bottom_start=add(sub(bottom_end,length,"bottom_minus_len"),"one","bottom_start")

    top_oh=onehot("iota_r",top_start,"top_oh")
    bot_oh=onehot("iota_r",bottom_start,"bot_oh")
    top_at_start=mul(bar,top_oh,"top_at_start")
    bot_at_start=mul(bar,bot_oh,"bot_at_start")
    top_col=op("ReduceSum",[mul(top_at_start,"iota_c","top_cw")],"top_col",axes=[2,3],keepdims=1)
    bottom_col=op("ReduceSum",[mul(bot_at_start,"iota_c","bot_cw")],"bottom_col",axes=[2,3],keepdims=1)
    top_is_left=clip(sub(bottom_col,top_col,"lr_diff"),"top_is_left")
    top_is_right=sub("one",top_is_left,"top_is_right")

    # Each marker's column, with a dynamic horizontal span from the near bar.
    mrow0=op("ReduceSum",[marks],"mrow0",axes=[3],keepdims=1)
    mrow=clip(mrow0,"mrow")
    marker_col=op("ReduceSum",[mul(marks,"iota_c","mark_cw")],"marker_col",axes=[3],keepdims=1)
    tc_plus=add(top_col,"one","tc_plus")
    mc_minus=sub(marker_col,"one","mc_minus")
    left_span=inclusive("iota_c",tc_plus,mc_minus,"left_span")
    mc_plus=add(marker_col,"one","mc_plus")
    tc_minus=sub(top_col,"one","tc_minus")
    right_span=inclusive("iota_c",mc_plus,tc_minus,"right_span")
    left_fill=mul(mul(left_span,mrow,"left_rows"),top_is_left,"left_fill")
    right_fill=mul(mul(right_span,mrow,"right_rows"),top_is_right,"right_fill")
    top_fill=clip(add(left_fill,right_fill,"top_fill0"),"top_fill")

    # Shift marker-row occupancy by the dynamic distance between bar starts.
    delta=sub(bottom_start,top_start,"delta")
    wanted_src=sub("iota_r",delta,"wanted_src")
    map_d=sub("src_rows",wanted_src,"map_d")
    map_q=mul(map_d,map_d,"map_q")
    row_map=op("Relu",[sub("one",map_q,"map_raw")],"row_map")
    mrow_t=op("Transpose",[mrow],"mrow_t",perm=[0,1,3,2])
    shifted=mul(row_map,mrow_t,"shifted")
    bottom_rows=op("ReduceSum",[shifted],"bottom_rows",axes=[3],keepdims=1)

    # The lower bar fires outward across the full active width.
    left_of_bottom=clip(sub(bottom_col,"iota_c","left_of_bottom_raw"),"left_of_bottom")
    right_of_bottom=clip(sub("iota_c",bottom_col,"right_of_bottom_raw"),"right_of_bottom")
    bottom_bar_right=top_is_left
    bottom_bar_left=top_is_right
    bottom_left_ray=mul(mul(bottom_rows,left_of_bottom,"bottom_left_rows"),bottom_bar_right,"bottom_left_ray")
    bottom_right_ray=mul(mul(bottom_rows,right_of_bottom,"bottom_right_rows"),bottom_bar_left,"bottom_right_ray")
    bottom_fill=clip(add(bottom_left_ray,bottom_right_ray,"bottom_fill0"),"bottom_fill")

    fill8=mul(clip(add(top_fill,bottom_fill,"fill8_raw"),"fill8"),present,"fill8_active")
    marker4=mul(marks,present,"marker4")
    bar2=mul(bar,present,"bar2")
    out2=mul(bar2,"ch2","out2")
    out4=mul(marker4,"ch4","out4")
    out8=mul(fill8,"ch8","out8")
    fg0=add(out2,out4,"fg0")
    fg=add(fg0,out8,"fg")
    anyfg=clip(op("ReduceSum",[fg],"anyfg0",axes=[1],keepdims=1),"anyfg")
    bgmask=sub(present,anyfg,"bgmask")
    bgout=mul(bgmask,"ch0","bgout")
    op("Add",[fg,bgout],"output")

    graph=onnx.helper.make_graph(ns,"wf2_indexed_bar_rays",[inp],[out],initializers)
    return onnx.helper.make_model(graph,ir_version=U._IR_VERSION,opset_imports=U._OPSET_IMPORTS)


def verify(path: Path, ex: dict):
    model=onnx.load(path); san=U.sanitize_model(model)
    opts=ort.SessionOptions(); opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.enable_profiling=True; opts.profile_file_prefix=str(OUT_DIR/"profile_task148")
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
             "rule":"Each 8 marker rays to the near upper 2-bar, becomes 4, and dynamically shifts its within-bar row to fire a full ray from the lower bar."}
    (OUT_DIR/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    if wrong: MODEL_PATH.unlink(missing_ok=True); return 1
    return 0

if __name__ == "__main__": raise SystemExit(main())
