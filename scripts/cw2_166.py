import sys, numpy as np, onnx
sys.path.insert(0,(str(__import__('pathlib').Path(__file__).resolve().parents[1]) + '/scripts'))
from onnx import helper, TensorProto, numpy_helper
import cw2_common as C

OUT=(str(__import__('pathlib').Path(__file__).resolve().parents[1]) + '/data/processed/campaign_w2_F/models/task166.onnx')
nodes=[]; inits=[]
# gp = color+1 (uint8 1,1,30,30), padding=0
C.collapse_plus1(nodes,inits,"gp")    # uint8 (1,1,30,30)
# m8: gp==9 (color8+1)
inits.append(numpy_helper.from_array(np.uint8(9),"c9"))   # 8+1
inits.append(numpy_helper.from_array(np.uint8(1),"c1"))   # 0+1 (bg)
inits.append(numpy_helper.from_array(np.uint8(3),"c3"))   # 2+1 (fill color)
nodes.append(helper.make_node("Equal",["gp","c9"],["m8"]))   # bool (1,1,30,30)
nodes.append(helper.make_node("Cast",["m8"],["m8u"],to=TensorProto.UINT8))
nodes.append(helper.make_node("ReduceMax",["m8u"],["rowany_u"],axes=[2],keepdims=1))  # (1,1,30,1)
nodes.append(helper.make_node("Cast",["rowany_u"],["rowany"],to=TensorProto.INT32))
inits.append(numpy_helper.from_array(np.array([2],np.int64),"axr"))  # row axis (H) for 4D
nodes.append(helper.make_node("CumSum",["rowany","axr"],["rfwd"]))
nodes.append(helper.make_node("CumSum",["rowany","axr"],["rrev"],reverse=1))
inits.append(numpy_helper.from_array(np.int32(0),"i0"))
nodes.append(helper.make_node("Greater",["rfwd","i0"],["rf_b"]))
nodes.append(helper.make_node("Greater",["rrev","i0"],["rr_b"]))
nodes.append(helper.make_node("And",["rf_b","rr_b"],["rowin"]))   # bool (1,1,30,1)
nodes.append(helper.make_node("ReduceMax",["m8u"],["colany_u"],axes=[3],keepdims=1))  # (1,1,1,30)
nodes.append(helper.make_node("Cast",["colany_u"],["colany"],to=TensorProto.INT32))
inits.append(numpy_helper.from_array(np.array([3],np.int64),"axc"))
nodes.append(helper.make_node("CumSum",["colany","axc"],["cfwd"]))
nodes.append(helper.make_node("CumSum",["colany","axc"],["crev"],reverse=1))
nodes.append(helper.make_node("Greater",["cfwd","i0"],["cf_b"]))
nodes.append(helper.make_node("Greater",["crev","i0"],["cr_b"]))
nodes.append(helper.make_node("And",["cf_b","cr_b"],["colin"]))   # bool (1,1,1,30)
nodes.append(helper.make_node("And",["rowin","colin"],["box"]))   # (1,1,30,30)
nodes.append(helper.make_node("Equal",["gp","c1"],["isbg"]))      # bg = color0 = gp==1
nodes.append(helper.make_node("And",["isbg","box"],["fill"]))
nodes.append(helper.make_node("Where",["fill","c3","gp"],["oidx"]))  # uint8 (1,1,30,30) color+1
C.emit_from_plus1(nodes,inits,"oidx")
C.save(nodes,inits,OUT)
print("saved")
