import sys, numpy as np, onnx
sys.path.insert(0,(str(__import__('pathlib').Path(__file__).resolve().parents[1]) + '/scripts'))
from onnx import helper, TensorProto, numpy_helper
import cw2_common as C

OUT=(str(__import__('pathlib').Path(__file__).resolve().parents[1]) + '/data/processed/campaign_w2_F/models/task093.onnx')
nodes=[]; inits=[]
C.collapse_plus1(nodes,inits,"gp")     # uint8 (1,1,30,30) color+1, padding=0

def k(name,val,dt=np.uint8): inits.append(numpy_helper.from_array(dt(val),name))
k("c6",6)   # color5+1 -> wall
k("c1",1)   # color0+1 -> bg
ize=numpy_helper.from_array(np.int32(0),"i0"); inits.append(ize)
inits.append(numpy_helper.from_array(np.array([3],np.int64),"axsum3"))
inits.append(numpy_helper.from_array(np.array([2],np.int64),"axsum2"))

# masks (1,1,30,30) bool
nodes.append(helper.make_node("Equal",["gp","c6"],["wall"]))          # wall
nodes.append(helper.make_node("Equal",["gp","c1"],["isbg"]))         # color0
nodes.append(helper.make_node("Greater",["gp","i0u"],["isreal"]))   # gp>0 real cell
k("i0u",0)
nodes.append(helper.make_node("Or",["wall","isbg"],["wallorbg"]))
nodes.append(helper.make_node("And",["isreal","wallorbg"],["nn_inv"]))  # real and (wall or bg)
nodes.append(helper.make_node("Not",["nn_inv"],["noise"]))          # noise = real & not(wall|bg)
# careful: padding gp=0 -> isreal false -> nn_inv false -> noise=Not(false)=true! must AND isreal
nodes.append(helper.make_node("And",["noise","isreal"],["noise2"]))
nodes.append(helper.make_node("Cast",["wall"],["wallu"],to=TensorProto.UINT8))
nodes.append(helper.make_node("Not",["isreal"],["notreal"]))
nodes.append(helper.make_node("Or",["wall","notreal"],["wallpad"]))
nodes.append(helper.make_node("Cast",["wallpad"],["wallpadu"],to=TensorProto.UINT8))

nodes.append(helper.make_node("Cast",["noise2"],["noiseu"],to=TensorProto.UINT8))

# ----- VERTICAL wall (full columns) -----
# colwall = wall true for all rows in that column -> ReduceMin over H(axis2)
nodes.append(helper.make_node("ReduceMin",["wallpadu"],["colwall_a"],axes=[2],keepdims=1))  # (1,1,1,30)
nodes.append(helper.make_node("ReduceMax",["wallu"],["colhas_u"],axes=[2],keepdims=1))
nodes.append(helper.make_node("Cast",["colwall_a"],["colwall_ab"],to=TensorProto.BOOL))
nodes.append(helper.make_node("Cast",["colhas_u"],["colhas_b"],to=TensorProto.BOOL))
nodes.append(helper.make_node("And",["colwall_ab","colhas_b"],["colwall_b2"]))
nodes.append(helper.make_node("Cast",["colwall_b2"],["colwall_u"],to=TensorProto.UINT8))
# is there a vertical wall at all?
nodes.append(helper.make_node("Cast",["colwall_u"],["colwall_i"],to=TensorProto.INT32))
# left region: columns left of first wall col. cum count of wall along cols forward:
k("axc",3,np.int64)
nodes.append(helper.make_node("CumSum",["colwall_i","axc"],["cw_fwd"]))   # (1,1,1,30)
nodes.append(helper.make_node("CumSum",["colwall_i","axc"],["cw_rev"],reverse=1))
# left of wall: cw_fwd==0 (no wall seen yet) AND a wall exists to the right (cw_rev>0)
nodes.append(helper.make_node("Equal",["cw_fwd","i0"],["cwf0"]))
nodes.append(helper.make_node("Greater",["cw_rev","i0"],["cwr_pos"]))
nodes.append(helper.make_node("And",["cwf0","cwr_pos"],["left_cols"]))  # (1,1,1,30) bool
# right of wall: cw_rev==0 AND cw_fwd>0
nodes.append(helper.make_node("Equal",["cw_rev","i0"],["cwr0"]))
nodes.append(helper.make_node("Greater",["cw_fwd","i0"],["cwf_pos"]))
nodes.append(helper.make_node("And",["cwr0","cwf_pos"],["right_cols"]))
# noise on left side per row: nl[r] = sum over left_cols of noise
# left noise grid = noise2 & left_cols(broadcast over rows)
nodes.append(helper.make_node("And",["noise2","left_cols"],["lnoise"]))   # (1,1,30,30)
nodes.append(helper.make_node("Cast",["lnoise"],["lnoise_i"],to=TensorProto.INT32))
nodes.append(helper.make_node("ReduceSum",["lnoise_i","axsum3"],["nl"],keepdims=1))  # (1,1,30,1)
# For each row, fill left bar: cells in left_cols, distance-from-wall <= nl.
# distance from wall (going leftward) at col c = number of left_cols columns from c..(wall-1) = reverse cumcount of left_cols
nodes.append(helper.make_node("Cast",["left_cols"],["leftc_i"],to=TensorProto.INT32))
nodes.append(helper.make_node("CumSum",["leftc_i","axc"],["ldist"],reverse=1))  # (1,1,1,30): cols remaining to wall
# bar fill if left_cols AND ldist<=nl AND ldist>0
nodes.append(helper.make_node("LessOrEqual",["ldist","nl"],["lle"]))      # broadcast (1,1,30,30)
nodes.append(helper.make_node("Greater",["ldist","i0"],["ldpos"]))
nodes.append(helper.make_node("And",["lle","ldpos"],["lbar0"]))
nodes.append(helper.make_node("And",["lbar0","left_cols"],["lbar"]))
# right side
nodes.append(helper.make_node("And",["noise2","right_cols"],["rnoise"]))
nodes.append(helper.make_node("Cast",["rnoise"],["rnoise_i"],to=TensorProto.INT32))
nodes.append(helper.make_node("ReduceSum",["rnoise_i","axsum3"],["nr"],keepdims=1))
nodes.append(helper.make_node("Cast",["right_cols"],["rightc_i"],to=TensorProto.INT32))
nodes.append(helper.make_node("CumSum",["rightc_i","axc"],["rdist"]))   # forward: cols from wall rightward
nodes.append(helper.make_node("LessOrEqual",["rdist","nr"],["rle"]))
nodes.append(helper.make_node("Greater",["rdist","i0"],["rdpos"]))
nodes.append(helper.make_node("And",["rle","rdpos"],["rbar0"]))
nodes.append(helper.make_node("And",["rbar0","right_cols"],["rbar"]))
nodes.append(helper.make_node("Or",["lbar","rbar"],["vbar"]))   # (1,1,30,30) vertical bars

# ----- HORIZONTAL wall (full rows) -----
nodes.append(helper.make_node("ReduceMin",["wallpadu"],["rowwall_a"],axes=[3],keepdims=1))  # (1,1,30,1)
nodes.append(helper.make_node("ReduceMax",["wallu"],["rowhas_u"],axes=[3],keepdims=1))
nodes.append(helper.make_node("Cast",["rowwall_a"],["rowwall_ab"],to=TensorProto.BOOL))
nodes.append(helper.make_node("Cast",["rowhas_u"],["rowhas_b"],to=TensorProto.BOOL))
nodes.append(helper.make_node("And",["rowwall_ab","rowhas_b"],["rowwall_b2"]))
nodes.append(helper.make_node("Cast",["rowwall_b2"],["rowwall_u"],to=TensorProto.UINT8))
nodes.append(helper.make_node("Cast",["rowwall_u"],["rowwall_i"],to=TensorProto.INT32))
k("axr",2,np.int64)
nodes.append(helper.make_node("CumSum",["rowwall_i","axr"],["rw_fwd"]))
nodes.append(helper.make_node("CumSum",["rowwall_i","axr"],["rw_rev"],reverse=1))
nodes.append(helper.make_node("Equal",["rw_fwd","i0"],["rwf0"]))
nodes.append(helper.make_node("Greater",["rw_rev","i0"],["rwr_pos"]))
nodes.append(helper.make_node("And",["rwf0","rwr_pos"],["up_rows"]))     # (1,1,30,1)
nodes.append(helper.make_node("Equal",["rw_rev","i0"],["rwr0"]))
nodes.append(helper.make_node("Greater",["rw_fwd","i0"],["rwf_pos"]))
nodes.append(helper.make_node("And",["rwr0","rwf_pos"],["dn_rows"]))
nodes.append(helper.make_node("And",["noise2","up_rows"],["unoise"]))
nodes.append(helper.make_node("Cast",["unoise"],["unoise_i"],to=TensorProto.INT32))
nodes.append(helper.make_node("ReduceSum",["unoise_i","axsum2"],["nu"],keepdims=1))  # (1,1,1,30)
nodes.append(helper.make_node("Cast",["up_rows"],["uprows_i"],to=TensorProto.INT32))
nodes.append(helper.make_node("CumSum",["uprows_i","axr"],["udist"],reverse=1))   # (1,1,30,1)
nodes.append(helper.make_node("LessOrEqual",["udist","nu"],["ule"]))
nodes.append(helper.make_node("Greater",["udist","i0"],["udpos"]))
nodes.append(helper.make_node("And",["ule","udpos"],["ubar0"]))
nodes.append(helper.make_node("And",["ubar0","up_rows"],["ubar"]))
nodes.append(helper.make_node("And",["noise2","dn_rows"],["dnoise"]))
nodes.append(helper.make_node("Cast",["dnoise"],["dnoise_i"],to=TensorProto.INT32))
nodes.append(helper.make_node("ReduceSum",["dnoise_i","axsum2"],["nd"],keepdims=1))
nodes.append(helper.make_node("Cast",["dn_rows"],["dnrows_i"],to=TensorProto.INT32))
nodes.append(helper.make_node("CumSum",["dnrows_i","axr"],["ddist"]))
nodes.append(helper.make_node("LessOrEqual",["ddist","nd"],["dle"]))
nodes.append(helper.make_node("Greater",["ddist","i0"],["ddpos"]))
nodes.append(helper.make_node("And",["dle","ddpos"],["dbar0"]))
nodes.append(helper.make_node("And",["dbar0","dn_rows"],["dbar"]))
nodes.append(helper.make_node("Or",["ubar","dbar"],["hbar"]))

# combine: any 5 cell = wall OR vbar OR hbar
nodes.append(helper.make_node("Or",["vbar","hbar"],["bars"]))
nodes.append(helper.make_node("Or",["bars","wall"],["is5_b"]))
# only fill within real cells (mask padding)
nodes.append(helper.make_node("And",["is5_b","isreal"],["is5"]))
# build gp_out (color+1): 6 where is5 else 1 where real else 0
k("c6b",6); k("c1b",1); k("c0b",0)
nodes.append(helper.make_node("Where",["isreal","c1b","c0b"],["base"]))   # real->1(bg) pad->0
nodes.append(helper.make_node("Where",["is5","c6b","base"],["gp_out"]))   # 5->6
C.emit_from_plus1(nodes,inits,"gp_out")
C.save(nodes,inits,OUT)
print("saved")
