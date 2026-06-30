import sys, numpy as np, onnx
from onnx import helper as h, TensorProto as TP, numpy_helper as nh
sys.path.insert(0,(str(__import__('pathlib').Path(__file__).resolve().parents[1]) + '/scripts'))
import cw2_C_cost as C

OUT=f'{C.ROOT}/data/processed/campaign_w2_C/models/task301.onnx'

def u8(n,v): return nh.from_array(np.array(v,np.uint8),n)
def i64(n,v): return nh.from_array(np.array(v,np.int64),n)
def f16(n,v): return nh.from_array(np.array(v,np.float16),n)

nodes=[]; inits=[]
inits.append(i64('rax2',[2])); inits.append(i64('rax3',[3]))
# --- collapse one-hot -> uint8 color grid (1,1,30,30) ---
w=np.arange(10,dtype=np.float32).reshape(1,10,1,1)
inits.append(nh.from_array(w,'cw'))
nodes.append(h.make_node('Conv',['input','cw'],['cg_f'],kernel_shape=[1,1]))  # 3600
nodes.append(h.make_node('Cast',['cg_f'],['cg'],to=TP.UINT8))  # (1,1,30,30) 900
# nonzero color mask
inits.append(u8('z',0))
nodes.append(h.make_node('Greater',['cg','z'],['nzb']))  # bool (1,1,30,30) 900
nodes.append(h.make_node('Cast',['nzb'],['nz'],to=TP.FLOAT16))  # (1,1,30,30) 1800

# --- real-cell rectangle: ReduceMax over channels of input>0 ---
nodes.append(h.make_node('ReduceMax',['input'],['realf'],axes=[1],keepdims=1))  # (1,1,30,30) 3600
inits.append(nh.from_array(np.array(0,np.float32),'zf'))
nodes.append(h.make_node('Greater',['realf','zf'],['realb']))  # bool (1,1,30,30) 900
nodes.append(h.make_node('Cast',['realb'],['realfp'],to=TP.FLOAT16))  # 1800

# --- per-row length L (count nonzero) as float16 column (1,1,30,1) ---
nodes.append(h.make_node('ReduceSum',['nz','rax3'],['Lcol'],keepdims=1))  # (1,1,30,1) f16 60
# per-row color = ReduceMax over cols of cg (uint8) -> (1,1,30,1) uint8
nodes.append(h.make_node('ReduceMax',['cg'],['Crow_u'],axes=[3],keepdims=1))  # (1,1,30,1) uint8 30
# H = number of grid rows = count rows with any real cell
nodes.append(h.make_node('ReduceMax',['realfp'],['rowreal'],axes=[3],keepdims=1))  # (1,1,30,1) f16 60
nodes.append(h.make_node('ReduceSum',['rowreal','rax2'],['Hc'],keepdims=1))  # (1,1,1,1) f16 scalar
# W = number of grid cols
nodes.append(h.make_node('ReduceMax',['realfp'],['colreal'],axes=[2],keepdims=1))  # (1,1,1,30) f16 60
nodes.append(h.make_node('ReduceSum',['colreal','rax3'],['Wc'],keepdims=1))  # (1,1,1,1) f16

# --- isbar[r] = L>0 ---
inits.append(f16('zh',0.0))
nodes.append(h.make_node('Greater',['Lcol','zh'],['isbarb']))  # bool (1,1,30,1)
nodes.append(h.make_node('Cast',['isbarb'],['isbar'],to=TP.FLOAT16))  # (1,1,30,1) f16 60
# nb = count bars
nodes.append(h.make_node('ReduceSum',['isbar','rax2'],['nbc'],keepdims=1))  # (1,1,1,1)

# --- rank[r] = sum_s isbar[s]*[ L[s]<L[r] or (L[s]==L[r] and s<r) ] ---
# Build pairwise on (30 x 30): rows index r (axis2), s (axis3). Reshape L to row-vec and col-vec.
# Lr: (1,1,30,1) already=Lcol ; Ls: (1,1,1,30)
inits.append(i64('shp_1_30',[1,1,1,30])); inits.append(i64('shp_30_1',[1,1,30,1]))
nodes.append(h.make_node('Reshape',['Lcol','shp_1_30'],['Ls']))     # (1,1,1,30) L[s]
nodes.append(h.make_node('Reshape',['isbar','shp_1_30'],['isbar_s']))# (1,1,1,30) isbar[s]
# Lr broadcast (1,1,30,1) vs Ls (1,1,1,30) -> (1,1,30,30)
nodes.append(h.make_node('Less',['Ls','Lcol'],['lt']))     # L[s] < L[r] bool (1,1,30,30)
nodes.append(h.make_node('Equal',['Ls','Lcol'],['eq']))    # L[s]==L[r]
# s<r : build index vectors
ar=np.arange(30,dtype=np.float16)
inits.append(nh.from_array(ar.reshape(1,1,30,1),'ridx_r'))  # r along axis2 (1,1,30,1)
inits.append(nh.from_array(ar.reshape(1,1,1,30),'ridx_s'))  # s along axis3 (1,1,1,30)
nodes.append(h.make_node('Less',['ridx_s','ridx_r'],['slt']))  # s<r bool (1,1,30,30)
nodes.append(h.make_node('And',['eq','slt'],['eqtie']))        # eq & s<r
nodes.append(h.make_node('Or',['lt','eqtie'],['before']))      # bool (1,1,30,30)
# need isbar_s as bool
nodes.append(h.make_node('Cast',['isbar_s'],['isbar_s_b'],to=TP.BOOL))
nodes.append(h.make_node('And',['before','isbar_s_b'],['beforebar']))  # (1,1,30,30) bool
nodes.append(h.make_node('Cast',['beforebar'],['beforef'],to=TP.FLOAT16))  # 1800
nodes.append(h.make_node('ReduceSum',['beforef','rax3'],['rankc'],keepdims=1))  # (1,1,30,1) rank[r] f16

# --- dest[r] = H - nb + rank ---  (only meaningful where isbar)
nodes.append(h.make_node('Sub',['Hc','nbc'],['Hmnb']))            # scalar (1,1,1,1)
nodes.append(h.make_node('Add',['rankc','Hmnb'],['destc']))       # (1,1,30,1) f16 dest row

# --- Build per-OUTPUT-row descriptors via permutation: for each output row dr,
#     find source bar r with dest[r]==dr. Use selection matrix Sel[dr, r] = isbar[r] & (dest[r]==dr).
# dr along axis2, r along axis3.
inits.append(nh.from_array(ar.reshape(1,1,30,1),'dridx'))  # dr (1,1,30,1)
nodes.append(h.make_node('Reshape',['destc','shp_1_30'],['dest_s']))  # (1,1,1,30) dest[r] as s-axis
nodes.append(h.make_node('Reshape',['isbar','shp_1_30'],['isbar_s2']))     # reuse
nodes.append(h.make_node('Equal',['dest_s','dridx'],['deq']))  # (1,1,30,30) dest[r]==dr
nodes.append(h.make_node('Cast',['isbar_s2'],['isbar_s2b'],to=TP.BOOL))
nodes.append(h.make_node('And',['deq','isbar_s2b'],['selb']))  # (1,1,30,30) bool
nodes.append(h.make_node('Cast',['selb'],['self16'],to=TP.FLOAT16))  # 1800 (30x30 perm)

# output-row length Lout[dr] = sum_r Sel[dr,r]*L[r]; color similar
nodes.append(h.make_node('Reshape',['Lcol','shp_1_30'],['Ls2']))  # L[r] as s (1,1,1,30)
nodes.append(h.make_node('Mul',['self16','Ls2'],['selL']))        # (1,1,30,30)
nodes.append(h.make_node('ReduceSum',['selL','rax3'],['Lout'],keepdims=1))  # (1,1,30,1) f16
# color: cast Crow to f16
nodes.append(h.make_node('Cast',['Crow_u'],['Crow_f'],to=TP.FLOAT16))  # (1,1,30,1)
nodes.append(h.make_node('Reshape',['Crow_f','shp_1_30'],['Cs']))  # (1,1,1,30)
nodes.append(h.make_node('Mul',['self16','Cs'],['selC']))
nodes.append(h.make_node('ReduceSum',['selC','rax3'],['Coutf'],keepdims=1))  # (1,1,30,1) f16

# --- render: output cell (dr,c) gets color Cout[dr] if c >= W - Lout[dr], else 0 ---
# col index c along axis3 (1,1,1,30)
inits.append(nh.from_array(np.arange(30,dtype=np.float16).reshape(1,1,1,30),'cidx'))
# threshold T[dr] = W - Lout[dr]  (1,1,30,1)
nodes.append(h.make_node('Sub',['Wc','Lout'],['Tcol']))   # (1,1,30,1)
nodes.append(h.make_node('GreaterOrEqual',['cidx','Tcol'],['rightb']))  # (1,1,30,30) c>=T
# also must be within actual width (c<W) and Lout>0
nodes.append(h.make_node('Less',['cidx','Wc'],['inW']))    # (1,1,30,30) bool
nodes.append(h.make_node('Greater',['Lout','zh'],['hasbar']))  # (1,1,30,1) bool
nodes.append(h.make_node('And',['rightb','inW'],['fillb0']))
nodes.append(h.make_node('And',['fillb0','hasbar'],['fillb']))  # (1,1,30,30) bool
# color grid: where fillb -> Cout(uint8) else 0
nodes.append(h.make_node('Cast',['Coutf'],['Cout_u'],to=TP.UINT8))  # (1,1,30,1) uint8
inits.append(u8('sent',255))
nodes.append(h.make_node('Where',['fillb','Cout_u','z'],['Mraw']))  # (1,1,30,30) uint8 (z=0)
# restrict to real rectangle so padded stays 0 (already 0). Build sentinel outside grid:
# padded cells (not real) should be all-zero one-hot. Mraw=0 there gives channel0=1 -> wrong. mask with realb.
nodes.append(h.make_node('Where',['realb','Mraw','sent'],['M2']))   # (1,1,30,30) uint8
# emit one-hot output (FREE)
rng=np.arange(10,dtype=np.uint8).reshape(1,10,1,1)
inits.append(nh.from_array(rng,'rng'))
nodes.append(h.make_node('Equal',['M2','rng'],['output']))  # (1,10,30,30) bool

inp=h.make_tensor_value_info('input',TP.FLOAT,[1,10,30,30])
out=h.make_tensor_value_info('output',TP.BOOL,[1,10,30,30])
nodes=[n for n in nodes if n is not None]
g=h.make_graph(nodes,'t301',[inp],[out],inits)
m=h.make_model(g,opset_imports=[h.make_operatorsetid("",13)])
m.ir_version=7
onnx.save(m,OUT)
print('saved')
w,mem,params=C.score_path(OUT,C.load(301))
print(f'task301 NEW wrong={w} mem={mem} params={params} cost={mem+params} pts={C.points(mem,params):.3f}')
