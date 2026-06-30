"""Golf task076: dead-node elimination + common-subexpression elimination (CSE).
The graph is auto-generated and contains duplicate subexpressions and unused Adds.
Removing them reduces the number of distinct intermediate tensors (memory) without
changing semantics. Verified exact via the harness."""
import sys, json, onnx, copy
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
sys.path.insert(0, f'{ROOT}/data/raw/neurogolf-2026/neurogolf_utils')

SRC=f'{ROOT}/best_solution/runs/53646685/models/task076.onnx'
OUT=f'{ROOT}/data/processed/golfw_c2/models/task076.onnx'

def node_sig(n):
    attrs=tuple(sorted((a.name,a.SerializeToString()) for a in n.attribute))
    return (n.op_type, tuple(n.input), attrs)

def cse_dce(model):
    g=model.graph
    changed=True
    while changed:
        changed=False
        # CSE: map duplicate node-output -> canonical output
        seen={}; remap={}
        new_nodes=[]
        for n in g.node:
            s=node_sig(n)
            if s in seen and len(n.output)==1:
                remap[n.output[0]]=seen[s]
                changed=True
                continue  # drop duplicate
            seen[s]=n.output[0] if len(n.output)==1 else None
            new_nodes.append(n)
        if remap:
            for n in new_nodes:
                for i in range(len(n.input)):
                    if n.input[i] in remap:
                        n.input[i]=remap[n.input[i]]
            for o in g.output:
                if o.name in remap: o.name=remap[o.name]
        del g.node[:]; g.node.extend(new_nodes)
        # DCE: drop nodes whose outputs are never consumed
        consumed=set(o.name for o in g.output)
        for n in g.node:
            for i in n.input: consumed.add(i)
        keep=[n for n in g.node if any(o in consumed for o in n.output if o)]
        if len(keep)!=len(g.node):
            changed=True
            del g.node[:]; g.node.extend(keep)
    # prune value_info for removed tensors
    live=set()
    for n in g.node:
        for o in n.output:
            if o: live.add(o)
    for i in g.input: live.add(i.name)
    for o in g.output: live.add(o.name)
    vis=[v for v in g.value_info if v.name in live]
    del g.value_info[:]; g.value_info.extend(vis)
    return model

m=onnx.load(SRC)
print("before nodes:",len(m.graph.node))
m=cse_dce(m)
print("after  nodes:",len(m.graph.node))
onnx.save(m, OUT)
print("saved", OUT)
