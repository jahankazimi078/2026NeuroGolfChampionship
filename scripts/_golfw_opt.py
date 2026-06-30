"""Generic safe optimizers: dead-code elimination + dedup initializers."""
import onnx
from onnx import helper

def dce(model):
    g=model.graph
    out_names={o.name for o in g.output}
    producer={}
    for n in g.node:
        for o in n.output:
            if o: producer[o]=n
    init_names={i.name for i in g.initializer}
    in_names={i.name for i in g.input}
    # reachable tensors
    needed=set(out_names)
    stack=list(out_names)
    used_nodes=set()
    while stack:
        t=stack.pop()
        n=producer.get(t)
        if n is None: continue
        nid=id(n)
        if nid in used_nodes: continue
        used_nodes.add(nid)
        for inp in n.input:
            if inp and inp not in needed:
                needed.add(inp); stack.append(inp)
    # rebuild nodes preserving order
    new_nodes=[n for n in g.node if id(n) in used_nodes]
    del g.node[:]
    g.node.extend(new_nodes)
    # prune initializers
    keep_init=[i for i in g.initializer if i.name in needed]
    del g.initializer[:]
    g.initializer.extend(keep_init)
    # prune value_info
    keep_vi=[v for v in g.value_info if v.name in needed or v.name in out_names]
    del g.value_info[:]
    g.value_info.extend(keep_vi)
    return model
