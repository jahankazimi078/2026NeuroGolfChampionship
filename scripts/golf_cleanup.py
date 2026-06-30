"""Generic, semantics-preserving ONNX cleanup: dead-node elimination, common-subexpression
elimination, redundant-Identity removal, unused-initializer removal, opset trim.
Bit-identical outputs by construction. Returns a new ModelProto."""
import onnx, copy, hashlib
from onnx import helper

def _attr_key(node):
    parts=[]
    for a in sorted(node.attribute, key=lambda x:x.name):
        parts.append(a.name+"="+a.SerializeToString().hex())
    return "|".join(parts)

def cleanup(model):
    m=copy.deepcopy(model)
    g=m.graph
    out_names={o.name for o in g.output}

    # --- remove redundant Identity nodes (rewire consumers x<-Identity(x)) if output not a graph output ---
    changed=True
    while changed:
        changed=False
        idmap={}
        for n in list(g.node):
            if n.op_type=="Identity" and n.output[0] not in out_names:
                idmap[n.output[0]]=n.input[0]
        if idmap:
            # resolve chains
            def res(x):
                seen=set()
                while x in idmap and x not in seen: seen.add(x); x=idmap[x]
                return x
            for n in g.node:
                for i,inp in enumerate(n.input):
                    if inp in idmap: n.input[i]=res(inp); changed=True
            # drop the identity nodes
            keep=[n for n in g.node if not (n.op_type=="Identity" and n.output[0] in idmap)]
            del g.node[:]; g.node.extend(keep)

    # --- CSE: merge nodes with identical (op_type, inputs, attrs); iterate ---
    changed=True
    while changed:
        changed=False
        seen={}; remap={}
        for n in g.node:
            key=(n.op_type, tuple(n.input), _attr_key(n), len(n.output))
            if key in seen and len(n.output)==len(seen[key]):
                for a,b in zip(n.output, seen[key]):
                    if a and b and a not in out_names: remap[a]=b
            else:
                seen[key]=list(n.output)
        if remap:
            keep=[]
            for n in g.node:
                if any(o in remap for o in n.output) and all((o in remap) or (not o) for o in n.output):
                    continue
                for i,inp in enumerate(n.input):
                    if inp in remap: n.input[i]=remap[inp]
                keep.append(n)
            # also rewire remaining consumers
            for n in keep:
                for i,inp in enumerate(n.input):
                    if inp in remap: n.input[i]=remap[inp]
            del g.node[:]; g.node.extend(keep); changed=True

    # --- dedup identical initializers ---
    by_hash={}; init_remap={}
    for init in g.initializer:
        h=hashlib.md5(init.SerializeToString().replace(init.name.encode(),b"")).hexdigest()+str(list(init.dims))+str(init.data_type)
        if h in by_hash: init_remap[init.name]=by_hash[h]
        else: by_hash[h]=init.name
    if init_remap:
        for n in g.node:
            for i,inp in enumerate(n.input):
                if inp in init_remap: n.input[i]=init_remap[inp]

    # --- DCE: keep only nodes/inits reachable backward from outputs ---
    needed=set(out_names); changed=True
    producers={}
    for n in g.node:
        for o in n.output:
            if o: producers[o]=n
    # iterate
    frontier=set(out_names)
    while frontier:
        nf=set()
        for t in frontier:
            n=producers.get(t)
            if n:
                for inp in n.input:
                    if inp and inp not in needed: needed.add(inp); nf.add(inp)
        frontier=nf
    keep=[n for n in g.node if any(o in needed for o in n.output)]
    del g.node[:]; g.node.extend(keep)
    keepinit=[init for init in g.initializer if init.name in needed]
    del g.initializer[:]; g.initializer.extend(keepinit)
    # clear stale value_info (memory accounting uses profiler trace anyway; stale shapes can inflate)
    del g.value_info[:]
    # trim opsets to standard
    keepops=[o for o in m.opset_import if o.domain in ("","ai.onnx")]
    if keepops: del m.opset_import[:]; m.opset_import.extend(keepops)
    return m

if __name__=="__main__":
    import sys
    sys.path.insert(0,'scripts'); from golf_equiv import score_model, equivalent
    src="best_solution/runs/53566061/models/task118.onnx"
    m=cleanup(onnx.load(src)); onnx.save(m,"/tmp/clean118.onnx")
    print("118 orig:", score_model(src,118))
    print("118 clean:", score_model("/tmp/clean118.onnx",118))
    print("118 equiv:", equivalent("/tmp/clean118.onnx",src,118,n=1000))
