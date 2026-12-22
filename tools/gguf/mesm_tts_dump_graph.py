#!/usr/bin/env python3
"""Dump an ONNX graph as a readable, shape-annotated topological listing.

Usage: dump_graph.py model.onnx [--start NODE] [--count N] [--full]
Marks: [W] weight initializer consumed, [D] dynamic shape.
"""
import argparse, onnx
import numpy as np
from onnx import TensorProto, numpy_helper, shape_inference

DT = TensorProto.DataType.Name

def fmt_dims(dims):
    out = []
    for d in dims:
        if d.HasField('dim_value'): out.append(str(d.dim_value))
        elif d.HasField('dim_param'): out.append(d.dim_param)
        else: out.append('?')
    return '[' + ','.join(out) + ']'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--count', type=int, default=100)
    ap.add_argument('--full', action='store_true', help='print all inputs incl constants')
    a = ap.parse_args()
    m = onnx.load(a.model)
    try:
        m = shape_inference.infer_shapes(m, strict_mode=False)
    except Exception as e:
        print('shape inference failed:', e)
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    vi = {}
    for v in list(g.value_info) + list(g.output) + list(g.input):
        t = v.type.tensor_type
        vi[v.name] = (DT(t.elem_type), [d.dim_value if d.HasField('dim_value') else (d.dim_param or '?') for d in t.shape.dim])
    for n_i, n in enumerate(g.node):
        if n_i < a.start: continue
        if n_i >= a.start + a.count: break
        ins = []
        for x in n.input:
            if not x: ins.append(''); continue
            if x in inits:
                i = inits[x]
                tag = f"W:{DT(i.data_type)}{tuple(i.dims)}"
                if x in vi: tag += str(vi[x][1])
                ins.append(tag)
            elif not a.full and x not in vi:
                ins.append(x)
            else:
                d, dims = vi.get(x, ('?', ['?']))
                ins.append(f"{x}:{dims}")
        attrs = []
        for at in n.attribute:
            if at.type == onnx.AttributeProto.TENSOR and at.t:
                vals = None
                for f in ('ints','int64s','int32s','floats','strings'):
                    if hasattr(at.t, f):
                        v = list(getattr(at.t, f))
                        if v: vals = v; break
                if vals is None: vals = '<tensor>'
                attrs.append(f"{at.name}={vals if len(vals)<12 else str(vals[:12])+'...'}")
            elif at.type == onnx.AttributeProto.INT: attrs.append(f"{at.name}={at.i}")
            elif at.type == onnx.AttributeProto.INTS: attrs.append(f"{at.name}={list(at.ints)}")
            elif at.type == onnx.AttributeProto.STRING: attrs.append(f"{at.name}={at.s.decode(errors='replace')}")
            elif at.type == onnx.AttributeProto.FLOAT: attrs.append(f"{at.name}={at.f}")
        w = ' [W]' if any(x in inits for x in n.input if x) else ''
        print(f"#{n_i:4d} {n.op_type:22s}{w}  {', '.join(ins)}  ->  {', '.join(n.output)}   {' '.join(attrs)}")

if __name__ == '__main__':
    main()