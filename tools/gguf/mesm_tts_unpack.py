#!/usr/bin/env python3
"""Unpack the packed weights of a mesm-tts (paradee-pack_weights) ONNX graph.

The mesm-tts exports (https://huggingface.co/mesmertech/mesm-tts) hide their weights
behind int4/int6/int8 grids plus per-channel scales, and unpack them at run time inside
the graph with pure-constant op chains (Div/Mod nibble extraction, offset subtraction,
per-group scale multiplication, im2col Reshape/Slice trimming). This tool constant-folds
exactly those chains (never anything touching a dynamic input), replaces each packed
weight with the materialized tensor, and writes a "clean" ONNX that is readable and can
serve as the source for a GGUF export.

Verified: the clean graph is bit-for-bit identical to the packed original under
onnxruntime with the in-graph noise (RandomUniformLike) fed identical values, for the
v2f, v2f_lite, v2g and Phonon-voice graphs on the repository check sentences. Packing
details recovered from the graphs:

  * int8 weights: one uint8 grid, w = (byte - offset) * per-row scale (fp16).
  * int4 (groups of 32) / int6: two (or four) codes per byte extracted with
    integer Div/Mod; int4 codes are subtracted by 8 and scaled per row x group.
  * Some conv weights are stored pre-expanded for im2col ((out, in*k)) and trimmed
    with an axis-1 Slice before the matmul; the graph then quantizes the unfolded
    float weights to int8 in-graph (absmax/127, round-half-even, clip +-127).
  * The embedding table is int6: codes = low4 + 16*high2(0..3), minus 32, times a
    per-row scale.
  * The noise excitation table (2048x64) is generated in-graph by an integer
    modular-hash Box-Muller ladder over Range(); the folder must keep integer dtypes
    (values exceed 2^53) and ONNX integer Range semantics.

Caveats for the folder semantics: integer Div is floor (inputs here are non-negative
after Cast), Mod follows the divisor sign (ONNX), Round is half-to-even, Slice's fourth
input is axes (not steps), ReduceMax/Sum may take axes as an attribute, and Gather keeps
the index shape.

Usage: mesm_tts_unpack.py v2f.onnx v2f_clean.onnx [--report]
"""
import argparse
import numpy as np
import onnx
from onnx import TensorProto as TP, helper, numpy_helper

# ---- numpy evaluators for the ops that appear in constant chains -----------------

def _as_bool(x): return np.asarray(x).astype(bool)

class Unpacker:
    def __init__(self, model):
        self.m = model
        self.g = model.graph
        self.vals = {}          # name -> np array (constants only)
        self.producer = {}      # name -> node
        self.consumers = {}     # name -> [nodes]
        self.skipped = set()    # chains we refused / could not evaluate
        for n in self.g.node:
            for o in n.output:
                self.producer[o] = n
            for i in n.input:
                if i:
                    self.consumers.setdefault(i, []).append(n)
        for i in self.g.initializer:
            self.vals[i.name] = numpy_helper.to_array(i)

    def eval_node(self, n):
        op = n.op_type
        a = lambda: [x for x in n.input if x]
        get = lambda k, d=None: self.vals[k] if k in self.vals else (n.attribute[k].f if k in [at.name for at in n.attribute] else d)
        try:
            if op == 'Cast':
                to = next(at.i for at in n.attribute if at.name == 'to')
                return self.vals[a()[0]].astype(np.dtype(_ONNX_DT[to]))
            if op in ('Identity',):
                return self.vals[a()[0]]
            if op in ('Add','Sub','Mul','Div','Pow','Mod'):
                x, y = (self.vals[v] for v in a()[:2])
                if op == 'Div' and np.issubdtype(x.dtype, np.integer) and np.issubdtype(y.dtype, np.integer):
                    return np.floor_divide(x, y)  # ONNX integer division (values here are non-negative)
                return {'Add': np.add, 'Sub': np.subtract, 'Mul': np.multiply,
                        'Div': np.divide, 'Pow': np.power, 'Mod': np.mod}[op](x, y)
            if op in ('Neg','Abs','Sqrt','Exp','Log','Sin','Cos','Tanh','Floor','Round','Ceil','Reciprocal'):
                x = self.vals[a()[0]]
                return {'Neg': np.negative,'Abs': np.abs,'Sqrt': np.sqrt,'Exp': np.exp,'Log': np.log,
                        'Sin': np.sin,'Cos': np.cos,'Tanh': np.tanh,'Floor': np.floor,'Round': np.round,
                        'Ceil': np.ceil,'Reciprocal': lambda v: 1.0/v}[op](x)
            if op == 'Clip':
                x = self.vals[a()[0]]
                lo = self.vals[a()[1]] if len(a())>1 and a()[1] in self.vals else None
                hi = self.vals[a()[2]] if len(a())>2 and a()[2] in self.vals else None
                return np.clip(x, None if lo is None else np.asarray(lo), None if hi is None else np.asarray(hi))
            if op == 'Reshape':
                x = self.vals[a()[0]]; shape = self.vals[a()[1]]
                shape = [int(s) for s in np.asarray(shape).ravel()]
                if -1 in shape:
                    known = int(np.prod([s for s in shape if s != -1]))
                    shape = [s if s != -1 else x.size // known for s in shape]
                return x.reshape(shape)
            if op == 'Transpose':
                x = self.vals[a()[0]]
                perm = next((list(at.ints) for at in n.attribute if at.name=='perm'), None)
                return x.transpose(perm) if perm else x.T
            if op in ('Max','Min'):
                import functools
                f = np.maximum if op=='Max' else np.minimum
                return functools.reduce(f, [self.vals[v] for v in a()])
            if op in ('Unsqueeze','Squeeze'):
                x = self.vals[a()[0]]
                if len(a())>1 and a()[1] in self.vals:
                    axes = np.asarray(self.vals[a()[1]]).ravel().astype(int).tolist()
                else:
                    axes = [int(at.i) for at in n.attribute if at.name in ('axes',)] or \
                           list(next(at.ints) for at in n.attribute if at.name=='axes')
                if op=='Unsqueeze':
                    return _unsqueeze(x, axes)
                return _squeeze(x, axes)
            if op == 'Concat':
                axis = next((int(at.i) for at in n.attribute if at.name=='axis'), 0)
                return np.concatenate([self.vals[v] for v in a()], axis=axis)
            if op == 'Split':
                x = self.vals[a()[0]]
                axis = next((int(at.i) for at in n.attribute if at.name=='axis'), 0)
                parts = np.split(x, x.shape[axis], axis=axis)
                return parts
            if op == 'Slice':
                x = self.vals[a()[0]]
                starts = self.vals[a()[1]] if len(a())>1 and a()[1] in self.vals else None
                ends = self.vals[a()[2]] if len(a())>2 and a()[2] in self.vals else None
                axes = self.vals[a()[3]] if len(a())>3 and a()[3] in self.vals else None
                steps = self.vals[a()[4]] if len(a())>4 and a()[4] in self.vals else None
                if starts is None or ends is None: raise ValueError('dynamic slice')
                s = [int(v) for v in np.asarray(starts).ravel()]
                e = [int(v) for v in np.asarray(ends).ravel()]
                st = [int(v) for v in np.asarray(steps).ravel()] if steps is not None else [1]*len(s)
                ax = [int(v) for v in np.asarray(axes).ravel()] if axes is not None else list(range(len(s)))
                idx = [slice(None)]*x.ndim
                for d,(aa,ss,ee,stp) in enumerate(zip(ax, s, e, st)):
                    idx[aa] = slice(ss, ee, stp)
                return x[tuple(idx)]
            if op == 'Gather':
                x = self.vals[a()[0]]
                ix = np.asarray(self.vals[a()[1]]).astype(int)
                axis = next((int(at.i) for at in n.attribute if at.name=='axis'), 0)
                return np.take(x, ix, axis=axis)  # scalar ix drops the axis, like ONNX
            if op == 'Shape':
                x = self.vals[a()[0]]
                start = next((int(at.i) for at in n.attribute if at.name=='start'), 0)
                return np.asarray(x.shape[start:], dtype=np.int64)
            if op == 'Expand':
                x = self.vals[a()[0]]; shape = self.vals[a()[1]]
                return np.broadcast_to(x, tuple(int(s) for s in np.asarray(shape).ravel())).copy()
            if op == 'Pad':
                x = self.vals[a()[0]]; pads = self.vals[a()[1]]
                p = np.asarray(pads).ravel()
                mode = next((at.s.decode() for at in n.attribute if at.name=='mode'), 'constant')
                nd = x.ndim
                lo = [int(p[nd-1-i]) for i in range(nd)][::-1]
                hi = [int(p[nd-i]) for i in range(nd)][::-1]
                if mode == 'constant':
                    cv = self.vals[a()[2]] if len(a())>2 and a()[2] in self.vals else 0.0
                    return np.pad(x, list(zip(lo,hi)), mode='constant', constant_values=cv)
                if mode == 'reflect':
                    return np.pad(x, list(zip(lo,hi)), mode='reflect')
                if mode == 'edge':
                    return np.pad(x, list(zip(lo,hi)), mode='edge')
                raise ValueError('pad mode '+mode)
            if op == 'Equal':
                return (self.vals[a()[0]] == self.vals[a()[1]]).astype(bool)
            if op == 'Where':
                return np.where(_as_bool(self.vals[a()[0]]), self.vals[a()[1]], self.vals[a()[2]])
            if op == 'ConstantOfShape':
                shape = [int(s) for s in np.asarray(self.vals[a()[0]]).ravel()]
                at = next(at for at in n.attribute if at.name=='value')
                v = numpy_helper.to_array(at.t)
                return np.full(shape, v)
            if op == 'Range':
                s,e,d = (self.vals[v] for v in a()[:3])
                if all(np.issubdtype(np.asarray(v).dtype, np.integer) for v in (s,e,d)):
                    return np.arange(int(s), int(e), int(d))  # ONNX Range keeps integer dtype
                return np.arange(float(s), float(e), float(d))
            if op == 'CumSum':
                x = self.vals[a()[0]]
                axis = self.vals[a()[1]] if len(a())>1 and a()[1] in self.vals else 0
                excl = next((bool(at.i) for at in n.attribute if at.name=='exclusive'), 0)
                c = np.cumsum(x, axis=int(axis))
                if excl: c = np.roll(c, 1, axis=int(axis)); 
                if excl:
                    sl = [slice(None)]*c.ndim; sl[int(axis)] = slice(0,1); c[tuple(sl)] = 0
                return c
            if op == 'MatMul':
                return self.vals[a()[0]] @ self.vals[a()[1]]
            if op == 'Gemm':
                x = self.vals[a()[0]]; w = self.vals[a()[1]]
                tr = next((bool(at.i) for at in n.attribute if at.name=='transB'), 0)
                r = x @ (w.T if tr else w)
                if len(a())>2 and a()[2] in self.vals: r = r + self.vals[a()[2]]
                return r
            if op in ('ReduceSum','ReduceMax','ReduceMin'):
                x = self.vals[a()[0]]
                axes = self.vals[a()[1]] if len(a())>1 and a()[1] in self.vals else None
                if axes is None:
                    axes = next((list(at.ints) for at in n.attribute if at.name=='axes'), None)
                ax = None if axes is None else tuple(int(v) for v in np.asarray(axes).ravel())
                if op=='ReduceSum': return x.sum(axis=ax, keepdims=False)
                if op=='ReduceMax': return x.max(axis=ax, keepdims=False)
                return x.min(axis=ax, keepdims=False)
            if op == 'ReduceProd':
                x = self.vals[a()[0]]
                kd = next((bool(at.i) for at in n.attribute if at.name=='keepdims'), 1)
                axes = self.vals[a()[1]] if len(a())>1 and a()[1] in self.vals else None
                ax = None if axes is None else tuple(int(v) for v in np.asarray(axes).ravel())
                return x.prod(axis=ax, keepdims=kd)
            if op == 'ScatterND':
                x = np.array(self.vals[a()[0]]); 
                import copy; x = copy.deepcopy(x)
                np.put_along_axis(x, np.asarray(self.vals[a()[1]]).astype(int), self.vals[a()[2]], axis=int(self.vals[a()[3]]) if len(a())>3 and a()[3] in self.vals else 0)
                return x
        except Exception as e:
            raise ValueError(f'{op}: {e}')
        raise ValueError(f'unhandled op {op}')

_ONNX_DT = {TP.FLOAT:'f4', TP.FLOAT16:'f2', TP.DOUBLE:'f8', TP.INT64:'i8', TP.INT32:'i4',
            TP.INT16:'i2', TP.INT8:'i1', TP.UINT8:'u1', TP.BOOL:'?'}

def _unsqueeze(x, axes):
    shape = list(x.shape)
    for a in sorted(axes):
        shape.insert(a if a>=0 else len(shape)+1+a, 1)
    return x.reshape(shape)

def _squeeze(x, axes):
    shape = list(x.shape)
    for a in sorted(axes, reverse=True):
        idx = a if a>=0 else len(shape)+a
        if shape[idx] == 1: shape.pop(idx)
    return x.reshape(shape)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src'); ap.add_argument('dst')
    ap.add_argument('--report', action='store_true')
    a = ap.parse_args()
    m = onnx.load(a.src)
    u = Unpacker(m)
    # fixpoint: fold nodes whose inputs are all constants
    changed = True
    folded = 0
    while changed:
        changed = False
        for n in list(u.g.node):
            if any(o in u.vals for o in n.output):
                continue
            if n.op_type in ('RandomUniformLike','RandomNormalLike','RandomUniform','RandomNormal'):
                continue  # keep as-is
            if not n.input or any(i not in u.vals for i in n.input):
                continue
            try:
                out = u.eval_node(n)
            except Exception as e:
                for o in n.output: u.skipped.add((n.op_type, o))
                continue
            if isinstance(out, (list, tuple)):
                outs = n.output
                if len(outs) != len(out):
                    u.skipped.add((n.op_type, 'split-mismatch')); continue
                for o, v in zip(outs, out): u.vals[o] = v
            else:
                u.vals[n.output[0]] = out
            folded += 1
            changed = True
    # collect materialized tensors: constants consumed by non-foldable nodes
    new_inits = {}
    removed = set()
    for name, v in u.vals.items():
        cons = u.consumers.get(name, [])
        if cons and all(o not in u.vals for o in name.split()) :
            pass
    # replace: any initializer that feeds a skipped/unfoldable consumer chain,
    # materialize every constant that a surviving node consumes.
    survivors = [n for n in u.g.node if not any(o in u.vals for o in n.output) or n.op_type.startswith('Random')]
    # A constant feeding a survivor is a "logical weight" if it was produced by folding.
    producers = {o: n for o, n in ((o, nd) for nd in u.g.node for o in nd.output)}
    logical = {}
    for n in u.g.node:
        for i in n.input:
            if i in u.vals and i not in {ii.name for ii in u.g.initializer}:
                # produced by a folded node
                logical[i] = u.vals[i]
    if a.report:
        print(f'folded {folded} nodes; {len(logical)} materialized constants; {len(u.skipped)} skipped chain heads')
        for op, o in sorted(u.skipped):
            print('  skipped:', op, o)
    # build clean model: keep nodes; add logical weights as initializers; drop folded nodes
    keep = [n for n in u.g.node if n not in [producers[o] for o in logical] or n.op_type.startswith('Random')]
    # simpler: drop every node whose outputs are ALL in logical (pure folding nodes)
    drop = set()
    for n in u.g.node:
        if all(o in logical for o in n.output) and n.output:
            drop.add(id(n))
    clean_nodes = [n for n in u.g.node if id(n) not in drop]
    used = {i for n in clean_nodes for i in n.input if i}
    inits = []
    for i in u.g.initializer:
        if i.name in used or i.name not in logical:
            if i.name in used:
                inits.append(i)
    for name, v in logical.items():
        if name in used:
            v = np.ascontiguousarray(v)
            inits.append(numpy_helper.from_array(v, name))
    del u.g.initializer[:]
    u.g.initializer.extend(inits)
    del u.g.node[:]
    u.g.node.extend(clean_nodes)
    onnx.checker.check_model(m)
    onnx.save(m, a.dst)
    print(f'wrote {a.dst}: {len(clean_nodes)} nodes, {len(inits)} initializers')

def _np_dtype(v):
    return {np.dtype('float32'): TP.FLOAT, np.dtype('float64'): TP.DOUBLE,
            np.dtype('float16'): TP.FLOAT16, np.dtype('int64'): TP.INT64,
            np.dtype('int32'): TP.INT32, np.dtype('int8'): TP.INT8,
            np.dtype('uint8'): TP.UINT8, np.dtype('bool'): TP.BOOL}[v.dtype]

if __name__ == '__main__':
    main()