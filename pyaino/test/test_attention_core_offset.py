"""AttentionCore / QueryChunkAttentionCore: rectangular causal mask regression.
Run against installed pyaino, with Config.create_graph=False.
"""
from pyaino.Config import *
from pyaino.Neuron import AttentionCore, QueryChunkAttentionCore
from itertools import product

DTYPES = ('float32', 'float64', 'float16')
TOLS = {'float32': (2e-6, 2e-5), 'float64': (1e-12, 1e-11),
        'float16': (3e-3, 2e-2)}
# Same rectangular shape with changing offsets, then shape change and return.
CASES = ((8,8,0), (1,8,7), (3,8,5), (3,8,0), (3,8,2),
         (3,8,5), (8,3,0), (8,8,0))
HEADS = ((4,4,4), (4,2,2), (4,1,1), (4,2,1))
CHUNKS = (1, 2, 5, None)
B, H, HV = 2, 4, 3


def rand(shape):
    return (np.random.randn(*shape)*0.4).astype(Config.dtype)


def truth(q,k,v,gy,offset,causal,mask,damp,temperature,drop_factor):
    # Independent FP64 reference: explicitly expand grouped heads and use
    # position comparisons, not np.tri or either pyaino Core.
    q,k,v,gy = [a.astype('float64') for a in (q,k,v,gy)]
    hq,hk,hv = q.shape[1],k.shape[1],v.shape[1]
    tq,tk = q.shape[2],k.shape[2]
    ke = np.repeat(k,hq//hk,axis=1)
    ve = np.repeat(v,hq//hv,axis=1)
    scale = H**-0.5 if damp else 1.0
    valid = np.ones((B,1,tq,tk),dtype=bool)
    if causal:
        valid &= (np.arange(tk)[None,:] <= np.arange(tq)[:,None]+offset)[None,None,:,:]
    if mask is not None:
        valid &= mask[:,None,None,:].astype(bool)
    assert bool(np.all(np.any(valid,axis=-1)))
    a = np.matmul(q,ke.swapaxes(-1,-2))*scale/temperature
    a = np.where(valid,a,-np.inf)
    p = np.exp(a-np.max(a,axis=-1,keepdims=True))
    p /= np.sum(p,axis=-1,keepdims=True)
    pd = p*drop_factor
    y = np.matmul(pd,ve)
    gv = np.matmul(pd.swapaxes(-1,-2),gy)
    gp = np.matmul(gy,ve.swapaxes(-1,-2))*drop_factor
    ga = p*(gp-np.sum(p*gp,axis=-1,keepdims=True))*scale/temperature
    gq = np.matmul(ga,ke)
    gk = np.matmul(ga.swapaxes(-1,-2),q)
    gk = gk.reshape(B,hk,hq//hk,tk,H).sum(axis=2)
    gv = gv.reshape(B,hv,hq//hv,tk,HV).sum(axis=2)
    return y,gq,gk,gv


def compare(label,actual,expected,tol,errors):
    assert actual.shape == expected.shape, (label,actual.shape,expected.shape)
    assert bool(np.all(np.isfinite(actual))), (label,'nonfinite')
    err = float(np.max(np.abs(actual.astype('float64')-expected)))
    errors[label] = max(errors.get(label,0.0),err)
    assert bool(np.allclose(actual,expected,atol=tol[0],rtol=tol[1])), (label,err,tol)


def main():
    assert not Config.create_graph
    original_dtype = Config.dtype
    print('Backend:',np.__name__,'create_graph:',Config.create_graph)
    set_seed(200)
    total = 0
    try:
        for dtype in DTYPES:
            set_dtype(dtype)
            tol = TOLS[dtype]
            errors = {}
            count = 0
            for heads,causal,damp,use_mask,dropout in product(HEADS,(True,False),(True,False),(True,False),(0.0,0.3)):
                hq,hk,hv = heads
                temperature = 0.75
                kw = dict(causality=causal,score_damp=damp,temperature=temperature)
                # Reuse the SAME objects across offsets and shapes.
                models = [AttentionCore(**kw)] + [QueryChunkAttentionCore(chunk_size=c,**kw) for c in CHUNKS]
                for tq,tk,offset in CASES:
                    q,k,v,gy = [rand(s) for s in ((B,hq,tq,H),(B,hk,tk,H),(B,hv,tk,HV),(B,hq,tq,HV))]
                    mask = None
                    if use_mask:
                        mask = np.ones((B,tk),dtype=bool)
                        mask[0,1::3] = False
                        mask[1,2::3] = False
                    expected_tril = (np.arange(tk)[None,:] <= np.arange(tq)[:,None]+offset)[None,None,:,:]
                    for model in models:
                        context = (dtype,heads,causal,damp,use_mask,dropout,tq,tk,offset,type(model).__name__,getattr(model,'chunk_size',None))
                        try:
                            y = model.forward(q,k,v,mask=mask,dropout=dropout,offset=offset)
                            if causal:
                                assert bool(np.array_equal(model.tril,expected_tril)), 'causal mask'
                                saved = model.tril.copy()
                            factor = 1.0
                            if dropout:
                                dm = model.dropout_mx if isinstance(model,QueryChunkAttentionCore) else model.DO.dropout_mx
                                factor = dm.astype('float64')/(1-dropout+1e-7)
                            ref = truth(q,k,v,gy,offset,causal,mask,damp,temperature,factor)
                            grads = model.backward(gy.copy())
                            for name,actual,expected in zip(('y','gq','gk','gv'),(y,*grads),ref):
                                compare(name,actual,expected,tol,errors)
                            if causal:
                                assert bool(np.array_equal(model.tril,saved)), 'backward changed mask'
                            count += 1
                        except Exception:
                            print('FAILED:',context)
                            raise
            # Direct full vs query-slice: upstream gradient zero outside slice.
            for heads in HEADS:
                hq,hk,hv = heads
                q,k,v,gy = [rand(s) for s in ((B,hq,8,H),(B,hk,8,H),(B,hv,8,HV),(B,hq,8,HV))]
                for start,length in ((0,3),(2,3),(5,3),(7,1)):
                    full_gy = np.zeros_like(gy)
                    full_gy[:,:,start:start+length,:] = gy[:,:,start:start+length,:]
                    for cls,c in [(AttentionCore,None)]+[(QueryChunkAttentionCore,c) for c in CHUNKS]:
                        kw = dict(causality=True)
                        if cls is QueryChunkAttentionCore: kw['chunk_size']=c
                        model = cls(**kw)
                        yf = model.forward(q,k,v)
                        gf = model.backward(full_gy)
                        ys = model.forward(q[:,:,start:start+length,:],k,v,offset=start)
                        gs = model.backward(gy[:,:,start:start+length,:].copy())
                        compare('slice_y',ys,yf[:,:,start:start+length,:],tol,errors)
                        compare('slice_gq',gs[0],gf[0][:,:,start:start+length,:],tol,errors)
                        compare('slice_gk',gs[1],gf[1],tol,errors)
                        compare('slice_gv',gs[2],gf[2],tol,errors)
                        count += 1
            print(f'{dtype}: {count}/{count} PASS | max_abs={errors}')
            total += count
    finally:
        set_dtype(original_dtype)
    print(f'TOTAL: {total}/{total} PASS')

if __name__ == '__main__':
    main()
