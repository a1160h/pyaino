
from pyaino.Config import *
from pyaino import Neuron
from pyaino import Regularizers as R

def make_regularizer():
    return R.AttentionRegularizer(
        divergence1=R.EntropyDivergence(),
        regularize1=R.PairwiseGap(gap=0.04),
        #eta1=0.1,
    )

B  = 4 #2
Tk = 256 #3
H  = 240 #4
Tq = 256 #3
n_head = 8 #2
chunk_size = 32

kwargs = {'causality': True, 'score_damp': True}
set_seed(1234)
mask = np.random.randint(0, 2, size=(B, Tk))
mask[:, 0] = 1  # causal maskとの併用で全マスク行を作らない
opt = {'mask' : mask, 'dropout' : 0.1}

x = np.arange(B*Tk*H, dtype=Config.dtype).reshape(B, Tk, n_head, H//n_head).transpose(0, 2, 1, 3)
q = np.arange(B*Tq*H, dtype=Config.dtype).reshape(B, Tq, n_head, H//n_head).transpose(0, 2, 1, 3)
gy = np.ones((B,n_head,Tq,H//n_head), dtype=Config.dtype)

model0 = Neuron.AttentionCore(regularizer=make_regularizer(), **kwargs)
model1 = Neuron.QueryChunkAttentionCore(chunk_size=chunk_size, regularizer=make_regularizer(), **kwargs)

set_seed(1234)
mem0b = np.get_default_memory_pool().used_bytes()
y0 = model0.forward(q.copy(), x.copy(), x.copy(), **opt)
gq0, gk0, gv0 = model0.backward(gy.copy())
mem0a = np.get_default_memory_pool().used_bytes()

set_seed(1234)
mem1b = np.get_default_memory_pool().used_bytes()
y1 = model1.forward(q.copy(), x.copy(), x.copy(), **opt)
gq1, gk1, gv1 = model1.backward(gy.copy())
mem1a = np.get_default_memory_pool().used_bytes()

print('y  ', np.allclose(y0,  y1), np.max(np.abs(y0  - y1)))
print('gq ', np.allclose(gq0, gq1), np.max(np.abs(gq0 - gq1)))
print('gk ', np.allclose(gk0, gk1), np.max(np.abs(gk0 - gk1)))
print('gv ', np.allclose(gv0, gv1), np.max(np.abs(gv0 - gv1)))

print('AttentionCore retained bytes:', mem0a - mem0b)
print('QueryChunkAttentionCore retained bytes:', mem1a - mem1b)

for name, a, b in [('y', y0, y1), ('gq', gq0, gq1),
                   ('gk', gk0, gk1), ('gv', gv0, gv1)]:
    assert a.shape == b.shape, name
    assert bool(np.all(np.isfinite(a)) & np.all(np.isfinite(b))), name
    assert bool(np.allclose(a, b)), name + ' mismatch'
print('ALL AttentionCore / QueryChunkAttentionCore checks PASS')
