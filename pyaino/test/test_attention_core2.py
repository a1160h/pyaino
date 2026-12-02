# AttentionCoreの動作確認

from pyaino.Config import *
from pyaino import Neuron

B  = 2
Tk = 3
h  = 1
H  = 4
Tq = 3

x = np.arange(B*Tk*h*H, dtype=Config.dtype).reshape(B, h, Tk, H) 
q = np.arange(B*Tq*h*H, dtype=Config.dtype).reshape(B, h, Tq, H)

print('x.shape = (B, h, Tk, H) =', x.shape, '　q.shape = (B, h, Tq, H) =', q.shape)
print('x\n', x, '\nq\n', q)

model = Neuron.AttentionCore(causality=True, score_damp=True)

y = model.forward(q, x, x)

print('y.shape = (B, h, Tq, H) =', y.shape) 
print('y\n', y) 

dy = np.ones_like(y)
print('dy.shape = (B, h, Tq, H) =', dy.shape)
print('dy\n', dy)

dq, dk, dv = model.backward(dy)

print('dv.shape = (B, h, Tk, H) =', dv.shape) 
print('dq.shape = (B, h, Tq, H) =', dq.shape) 
print('dv\n', dv) 
print('dq\n', dq) 
