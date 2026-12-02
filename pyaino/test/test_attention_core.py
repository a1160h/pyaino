# AttentionCoreの動作確認

from pyaino.Config import *
from pyaino import Neuron

B  = 2
Tk = 3
h  = 2
H  = 2
Tq = 2

x = np.arange(B*Tk*h*H, dtype=Config.dtype).reshape(B, Tk, h, H).transpose(0, 2, 1, 3)
q = np.arange(B*Tq*h*H, dtype=Config.dtype).reshape(B, Tq, h, H).transpose(0, 2, 1, 3)

model = Neuron.AttentionCore()

y = model.forward(q, x, x)

gy = np.ones_like(y)
gq, gk, gv = model.backward(gy)

print('y.shape  =', y.shape)
print('gq.shape =', gq.shape)
print('gk.shape =', gk.shape)
print('gv.shape =', gv.shape)

print('y\n', y)
print('gq\n', gq)
print('gk\n', gk)
print('gv\n', gv)
