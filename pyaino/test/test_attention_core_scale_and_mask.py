# AttentionCoreの動作確認（入出力: B, h, T, H）

from pyaino.Config import *
from pyaino import Neuron

B  = 2
Tk = 3
Tq = 4
h  = 1
H  = 3

# SingleHeadAttentionのテスト
print('SingleHeadAttentionのテスト')
x = np.arange(B*Tk*H).reshape(B, h, Tk, H).astype(float) 
q = np.arange(B*Tq*H).reshape(B, h, Tq, H).astype(float)
print('x(v, k) : (B, h, Tk, H) =', x.shape, '　q :(B, h, Tq, H) =', q.shape)

model0 = Neuron.AttentionCore()

y0 = model0.forward(q, x, x)

print('y0.shape = (B, h, Tq, H) =', y0.shape)
print('y0\n', y0)

dy0 = np.ones_like(y0)
print('dy0.shape = (B, h, Tq, H) =', dy0.shape)
print('dy0\n', dy0)

dq0, dk0, dx0 = model0.backward(dy0)

print('dx0.shape = (B, h, Tk, H) =', dx0.shape)
print('dq0.shape = (B, h, Tq, H) =', dq0.shape)
print('dx0\n', dx0)
print('dq0\n', dq0)


# MultiHeadAttentionのテスト（旧テストと同じ特徴幅3を3ヘッドに分割）
print('MultiHeadAttentionのテスト')
h = 3
H = 1
x = np.arange(B*Tk*h*H).reshape(B, Tk, h, H).transpose(0, 2, 1, 3).astype(float)
q = np.arange(B*Tq*h*H).reshape(B, Tq, h, H).transpose(0, 2, 1, 3).astype(float)

print('x.shape = (B, h, Tk, H) =', x.shape, '　q.shape = (B, h, Tq, H) =', q.shape)
#print('x\n', x, '\nq\n', q)

model1 = Neuron.AttentionCore()

y1 = model1.forward(q, x, x)

print('y1.shape = (B, h, Tq, H) =', y1.shape)
print('y1\n', y1)

dy1 = np.ones_like(y1)
print('dy1.shape = (B, h, Tq, H) =', dy1.shape)
print('dy1\n', dy1)

dq1, dk1, dx1 = model1.backward(dy1)

print('dx1.shape = (B, h, Tk, H) =', dx1.shape)
print('dq1.shape = (B, h, Tq, H) =', dq1.shape)
print('dx1\n', dx1)
print('dq1\n', dq1)
