"""pyaino の MatMul と Transpose の試験。IDLE では F5 で実行する。
通常はインストール済みの pyaino を使用。試作版は test_matmul_trial.py から実行。
引数なしは NumPy と導入済み CuPy。numpy / cupy の個別指定も可。
"""
import sys
import subprocess
import importlib.util
import platform
from pathlib import Path

SHAPES = [
    ((3,), (3,)), ((3,), (3, 4)), ((2, 3), (3,)), ((2, 3), (3, 4)),
    ((5, 2, 3), (5, 3, 4)), ((5, 2, 3), (3, 4)), ((2, 3), (5, 3, 4)),
    ((3,), (5, 3, 4)), ((5, 2, 3), (3,)),
    ((2, 1, 2, 3), (1, 4, 3, 2)), ((2, 1, 3), (1, 3, 1)),
    ((3, 2, 3), (3, 4)), ((2, 3), (2, 3, 4)), ((3,), (2, 3, 3, 1)),
    ((3, 2, 1, 3), (3,)), ((1, 2, 3), (3, 1)), ((1,), (1,)),
    ((2, 1, 3, 2, 3), (4, 1, 3, 2)), ((2, 3), (1, 1, 3, 4)),
    ((2, 0), (0, 3)), ((0, 2, 3), (3, 4)), ((0,), (0,)),
]
TRANSPOSE = [(s, args) for s in ((), (3,), (2, 3), (2, 3, 4), (2, 1, 3, 4))
             for args in ((), (None,))] + [
    ((3,), (0,)), ((3,), (-1,)), ((2, 3), (1, 0)),
    ((2, 3, 4), ((-1, 0, 1),)), ((2, 3, 4), (1, -1, 0)),
    ((2, 1, 3, 4), (0, 1, -1, -2)), ((2, 3, 4), ([2, 0, 1],)),
    ((), ((),)),
]

def run(backend, high, trial):
    import numpy as host
    if backend == 'numpy':
        sys.modules['cupy'] = None
    import pyaino
    if trial:
        folder = Path(__file__).resolve().parent
        pyaino.__path__.insert(0, str(folder))
    from pyaino import Config as cfg, nucleus, Functions, HDFunctions
    np = cfg.Config.np
    assert np.__name__ == backend, np.__name__
    mod = HDFunctions if high else Functions
    print('Testing:', mod.__file__)
    print('Nucleus:', nucleus.__file__)
    print('Python', platform.python_version(), backend, np.__version__)
    if backend == 'cupy':
        dev = np.cuda.Device()
        print('GPU', dev.id, np.cuda.runtime.getDeviceProperties(dev.id)['name'],
              'CC', dev.compute_capability)
    if trial:
        assert Path(mod.__file__).resolve() == folder / (mod.__name__.split('.')[-1]+'.py')
    assert not hasattr(HDFunctions, 'Transpose_s') and not hasattr(HDFunctions, 'transpose_s')
    A = nucleus.HDArray
    names = ['__'+n+'__' for n in 'neg add radd sub rsub mul rmul truediv rtruediv pow rpow getitem eq gt ge lt le'.split()]
    names += 'reshape transpose mean sum var std'.split()
    before = [getattr(A, n) for n in names]
    toggle = cfg.set_higher_derivative if high else cfg.set_derivative
    toggle(True)
    rng = host.random.default_rng(57)
    def data(shape):
        return rng.uniform(-1, 1, size=shape).astype('f')
    def array(v):
        return A(np.asarray(v))
    def check(got, ref, label):
        assert got is not None, label
        out = got.get() if backend == 'cupy' else host.asarray(got)
        assert out.shape == ref.shape, (label, out.shape, ref.shape)
        host.testing.assert_allclose(out, ref, rtol=3e-5, atol=3e-5, err_msg=label)
    def grad(a, b, seed, side):
        # 各成分を単位ベクトルに置換。双線形性から直接求め、逆伝播実装と独立に照合。
        out = host.zeros_like((a, b)[side], dtype='d')
        e = host.zeros_like(out)
        for i in host.ndindex(e.shape):
            e[i] = 1
            out[i] = host.sum(seed * (e @ b if side == 0 else a @ e))
            e[i] = 0
        return out
    for sa, sb in SHAPES:
        print('CASE MatMul', sa, sb)
        a, b = data(sa), data(sb)
        v = a @ b
        w = data(v.shape)
        ga, gb = grad(a,b,w,0), grad(a,b,w,1)
        x, z = array(a), array(b)
        y = mod.matmul(x,z)
        check(y,v,'forward')
        y.backtrace(np.asarray(w))
        check(x.grad,ga,'gx0')
        check(z.grad,gb,'gx1')
        if high:
            # 一方の勾配を起点に両入力へ戻る。純二階はゼロ、混合二階は一般に非ゼロ。
            u, t = data(sa), data(sb)
            gx, gz = x.grad, z.grad
            gx.backtrace(np.asarray(u))
            check(x.grad,host.zeros_like(a),'xx')
            check(z.grad,grad(u,b,w,1),'xz')
            gz.backtrace(np.asarray(t))
            check(x.grad,grad(a,t,w,0),'zx')
            check(z.grad,host.zeros_like(b),'zz')
            # 二乗を合成して、ゼロでない純二階微分も確認する。
            x, z = array(a), array(b)
            mod.square(mod.matmul(x,z)).backtrace(np.asarray(w))
            x.grad.backtrace(np.asarray(u))
            check(x.grad,grad(a,b,2*w*(u @ b),0),'square xx')
        else:
            with nucleus.using_config('create_graph', False):
                f = mod.MatMul()
                check(f.forward(np.asarray(a), np.asarray(b)),v,'direct')
                g0,g1 = f.backward(np.asarray(w))
                check(g0,ga,'direct gx0')
                check(g1,gb,'direct gx1')
        print('PASS MatMul')
    for s, args in TRANSPOSE:
        print('CASE Transpose',s,args)
        a = data(s)
        v = a.transpose(*args)
        w = data(v.shape)
        # 元の要素番号を転置し、対応する位置に初期勾配を配る。
        g = host.empty_like(a)
        g.flat[host.arange(a.size).reshape(s).transpose(*args).ravel()] = w.ravel()
        x = array(a)
        y = x.transpose(*args)
        check(y,v,'transpose')
        if high:
            mod.square(y).backtrace(np.asarray(w))
            check(x.grad,2*a*g,'transpose gx')
            x.grad.backtrace()
            check(x.grad,2*g,'transpose ggx')
        else:
            y.backtrace(np.asarray(w))
            check(x.grad,g,'transpose gx')
        print('PASS Transpose')
    toggle(False)
    assert cfg.Config.operator_state == 1
    assert all(getattr(A,n) is o for n,o in zip(names,before))
    if backend == 'cupy':
        np.cuda.get_current_stream().synchronize()
    print('PASS OverloadContents 23/23')

def main(trial=False):
    if sys.argv[1:2] == ['--worker']:
        run(sys.argv[2],sys.argv[3]=='HDFunctions',sys.argv[4]=='trial')
        return
    backends = sys.argv[1:] or ['numpy','cupy']
    mode = 'trial' if trial else 'installed'
    print('Python',sys.executable,mode)
    ok = True
    for backend in backends:
        if backend not in ('numpy','cupy'):
            raise ValueError('Specify numpy or cupy')
        if backend=='cupy' and importlib.util.find_spec('cupy') is None and not sys.argv[1:]:
            print('SKIP cupy (not installed)')
            continue
        for name in ('Functions','HDFunctions'):
            p = subprocess.run([sys.executable,'-B','-u','-X','utf8',str(Path(__file__).resolve()),
                                '--worker',backend,name,mode],stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT,encoding='utf8',errors='replace')
            lines = p.stdout.splitlines()
            counts = [lines.count('PASS MatMul'),lines.count('PASS Transpose'),
                      lines.count('PASS OverloadContents 23/23')]
            passed = p.returncode==0 and counts==[len(SHAPES),len(TRANSPOSE),1]
            ok &= passed
            for line in lines:
                if not passed or line.startswith(('Testing:', 'Nucleus:', 'GPU ', 'Python ', 'PASS Overload')):
                    print(line)
            print(backend,name,'MatMul %d/%d Transpose %d/%d'%(
                counts[0],len(SHAPES),counts[1],len(TRANSPOSE)),
                'PASS' if passed else 'FAIL exit=0x%08X'%(p.returncode & 0xffffffff))
    if not ok:
        raise SystemExit(1)

if __name__=='__main__':
    main()
