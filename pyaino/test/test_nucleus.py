"""pyaino.nucleus の回帰試験。IDLEのF5、または python -m pyaino.test.test_nucleus。
引数なしではNumPyと導入済みのCuPyを試験。引数 numpy / cupy で個別実行。
通常微分14件、高階微分11件、走査状態5件、AttentionCore 2件。
モード間の状態の持ち越しとCuPyでの終了時障害を切り分けるため、各組を別プロセスで実行する。
"""
import importlib.util
import platform
import subprocess
import sys
import traceback
from pathlib import Path


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def verify(*modules):
    import pyaino
    folder = Path(pyaino.__file__).resolve().parent
    for mod in modules:
        path = Path(mod.__file__).resolve()
        print('Loaded', path)
        check(path.parent == folder, 'Mixed pyaino modules: ' + str(path))


def run(backend, mode):
    import numpy as host
    if backend == 'cupy':
        import cupy as cp
        devices = []
        for i in range(cp.cuda.runtime.getDeviceCount()):
            name = cp.cuda.runtime.getDeviceProperties(i)['name']
            devices.append(name.decode() if isinstance(name, bytes) else name)
        check(devices, 'No CUDA device')
        i = cp.cuda.runtime.getDevice()
        dev = cp.cuda.Device(i)
        dev.use()
        print('GPU', i, devices[i], 'CC', dev.compute_capability)

    from pyaino import Config as cfg, nucleus, Functions, HDFunctions, safe_np
    from pyaino.nucleus import HDArray, Function, HDFunction
    verify(cfg, nucleus, Functions, HDFunctions, safe_np)
    np = cfg.Config.np
    high = mode == 'higher_derivative'
    check(np.__name__ == backend, 'Wrong backend')
    print('Python', platform.python_version(), 'NumPy', host.__version__, backend, np.__version__)
    if high:
        cfg.set_higher_derivative(True)
        F = HDFunctions
        Base = HDFunction
    else:
        cfg.set_derivative(True)
        F = Functions
        Base = Function
    check(cfg.Config.create_graph and cfg.Config.operator_state == 3, 'setup failed')
    check(cfg.Config.higher_derivative == high, 'wrong mode')

    def cpu(a):
        check(a is not None, 'missing gradient')
        a = a.view(np.ndarray)
        return a.get() if backend == 'cupy' else a

    def compare(a, expected, label):
        v = cpu(a) if isinstance(a, np.ndarray) else host.asarray(a)
        check(v.shape == expected.shape, f'{label}: {v.shape} vs {expected.shape}')
        host.testing.assert_allclose(v, expected, rtol=5e-5, atol=5e-6, err_msg=label)

    def ptr(x):
        return x.data.ptr if backend == 'cupy' else x.ctypes.data

    # 引数、保存入力、明示的な逆伝播を実際に観察する。
    class Probe(F.Square):
        def __forward__(self, x):
            self.arg = x
            return super().__forward__(x)

    class Fourth(Base):
        def __init__(self):
            super().__init__()
            self.a = Probe()
            self.b = F.Square()
            self.calls = []

        def __forward__(self, x):
            self.arg = x
            return self.b(self.a(x))

        def __backward__(self, gy):
            gz = self.b.backward(gy)
            self.calls.append('b')
            gx = self.a.backward(gz)
            self.calls.append('a')
            return gx

    class Chain(Base):
        def __init__(self, *layers):
            super().__init__()
            self.layers = layers

        def __forward__(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

        def __backward__(self, g):
            for layer in reversed(self.layers):
                g = layer.backward(g)
            return g

    class Affine(Base):
        def __init__(self):
            super().__init__()
            self.mul = F.Mul()
            self.add = F.Add()

        def __forward__(self, x):
            z = self.mul(x, np.array([2.0], dtype=np.float32))
            return self.add(z, np.array([1.0], dtype=np.float32))

        def __backward__(self, gy):
            gz, _ = self.add.backward(gy)
            gx, _ = self.mul.backward(gz)
            return gx

    class Branch(Base):
        def __init__(self):
            super().__init__()
            self.a, self.b, self.add = F.Square(), F.Exp(), F.Add()

        def __forward__(self, x):
            return self.add(self.a(x), self.b(x))

        def __backward__(self, gy):
            ga, gb = self.add.backward(gy)
            return self.a.backward(ga) + self.b.backward(gb)

    # 全て要素ごとの関数。単位勾配からのbacktraceで各要素の導関数を比較できる。
    t = host.array([-1., -0.5, 0., 0.25, 1., 1.5], dtype=host.float64)
    one = host.ones_like(t)
    e, e2, q = host.exp(t), host.exp(2*t), host.exp(t*t)
    s, c = host.sin(t), host.cos(t)
    refs = [
        ('2x+1', Affine(), (2*t+1, 2*one, 0*t, 0*t)),
        ('square', Chain(F.Square()), (t*t, 2*t, 2*one, 0*t)),
        ('x^4', Fourth(), (t**4, 4*t**3, 12*t*t, 24*t)),
        ('nested x^8', Chain(Fourth(), F.Square()),
         (t**8, 8*t**7, 56*t**6, 336*t**5)),
        ('exp', Chain(F.Exp()), (e, e, e, e)),
        ('exp(x)^2', Chain(F.Exp(), F.Square()), (e2, 2*e2, 4*e2, 8*e2)),
        ('sin', Chain(F.Sin()), (s, c, -s, -c)),
        ('exp(x^2)', Chain(F.Square(), F.Exp()),
         (q, 2*t*q, (2+4*t*t)*q, (12*t+8*t**3)*q)),
        ('x^2+exp(x)', Branch(), (t*t+e, 2*t+e, 2+e, e)),
    ]

    def variable():
        return HDArray(np.asarray(t, dtype=np.float32))

    def test_direct():
        p = Fourth()
        x = variable()
        with cfg.using_config('create_graph', False):
            y = p(x)
            check(not p.graph_exist and not p.a.graph_exist, 'graph created when disabled')
            gx = p.backward(np.ones(x.shape, dtype=np.float32))
            check(x.grad is None, 'direct backward wrote to x.grad')
            compare(y, t**4, 'direct forward')
            compare(gx, 4*t**3, 'direct backward')

    def test_math(p, ref):
        x = variable()
        y = p(x)
        check(p in y.creator, 'missing outer creator')
        compare(y, ref[0], 'forward')
        for order in range(1, 4 if high else 2):
            x.grad = None
            seen, _ = y.backtrace()
            check(id(x) in seen, f'd{order}: x was not visited')
            y = x.grad
            compare(y, ref[order], f'd{order}')

    def test_views():
        class Inspect(Function):
            def __forward__(self, x):
                self.x = x
                self.fstate = cfg.Config.operator_state
                return np.square(x)

            def __backward__(self, gy):
                self.gy = gy
                self.bstate = cfg.Config.operator_state
                return 2 * self.x * gy

        for data in (np.array(1.5, dtype=np.float32),
                     np.arange(12, dtype=np.float32).reshape(3, 4),
                     np.arange(12, dtype=np.float32).reshape(3, 4)[::-1, ::2]):
            x, g = HDArray(data), HDArray(data.copy())
            p = Inspect()
            y = p(x)
            gx = p.backward(g)
            check(p.inputs[0] is x and y.creator == {p}, 'outer graph')
            for arg, original in ((p.x, x), (p.gy, g)):
                check(type(arg) is np.ndarray, type(arg))
                check(ptr(arg) == ptr(original) and arg.strides == original.strides
                      and arg.shape == original.shape and arg.dtype == original.dtype, 'view')
            check(p.fstate == p.bstate == 3, 'operator state')
            compare(gx, 2 * cpu(x)**2, 'view gradient')
        print('  inside forward/backward:', type(p.x).__name__, type(p.gy).__name__,
              'operator_state', p.fstate, p.bstate)

    def test_release():
        class Pair(Function):
            def __forward__(self, x):
                self.a, self.b = Functions.Square(), Functions.Exp()
                return self.b(self.a(x))

            def __backward__(self, gy):
                return self.a.backward(self.b.backward(gy))

        p, x = Pair(), variable()
        y = p(x)
        check(not p.a.graph_exist and not p.b.graph_exist, 'unexpected child graph')
        check('x' in p.a.io_aliases and 'y' in p.b.io_aliases, 'aliases not recorded')
        y.backtrace()
        compare(x.grad, 2*t*q, 'exp(x^2)')
        check(p.a.x is None and p.b.y is None and p.a.outputs is None
              and p.b.outputs is None, 'child references retained')

    def test_external():
        class Product(Function):
            def __forward__(self, x, *, factor):
                self.factor = factor
                return x * factor

            def __backward__(self, gy):
                return gy * self.factor

        calls = []
        original = Function.forward
        def trace(obj, *args, **kwargs):
            internal = cfg.Config.in_forward or cfg.Config.in_backward
            y = original(obj, *args, **kwargs)
            if internal:
                calls.append(type(obj).__name__)
                check(not obj.graph_exist, 'unexpected child graph')
            return y

        Function.forward = trace
        try:
            x = variable()
            c = HDArray(np.array(2., dtype=np.float32))
            y = Product()(x, factor=c)
            y.backtrace()
            compare(y, 2*t, 'keyword')
            compare(x.grad, 2*one, 'keyword grad')
            check(c.grad is None, 'keyword grad written')
            print('  keyword HDArray, child calls:', calls)
            calls.clear()
            x = variable()
            y = Functions.Pow(c)(x)
            y.backtrace()
            compare(x.grad, 2*t, 'Pow grad')
            print('  Pow exponent HDArray, child calls:', calls)
        finally:
            Function.forward = original

    def test_outer():
        x = variable()
        y = x*x + x
        y.backtrace()
        compare(x.grad, 2*t+1, 'shared input')
        check(cfg.Config.operator_state == 3, 'overload lost')

    tests = [('direct', test_direct)]
    if not high:
        tests += [('views and operator state', test_views),
                  ('release aliases', test_release),
                  ('HDArray via kwargs and attribute', test_external),
                  ('outer operators and shared input', test_outer)]
    else:
        tests.append(('standalone Square', lambda: test_math(F.Square(), refs[1][2])))
    for label, obj, ref in refs:
        tests.append((label, lambda p=obj, r=ref: test_math(p, r)))

    passed = 0
    for label, test in tests:
        try:
            test()
            if backend == 'cupy':
                np.cuda.get_current_stream().synchronize()
            check(cfg.Config.create_graph and nucleus.backtrace_graph.current_func is None
                  and cfg.Config.operator_state == 3, 'state not restored')
            print('PASS', label)
            passed += 1
        except Exception as exc:
            print('FAIL', label, '|', type(exc).__name__, str(exc).splitlines()[:1])
            traceback.print_exc()
    print(backend, mode, f'{passed}/{len(tests)}')
    return passed == len(tests)


def state(backend):
    from pyaino import Config as cfg, nucleus, Functions
    verify(cfg, nucleus, Functions)
    cfg.set_derivative(True)
    np = cfg.Config.np
    assert np.__name__ == backend
    trace = nucleus.backtrace_graph
    assert isinstance(trace, nucleus.BacktraceGraph)
    print("Config file:", cfg.__file__)
    if hasattr(cfg.Config, "backtrace_duration"):
        print("NOTE: unused Config.backtrace_duration =", repr(cfg.Config.backtrace_duration))
    events = []

    def idle():
        assert trace.current_func is None

    def x():
        return nucleus.HDArray(np.array([3.], dtype=np.float32))

    class Probe(nucleus.Function):
        def __forward__(self, x):
            return x * 2

        def __backward__(self, gy):
            events.append(trace.current_func)
            return gy * 2

    idle()
    a, b = Probe(), Probe()
    v = x()
    y = b(a(v))
    sv, sf = set(), set()
    rv, rf = y.backtrace(seen_var=sv, seen_func=sf)
    assert rv is sv and rf is sf and id(v) in sv and {id(a),id(b)} <= sf
    assert events == [b, a] and v.grad.item() == 4
    idle()
    print('PASS order and shared sets')

    class Parent(nucleus.Function):
        def __forward__(self, v):
            self.child = Probe()
            return self.child(v)
        def __backward__(self, gy):
            return self.child.backward(gy)

    p = Parent()
    v = x()
    p(v).backtrace()
    assert events[-1] is p and v.grad.item() == 2
    idle()
    print('PASS direct child keeps parent as current_func')

    other = Probe()(x())
    class Nested(Probe):
        def __backward__(self, gy):
            try:
                other.backtrace()
            except Exception as exc:
                assert 'During backtrace' in str(exc)
            else:
                raise AssertionError('nested trace was accepted')
            assert trace.current_func is self
            return gy * 2

    Nested()(x()).backtrace()
    idle()
    print('PASS reentry blocked')

    class Broken(Probe):
        def __backward__(self, gy):
            assert trace.current_func is self
            raise RuntimeError('intentional')

    try:
        Broken()(x()).backtrace()
    except RuntimeError as exc:
        assert str(exc) == 'intentional'
    else:
        raise AssertionError('missing exception')
    idle()
    v = x()
    Probe()(v).backtrace()
    assert v.grad.item() == 2
    idle()
    print('PASS exception cleanup and next trace')

    class DefaultParent(Parent):
        def __backward__(self, gy):
            return self.child.backward() * gy

    p = DefaultParent()
    v = x()
    p(v).backtrace(grad=3)
    assert events[-1] is p and v.grad.item() == 6
    idle()
    print('PASS child.backward() uses default gradient')


def attention(backend, divname):
    from pyaino import Config as cfg, nucleus, Neuron, Regularizers as R
    verify(cfg, nucleus, Neuron, R)
    cfg.set_derivative(True)
    np = cfg.Config.np
    assert np.__name__ == backend
    np.random.seed(123)
    def sample():
        return np.random.randn(2, 4, 6, 4).astype('float32')
    data = [sample() for _ in range(3)]
    gy = sample()
    for div in (getattr(R, divname),):
        def make():
            reg = R.AttentionRegularizer(divergence1=div(), regularize1=R.PairwiseGap(gap=0.04), eta1=0.1)
            return Neuron.AttentionCore(regularizer=reg, causality=True)
        with cfg.using_config('create_graph', False):
            ref = make()
            ref(*(a.copy() for a in data))
            expected = ref.backward(gy.copy())
        args = [nucleus.HDArray(a.copy()) for a in data]
        model = make()
        y = model(*args)
        y.backtrace(grad=gy.copy())
        errors = []
        for arg, target in zip(args, expected, strict=True):
            val = arg.grad.view(np.ndarray)
            target = target.view(np.ndarray)
            assert bool(np.isfinite(val).all()) and bool(np.allclose(val,target,rtol=1e-5,atol=1e-6))
            errors.append(float(np.abs(val-target).max()))
        print('PASS',div.__name__,'+ PairwiseGap max_abs(gq,gk,gv)',errors)

    if backend == 'cupy':
        np.cuda.get_current_stream().synchronize()


def worker(backend, mode):
    check(__debug__, 'Run without Python optimization')
    if backend == 'numpy':
        sys.modules['cupy'] = None
    from pyaino import nucleus
    path = Path(nucleus.__file__).resolve()
    print('Testing:', path)
    if mode in ('derivative', 'higher_derivative'):
        return run(backend, mode)
    if mode == 'state':
        state(backend)
    else:
        attention(backend, mode)
    return True


GROUPS = (('derivative', 14), ('higher_derivative', 11), ('state', 5),
          ('EntropyDivergence', 1), ('JSDivergence', 1))


def run_group(backend, mode, expected):
    # IDLE (pythonw.exe) でも子プロセスの標準出力と例外を画面で確認できるようにする。
    cmd = [sys.executable, '-B', '-u', '-X', 'utf8', str(Path(__file__).resolve()),
           '--worker', backend, mode]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            encoding='utf8', errors='replace')
    lines = result.stdout.splitlines()
    count = sum(line.startswith('PASS ') for line in lines)
    ok = (result.returncode == 0 and count == expected
          and not any(line.startswith('FAIL ') for line in lines))
    if ok:
        for line in lines:
            if line.startswith(('  inside forward/', 'Config file:', 'NOTE:', 'PASS Entropy', 'PASS JS')):
                print(line)
            elif mode == 'derivative' and line.startswith(('Testing:', 'Python ', 'GPU ')):
                print(line)
    else:
        print(result.stdout)
    status = 'PASS' if ok else f'FAIL exit=0x{result.returncode & 0xffffffff:08X}'
    print(backend, mode, f'{count}/{expected}', status, flush=True)
    return count, ok


def main(targets=()):
    print('Python', sys.executable)
    ok = True
    for backend in targets or ('numpy', 'cupy'):
        if backend not in ('numpy', 'cupy'):
            raise SystemExit('Specify numpy or cupy')
        if backend == 'cupy' and importlib.util.find_spec('cupy') is None:
            print('SKIP cupy (not installed)')
            if targets:
                ok = False
            continue
        print(f'\n=== nucleus / {backend} ===', flush=True)
        results = [run_group(backend, mode, n) for mode, n in GROUPS]
        passed = all(success for _, success in results)
        count = sum(n for n, _ in results)
        total = sum(n for _, n in GROUPS)
        print(backend, f'{count}/{total}', 'PASS' if passed else 'FAIL')
        ok &= passed
    return ok


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        raise SystemExit(0 if worker(*sys.argv[2:]) else 1)
    if not main(sys.argv[1:]):
        raise SystemExit(1)
