"""pyaino.nucleus の回帰試験。IDLEのF5、または python -m pyaino.test.test_nucleus。
引数なしではNumPyと導入済みのCuPyを試験。引数 numpy / cupy で個別実行。
通常微分14件、高階微分11件、走査状態5件、backtrace 9件、AttentionCore 2件、グラフ管理9件、高階微分の追加確認2件、接続と独立走査8件、勾配グラフ10件、演算子の初回切り替え4件の計74件。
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
            y.backtrace()
            check(id(x) in nucleus.backtrace_graph.seen_var, f'd{order}: x was not visited')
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
    sv, sf = trace.seen_var, trace.seen_func
    result = y.backtrace()
    assert result is None
    assert trace.seen_var is sv and trace.seen_func is sf
    assert sv == {id(y), id(v), id(b.inputs[0])} and sf == {id(a), id(b)}
    assert events == [b, a] and v.grad.item() == 4
    idle()
    print('PASS order and graph-owned sets')

    class Parent(nucleus.Function):
        def __forward__(self, v):
            self.child = Probe()
            return self.child(v)
        def __backward__(self, gy):
            return self.child.backward(gy)

    p = Parent()
    v = x()
    root = p(v)
    root.backtrace()
    assert sv == {id(root), id(v)} and sf == {id(p)}
    assert events[-1] is p and v.grad.item() == 2
    idle()
    print('PASS direct child keeps parent as current_func')

    other = Probe()(x())
    class Nested(Probe):
        def __backward__(self, gy):
            try:
                other.backtrace(grad=7, create_graph=True)
            except RuntimeError as exc:
                assert str(exc) == 'Backtrace is already running in Nested.'
                assert not cfg.Config.create_graph
            else:
                raise AssertionError('nested trace was accepted')
            assert trace.current_func is self
            assert other.grad is None and sf == {id(self), id(tail)}
            assert sv == {id(root), id(mid)}
            return gy * 2

    mid = Nested()(x())
    tail = Probe()
    root = tail(mid)
    root.backtrace()
    idle()
    print('PASS reentry blocked')

    class DefaultParent(Parent):
        def __backward__(self, gy):
            return self.child.backward() * gy

    p = DefaultParent()
    v = x()
    p(v).backtrace(grad=3)
    assert events[-1] is p and v.grad.item() == 6
    idle()
    print('PASS child.backward() uses default gradient')

    # 異常終了後は走査状態を保持するため、この試験をグループの最後に置く。
    class Broken(Probe):
        def __backward__(self, gy):
            assert trace.current_func is self
            raise RuntimeError('intentional')

    broken, tail = Broken(), Probe()
    mid = broken(x())
    root = tail(mid)
    try:
        root.backtrace()
    except RuntimeError as exc:
        assert str(exc) == 'intentional'
    else:
        raise AssertionError('missing exception')
    assert trace.current_func is broken
    assert sv == {id(root), id(mid)} and sf == {id(broken), id(tail)}
    assert not cfg.Config.in_backward and cfg.Config.create_graph
    print('PASS failed backward retains current_func and trace records')


def backtrace(backend):
    """独立した走査と合流、起点の勾配、再入、単一出力の合成関数を確認する。"""
    from pyaino import Config as cfg, nucleus as n, Activators as A, Functions as F
    verify(cfg, n, A, F)
    cfg.set_derivative(True)
    np = cfg.Config.np
    assert np.__name__ == backend
    graph = n.backtrace_graph
    sv, sf = graph.seen_var, graph.seen_func

    def data():
        return np.array([2.], dtype=np.float32)

    x = n.HDArray(data())
    u = x*x
    y, z = u*2, u*3
    y.backtrace()
    assert (u.grad.item(), x.grad.item()) == (2,8)
    z.backtrace()
    assert (u.grad.item(), x.grad.item()) == (3,12)
    assert not sf.intersection(id(f) for f in y.creator)
    assert graph.seen_var is sv and graph.seen_func is sf
    print('PASS separate traces 8 then 12')

    (y+z).backtrace()
    assert (u.grad.item(), x.grad.item()) == (5,20)
    assert id(x) in sv and id(u) in sv
    print('PASS shared branch 20')

    snapshot = sv.copy(), sf.copy()
    f = F.Square()
    f(x)
    f.backward(np.ones_like(data()))
    assert snapshot == (sv,sf) and x.grad.item()==20
    print('PASS explicit backward leaves trace unchanged')

    x.backtrace(grad=4)
    assert sv == {id(x)} and not sf and graph.current_func is None and x.grad.item()==4
    print('PASS leaf resets previous trace')

    x = n.HDArray(data())
    a = A.Sigmoid()
    y = a(x)
    (x+y).backtrace()
    t = y.item()
    assert abs(x.grad.item()-(1+t*(1-t))) < 1e-5
    assert id(a) in sf and id(x) in sv
    print('PASS ActivatorBase and shared input')

    x = n.HDArray(data())
    y = F.Square()(x)
    graph(y, grad=3)
    assert y.grad.item()==3 and x.grad.item()==12
    y.backtrace()
    assert y.grad.item()==1 and x.grad.item()==4
    assert cfg.Config.create_graph
    print('PASS explicit seed then default seed')

    with cfg.using_config('create_graph', False):
        graph(y, create_graph=True)
        assert isinstance(y.grad, n.HDArray) and x.grad.item()==4
        assert not cfg.Config.create_graph
        try:
            graph(y, grad=object(), create_graph=True)
        except Exception as exc:
            assert 'Invalid gradient specified' in str(exc)
        else:
            raise AssertionError('invalid gradient accepted')
        assert graph.current_func is None and not sv and not sf
        assert not cfg.Config.create_graph
    print('PASS create_graph restored on success and invalid seed')

    class Reenter(n.Function):
        def __forward__(self, x):
            return x * 2
        def __backward__(self, gy):
            seed = root.grad
            before = sv.copy(), sf.copy()
            assert cfg.Config.create_graph and seed.item()==3
            try:
                root.backtrace()
            except RuntimeError as exc:
                assert str(exc)=='Backtrace is already running in Reenter.'
            else:
                raise AssertionError('reentry accepted')
            assert cfg.Config.create_graph and graph.current_func is self
            assert root.grad is seed and seed.item()==3 and before==(sv,sf)
            return gy * 2

    root = Reenter()(x)
    root.backtrace(grad=3, create_graph=True)
    assert x.grad.item()==6 and graph.current_func is None
    print('PASS same root reentry preserves seed and trace')

    class Composite(n.CompositFunction):
        def _forward(self, x):
            u = x * x
            return u * 2

    with cfg.using_config('create_graph', False):
        c = Composite()
        c(data())
        gx = c.backward(1)
        assert gx.item() == 8, gx
        assert graph.current_func is None
        print('PASS CompositFunction single 8')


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


def graph_checks(backend, high):
    from pyaino import Config as cfg, nucleus as n, Functions, HDFunctions
    verify(cfg, n, Functions, HDFunctions)
    np = cfg.Config.np
    assert np.__name__ == backend
    (cfg.set_higher_derivative if high else cfg.set_derivative)(True)
    graph = n.computation_graph
    assert graph is n.backtrace_graph and isinstance(graph, n.ComputationGraph)
    for name in ('build_graph', 'get_grads', 'set_input_grads'):
        assert hasattr(graph, name) and not hasattr(n.Function, name)
    def data():
        return n.HDArray(np.array([2.], dtype=np.float32))

    if high:
        class ProbeHD(HDFunctions.Square):
            def fix_grads(self, gys):
                self.incoming = gys[0]
                result = super().fix_grads(gys)
                assert result[0] is self.incoming
                return result
        x = data()
        f = ProbeHD()
        y = f(x)
        gx = n.gradient(y, x)
        assert f.incoming is y.grad and isinstance(y.grad, n.HDArray)
        assert gx.item() == 4 and gx.creator
        print('PASS HD seed identity through fix_grads')
        assert n.gradient(gx, x).item() == 2
        assert graph.current_func is None
        print('PASS gradient twice via computation_graph')
        return

    class Twice(n.Function):
        def __forward__(self, x):
            return x * 2
        def __backward__(self, gy):
            return gy * 2

    x, f = data(), Twice()
    y = f(x)
    assert f.inputs[0] is x and f.outputs[0]() is y
    assert f in y.creator and y.generation == f.generation + 1
    assert graph.get_grads(f)[0].item() == 0
    print('PASS graph connections and missing output gradient')

    class Explicit(Twice):
        def backward(self, gy):
            self.received = gy
            return super().backward(gy)
        def fix_grads(self, gys):
            result = super().fix_grads(gys)
            assert result[0] is self.received
            self.fixed = result[0]
            return result
    x, f = data(), Explicit()
    y = f(x)
    graph.backtrace(y, grad=3)
    assert f.fixed is y.grad and f.received is y.grad and x.grad.item() == 6
    print('PASS explicit gradient passed to backward and fix_grads')

    # 独立した走査で、グローバルな記録に誤って書き込まないか確認する。
    snapshot = graph.seen_var.copy(), graph.seen_func.copy()
    other = n.ComputationGraph()
    v, h = data(), Twice()
    z = h(v)
    other.backtrace(z, grad=4)
    assert v.grad.item() == 8 and other.seen_var == {id(z), id(v)}
    assert other.seen_func == {id(h)} and other.current_func is None
    assert snapshot == (graph.seen_var, graph.seen_func)
    print('PASS registration belongs to the traversing graph')

    # backward単独ではcurrent_funcが一致していても登録しない。
    graph.current_func = h
    try:
        assert h.backward().item() == 2
        assert h.backward(5).item() == 10 and v.grad.item() == 8
        assert snapshot == (graph.seen_var, graph.seen_func)
    finally:
        graph.current_func = None
    print('PASS backward independent of current_func')

    class Stop(Twice):
        def __backward__(self, gy):
            return None
    v = data()
    root = Stop()(v)
    root.backtrace()
    assert v.grad is None and graph.seen_var == {id(root)}
    assert graph.current_func is None
    print('PASS None skips gradient registration')

    # 一回の順伝播で得た二つの出力を保持したまま、起点を切り替える。
    class TwoOutputs(n.Function):
        def __forward__(self, x):
            return 2 * x, 3 * x

        def __backward__(self, gy, gz):
            self.received = (gy.item(), gz.item())
            return 2 * gy + 3 * gz

    x, f = data(), TwoOutputs()
    y, z = f(x)
    for label, root, expected_gys, expected_gx in (
        ('y', y, (1, 0), 2),
        ('z after y', z, (0, 1), 3),
        ('y after z', y, (1, 0), 2),
    ):
        root.backtrace()
        assert graph.seen_var == {id(root), id(x)}
        assert f.received == expected_gys, (label, f.received)
        assert x.grad.item() == expected_gx, (label, x.grad)
        print('PASS two outputs', label, 'gx', expected_gx)

    total = y + z
    total.backtrace()
    assert graph.seen_var == {id(total), id(y), id(z), id(x)}
    assert f.received == (1, 1) and x.grad.item() == 5
    print('PASS two outputs y+z gx 5')


def independent_graph_checks(backend):
    from pyaino import Config as cfg
    from pyaino import nucleus as n
    verify(cfg, n)
    cfg.set_derivative(True)
    np = cfg.Config.np
    check(np.__name__ == backend, 'Wrong backend')
    outer = n.computation_graph

    def data():
        return np.array([2.0], dtype=cfg.Config.dtype)

    def snapshot(g):
        return g.current_func, g.seen_var.copy(), g.seen_func.copy()

    # 接続はクラスから直接呼べる。既存の走査記録には触れない。
    assert isinstance(vars(n.ComputationGraph)['build_graph'], staticmethod)
    x = n.HDArray(data())
    (x * x).backtrace()
    before = snapshot(outer)
    f, y = n.Function(), n.HDArray(data())
    x.generation = 4
    n.ComputationGraph.build_graph(f, [x], [y])
    assert f.generation == 4 and f.graph_exist
    assert y.generation == 5 and y.creator == {f}
    assert snapshot(outer) == before
    # 同じ接続試験で、入力なし・None・不完全な入出力も確認する。
    graph = n.ComputationGraph
    assert isinstance(vars(graph)['assert_graph_ready'], staticmethod)
    for inputs, generation in (([], 0), ([None], 0), ([None, None], 0), ([None, x], 4)):
        probe, out = n.Function(), n.HDArray(data())
        probe.generation = 9
        graph.build_graph(probe, inputs, [out])
        assert probe.generation == generation
        assert out.generation == probe.generation + 1 and out.creator == {probe}

    for attr in (None, 'creator', 'generation'):
        bad = data() if attr is None else n.HDArray(data())
        if attr is not None:
            delattr(bad, attr)
        expected = TypeError if attr is None else RuntimeError
        for inputs, outputs in (([bad], [n.HDArray(data())]), ([x], [bad])):
            probe = n.Function()
            try:
                graph.build_graph(probe, inputs, outputs)
            except expected:
                assert not probe.graph_exist
            else:
                raise AssertionError('invalid graph variable accepted')
    assert snapshot(outer) == before
    print('PASS static build_graph, generation and input/output validation')

    # グローバルなインスタンスのメソッドを経由していないことを確認する。
    def unexpected(*args):
        raise AssertionError('forward called the global instance')
    outer.build_graph = unexpected
    try:
        x = n.HDArray(data())
        y = x * x
        assert y.generation == 1 and len(y.creator) == 1
        assert snapshot(outer) == before
    finally:
        del outer.build_graph
    print('PASS forward uses class-level connection')

    class Composite(n.CompositFunction):
        def _forward(self, x):
            return x * x

    a, b = Composite(), Composite()
    assert isinstance(a.graph, n.ComputationGraph)
    assert len({id(g) for g in (a.graph, b.graph, outer)}) == 3
    with cfg.using_config('create_graph', False):
        a(data())
        assert a.backward(3).item() == 12
        assert a.graph.seen_var == {id(a.inputs[0]), id(a.outputs[0])}
        assert a.graph.seen_func == {id(f) for f in a.outputs[0].creator}
        first = snapshot(a.graph)
        assert snapshot(b.graph) == (None, set(), set())
        b(data())
        assert b.backward().item() == 4
        assert snapshot(a.graph) == first and snapshot(outer) == before
        assert a.graph.seen_var.isdisjoint(b.graph.seen_var)
        assert a.graph.seen_func.isdisjoint(b.graph.seen_func)
    print('PASS independent instances and explicit backward')

    # create_graph=True では従来どおり外側のグラフを使う。
    c = Composite()
    x = n.HDArray(data())
    y = c(x)
    y.backtrace()
    assert x.grad.item() == 4 and id(x) in outer.seen_var
    assert snapshot(c.graph) == (None, set(), set())
    try:
        c.backward()
    except NotImplementedError:
        pass
    else:
        raise AssertionError('explicit backward in graph mode')
    print('PASS graph-enabled forward uses outer graph')

    class Block(n.Function):
        def __init__(self, part):
            super().__init__()
            self.part = part

        def __forward__(self, x):
            assert type(x) is np.ndarray
            return self.part.forward(x)

        def __backward__(self, gy):
            assert outer.current_func is self
            state = snapshot(outer)
            gx = self.part.backward(gy)
            assert snapshot(outer) == state
            assert self.part.graph.current_func is None
            assert not cfg.Config.create_graph
            return gx

    def nested(seed, expected):
        part = Composite()
        block = Block(part)
        x = n.HDArray(data())
        u = block(x)
        root = u + x
        assert part.inputs[0] is not x
        root.backtrace(grad=seed)
        assert root.item() == 6 and x.grad.item() == expected
        assert part.inputs[0].grad.item() == 4 * seed
        assert outer.seen_var == {id(root), id(u), id(x)}
        assert outer.seen_func == {id(block), id(next(iter(root.creator)))}
        assert part.graph.seen_var == {id(part.inputs[0]), id(part.outputs[0])}
        assert len(part.graph.seen_func) == 1
        assert outer.seen_func.isdisjoint(part.graph.seen_func)
        assert outer.current_func is None and cfg.Config.create_graph

    nested(1, 5)
    print('PASS nested square plus direct branch gx 5')
    nested(3, 15)
    print('PASS nested weighted branch gx 15')

    class InnerError(Exception):
        pass

    class Guard(n.Function):
        def __forward__(self, x):
            return 2 * x

        def __backward__(self, gy):
            assert outer.current_func is block
            assert part.graph.current_func is self
            state = snapshot(part.graph)
            root = part.outputs[0]
            seed = root.grad
            try:
                part.graph.backtrace(root, grad=99)
            except RuntimeError as exc:
                assert 'already running' in str(exc)
            else:
                raise AssertionError('same graph reentry allowed')
            assert root.grad is seed and snapshot(part.graph) == state
            if part.fail:
                raise InnerError()
            return 2 * gy

    class Guarded(n.CompositFunction):
        def _forward(self, x):
            self.guard = Guard()
            return self.guard(x)

    part = Guarded()
    block = Block(part)
    part.fail = True
    x = n.HDArray(data())
    root = block(x)
    try:
        root.backtrace()
    except InnerError:
        pass
    else:
        raise AssertionError('inner exception lost')
    # 内外の走査は、それぞれ異常終了時の関数と記録を保持する。
    assert outer.current_func is block
    assert part.graph.current_func is part.guard
    assert cfg.Config.create_graph and not cfg.Config.in_backward
    assert outer.seen_var == {id(root)} and outer.seen_func == {id(block)}
    assert part.graph.seen_var == {id(part.outputs[0])}
    assert part.graph.seen_func == {id(part.guard)}
    print('PASS nested failure retains both functions and independent records')

    # 再入禁止の判定で、障害解析に必要な記録や起点の勾配を上書きしない。
    for graph, y in ((outer, root), (part.graph, part.outputs[0])):
        before = snapshot(graph)
        seed = y.grad
        try:
            graph.backtrace(y, grad=99)
        except RuntimeError as exc:
            assert 'already running' in str(exc)
        else:
            raise AssertionError('trace accepted after failed backward')
        assert snapshot(graph) == before and y.grad is seed
    print('PASS reentry after failure preserves both traces')


def grad_graph_checks(backend):
    """勾配値の集積と、高階微分に必要なグラフの接続を分けて確認する。"""
    import weakref
    from pyaino import Config as cfg, nucleus as n, HDFunctions as H
    verify(cfg, n, H)
    cfg.set_higher_derivative(True)
    np = cfg.Config.np
    assert np.__name__ == backend
    Graph = n.ComputationGraph
    assert isinstance(vars(Graph)['build_grad_graph'], staticmethod)

    def data(value=2):
        return n.HDArray(np.array([value], dtype=np.float32))

    def put(graph, x, gx):
        f = n.Function()
        f.inputs = [x]
        graph.set_input_grads(f, (gx,))

    # 通常の配列も値を登録する。高階微分時の集積先は最初からHDArray。
    graph, x = Graph(), data()
    put(graph, x, np.array([3.], dtype=np.float32))
    assert isinstance(x.grad, n.HDArray) and x.grad.item() == 3
    assert x.grad.generation == 0 and not x.grad.creator
    assert graph.seen_var == {id(x)}
    print('PASS ndarray gradient initializes HD accumulator without creator')

    # 生成元が空でも世代を引き継ぐ。集積済みの世代は下げない。
    original = x.grad
    for generation in (4, 1):
        gx = data(1)
        gx.generation = generation
        put(graph, x, gx)
        assert x.grad is original and x.grad.generation == 4 and not x.grad.creator
    assert x.grad.item() == 5
    print('PASS generation maximum with empty creator')

    # グラフに接続する両端の型と属性を検査する。
    for side in ('accumulator', 'source'):
        for missing in (None, 'generation', 'creator'):
            x = data()
            x.grad, gx = data(), data()
            bad = np.array([1.], dtype=np.float32) if missing is None else data()
            if missing:
                delattr(bad, missing)
            if side == 'accumulator':
                x.grad = bad
            else:
                gx = bad
            expected = TypeError if missing is None else RuntimeError
            try:
                Graph.build_grad_graph(x, gx)
            except expected:
                pass
            else:
                raise AssertionError((side, missing))
        print('PASS build_grad_graph validates ' + side)

    # 片方の枝にだけ、別の変数から計算したバイアスを渡す。
    # その枝の世代が高くなり、同世代の関数の走査順に依存せず順序を指定できる。
    class Linear(n.Function):
        def __forward__(self, x, b):
            return 3 * x + b

        def __backward__(self, gy):
            gx = 3 * gy
            assert type(gx) is np.ndarray
            order.append('linear')
            return gx, gy

    class Quadratic(n.HDFunction):
        def __forward__(self, x, b):
            self.x = x
            return x * x + b

        def __backward__(self, gy):
            gx = gy * 2 * self.x
            assert isinstance(gx, n.HDArray) and gx.creator
            order.append('square')
            return gx, gy

    for first in ('linear', 'square'):
        order = []
        x, b = data(), data(1)
        late = H.assign(data(1))
        u = Linear()(x, late if first == 'linear' else b)
        v = Quadratic()(x, b if first == 'linear' else late)
        y = u + v
        g = n.gradient(y, x)
        assert order == ([first, 'square'] if first == 'linear' else [first, 'linear'])
        assert g.item() == 7 and isinstance(g, n.HDArray) and g.creator
        assert n.gradient(g, x).item() == 2
        print('PASS mixed branches ' + first + ' first: gx=7 ggx=2')

    # 異なる二つの生成元を一つの勾配変数につなぐ。
    x, t = data(), data()
    a, b = H.square(t), H.assign(t)
    expected = a.creator | b.creator
    graph = Graph()
    put(graph, x, a)
    put(graph, x, b)
    assert len(expected) == 2 and x.grad.creator == expected
    assert x.grad.item() == 6 and x.grad.generation == max(a.generation, b.generation)
    assert all(f.outputs[0]() is x.grad for f in expected)
    assert n.gradient(x.grad, t).item() == 5
    print('PASS merged creators and reverse links')

    # 生成元の二出力のうち、対象の弱参照だけを差し替える。
    class Pair(n.HDFunction):
        def __forward__(self, t):
            return 2 * t, 3 * t

        def __backward__(self, ga, gb):
            return 2 * ga + 3 * gb

    for index in (0, 1):
        f, t, x = Pair(), data(), data()
        ys = f(t)
        other = f.outputs[1 - index]
        put(Graph(), x, ys[index])
        assert len(f.outputs) == 2 and x.grad.creator == {f}
        assert isinstance(f.outputs[index], weakref.ReferenceType)
        assert f.outputs[index]() is x.grad and x.grad is not ys[index]
        assert f.outputs[1 - index] is other and other() is ys[1 - index]
        assert n.gradient(x.grad, t).item() == 2 + index
        assert n.gradient(ys[1 - index], t).item() == 3 - index
        print('PASS replace output ' + str(index) + ' and preserve sibling')

    # 使われない出力の弱参照がすでに切れていても位置を維持する。
    import gc
    f, t, x = Pair(), data(), data()
    gx, unused = f(t)
    ref = f.outputs[1]
    del unused
    gc.collect()
    assert ref() is None
    put(Graph(), x, gx)
    assert len(f.outputs) == 2 and f.outputs[0]() is x.grad and f.outputs[1] is ref
    assert n.gradient(x.grad, t).item() == 2
    print('PASS preserve expired sibling weak reference')


def operator_checks(backend, composite):
    """各プロセスで ID 0 から開始し、状態番号と実際の乗算の両方を確認する。"""
    from pyaino import Config as cfg, nucleus, Functions, HDFunctions
    np = cfg.Config.np
    A = nucleus.HDArray
    original = A.__mul__
    check(np.__name__ == backend and cfg.Config.operator_state == 0, 'initial state')

    def expect(state, mul):
        check(cfg.Config.operator_state == state, f'expected operator_state {state}')
        check(A.__mul__ is mul, 'unexpected HDArray.__mul__')

    if not composite:
        with nucleus.OperatorOverload(True):
            expect(3, Functions.mul)
        expect(1, original)
        print('PASS first with 0 -> 1 -> 3 -> 1')

        with nucleus.OperatorOverload(True):
            try:
                with nucleus.OperatorOverload(False):
                    expect(1, original)
                    raise ValueError('test exit')
            except ValueError:
                pass
            expect(3, Functions.mul)
        expect(1, original)
        print('PASS nested temporary stop and exception restoration')
        return

    class Square(nucleus.CompositFunction):
        def _forward(self, x):
            expect(3, Functions.mul)
            return x * x

    f = Square()
    y = f.forward(np.array([2.0], dtype=cfg.Config.dtype))
    expect(1, original)
    check(not cfg.Config.create_graph and not cfg.Config.derivative
          and not cfg.Config.higher_derivative, 'mode leaked')
    check(y.item() == 4 and f.backward(1).item() == 4, 'composite square')
    expect(1, original)
    print('PASS first CompositFunction restores operators')

    cfg.set_higher_derivative(True)
    expect(3, HDFunctions.mul)
    x = A(np.array([2.0], dtype=cfg.Config.dtype))
    gx = nucleus.gradient(x * x, x)
    ggx = nucleus.gradient(gx, x)
    check(gx.item() == 4 and ggx.item() == 2, 'higher derivative after composite')
    cfg.set_higher_derivative(False)
    expect(1, original)
    print('PASS higher derivative after first CompositFunction')


def worker(backend, mode):
    check(__debug__, 'Run without Python optimization')
    if backend == 'numpy':
        sys.modules['cupy'] = None
    from pyaino import nucleus
    path = Path(nucleus.__file__).resolve()
    print('Testing:', path)
    if mode in ('derivative', 'higher_derivative'):
        return run(backend, mode)
    if mode in ('operator', 'operator_composite'):
        operator_checks(backend, mode == 'operator_composite')
    elif mode in ('graph', 'graph_hd'):
        graph_checks(backend, mode == 'graph_hd')
    elif mode == 'grad_graph':
        grad_graph_checks(backend)
    elif mode == 'independent':
        independent_graph_checks(backend)
    elif mode == 'state':
        state(backend)
    elif mode == 'backtrace':
        backtrace(backend)
    else:
        attention(backend, mode)
    return True


GROUPS = (('derivative', 14), ('higher_derivative', 11), ('state', 5), ('backtrace', 9),
          ('EntropyDivergence', 1), ('JSDivergence', 1), ('graph', 9), ('graph_hd', 2), ('independent', 8),
          ('grad_graph', 10), ('operator', 2), ('operator_composite', 2))


WORKER_SCRIPT = Path(__file__).resolve()


def run_group(backend, mode, expected):
    # IDLE (pythonw.exe) でも子プロセスの標準出力と例外を画面で確認できるようにする。
    cmd = [sys.executable, '-B', '-u', '-X', 'utf8', str(WORKER_SCRIPT),
           '--worker', backend, mode]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            encoding='utf8', errors='replace')
    lines = result.stdout.splitlines()
    count = sum(line.startswith('PASS ') for line in lines)
    ok = (result.returncode == 0 and count == expected
          and not any(line.startswith('FAIL ') for line in lines))
    if ok:
        for line in lines:
            if mode in ('graph', 'graph_hd', 'independent', 'grad_graph', 'operator', 'operator_composite') and line.startswith('PASS '):
                print(line)
            elif line.startswith(('  inside forward/', 'Config file:', 'NOTE:', 'PASS Entropy', 'PASS JS')):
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
