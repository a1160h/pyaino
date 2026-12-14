# CausalConvFeedForward: full sequence / cached chunk equivalence
# Install the revised stems_blocks_heads.py in pyaino before running.
from pyaino.Config import *
from pyaino.stems_blocks_heads import CausalConvFeedForward

set_seed(1234)


def compare(ccff, x, expected, chunks):
    ccff.reset_cache()
    outputs = []
    start = 0
    for length in chunks:
        y = ccff.forward(x[:, start:start+length, :], use_cache=True)
        assert y.shape == x[:, start:start+length, :].shape
        outputs.append(y)
        start += length
    assert start == x.shape[1]
    actual = np.concatenate(outputs, axis=1)
    tol = 2e-3 if x.dtype == np.float16 else 1e-5
    err = float(np.max(np.abs(expected - actual)))
    print('  chunks:', chunks, 'max_abs:', err)
    assert np.allclose(expected, actual, atol=tol, rtol=tol)

    pad = ccff.kernel_size - 1
    if pad > 0:
        history = np.pad(x.transpose(0, 2, 1), ((0, 0), (0, 0), (pad, 0)))
        assert ccff.cache.shape == (x.shape[0], x.shape[-1], pad)
        assert np.array_equal(ccff.cache, history[:, :, -pad:])
    else:
        assert ccff.cache is None

    ccff.reset_cache()
    assert ccff.cache is None


for kernel_size in (1, 2, 3, 5):
    print('\nkernel_size:', kernel_size)
    ccff = CausalConvFeedForward(emb_dim=16, expansion=2,
                                 kernel_size=kernel_size)
    x = np.random.randn(2, 9, 16).astype(Config.dtype)
    expected = ccff.forward(x, use_cache=False).copy()
    for chunks in ([1]*9, [4, 1, 4], [2, 3, 4], [9]):
        compare(ccff, x, expected, chunks)

    # Prefill shorter than the required history, including zero padding.
    short = x[:, :2, :]
    expected_short = ccff.forward(short).copy()
    compare(ccff, short, expected_short, [1, 1])

    # Cached forward must not allow backward.
    y = ccff.forward(x[:, :1, :], use_cache=True)
    try:
        ccff.backward(np.ones_like(y))
    except RuntimeError as exc:
        assert str(exc) == 'CCFF cache does not support backward'
    else:
        raise AssertionError('Cached backward was not rejected')
    ccff.reset_cache()

    # Existing training path remains usable after cached inference.
    y = ccff.forward(x, use_cache=False)
    assert np.allclose(y, expected)
    gx = ccff.backward(np.ones_like(y))
    assert gx.shape == x.shape and bool(np.isfinite(gx).all())
    print('  PASS')

print('\nALL PASS')
