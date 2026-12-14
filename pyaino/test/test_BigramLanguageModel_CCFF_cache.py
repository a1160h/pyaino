# BigramLanguageModel: CCFF / KV cache integration test
# Requires the revised stems_blocks_heads.py and BigramLanguageModel.py.
from pyaino.Config import *
from pyaino.BigramLanguageModel import BigramLanguageModel
from pyaino.stems_blocks_heads import CausalConvFeedForward

set_seed(1234)


class TestModel(BigramLanguageModel):
    """Record the actual input lengths and offsets used by generate()."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.records = []

    def predict(self, idx, *args, **kwargs):
        next_idx = super().predict(idx, *args, **kwargs)
        self.records.append((idx.shape[-1], kwargs.get('offset', 0),
                             bool(kwargs.get('use_cache', False)),
                             self.get_cache_length()))
        return next_idx


def ccff_layers(model):
    if model.stem is not None:
        if isinstance(model.stem.transform, CausalConvFeedForward):
            yield model.stem.transform
    for block in model.blocks.layers:
        if isinstance(block.ffwd, CausalConvFeedForward):
            yield block.ffwd


def check_reset(model):
    for block in model.blocks.layers:
        assert block.get_cache_length() == 0
    for ccff in ccff_layers(model):
        assert ccff.cache is None


def check_cache(model, length):
    for block in model.blocks.layers:
        assert block.get_cache_length() == length
    for ccff in ccff_layers(model):
        pad = ccff.kernel_size - 1
        if pad > 0:
            assert ccff.cache.shape == (1, model.emb_dim, pad)
        else:
            assert ccff.cache is None


def predict_logits(model, idx, use_cache=False, offset=0):
    # Use the real predict() path (including Stem and all Blocks).
    model.predict(idx, stochastic=False, use_cache=use_cache, offset=offset)
    # unify=False: obtain logits at every position, not just the last token.
    z = model.blocks.layers[-1].y
    return model.lm_head.forward(z).copy()


def compare(expected, actual, label):
    assert expected.shape == actual.shape, label
    assert bool(np.isfinite(expected).all()), label
    assert bool(np.isfinite(actual).all()), label
    tol = 5e-3 if expected.dtype == np.float16 else 1e-4
    err = float(np.max(np.abs(expected - actual)))
    print(' ', label, 'max_abs:', err)
    assert bool(np.allclose(expected, actual, atol=tol, rtol=tol)), label


def test_chunks(model, idx, expected, chunks):
    model.reset_cache()
    check_reset(model)
    outputs = []
    offset = 0
    for length in chunks:
        outputs.append(predict_logits(model, idx[:, offset:offset+length],
                                      use_cache=True, offset=offset))
        offset += length
        check_cache(model, offset)
    assert offset == idx.shape[-1]
    compare(expected, np.concatenate(outputs, axis=1), str(chunks))
    model.reset_cache()
    check_reset(model)


def test_generate(model, seed, max_tokens):
    model.records.clear()
    expected = model.generate(seed, max_tokens=max_tokens, stochastic=False,
                              use_cache=False, flush=True).copy()
    check_reset(model)
    assert len(expected) == max_tokens
    assert all(not record[2] for record in model.records)

    model.records.clear()
    actual = model.generate(seed, max_tokens=max_tokens, stochastic=False,
                            use_cache=True, flush=True)
    check_reset(model)
    print('  generation exact:', bool(np.array_equal(expected, actual)))
    print('  cache trace (input length, offset, use_cache, cache length):')
    print(' ', model.records)

    # The current sliding-window implementation rebuilds the cache
    # whenever block_size has been reached.
    block_size = model.block_size
    expected_records = []
    for length in range(len(seed), max_tokens):
        if length == len(seed) or length > block_size:
            n = min(length, block_size)
            expected_records.append((n, 0, True, n))
        else:
            expected_records.append((1, length-1, True, length))
    assert model.records == expected_records, 'generate cache path mismatch'
    assert bool(np.array_equal(expected, actual)), 'generation mismatch'


def test_model(stem, ffwd, kernel_size=2, rope=True):
    print('\nstem:', stem, 'ffwd:', ffwd, 'kernel_size:', kernel_size,
          'rope:', rope)
    model = TestModel(vocab_size=64, block_size=12, emb_dim=32,
                      n_layer=2, n_head=4, expansion=2,
                      stem=stem, ffwd=ffwd, kernel_size=kernel_size,
                      kv_cache=True, sliding_window=True, unify=False,
                      rope=rope, positional_embedding=not rope)
    assert model.cache_available, 'CCFF cache is disabled in ModelBase'
    idx = np.array([[1, 5, 8, 2, 11, 7, 13, 4, 9]], dtype=np.int64)

    expected = predict_logits(model, idx)
    for chunks in ([1]*9, [3, 2, 4], [9]):
        test_chunks(model, idx, expected, chunks)

    # Generation beyond block_size, including rebuild and final reset.
    test_generate(model, idx[0, :3], max_tokens=17)

    # A normal forward/backward after cached generation.
    y, loss = model.forward(idx[:, :-1], idx[:, 1:], train=True,
                            use_cache=False)
    assert bool(np.isfinite(loss).all())
    model.backward()
    check_reset(model)
    print('  backward PASS')
    print('  PASS')


if __name__ == '__main__':
    test_model(None, 'ffn')           # control: conventional FFN
    test_model(None, 'ccff')          # CCFF in TransformerBlock
    test_model('NormCCFF', 'ffn')     # CCFF in Stem only
    test_model('NormCCFF', 'ccff')    # CCFF in Stem and Blocks
    test_model('NormCCFF', 'ccff', kernel_size=5)
    test_model('NormCCFF', 'ccff', rope=False)
    print('\nALL PASS')
