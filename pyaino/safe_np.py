# safe_np.py
# 20261218 A.Inoue

# ================================================================
# safe_np 使用ガイドライン（最新版・NumPy 問題対応版）
# ================================================================
#
# 本モジュールは、NumPy / CuPy 間の差異や版数依存、
# さらに NumPy が HDArray を壊す問題を吸収し、
# 実装の安定性を高めるための「互換レイヤ」である。
#
# safe_np は自動微分のための必須要素ではなく、
# あくまで「NumPy 側の危険箇所を安全化するための補助レイヤ」である。
#
# ------------------------------------------------
# 【基本方針】
# ------------------------------------------------
# - safe_np は「NumPy 側で問題が起きる箇所に限定して使用する」
# - CuPy 側は既存の safe_cp をそのまま使用する（今回問題なし）
# - HDArray → ndarray 変換は np.asarray() によるゼロコピーを基本とする
# - すべての np 呼び出しを置き換えることは目的としない
#
# ------------------------------------------------
# 【使用すべき箇所（必須）】
# ------------------------------------------------
# NumPy 側で HDArray が壊れる可能性が高い関数は必ず safe_np を使う。
#
# ● 軸を扱う高レベル関数（NumPy が HDArray を壊す代表例）
#   sum, mean, max, min, std, var, prod,
#   argmax, argmin, cumsum, cumprod,
#   any, all, einsum
#
# ● 比較演算後の集約（最も壊れやすい）
#     y = x == a
#     np.sum(y)   ← safe_np.sum に置換必須
#
# ● ブールマスク関連
#     np.sum(x > 0)
#     np.any(x < 0)
#
# ● 結合・分割・形状操作で HDArray が混ざる場合
#   concatenate, stack, hstack, vstack, dstack
#   split, tile, repeat, take, put
#   reshape, broadcast_to, moveaxis, transpose
#   expand_dims, squeeze
#
# ------------------------------------------------
# 【使用が望ましい箇所（任意）】
# ------------------------------------------------
# - reshape, transpose, broadcast_to, expand_dims などの基本操作
# - concatenate / split / where / reduction 系など頻出処理
# → 統一的に扱いたい場合のみ safe_np を使用する
#
# ------------------------------------------------
# 【使用しなくてよい箇所】
# ------------------------------------------------
# - 明確に NumPy / CuPy 固有処理を行う場合
# - 外部ライブラリ制約により直接呼び出しが必要な場合
# - 挙動が完全に安定しており、ラップの必要がない場合
#
# ● CuPy 側の関数（今回問題なし）
#   einsum, sort, argsort, where, clip,
#   expand_dims, squeeze, triu_indices, tril_indices
#
# ------------------------------------------------
# 【設計原則】
# ------------------------------------------------
# - safe_np は「すべてを包む層」ではなく、
#     NumPy が HDArray を壊す箇所だけを吸収する層とする
#
# - HDArray → ndarray 変換は np.asarray() によるゼロコピーを徹底する
#     → 計算グラフ情報（creator, generation 等）を持ち込まない
#     → NumPy の __array_function__ 問題を完全に回避
#
# - 問題が起きた際に、
#     backend（NumPy/CuPy） / safe_np / 上位層
#   のどこが原因か切り分けやすく保つ
#
# - 必要最小限にとどめることで、
#     保守性と可読性のバランスを維持する
#
# ------------------------------------------------
# 【transpose の扱い】
# ------------------------------------------------
# - x.T はそのまま使用してよい（NumPy / CuPy 間で安定）
# - np.transpose(x) は x.T に置き換える（axes 指定なしの場合）
# - 軸指定あり transpose は safe_np 経由を推奨
#     snp.transpose(x, axes=...)
#
# ------------------------------------------------
# 【reduction 系（sum, mean など）】
# ------------------------------------------------
# - NumPy 側で HDArray を壊すため、safe_np で統一することが必須
# - CuPy 側は既存の safe_cp をそのまま使用する（問題なし）
#
# ================================================================

from pyaino.Config import *
from pyaino.nucleus import HDArray

if np.__name__ == "cupy":
    import cupy as _cupy
else:
    _cupy = None

try:
    import cupyx as _cupyx
except ImportError:
    _cupyx = None

import numpy as _numpy
from functools import lru_cache


"""
CuPy の高レベル API（cp.reshape, cp.transposeなど）は
内部で余計な引数を付けるので使いたくない
ndarray メソッド（gy.reshape(), gy.transpose()）は
pyaino の自動微分に捕まるので使えない
NumPy の API も使わない
だから CuPy の低レベル実装（core.core）を使う
NumPy のときは高レベル API (普通のもの np.reshape, np.transposeなど)
をそのまま使うが、逆にpyainoの自動微分を避ける（安全策）ため、ここで定義
（本来pyainoの自動微分は変数がHDArrayかどうかを見ているのでこれは安全策）

"""


def _resolve_attr(obj, path):
    """
    'a.b.c' のような属性パスを辿って取得する。
    見つからなければ None を返す。
    """
    for attr in path.split("."):
        obj = getattr(obj, attr, None)
        if obj is None:
            return None
    return obj


def _get_cupy12_modules():
    modules = []
    for path in ("_core.core", "core.core"):
        mod = _resolve_attr(_cupy, path)
        if mod is not None:
            modules.append(mod)
    return modules


def _get_cupy13_modules():
    modules = []
    core = getattr(_cupy, "_core", None)
    if core is not None:
        for attr in dir(core):
            if attr.startswith("_routines_"):
                mod = getattr(core, attr, None)
                if mod is not None:
                    modules.append(mod)
    return modules


@lru_cache(None)
def _load_cupy_func(name):
    """
    CuPy の内部関数を探索して返す（キャッシュ付き）。
    見つからなければ cupy.<name> を返す。

    - "reshape" → "reshape", "_reshape" の両方を探索
    - CuPy 12 / 13+ に対応
    """
    if _cupy is None:
        raise RuntimeError(
            f"_load_cupy_func('{name}') called but CuPy is not available")

    # 候補名
    candidate_names = (name, f"_{name}")

    # 探索対象モジュール
    modules = []
    modules.extend(_get_cupy12_modules())
    modules.extend(_get_cupy13_modules())

    # 探索
    for mod in modules:
        for cand in candidate_names:
            func = getattr(mod, cand, None)
            if callable(func):

                #print(f'###_load_cupy_func {func}')
                
                return func

    # フォールバック
    func = getattr(_cupy, name, None)
    if callable(func):
        return func

    raise AttributeError(f"{name} not found in CuPy internals or public API.")


# ------------------------------------------------------------
# CuPy の参照を import 時に固定
# ------------------------------------------------------------
if _cupy is not None:
    _cupy_ndarray = _cupy.ndarray

    _cupy_expand_dims = _cupy.expand_dims
    _cupy_asarray = _cupy.asarray
    _cupy_asnumpy = _cupy.asnumpy

    _cupy_sum = _cupy_ndarray.sum
    _cupy_mean = _cupy_ndarray.mean
    _cupy_std = _cupy_ndarray.std
    _cupy_var = _cupy_ndarray.var
    _cupy_prod = _cupy_ndarray.prod
    _cupy_max = _cupy_ndarray.max
    _cupy_min = _cupy_ndarray.min
    _cupy_argmax = _cupy_ndarray.argmax
    _cupy_argmin = _cupy_ndarray.argmin
    _cupy_cumsum = _cupy_ndarray.cumsum
    _cupy_cumprod = _cupy_ndarray.cumprod

    _cupy_reduction_methods = {
        "sum": _cupy_sum,
        "mean": _cupy_mean,
        "std": _cupy_std,
        "var": _cupy_var,
        "prod": _cupy_prod,
        "max": _cupy_max,
        "min": _cupy_min,
        "argmax": _cupy_argmax,
        "argmin": _cupy_argmin,
        "cumsum": _cupy_cumsum,
        "cumprod": _cupy_cumprod,
    }
else:
    _cupy_ndarray = None
    _cupy_expand_dims = None
    _cupy_asarray = None
    _cupy_asnumpy = None
    _cupy_reduction_methods = {}


def _cupy_reduction(a, method_name, axis, dtype, out, keepdims):
    """
    CuPy の reduction を ndarray メソッド経由で安全に実行する。

    safe_np では reduction 系の呼び出し形をある程度そろえるため、
    一部メソッドでも共通引数（axis, dtype, out, keepdims）を受ける。
    ただし CuPy ndarray メソッドで未対応の機能は以下のように扱う。

    - out はサポートしない（指定時は例外）
    - keepdims は必要に応じて safe_np 側で再現する
    - dtype を受けないメソッドでは無視または非使用とする

    """
    method = _cupy_reduction_methods.get(method_name, None)
    if method is None:
        raise AttributeError(f"CuPy ndarray method '{method_name}' is not available")

    # CuPy ndarray メソッドは out を受け取れない
    if out is not None:
        raise NotImplementedError(f"CuPy ndarray.{method_name} does not support 'out'")

    #print(f'###_cupy_reduction {method} {type(a)}')

    # ---- CuPy ndarray メソッド流儀で呼ぶ ----
    if method_name in ("sum", "mean", "std", "var", "prod"):
        # 元の実装と同様、位置引数で呼ぶ
        res = method(a, axis, dtype)

    elif method_name in ("max", "min"):
        # CuPy の max/min は dtype を受けない
        res = method(a, axis)

    elif method_name in ("argmax", "argmin"):
        # dtype も out も keepdims も元メソッドでは未対応
        res = method(a, axis)

    elif method_name in ("cumsum", "cumprod"):
        # axis, dtype は環境差が出やすいので分岐
        if axis is None and dtype is None:
            res = method(a)
        elif axis is None:
            res = method(a, None, dtype)
        elif dtype is None:
            res = method(a, axis)
        else:
            res = method(a, axis, dtype)

    else:
        raise ValueError(f"Unsupported reduction method: {method_name}")

    # --- keepdims の再現 ---
    if keepdims:
        if axis is None:
            # NumPy と同じ：全軸縮約 → (1,1,1,...)
            return res.reshape((1,) * a.ndim)
        else:
            # axis が単数か複数かを正規化
            axes = axis if isinstance(axis, tuple) else (axis,)
            axes = tuple(ax if ax >= 0 else ax + a.ndim for ax in axes)
            for ax in sorted(axes):
                res = _cupy_expand_dims(res, ax)

    return res


# ------------------------------------------------------------
# NumPy の場合の純粋ndarrayへの戻し
# ------------------------------------------------------------
def _to_numpy(x):
    """ HDArray をゼロコピーで ndarray に変換する """
    if isinstance(x, HDArray):
        return _numpy.asarray(x) # numpyならこれでndarrayに戻る
    return x

# ------------------------------------------------------------
# NumPy / CuPy の切り替え
# ------------------------------------------------------------
if np.__name__ == "cupy":
    reshape      = _load_cupy_func("reshape")
    broadcast_to = _load_cupy_func("broadcast_to")
    moveaxis     = _load_cupy_func("moveaxis")
    ascontiguousarray = _load_cupy_func("ascontiguousarray")
    transpose    = _load_cupy_func("transpose")

    # ここからは高レベル API を使う
    concatenate  = _cupy.concatenate
    stack        = _cupy.stack
    hstack       = _cupy.hstack
    vstack       = _cupy.vstack
    dstack       = _cupy.dstack
    split        = _cupy.split
    tile         = _cupy.tile
    repeat       = _cupy.repeat
    take         = _cupy.take
    put          = _cupy.put

    def sum(a, axis=None, dtype=None, out=None, keepdims=False):
        return _cupy_reduction(a, "sum", axis, dtype, out, keepdims)

    def mean(a, axis=None, dtype=None, out=None, keepdims=False):
        return _cupy_reduction(a, "mean", axis, dtype, out, keepdims)

    def std(a, axis=None, dtype=None, out=None, keepdims=False):
        return _cupy_reduction(a, "std", axis, dtype, out, keepdims)

    def var(a, axis=None, dtype=None, out=None, keepdims=False):
        return _cupy_reduction(a, "var", axis, dtype, out, keepdims)

    def prod(a, axis=None, dtype=None, out=None, keepdims=False):
        return _cupy_reduction(a, "prod", axis, dtype, out, keepdims)

    def max(a, axis=None, dtype=None, out=None, keepdims=False):
        return _cupy_reduction(a, "max", axis, dtype, out, keepdims)

    def min(a, axis=None, dtype=None, out=None, keepdims=False):
        return _cupy_reduction(a, "min", axis, dtype, out, keepdims)

    def argmax(a, axis=None, dtype=None, out=None, keepdims=False):
        return _cupy_reduction(a, "argmax", axis, dtype, out, keepdims)

    def argmin(a, axis=None, dtype=None, out=None, keepdims=False):
        return _cupy_reduction(a, "argmin", axis, dtype, out, keepdims)

    def cumsum(a, axis=None, dtype=None, out=None, keepdims=False):
        return _cupy_reduction(a, "cumsum", axis, dtype, out, keepdims)

    def cumprod(a, axis=None, dtype=None, out=None, keepdims=False):
        return _cupy_reduction(a, "cumprod", axis, dtype, out, keepdims)

    einsum       = _cupy.einsum

    sort         = _cupy.sort
    argsort      = _cupy.argsort

    where        = _cupy.where
    clip         = _cupy.clip
    expand_dims  = _cupy_expand_dims
    squeeze      = _cupy.squeeze

    triu_indices = _cupy.triu_indices
    tril_indices = _cupy.tril_indices

    # ---------- add.at ----------
    @lru_cache(maxsize=2)
    def _bf16_add_kernels(bf16_input):
        """BF16値はビット列のまま受け渡す。他の型は加算時に1要素ずつ変換する。"""
        from pathlib import Path
        options = ['--std=c++17']
        root = _cupy.cuda.get_cuda_path()
        if root:
            inc = Path(root) / 'include'
            for path in (inc, inc / 'cccl'):
                if path.is_dir():
                    options.append('-I' + str(path))

        read = ('__ushort_as_bfloat16(src[i])' if bf16_input
                else '__float2bfloat16((float)src[i])')
        settings = dict(preamble='#include <cuda_bf16.h>',
                        options=tuple(options), reduce_dims=False)
        basic = _cupy.ElementwiseKernel(
            'raw T src', 'raw uint16 dst',
            f'__nv_bfloat16 v = {read};' + r"""
            dst[i] = __bfloat16_as_ushort(__hadd(__ushort_as_bfloat16(dst[i]), v));
            """, 'pyaino_bf16_basic', **settings)
        scatter = _cupy.ElementwiseKernel(
            'raw I idx, raw T src, int64 rows, int64 width', 'raw uint16 dst',
            f'__nv_bfloat16 v = {read};' + r"""
            const long long k = (long long)i;
            long long row = (long long)idx[k / width] % rows;
            if (row < 0) row += rows;
            const long long pos = row * width + k % width;
            atomicAdd(reinterpret_cast<__nv_bfloat16*>(&dst[pos]), v);
            """, 'pyaino_bf16_scatter', **settings)
        return basic, scatter

    def add_at(a, slices, value):
        """重複添字を含む加算。BF16の加算先は同じ記憶領域のまま更新する。"""
        from builtins import all
        from math import prod
        cp = _cupy
        bf16 = _numpy.dtype(Config.dtype).name == 'bfloat16'
        if not bf16 or a.dtype.name != 'bfloat16':
            if hasattr(cp.add, 'at'):
                return cp.add.at(a, slices, value)
            if hasattr(_cupyx, 'scatter_add'):
                return _cupyx.scatter_add(a, slices, value)
            raise NotImplementedError('CuPy requires add.at or cupyx.scatter_add')

        # CuPy 13.3 でも BF16 を転送できるよう、型変換せずにビット列を渡す。
        dst = a.view(cp.uint16)
        if not isinstance(value, cp.ndarray):
            value = _numpy.asarray(value)
        bf16_input = value.dtype.name == 'bfloat16'
        if bf16_input:
            value = value.view(_numpy.uint16)
        elif value.dtype.kind not in 'biuf':
            raise TypeError('BF16 add_at requires real values')
        if not isinstance(value, cp.ndarray):
            value = _cupy_asarray(value)
        if cp.may_share_memory(dst, value):
            value = value.copy()
        add_basic, add_scatter = _bf16_add_kernels(bf16_input)

        # 基本添字はビューを作り、整数配列とマスクは後で加算先を指定する。
        def normalize(s):
            if s is None or s is Ellipsis or isinstance(s, slice):
                return s
            if isinstance(s, (int, _numpy.integer)) and not isinstance(s, (bool, _numpy.bool_)):
                return int(s)
            if isinstance(s, (tuple, list)) and not len(s):
                return _cupy_asarray(s, dtype=cp.int32)
            s = _cupy_asarray(s)
            if s.dtype.kind not in 'biu' or s.dtype == cp.uint64:
                raise TypeError('expected mask or integer index up to signed 64 bits')
            return s

        if not isinstance(slices, tuple):
            slices = (slices,)
        key = tuple(normalize(s) for s in slices)
        arrays = [s for s in key if isinstance(s, cp.ndarray)]
        if not arrays:
            dst = dst[key]
            src = cp.broadcast_to(value, dst.shape)
            if dst.size:
                add_basic(src, dst, size=dst.size)
            return

        # 整数配列だけなら、対象軸はすでに先頭に並んでいる。
        if len(arrays) == len(key) and all(s.dtype.kind != 'b' for s in arrays):
            if len(key) > dst.ndim:
                raise IndexError("invalid key")
            indices, n_axes, start = key, len(key), 0
        else:
            dst, indices, n_axes, start = _prepare_scatter_view(dst, key, len(arrays))

        # 対象軸を行番号、残りの軸を1行の幅として扱う。
        dims, tail = dst.shape[:n_axes], dst.shape[n_axes:]
        rows, width = prod(dims), prod(tail)
        if rows == 0:
            if prod(_numpy.broadcast_shapes(*(s.shape for s in indices))) == 0:
                return
            raise IndexError('index into empty axis')

        if len(indices) == 1:
            idx = indices[0]
        else:
            idx = cp.ravel_multi_index(indices, dims, mode='wrap')

        # 順伝播の出力形状に合わせてから、加算先と同じ軸順にする。
        shape = tail[:start] + idx.shape + tail[start:]
        src = cp.broadcast_to(value, shape)
        if start and idx.ndim:
            axes = tuple(range(start, start + idx.ndim))
            src = cp.moveaxis(src, axes, tuple(range(idx.ndim)))
        if src.size:
            add_scatter(idx, src, _numpy.int64(rows), _numpy.int64(width), dst, size=src.size)

    def _prepare_scatter_view(dst, key, array_count):
        """基本添字でビューを作り、そのビュー上で加算対象の軸を先頭に集める。"""
        cp = _cupy

        # 整数も連続性の判定に含める。幅が 0 の ... も添字群を分ける。
        positions = [i for i, s in enumerate(key) if isinstance(s, (int, cp.ndarray))]
        adjacent = positions[-1] - positions[0] + 1 == len(positions)

        # basic はビューを作る添字。layout は各軸に対応する配列添字を記録する。
        basic, layout = [], []
        ellipsis_at = None
        for s in key:
            if isinstance(s, cp.ndarray):
                n = s.ndim if s.dtype.kind == 'b' else 1
                if n == 0:
                    basic.append(None)  # 0次元マスクには長さ1の軸を用意する。
                else:
                    basic.extend([slice(None)] * n)
                layout.append(s)
                if n > 1:
                    layout.extend([None] * (n - 1))
                continue

            basic.append(s)
            if s is Ellipsis:
                ellipsis_at = len(layout)
            elif not isinstance(s, int):
                layout.append(None)

        dst = dst[tuple(basic)]
        if ellipsis_at is not None:
            gap = dst.ndim - len(layout)
            layout[ellipsis_at:ellipsis_at] = [None] * gap

        # ここからはビューの軸番号だけでマスクの形状と加算位置が決まる。
        axes, indices = [], []
        for axis, s in enumerate(layout):
            if s is None:
                continue
            if s.dtype.kind != 'b':
                axes.append(axis)
                indices.append(s)
                continue

            mask = s if s.ndim else s.reshape(1)
            stop = axis + mask.ndim
            if mask.shape != dst.shape[axis:stop]:
                raise IndexError('boolean mask shape mismatch')
            axes.extend(range(axis, stop))
            if array_count == 1:
                indices.append(cp.flatnonzero(mask))
            else:
                indices.extend(cp.nonzero(mask))

        front = tuple(range(len(axes)))
        if tuple(axes) != front:
            dst = cp.moveaxis(dst, tuple(axes), front)
        start = axes[0] if adjacent else 0
        return dst, tuple(indices), len(axes), start

else: # numpy環境
    # ---------- 形状操作 ----------
    def reshape(x, *args, **kwargs):
        return _numpy.reshape(_to_numpy(x), *args, **kwargs)

    def broadcast_to(x, *args, **kwargs):
        return _numpy.broadcast_to(_to_numpy(x), *args, **kwargs)

    def moveaxis(x, *args, **kwargs):
        return _numpy.moveaxis(_to_numpy(x), *args, **kwargs)

    def ascontiguousarray(x, *args, **kwargs):
        return _numpy.ascontiguousarray(_to_numpy(x), *args, **kwargs)

    def transpose(x, *args, **kwargs):
        return _numpy.transpose(_to_numpy(x), *args, **kwargs)


    # ---------- 結合・分割 ----------
    def concatenate(xs, *args, **kwargs):
        xs = [_to_numpy(x) for x in xs]
        return _numpy.concatenate(xs, *args, **kwargs)

    def stack(xs, *args, **kwargs):
        xs = [_to_numpy(x) for x in xs]
        return _numpy.stack(xs, *args, **kwargs)

    def hstack(xs, *args, **kwargs):
        xs = [_to_numpy(x) for x in xs]
        return _numpy.hstack(xs, *args, **kwargs)

    def vstack(xs, *args, **kwargs):
        xs = [_to_numpy(x) for x in xs]
        return _numpy.vstack(xs, *args, **kwargs)

    def dstack(xs, *args, **kwargs):
        xs = [_to_numpy(x) for x in xs]
        return _numpy.dstack(xs, *args, **kwargs)

    def split(x, *args, **kwargs):
        return _numpy.split(_to_numpy(x), *args, **kwargs)

    def tile(x, *args, **kwargs):
        return _numpy.tile(_to_numpy(x), *args, **kwargs)

    def repeat(x, *args, **kwargs):
        return _numpy.repeat(_to_numpy(x), *args, **kwargs)

    def take(x, *args, **kwargs):
        return _numpy.take(_to_numpy(x), *args, **kwargs)

    def put(x, *args, **kwargs):
        return _numpy.put(_to_numpy(x), *args, **kwargs)


    # ---------- 集約 ----------
    def sum(x, *args, **kwargs):
        return _numpy.sum(_to_numpy(x), *args, **kwargs)

    def mean(x, *args, **kwargs):
        return _numpy.mean(_to_numpy(x), *args, **kwargs)

    def std(x, *args, **kwargs):
        return _numpy.std(_to_numpy(x), *args, **kwargs)

    def var(x, *args, **kwargs):
        return _numpy.var(_to_numpy(x), *args, **kwargs)

    def prod(x, *args, **kwargs):
        return _numpy.prod(_to_numpy(x), *args, **kwargs)

    def max(x, *args, **kwargs):
        return _numpy.max(_to_numpy(x), *args, **kwargs)

    def min(x, *args, **kwargs):
        return _numpy.min(_to_numpy(x), *args, **kwargs)

    def argmax(x, *args, **kwargs):
        return _numpy.argmax(_to_numpy(x), *args, **kwargs)

    def argmin(x, *args, **kwargs):
        return _numpy.argmin(_to_numpy(x), *args, **kwargs)

    def cumsum(x, *args, **kwargs):
        return _numpy.cumsum(_to_numpy(x), *args, **kwargs)

    def cumprod(x, *args, **kwargs):
        return _numpy.cumprod(_to_numpy(x), *args, **kwargs)

    def einsum(*args, **kwargs):
        # einsum は複数引数を取るので、すべて変換する
        new_args = [_to_numpy(a) for a in args]
        return _numpy.einsum(*new_args, **kwargs)


    # ---------- ソート ----------
    def sort(x, *args, **kwargs):
        return _numpy.sort(_to_numpy(x), *args, **kwargs)

    def argsort(x, *args, **kwargs):
        return _numpy.argsort(_to_numpy(x), *args, **kwargs)


    # ---------- 条件 ----------
    def where(*args, **kwargs):
        new_args = [_to_numpy(a) for a in args]
        return _numpy.where(*new_args, **kwargs)

    def clip(x, *args, **kwargs):
        return _numpy.clip(_to_numpy(x), *args, **kwargs)

    def expand_dims(x, *args, **kwargs):
        return _numpy.expand_dims(_to_numpy(x), *args, **kwargs)

    def squeeze(x, *args, **kwargs):
        return _numpy.squeeze(_to_numpy(x), *args, **kwargs)


    # ---------- インデックス ----------
    def triu_indices(*args, **kwargs):
        return _numpy.triu_indices(*args, **kwargs)

    def tril_indices(*args, **kwargs):
        return _numpy.tril_indices(*args, **kwargs)


    # ---------- add.at ----------
    def add_at(x, *args, **kwargs):
        return _numpy.add.at(_to_numpy(x), *args, **kwargs)

#### 数値的に安定な演算 ################################################
# safe_npは、NumPy/CuPy間の実装上の差異を吸収するとともに、
# オーバーフローや桁落ちなどの数値演算上の問題を回避するための
# 共通の数値演算を提供する。
# ここでは数値演算のみを定義し、自動微分機構は持たせない。
# 順伝播・逆伝播の定義はFunctionsやActivatorsなどで行う。

def erf(x):
    """誤差関数。backend の差異を吸収し、浮動小数点入力の dtype を維持する。"""
    x = np.asarray(x)
    dtype = x.dtype
    lowp = dtype.name in ('float16', 'bfloat16')
    v = x.astype('float32') if lowp else x
    if np.__name__ == 'cupy':
        from cupyx.scipy.special import erf as backend_erf
        y = backend_erf(v)
    else:
        try:
            from scipy.special import erf as backend_erf
        except ImportError:
            y = _erf_approx(v)
        else:
            y = backend_erf(v)
    if dtype.kind == 'f' or lowp:
        y = y.astype(dtype, copy=False)
    return y


def _erf_approx(x):
    # Abramowitz–Stegun approximation (SciPy がない NumPy 環境)
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    p  = 0.3275911
    ax = np.abs(x)
    t = 1.0 / (1.0 + p * ax)
    poly = (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t
    return np.sign(x) * (1.0 - poly * np.exp(-ax * ax))


def sigmoid(x):
    # expの引数を常に0以下にすることでオーバーフローを防止
    # np.whereによる型昇格の対応
    e = np.exp(-np.abs(x))
    y = np.where(x >= 0, 1, e).astype(x.dtype, copy=False)
    return y / (1 + e)

def softplus(x):
    # 数学的に等価な式への変形によりオーバーフローを防止
    # log1pを用いることで微小値に対する計算精度も確保
    return np.maximum(x, 0) + np.log1p(np.exp(-np.abs(x)))

# 有限の疑似無限大（finite pseudo-infinity）
# np.inf では 0 * np.inf が NaN となるため、
# 無限大の代用となる十分に大きな有限値を用いる。
# Config.dtype に応じた値を参照時に動的に返す。

def __getattr__(name):
    if name == 'inf':
        return 1e4 if np.dtype(Config.dtype) == np.dtype('float16') else 1e30
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")




def matmul(x, w):
    if (np.__name__ == 'cupy'
            and x.dtype.name == 'bfloat16'
            and w.dtype.name == 'bfloat16'):

        if x.ndim > 2 and w.ndim == 2:
            y = np.matmul(x.reshape(-1, x.shape[-1]), w)
            return y.reshape(*x.shape[:-1], w.shape[-1])

        if x.ndim > 2 or w.ndim > 2:
            y = np.matmul(x.astype('float32'),
                          w.astype('float32'))
            return y.astype(x.dtype)

    return np.matmul(x, w)
