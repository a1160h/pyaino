# nucleus
# define by runによる自動微分の核心モジュール
# 20261223 A.Inoue

from pyaino.Config import *
import weakref
import os, sys
import warnings, copy

def asndarray(x):
    """ int, float, numpy.ndarray, cupy.ndarrayなどをConfig.np.ndarrayにする """
    if isinstance(x, np.ndarray):
        return x
    elif type(x) in (float, int, bool, list):
        return np.array(x)
    else: # numpy/cupyが違うとnp.ndarrayには見えない
        try:
            return np.array(x) # numpy.ndarray -> cupy.ndarray
        except:
            try:
                return x.get() # cupy.ndarray -> numpy.ndarray
            except:
                try:
                    return np.array(x.tolist()) # ダメ元
                except TypeError as e:
                    print(e)

class HDArray(np.ndarray): 
    def __new__(cls, data, dtype=None):
        """
        Higher Derivative Array (HDA) 高階微分可能配列
        np.ndarrayを継承した新たなクラスを定義し、ndarrayに無い属性を付加する　　
        asarrayでdataをコピーせずそのままndarrayにし、
        .viewで元のクラスと同じメモリを参照するobjを作る

        """
        #obj = np.asarray(data, dtype=Config.dtype)
        obj = np.asarray(data, dtype=dtype) # 20241030型指定をやめる(元の型を継承) 
        obj = obj.view(cls)
        obj.generation = 0
        obj.creator = set() 
        obj.grad = None
        obj.name = None
        return obj

    def backtrace(self, grad=None, create_graph=False):
        """ 自身を起点として逆伝播を開始する """
        computation_graph.backtrace(self, grad, create_graph)

    def reset(self):
        self.generation = 0
        self.creator = set() 
        self.grad = None
        self.name = None
        
    def set_grad(self, grad=None, default=1.0):
        """ 自身のアトリビュートに勾配を設定 """
        if isinstance(grad, np.ndarray) and grad.shape==self.shape:
            pass
        else:
            if grad is None:
                grad = default
            elif grad is not None and type(grad) in (int, float):
                pass
            else:
                raise Exception('Invalid gradient specified.' + str(grad))
            grad = np.broadcast_to(np.array(grad, dtype=Config.dtype), self.shape)
        # バックトレース中にグラフ生成するには勾配もHDArrayでなければならない
        self.grad = HDArray(grad) \
            if Config.create_graph and not isinstance(grad, HDArray)  else grad


class XArray(np.ndarray):
    """
    HDArrayは演算子オーバーロード対象なので、
    対象から外すには通常のndarrayに戻さなければならない．
    しかしそのためには、np.array()で別オブジェクトを起こす必要があり、
    頻繁な処理では好ましくない．
    そこで、np.asarray()でデータを引き継ぐことができ、
    かつ、演算子オーバーロード非対象のオブジェクトとしてXArrayを設ける．    

    """
    def __new__(cls, data):
        #obj = np.asarray(data, dtype=Config.dtype)
        obj = np.asarray(data) # 2024225型指定をやめる(元の型を継承) 
        obj = obj.view(cls)
        obj.name = data.name if hasattr(data, 'name') else None
        return obj

def record_log():
    """ Config.log_setをlog_fileに記録する """
    main_dir = os.getcwd()
    log_file = Config.log_file
    file_path = os.path.join(main_dir, log_file)
    debug_print(file_path, 'に Config.log_set が記録されます。')
    with open(file_path, "a") as f:
        for l in Config.log_set:
            f.write(str(l)+'\n')
    Config.log_set.clear()    

def clear_log():
    """ Config.function_listを空にする """
    Config.function_list.clear()

    #main_dir = os.getcwd()
    #log_file = Config.log_file
    #file_path = os.path.join(main_dir, log_file)
    #with open(file_path, "w") as f:
    #    pass # 何も書かない

def as_tuple(x):
    """ タプル形式に正規化する """
    if isinstance(x, tuple):
        y = x
    elif isinstance(x, list):
        y = tuple(x)
    else:
        y = (x,)
    return y    

class Function:
    """ 微分可能関数の基底クラス """
    
    def __init__(self, log=False, log_file='log_file.txt', preserve_attr=False):
        self.inputs = None
        self.outputs = None
        self.generation = 0
        if not hasattr(self, 'config'): # 派生クラスのコントラクタの設定を壊さないように
            self.config = None          # layerとして使う場合に必要
        self.outputs_copy = None # weakrefでdeadしないようにするため
        self.output_shapes = None     # 同上仮処置20240927
        self.graph_exist = False # 仮20241003
        self.preserve_attr = preserve_attr # 出力の上書き時のアトリビュート保護
        self.called_in_forward  = None 
        self.called_in_backward = None 
        self.io_aliases = () # forward内で保持した入出力の別名属性名

        if Config.log_function:
            Config.function_list.append(id(self))

        # 後日preserve_attrは削除予定20260912AI
        if preserve_attr:
            raise ValueError(
                "preserve_attr=True is no longer supported. "
                "Backward state must be preserved by the Function subclass."
            )            


    def record_io_aliases(self, attrs_before, xs, ys):
        """ forward内で新たに保持した入出力配列の別名属性名を記録する """
        ys = as_tuple(ys)
        refs = tuple(v for v in (*xs, *ys) if isinstance(v, np.ndarray))
        sentinel = object()
        aliases = []

        for name, value in self.__dict__.items():
            if not isinstance(value, np.ndarray):
                continue

            old_value = attrs_before.get(name, sentinel)
            if old_value is value:
                continue

            if any(value is ref for ref in refs):
                aliases.append(name)

        self.io_aliases = tuple(aliases)

    def release_io_aliases(self):
        """ backward完了後、記録された入出力の別名参照を解放する """
        for name in self.io_aliases:
            setattr(self, name, None)
        self.io_aliases = ()

    def replace_output_aliases(self, raw_outputs, outputs, inputs):
        """ HDFのforward内で保持したraw outputのaliasをgraph outputへ置換する """
        input_ids = {id(x) for x in inputs}
        for y, o in zip(raw_outputs, outputs):
            # 入出力が同一objectの場合は、入力stateまで出力に置換しない
            if id(y) in input_ids:
                continue

            for name, value in tuple(self.__dict__.items()):
                if value is y:
                    setattr(self, name, o)

    def forward(self, *inputs, **kwargs):# kwargsはグラフ生成対象外
        """ 逆伝播のためにグラフを作りつつ順伝播 """
        '''
        入力は、呼び出される際に引数がHDAならば、属性を含めてそのままそれを、
        そうでないなら引数をHDAにしてself.inputsに保存する．
        前者の場合には、引数の変数は、値も属性もself.inputsと同じとなり、
        後者の場合には、self.inputのみにgenerationなどの属性が付随する
        出力は、派生クラスに定義された演算の結果を、self.outputsに保存する．
        HDAの変数はnumpy演算を行うと見かけはHDAでも属性は引き継がれない．
        この見掛け倒しのHDAは要注意（属性の存在でチェックできる）．
        そこで値を引き継ぎながら改めてHDAに明示的に変換し、
        その上でcreatorとgenerationを付与する．
        引数のうち、*inputsは*xsとして派生クラスの__forward__()メソッドに渡され、
        **kwargsはそのまま渡される．前者は計算グラフ生成の対象であり、後者は対象外．
        '''
        # 入出力は前回の状態を明示的に破棄し、CuPy poolで再利用可能になる時期を前倒し
        self.inputs  = None 
        self.outputs = None 
        self.graph_exist = False
        self.outputs_copy = None
        self.called_in_forward  = Config.in_forward  # 私は誰かのforward の中で呼ばれた
        self.called_in_backward = Config.in_backward # 私は誰かのbackwardの中で呼ばれた

        debug_print(f'<forward> {self.__class__.__name__}',
                    f'called_in_forward={self.called_in_forward}',
                    f'called_in_backward={self.called_in_backward}')

        # -- 派生クラスの引数がタプルやリストに複数オペランドをパックした形式の場合          
        if len(inputs)==1 and all(isinstance(x, (tuple, list)) for x in inputs):
            inputs, = inputs
            warnings.warn(self.__class__.__name__+' inputs packed in list or tuple.')

        # グラフ用のinputsは保持し、実際に演算に渡すxsで別名参照を調べる。
        attrs_before = self.__dict__.copy() if self.called_in_forward else None
        with using_config('in_forward', True):
            if isinstance(self, HDFunction):
                # 内部のHDFunctionによるグラフ生成は許し、演算子だけを一時停止する。
                xs = inputs
                if Config.operator_state == 3:
                    with OperatorOverload(False, HDF=Config.higher_derivative):
                        ys = self.__forward__(*xs, **kwargs)
                else:
                    ys = self.__forward__(*xs, **kwargs)
            else:
                xs = tuple(x.view(np.ndarray) if isinstance(x, HDArray) else x
                           for x in inputs)
                with using_config('create_graph', False):
                    ys = self.__forward__(*xs, **kwargs)

        if attrs_before is not None:
            self.record_io_aliases(attrs_before, xs, ys)
        else:
            self.io_aliases = ()
        del attrs_before, xs
        ys = as_tuple(ys)

        # 属性保護が必要な場合だけ各出力をコピー 後日削除予定20260912AI
        if self.preserve_attr:
            ys = tuple(y.copy() for y in ys)

        self.output_shapes = [y.shape if isinstance(y, np.ndarray) else () for y in ys]    

        # -- グラフ非生成時の短縮パス ysを外から書き換えてもself.outputsに影響しない --
        if not Config.create_graph:
            return ys[0] if len(ys)<=1 else ys # 後日単純化予定　
        
        # 入力は既存のグラフを引き継ぎ、出力は今回の演算の変数として用意する。
        xs = [x if x is None or (isinstance(x, HDArray) and hasattr(x, 'generation'))
              else HDArray(x) for x in inputs]
        outputs = [HDArray(y) for y in ys]

        computation_graph.build_graph(self, xs, outputs)

        # HDFの逆伝播で参照する出力を、グラフに接続した変数に差し替える。
        if isinstance(self, HDFunction):
            self.replace_output_aliases(ys, outputs, inputs)

        return outputs[0] if len(outputs)<=1 else outputs

    def backward(self, *gys, **kwargs):
        # 走査からも明示的な呼び出しと同じ形で出力勾配を受け取る。
        if gys:
            gys = self.fix_grads(gys)
        else:
            gys = self.get_default_grads()

        debug_print(f'<backward> {self.__class__.__name__}',
                    f'create_graph={Config.create_graph}')

        # -- 派生クラスの逆伝播 --
        if not isinstance(self, HDFunction):
            gys = tuple(gy.view(np.ndarray) if isinstance(gy, HDArray) else gy
                        for gy in gys)
        with using_config('in_backward', True):
            gxs = self.__backward__(*gys, **kwargs)

        # forwardの中から呼ばれた場合の早期解放
        if self.called_in_forward and not isinstance(self, HDFunction): 
            self.release_io_aliases()
            self.outputs = None
        return gxs

    def get_default_grads(self, default=1):
        """ default勾配をoutput_shapesに合わせて返す """
        gys = [
            np.broadcast_to(np.array(default, dtype=Config.dtype), y_shape)
            for y_shape in self.output_shapes
            ]
        return gys

    def fix_grads(self, gys):
        """ 与えられた勾配の型と形状を出力に合わせる """
        if len(self.output_shapes)!=len(gys): # output_shapesもgysも常にタプル
            raise Exception("Can't fix grad's shape as output's shape.")
        gys = [gy if isinstance(gy, np.ndarray) and gy.shape == y_shape \
               else np.broadcast_to(asndarray(gy), y_shape) 
               for gy, y_shape in zip(gys, self.output_shapes)]
        return gys

    def __forward__(self, *args, **kwargs):
        raise NotImplementedError()
    
    def __backward__(self, *args, **kwargs):
        warnings.warn('Backward is not explicitly defined. Return with zeros.')
        gxs = tuple(HDArray(np.zeros_like(x)) for x in self.inputs)
        return gxs[0] if len(gxs)==1 else gxs

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def generate_dot_graph(self, var_set=None, verbose=False):
        """ 入出力を含めて自身の計算グラフを生成 """
        if var_set is None:
            var_set = set() # 変数の集合
        dot_func = '{} [label="{}", color=lightblue, style=filled, shape=box]\n'
        name = self.__class__.__name__

        if name=='Pow' and hasattr(self, 'c'):
            name += str(self.c)

        if name=='Exp' or 'Log'and hasattr(self, 'log_of_base'):
            name += '(base '+str(np.exp(self.log_of_base))[:8]+')'
        
        if verbose:
            name += ': ' + str(id(f))
        ret = dot_func.format(id(self), name)

        # -- 入出力 --
        for x in self.inputs:
            if id(x) not in var_set:
                ret += self._dot_var(x, verbose)
            var_set.add(id(x))
        for y in self.outputs:
            if isinstance(y, weakref.ReferenceType):
                y = y() 
            if id(y) not in var_set:
                ret += self._dot_var(y, verbose)
            var_set.add(id(y))

        # -- edge --
        dot_edge = '{} -> {}\n'
        for x in self.inputs:
            ret += dot_edge.format(id(x), id(self))
        for y in self.outputs:
            if isinstance(y, weakref.ReferenceType):
                y = y() 
            ret += dot_edge.format(id(self), id(y)) # yの弱参照に注意！
           
        self.ret = ret
        self.var_set = var_set
        return ret, var_set

    def _dot_var(self, v, verbose=False):
        dot_var = '{} [label="{}", color=orange, style=filled]\n'
        name = ''
        if hasattr(v, 'name'):
            if v.name is not None:
                name = v.name
            elif v.ndim==0:
                name = str(v)
            if v.ndim>=1:     
                name += str(v.shape)
               
        elif isinstance(v, (int, float)):
            name = str(v)

        if verbose:
            if name != '':
                name += ': '
            name += str(id(v))
             
        return dot_var.format(id(v), name)


class HDFunction(Function):
    """ 高階微分用Function。forward/backwardの実行文脈だけFunctionと分ける """
    '''
    サブクラスの中では以下のようになっている必要がある
    backward に入力が必要なら、graph-ready な入力を self.x 等として保持する
    backward に出力値が必要なら、__forward__ 内で self.y 等として保持してよい
    graph生成時にはnucleusがraw outputのaliasをgraph outputへ差し替える

    '''
    pass


def print_data_class_etc(xs, comment=None):
    xs = (xs,) if type(xs) not in(tuple, list) else xs # 常にタプルかリストにする
    for x in xs:
        if not isinstance(x, HDArray):
            print(comment, '>>>>変数がHDArrayでない', type(x))
            break
        if x.creator: # 集合が空でない
            x_creator_generation = max([xc.generation for xc in x.creator])
        else:
            x_creator_generation = ''
        print(comment, id(x), x.__class__.__name__, x, 
              '世代', x.generation, end=' ')
        print('親関数', end=' ')
        for c in x.creator:
            print(c.__class__.__name__, end=' ')
        print(x_creator_generation)


class ComputationGraph:
    """入出力変数と関数を接続し、逆伝播の走査と勾配の登録を管理する。正常終了・例外とも次の走査までIDを残す。"""

    def __init__(self):
        self.current_func = None
        self.seen_var = set()   # 今回の走査で入力勾配を登録した変数のID
        self.seen_func = set()  # 発見した関数のID（実行順や完了は表さない）

    def build_graph(self, f, inputs, outputs):
        """forwardで用意した入出力変数を、関数fを介して接続する。"""
        f.inputs = inputs
        if f.inputs:
            f.generation = max(x.generation for x in f.inputs if x is not None)

        for y in outputs:
            y.generation = f.generation + 1
            y.creator.add(f)

        debug_print('  graph',
            f"gen={[x.generation for x in f.inputs if x is not None]}",
            f"-> {[o.generation for o in outputs]}",
            f"shape={[x.shape if isinstance(x, np.ndarray) else x for x in f.inputs]}",
            f"-> {[y.shape if isinstance(y, np.ndarray) else y for y in outputs]}")
        # f.outputsはweakrefだが、その中身はoutputsと同一で生成者や世代も引継ぐ
        f.outputs = [weakref.ref(y) if y is not None else y for y in outputs]

        if Config.preserve_weakref_obj:
            f.outputs_copy = [y() for y in f.outputs] # weakrefでdeadしない為に
        f.graph_exist = True # 仮20241003

    def get_grads(self, f):
        """ 変数に設定された勾配（Noneなら0）を取得する """
        gys = []
        for y, y_shape in zip(f.outputs, f.output_shapes):
            if isinstance(y, weakref.ReferenceType):
                y = y()
            if y is not None and hasattr(y, 'grad') and y.grad is not None:
                gy = y.grad
            else:
                gy = np.zeros(y_shape, dtype=Config.dtype)
            gys.append(gy)
        return gys

    def set_input_grads(self, f, gxs):
        """  backwardで得た勾配を入力変数へ設定する """
        for x, gx in zip(f.inputs, gxs):

            if not isinstance(x, HDArray):
                warnings.warn(f.__class__.__name__+'non HDArray variable for backward.')
                x = self.fix_inconsistent_variable(f, x)
                        # xは別物になるため返り値で反映必要                　

            gx_generation = getattr(gx, 'generation', 0)
            gx_creator = getattr(gx, 'creator', ())
            
            if id(x) not in self.seen_var:
                if Config.create_graph:
                    x.grad = HDArray(gx.copy())
                    x.grad.generation = gx_generation
                    x.grad.creator = set(gx_creator)
                    if gx_creator:
                        self.gx_creator_update(x, gx)
                else:
                    x.grad = gx.copy()

                self.seen_var.add(id(x))

            else:
                x.grad += gx # x.gradのidを変えない
                             # (この操作で関数の定義次第ではgysが影響を受けるので要注意)
                if Config.create_graph:
                    self.assert_graph_ready(f, x.grad)
                    x.grad.generation = max(x.grad.generation, gx_generation)
                    x.grad.creator.update(gx_creator)
                    if gx_creator:
                        self.gx_creator_update(x, gx)
                        # x.gradに併合されたgx側の計算グラフの辻褄合わせ

            if gx is not None: # 勾配が帰らないような引数を持つ関数もありうる
                if x.grad is None:
                    print(id(x), 'in', self.seen_var, 'whereas', x.grad is None)
                    raise Exception("x is in seen_var, but, who's gradient is None")

    def is_graph_ready(self, x):
        return (isinstance(x, HDArray)
                and hasattr(x, 'generation')
                and hasattr(x, 'creator'))

    def assert_graph_ready(self, f, x):
        """ 高階微分用のgraph-readyなHDArrayであることを確認する """
        if not isinstance(x, HDArray):
            raise TypeError(f'{f.__class__.__name__}: '
                            f'non HDArray found during graph construction: {type(x)}')
        if not self.is_graph_ready(x):
            raise RuntimeError(f'{f.__class__.__name__}: '
                               'inconsistent HDArray found during graph construction.')

    
    def gx_creator_update(self, x, gx):
        """ gxの生成者の出力==gxそのものをx.gradで置換える(弱参照に注意) """
        for gxc in gx.creator:
            gxc.outputs = [weakref.ref(x.grad) for y in gxc.outputs if id(gx)==id(y())]

    def fix_inconsistent_variable(self, f, x):
        id_x_old = id(x)           # 元のid
        msg = 'During backward() of {} got non HDArray variable. {} id {} '\
        .format(f.__class__.__name__, type(x), id_x_old)
        x = HDArray(x)             # 新たにHDArrayにするとidが変わる
        x.grad = np.zeros_like(x, dtype=Config.dtype) # 勾配を初期化
        id_x_new = id(x)           # HDArrayにした後のid
        msg += str(id_x_new)       # これをmsgに追加
        warnings.warn(msg)         # waringの出力、停止しないで続行
        self.seen_var.discard(id_x_old) # 削除ただし、無くてもエラーしない
        self.seen_var.add(id_x_new)
        return x

    def backtrace(self, y, grad=None, create_graph=False):
        """変数yから生成元を辿り、各関数の入力変数に勾配を登録する。"""
        if self.current_func is not None:
            raise RuntimeError(
                f'Backtrace is already running in {self.current_func.__class__.__name__}.')

        self.seen_var.clear()
        self.seen_func.clear()
        with using_config('create_graph', create_graph or Config.higher_derivative):
            if not hasattr(y, 'generation'):
                raise Exception(
                    'Inconsistent HDArray for backtrace. May created by numpy arithmetic.')
            debug_print('\n<backtrace>',
                        f"creator={[c.__class__.__name__ for c in y.creator]}",
                        f'gen={y.generation}', f'shape={y.shape}',
                        f'create_graph={create_graph or Config.higher_derivative}')
            y.set_grad(grad)
            funcs = set(y.creator)

            try:
                self.seen_func.update(id(f) for f in funcs)
                while funcs:
                    f = max(funcs, key=lambda f: f.generation)
                    funcs.remove(f)
                    debug_print(f'<trace> {f.__class__.__name__}', f'gen={f.generation}')
                    self.current_func = f
                    gys = self.get_grads(f)
                    gxs = f.backward(*gys)
                    if gxs is not None and f.graph_exist:
                        self.set_input_grads(f, as_tuple(gxs))

                    for x in f.inputs:
                        if x is None:
                            continue
                        funcs.update(x.creator)
                        self.seen_func.update(id(g) for g in x.creator)
            finally:
                self.current_func = None

    # STEP3cまでの呼び出し方も維持する。
    __call__ = backtrace


computation_graph = ComputationGraph()
BacktraceGraph = ComputationGraph
backtrace_graph = computation_graph


def gradient(y, x, create_graph=True):
    """ y=f(x)に対しdydxを返す """
    computation_graph.backtrace(y, create_graph=create_graph)
    return x.grad


class CompositFunction:
    """ 合成関数
    _forwardメソッドに順方向だけ記述した合成関数の順逆両方の伝播メソッドを得る

    これにより静的計算グラフによる順・逆の両方向の伝播のものと組み合わせることが出来る
    逆伝播のメソッドは、define-by-runの機能を使って作るため、_forwardメソッドの定義は、
    Functionsに定義したnucleusのFunctionクラスを親とするクラスによらなければならない．
    引数については、Functionクラス同様に外でHDA化していればそのまま、
    否なら中でHDA化して、self.inputsに保存するとともに_forwardメソッドの引数とする．
    従って、_forwardメソッドの中で定義に使われるFunctionクラスでは、
    属性も含めてそのまま各々のself.inputsとなり、逆伝播の際にはそれを通じて、
    このCompositFunctionクラスのself.inputsに属性が反映されることになる．　　　
    """
    
    def __init__(self):
        self.inputs = None
        self.outputs = None
        print(f'derivative={Config.derivative}',
              f'higher_derivative={Config.higher_derivative}',
              f'create_graph{Config.create_graph}')
   
    def forward(self, *inputs):
        debug_print(f'<composite forward> {self.__class__.__name__}')
        self.inputs = [i if isinstance(i, HDArray) and hasattr(i, 'generation')
                       else HDArray(i) for i in inputs]

        if Config.create_graph: # 自動微分有効な場合は通常関数として実行
            return self._forward(*inputs) 

        with using_config('create_graph', True):
            with OperatorOverload(True):
                ys = self._forward(*self.inputs)
        self.outputs = (ys,) if type(ys) is not tuple else ys # 中は常にタプル
        outputs = [np.array(o) for o in self.outputs]         # 外は常にndarray
        return outputs[0] if len(self.outputs) <= 1 else outputs

    def _forward(self, *inputs):
        """ 個別の合成関数の順伝播の定義をHDFを用いて行う """
        raise NotImplimentedError()

    def __call__(self, *inputs):
        return self.forward(*inputs)

    def backward(self, *goutputs):
        """ 変数のバックトレースで求めるので、合成関数の内容によらず共通 """

        if Config.create_graph:
            raise NotImplementedError(f'backward() method of {self.__class__.__name__}')
        
        if len(goutputs)==0:
            goutputs = [None for o in self.outputs]
        elif len(goutputs)!=len(self.outputs):
            raise Exception('Invalid arguments specified.') 
        
        # 出力ごとに独立して走査する。走査間の勾配は合算しない。
        for y, gy in zip(self.outputs, goutputs):
            y.backtrace(grad=gy)
        debug_print(f'<composite backward> {self.__class__.__name__}',
                    f'input_shape={[i.shape for i in self.inputs]}')
        ginputs = [np.zeros_like(i, dtype=Config.dtype) if i.grad is None
                   else np.array(i.grad) for i in self.inputs]
                       # 勾配はndarrayにする(HDArrayではない)
        # 上記は引数が関数に含まれない場合(合成関数ではありうる)も正しい 
        return ginputs[0] if len(ginputs) <= 1 else ginputs


class OperatorOverload:
    def __init__(self, state=True, HDF=False): # 仮処置20241001
        if HDF:
            from pyaino.HDFunctions import OverloadContents
            warnings.warn('pyaino.HDFunctions will overload operators.')
        else:
            from pyaino.Functions import OverloadContents
            warnings.warn('pyaino.Functions will overload operators.')
        self.state = state
        self.save = OverloadContents().save
        self.overload = OverloadContents().overload
        self.recover = OverloadContents().recover
        self.operator_state = Config.operator_state # 元の状態を保持

        if Config.operator_state == 0:
            self.save()
            Config.operator_state += 1

        elif Config.operator_state == 2:
            raise Exception('Operator state is wrong.')

        debug_print('<operator init>', f'HDF={HDF}',
                    f'state={self.operator_state}->{Config.operator_state}')        

    def __enter__(self):

        if self.state:
            if Config.operator_state == 1:
                self.overload()
                Config.operator_state += 2

        else:
            if Config.operator_state == 3:
                self.recover()
                Config.operator_state -= 2

        debug_print('<operator enter>', f'state={Config.operator_state}')        

    def __exit__(self, exception_type, exception_value, traceback):

        if self.state:
            if self.operator_state == 1:
                self.recover()
                Config.operator_state -= 2
        else:
            if self.operator_state == 3:
                self.overload()
                Config.operator_state += 2

        debug_print('<operator exit>', f'state={Config.operator_state}')        

       
    def __call__(self):

        if self.state:
            if Config.operator_state == 1:
                self.overload()
                Config.operator_state += 2

        else:
            if Config.operator_state == 3:
                self.recover()
                Config.operator_state -= 2

        debug_print('<operator call>', f'state={Config.operator_state}')        

def operator_overload():
    OperatorOverload()()





"""
OperatorOverloadは以下の3つの場合がある

⓪　通常はOperatorOverloadは立てない

①　__main__の中で演算を定義するのに演算子が使いたくてOperatorOverloadを立てる場合

②　高階微分のためにbackwardメソッドでOeratorOverloadを立てて、
　　その中の演算をHDFとしてグラフ生成しながら実行する場合

これらを考慮してHDFの実行で

__forward__ メソッドでは、
⓪ではそのまま
①②ではOperatorOverloadの抑止が必須
抑止の手段は、with文により一時的にOperatorOverloadを無効にすることによる

__backward__ メソッドでは、
⓪ではそのまま
①ではそのままでも抑止してもどちらでも可
②ではOperatorOverloadを生かして全てHDFで実行する必要がある
しかし、もともとのOperatorOverloadの状態を鑑みれば、そのままそれに従えば良いだけ

またCompositFunctionは
_forwardメソッドの実行の際にcreate_graph並びにOperatorOverloadを一時的に強制して
HDFで実行し、そして、その外部とのやり取りに際してndarrayに戻す
だから外からは気にする必要がない



"""

if __name__=='__main__':
    import matplotlib.pyplot as plt
    set_derivative(True)    
   
    # メモリリークのテスト
    class Square(Function):
        def __forward__(self, x):
            self.x = x
            y = np.square(x)
            return y

        def __backward__(self, gy):
            x = self.x
            gx = gy * 2 * x 
            return gx

    for i in range(30):
        x = HDArray(np.random.randn(1000000))
        y = Square()(Square()(Square()(Square()(x))))
        y.backtrace()
        gx = x.grad
        print(i, y.shape, gx.shape)

    # 通常 Function モードを一度終了
    set_derivative(False)
    # 基本的な高階微分のテスト
    set_higher_derivative(True)    

    x = np.hdarray(np.linspace(-2, 2))

    f1 = lambda x : x + 1
    f2 = lambda x : x**4 + 2*x**3 + 3*x**2 + 4*x + 5
    f3 = lambda x : 1/(x + 3.5)
    f4 = lambda x : 2 ** x

    funcs = f1, f2, f3, f4

    rank = 5
    for f in funcs:
        y = f(x)
        label  = "y"; labels = ["y=f(x)"]; logs = [y]
        for i in range(rank):
            print('rank', i, 'backtrace')
            y.backtrace(create_graph=True)
            if not hasattr(x, 'grad'): # 勾配がセットされなかったら例外
                Exception('no grad for x held')
            label += "'"; labels.append(label); logs.append(x.grad)
            y = x.grad                 # 次のrankに備える

        for i, y in enumerate(logs):
            plt.plot(x.tolist(), y.tolist(), label=labels[i])
        plt.legend()#loc='lower right')
        plt.show()


    # 勾配の与え方のバリエーションのテスト
    class Func(Function):
        def __forward__(self, x):
            y = x + 1
            return y

        def __backward__(self, gy):
            return gy
        
    f = Func()

    x = np.arange(24).reshape(4, 6)
    y = f(x)

    print(x)
    print(y)

    gy = np.ones_like(y)

    gx = f.backward(gy) # 外から勾配を与える　
    print(type(gx))
    print(gx)

    gx = f.backward(1)  # 勾配をデフォルトとして1を指定
    print(type(gx))
    print(gx)

    gx = f.backward()   # 勾配を外から与えない
    print(type(gx))
    print(gx)
    

    from pyaino import HDFunctions 
    Config.enable_debug_print=True
    f = HDFunctions.Ones()
    x = np.hdarray(np.arange(24).reshape(4, 6))
    print('x\n', x)
    y = f(x)
    print('y\n', y)
    y.backtrace()
    print("y'\n", x.grad)
    y = x.grad
    y.backtrace()
    print("y''\n", x.grad)    
