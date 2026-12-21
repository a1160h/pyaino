# HDFunctions 
# 20261221 A.Inoue

from pyaino.Config import *
from pyaino.nucleus import HDArray, HDFunction
from pyaino import safe_np as snp
import copy


"""
ここで定義される関数の一群は高階微分をサポートする
このためには、逆伝播の際に行う演算も、HD関数で行ってグラフ生成する必要がある
導関数が定数となる場合も、元の変数との微分経路を ones(x) / zeros(x) 等
によって明示的に順伝播の引数からのグラフを保持する

"""

class Zeros(HDFunction):
    """ 加法の単位元 Derivative Identity """
    def __forward__(self, x):
        self.x = x
        y = np.zeros(np.shape(x), dtype=Config.dtype)
        return y

    def __backward__(self, gy):
        x = self.x
        gx = zeros(x)         # 0を微分しても0
        return gx
        
def zeros(x):
    return Zeros()(x)

class Ones(HDFunction):
    """ 乗法の単位元 Derivative Identity """
    def __forward__(self, x):
        self.x = x
        y = np.ones(np.shape(x), dtype=Config.dtype)
        return y

    def __backward__(self, gy):
        x = self.x
        gx = zeros(x)         # 1を微分したら0
        return gx
        
def ones(x):
    return Ones()(x)

class Assign(HDFunction):
    """ y=x 但し演算子オーバーロードは効かない """
    def __forward__(self, x):
        self.x = x
        return x.copy()

    def __backward__(self, gy):
        x = self.x
        gx = gy * ones(x)     # gx=gy*dydx 
        return gx

def assign(x):
    return Assign()(x)

class Neg(HDFunction):
    def __forward__(self, x):
        self.x = x
        return -x

    def __backward__(self, gy):
        x = self.x
        gx = - gy * ones(x)
        return gx

def neg(x):
    return Neg()(x)

class Pow(HDFunction):
    def __init__(self, c=1):
        super().__init__()
        self.c = HDArray(c)     # 20241019 nucleusでdtypeを指定しないならば元の型を継承
    
    def __forward__(self, x):
        self.x = x
        y = np.power(x, self.c) # 20241019
        return y

    def __backward__(self, gy):
        x = self.x
        c  = self.c
        gx = gy * c * x ** (c - 1)
        return gx

def pow(x, c):
    return Pow(c)(x)

class Square(HDFunction):
    def __forward__(self, x):
        self.x = x
        y = np.square(x)        # 20241019
        return y 

    def __backward__(self, gy):
        x = self.x
        gx = gy * 2 * x
        return gx

def square(x):
    return Square()(x)

class SquareRoot(HDFunction):
    def __forward__(self, x):
        self.x = x
        y = np.sqrt(x)
        return y 

    def __backward__(self, gy):
        x = self.x
        gx = gy * 0.5 * x ** -0.5
        return gx

class Sqrt(SquareRoot):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
    
def sqrt(x):
    return SquareRoot()(x)

class Exp(HDFunction):
    """ 指数関数(底を指定可能) """
    def __init__(self, a=None):
        super().__init__()
        self.a = a
        if a is None:          # 底がネイピア数eの場合
            log_of_base = 1          
        else:                  # 底が指定された場合　
            log_of_base = np.log(a) # 底がeの対数,これを用いて底の交換
        self.log_of_base = HDArray(log_of_base) # 20241019   
        self.log_of_base.name = None if a is None else 'log'+str(a)  
   
    def __forward__(self, x):
        y = np.exp(self.log_of_base * x)
        self.y = y
        return y

    def __backward__(self, gy):
        y = self.y
        gx = gy * self.log_of_base * y
        return gx

def exp(x, a=None):
    return Exp(a)(x)

class Log(HDFunction):
    """ 対数関数(底を指定可能) """
    def __init__(self, a=None):
        super().__init__()
        if a is None:          # 自然対数
            log_of_base = 1
        elif a > 0 and a != 1: # 対数の底が指定された場合
            log_of_base = np.log(a)
        else:
            raise Exception("Bad base is given for log")
        self.log_of_base = HDArray(log_of_base) # 20241019   
        self.log_of_base.name = None if a is None else 'log'+str(a)  
       
    def __forward__(self, x):
        self.x = x
        y = np.log(x)/self.log_of_base
        return y

    def __backward__(self, gy):
        x = self.x
        gx = gy * (x * self.log_of_base) ** -1
        return gx

def log(x, a=None): 
    return Log(a)(x) 


class Abs(HDFunction):
    def __forward__(self, x):
        self.x = x
        return np.abs(x)

    def __backward__(self, gy):
        x = self.x
        gx = gy * (step(x) * 2 - 1)
        return gx

def abs(x):
    return Abs()(x)

class Sin(HDFunction):
    def __forward__(self, x):
        self.x = x
        y = np.sin(x)
        return y

    def __backward__(self, gy):
        x = self.x
        gx = gy * cos(x)
        return gx

def sin(x):
    return Sin()(x)

class Cos(HDFunction):
    def __forward__(self, x):
        self.x = x
        y = np.cos(x)
        return y

    def __backward__(self, gy):
        x = self.x
        gx = - gy * sin(x)
        return gx

def cos(x):
    return Cos()(x)

class SinCos(HDFunction):
    def __forward__(self, x):
        """ 複数出力の関数の確認用 """
        self.x = x
        y = np.sin(x), np.cos(x)
        return y

    def __backward__(self, *gy):
        x = self.x
        gx = gy[0] * cos(x) - gy[1] * sin(x)
        return gx

def sin_cos(x):
    return SinCos()(x)

class Add(HDFunction):
    def __forward__(self, x0, x1):
        self.x0, self.x1 = x0, x1
        y = x0 + x1
        return y

    def __backward__(self, gy):
        x0, x1 = self.x0, self.x1
        gx0 = sum_to(gy, np.shape(x0)) * ones(x0)
        gx1 = sum_to(gy, np.shape(x1)) * ones(x1)
        return gx0, gx1

def add(x0, x1):
    return Add()(x0, x1)


class Sub(HDFunction):
    def __forward__(self, x0, x1):
        self.x0, self.x1 = x0, x1
        y = x0 - x1
        return y

    def __backward__(self, gy):
        x0, x1 = self.x0, self.x1
        gx0 = sum_to(gy, np.shape(x0)) * ones(x0)
        gx1 = - sum_to(gy, np.shape(x1)) * ones(x1)
        return gx0, gx1

def sub(x0, x1):
    return Sub()(x0, x1)

def rsub(x0, x1):
    return Sub()(x1, x0)

class Mul(HDFunction):
    def __forward__(self, x0, x1):
        self.x0, self.x1 = x0, x1
        y = x0 * x1
        return y

    def __backward__(self, gy):
        x0, x1 = self.x0, self.x1
        gx0 = sum_to(gy * ones(x0) * x1, np.shape(x0))
        gx1 = sum_to(gy * x0 * ones(x1), np.shape(x1))        
        return gx0, gx1

def mul(x0, x1):
    return Mul()(x0, x1)

class Div(HDFunction):
    def __init__(self, epsilon=0.0):
        super().__init__()
        self.epsilon = epsilon
        
    def __forward__(self, x0, x1):
        self.x0, self.x1 = x0, x1
        y = x0 / (x1 + self.epsilon)
        return y

    def __backward__(self, gy):
        x0, x1 = self.x0, self.x1
        x1 = x1 + self.epsilon
        gx0 = sum_to(gy * ones(x0) / x1, np.shape(x0))
        gx1 = sum_to(- gy * x0 * x1 ** -2, np.shape(x1))
        return gx0, gx1
   
def div(x0, x1):
    return Div()(x0, x1)

def rdiv(x0, x1):
    return Div()(x1, x0)
  
class SumTo(HDFunction):
    def __init__(self, shape=()):
        super().__init__()
        self.shape = shape
        self.gy_shape = None

    def __forward__(self, x):
        self.x = x
        if x.shape == self.shape:
            self.gy_shape = x.shape             # backwardで必要
            return x

        ope_shape = list(self.shape)            # 操作用にコピー
        target_shape = () 
        for i, sx in enumerate(x.shape):        # 次元数を揃えたターゲット形状を得る
            if   len(ope_shape) > i and ope_shape[i] == sx:
                target_shape += sx,
            elif len(ope_shape) > i and ope_shape[i] == 1:
                target_shape += 1,
            else:                               # ope_shape[i] != sxもこのケース
                target_shape += 1,
                ope_shape = [1] + ope_shape     # ope_shapeを1つずらす
        axis = ()
        for i in range(len(x.shape)):           # 同一次元数での比較して軸を得る　
            if target_shape[i] != x.shape[i]:
                axis += i,

        y = np.sum(x, axis=axis, keepdims=True) # 下記の為に次元保持
        self.gy_shape = y.shape                 # backwardで必要(操作したxの形状に)
        y = np.reshape(y, self.shape)
        return y

    def __backward__(self, gy):
        x = self.x
        gx = gy.reshape(self.gy_shape)          # 先ずは次元数を合わせる
        gx = broadcast_to(gx, np.shape(x))      # それから所望のbroadcast
        return gx * ones(x)

def sum_to(x, shape):
    return SumTo(shape)(x)

class BroadcastTo(HDFunction):
    def __init__(self, shape=()):
        super().__init__()
        self.shape = shape

    def __forward__(self, x):
        self.x = x
        y = np.broadcast_to(x, self.shape).copy() # copy()で結果をwriteableにする
        return y

    def __backward__(self, gy):
        x = self.x
        gx = sum_to(gy, np.shape(x))
        return gx * ones(x)

def broadcast_to(x, shape):
    return BroadcastTo(shape)(x)

class SumTo_bkup(HDFunction):
    def __init__(self, shape):
        super().__init__()
        self.shape = shape

    def __forward__(self, x):
        self.x = x
        ndim = len(self.shape)
        lead = x.ndim - ndim
        lead_axis = tuple(range(lead))
        axis = tuple([i + lead for i, sx in enumerate(self.shape) if sx==1])
        axis = lead_axis + axis
        y = np.sum(x, axis=axis, keepdims=True)
        if lead > 0:
            y = y.squeeze(lead_axis)
        return y

    def __backward__(self, gy):
        x = self.x
        gx = broadcast_to(gy, np.shape(x))
        return gx

class BroadcastTo_bkup(HDFunction):
    def __init__(self, shape):
        super().__init__()
        self.shape = shape

    def __forward__(self, x):
        self.x = x
        y = np.broadcast_to(x, self.shape)
        return y

    def __backward__(self, gy):
        x = self.x
        gx = sum_to(gy, np.shape(x))
        return gx

class Sum_bkup(HDFunction):
    def __init__(self, axis, keepdims):
        super().__init__()
        self.axis = axis
        self.keepdims = keepdims
        
    def __forward__(self, x):
        self.x = x
        y = np.sum(x, axis=self.axis, keepdims=self.keepdims)
        self.y_shape = np.shape(y)
        return y

    def __backward__(self, gy):
        x = self.x
        y_shape = self.y_shape
        if self.axis is not None: # 畳まれる軸を'1'とした形状
            gy_shape = x.shape[:self.axis] + (1,) + x.shape[self.axis+1:]
        else: # y.ndimはkeepdimsに従うからdon't care
            gy_shape = y_shape
            
        gy = gy.reshape(gy_shape)
        gx = broadcast_to(gy, x.shape)
        return gx

class SumMeanVar(HDFunction):
    """ 配列操作を担う共通クラス """
    def __init__(self, axis=None, keepdims=False):
        super().__init__()
        self.keepdims = keepdims
        self.axis = axis
        self.n = None
        self.gy_shape = None
        self.last_x_shape = None
    
    def set_axis_and_shape(self, shape):
        """ 畳まれる軸と残る軸を明らかにする """
        ndim = len(shape)
        axis = self.axis # 指定された軸
        all_axis = list(range(ndim))
        if axis is None:
            axis = all_axis
        if type(axis) not in (tuple, list):
            #print('axisをタプルに')
            axis = axis,
            
        # 畳まれる軸と畳まれない軸    
        axis = [ndim + ax if ax<0 else ax for ax in axis] # 負値に対応

        # 畳まれる軸を1、他はそのままの形状
        self.gy_shape = [1 if ax in axis else s for ax, s in zip(all_axis, shape)]

        n = 1
        for ax in axis:
            n *= shape[ax] # 畳まれる軸の形状の積=大きさ
        #print('指定された軸', self.axis)
        #print('畳まれる軸', axis)
        #print('畳まれる軸を1、他はそのままの形状', self.gy_shape)
        #print('畳まれる軸の形状の積=大きさ', n)
        self.n = HDArray(n) # VCG対応20241018
        self.n.name = 'n'   #  

    def __forward__(self, x):
        self.x = x

    def __backward__(self, gy):
        """ 逆伝播:形状のややこしい操作があるので親クラスのbackwardを上書き """
        x = self.x
        x_shape = np.shape(x)
        if self.last_x_shape != x_shape:
            self.set_axis_and_shape(x_shape)
            self.last_x_shape = x_shape
        gy = gy.reshape(self.gy_shape)          # gyは次元を合わせる
        gy = broadcast_to(gy, x_shape)          # 畳まれた分をbroadcastして元に戻す
        return gy * ones(x)

class Sum(SumMeanVar):
    """ 和 """
    def __forward__(self, x):
        super().__forward__(x)
        y = np.sum(x, axis=self.axis, keepdims=self.keepdims)
        return y

def sum(x, axis=None, keepdims=False):
    return Sum(axis, keepdims)(x)

class Mean(SumMeanVar):
    """ 平均 """
    def __forward__(self, x):
        super().__forward__(x)
        y = np.mean(x, axis=self.axis, keepdims=self.keepdims)
        return y
    
    def __backward__(self, gy):
        gy = super().__backward__(gy)
        gx = gy * (1/self.n) 
        return gx

def mean(x, axis=None, keepdims=False):
    return Mean(axis, keepdims)(x)

class Var(SumMeanVar):
    """ 分散 """
    def __forward__(self, x):
        super().__forward__(x)
        y = np.var(x, axis=self.axis, keepdims=self.keepdims)
        return y

    def __backward__(self, gy):
        gy = super().__backward__(gy)
        x = self.x
        mu = x.mean(axis=self.axis, keepdims=True)
        gx = gy * (2/self.n) * (x - mu)
        return gx

def var(x, axis=None, keepdims=False):
    return Var(axis, keepdims)(x)

def var_bkup(x, axis=None, keepdims=False):
    mu = mean(x, axis, keepdims=True)
    sq = square(sub(x, mu)) # (x - mu)**2
    return mean(sq, axis=axis, keepdims=keepdims)

class Std(SumMeanVar):
    """ 標準偏差 """
    def __forward__(self, x):
        super().__forward__(x)
        y = np.std(x, axis=self.axis, keepdims=self.keepdims)
        self.y = y
        return y

    def __backward__(self, gy):
        gy = super().__backward__(gy)
        x = self.x
        y = self.y
        mu = x.mean(axis=self.axis, keepdims=True)
        yr = y.reshape(self.gy_shape)
        gvar = gy * 0.5 / (yr + 1e-12) # std = sqrt(var) の逆伝播　
        dvar_dx = (2/self.n) * (x - mu)
        gx = gvar * dvar_dx
        return gx

def std(x, axis=None, keepdims=False):
    return Std(axis, keepdims)(x)

class SquareSum(SumMeanVar):
    """ 二乗和 """
    def __forward__(self, x):
        super().__forward__(x)
        y = np.sum(x**2, axis=self.axis, keepdims=self.keepdims)
        return y

    def __backward__(self, gy):
        gy = super().__backward__(gy)
        x = self.x
        gx = gy * 2 * x
        return gx
        
class SquareMean(SumMeanVar):
    """ 二乗平均 """
    def __forward__(self, x):
        super().__forward__(x)
        y = np.mean(x**2, axis=self.axis, keepdims=self.keepdims)
        return y

    def __backward__(self, gy):
        gy = super().__backward__(gy)
        x = self.x
        gx = gy * (1/self.n) * 2 * x
        return gx
    
class RootSumSquare(SumMeanVar):
    """ 二乗和平方根 """
    def __forward__(self, x):
        super().__forward__(x)
        sqsm = np.sum(x**2, axis=self.axis, keepdims=self.keepdims)
        y = np.sqrt(sqsm)
        self.y = y
        return y

    def __backward__(self, gy):
        gy = super().__backward__(gy)
        x = self.x
        y = self.y
        yr = y.reshape(self.gy_shape) # gyと形状を揃える
        gsqsm = gy * 0.5 / (yr + 1e-12)    # RMS = sqrt(sqmu)の逆伝播
        gx = 2 * x * gsqsm
        return gx

class RootMeanSquare(SumMeanVar):
    """ 二乗平均平方根(RootMeanSquare) """
    def __forward__(self, x):
        super().__forward__(x)
        sqmu = np.mean(x**2, axis=self.axis, keepdims=self.keepdims)
        y = np.sqrt(sqmu)
        self.y = y
        return y

    def __backward__(self, gy):
        gy = super().__backward__(gy)
        x = self.x
        y = self.y
        yr = y.reshape(self.gy_shape) # gyと形状を揃える
        gsqmu = gy * 0.5 / (yr + 1e-12)    # RMS = sqrt(sqmu)の逆伝播
        gx = (1/self.n) * 2 * x * gsqmu
        return gx

class RMS(RootMeanSquare):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

class MaxMin(HDFunction):
    """ MaxとMinの共通ベース """
    def __init__(self, axis=None, keepdims=False):
        super().__init__()
        self.axis = axis
        self.keepdims = keepdims

    def condition(self, x, y, axis):
        """ 抽出されたところを示す配列を作る、併せて逆伝播に必要なものを揃える """
        self.x_shape = x.shape
        self.y_shape = y.shape
        if axis is None:
            axis = range(x.ndim)
        elif isinstance(axis, int):
            axis = axis,                      
        self.z_shape = [1 if i in axis else s for i, s in enumerate(x.shape)] #xと同次元数のyの形
        self.cond = x == np.reshape(y, self.z_shape) # xとyの比較

    def __forward__(self, *args, **kwargs):
        raise NotImplementedError()

    def __backward__(self, gy):
        """ 逆伝播は共通 """
        x = self.x
        gy = broadcast_to(gy, self.y_shape)   # 先ずはyの形状に合わせる
        gy = gy.reshape(self.z_shape)            # 次にxに次元を揃える(keepdimsの形状)
        gx = gy * self.cond                      # yに抽出されたところにgyを入れる
        return gx * ones(x)

class Max(MaxMin):
    """ 最大値を抽出 """
    def __forward__(self, x):
        self.x = x
        y = np.max(x, axis=self.axis, keepdims=self.keepdims)
        self.condition(x, y, self.axis)
        return y

class Min(MaxMin):
    """ 最小値を抽出 """
    def __forward__(self, x):
        self.x = x
        y = np.min(x, axis=self.axis, keepdims=self.keepdims)
        self.condition(x, y, self.axis)
        return y

def max(x, axis=None, keepdims=False):
    return Max(axis, keepdims)(x)

def min(x, axis=None, keepdims=False):
    return Min(axis, keepdims)(x)

class GetItem(HDFunction):
    """ 要素を添字指定により部分取り出しする """
    def __init__(self, slices):
        super().__init__()
        self.slices = slices

    def __forward__(self, x):
        self.x = x
        y = x[self.slices]
        return y

    def __backward__(self, gy):
        x = self.x
        f = GetItemGrad(self.slices, x.shape)
        return f(gy) * ones(x)

class GetItemGrad(HDFunction):
    def __init__(self, slices, in_shape):
        super().__init__()
        self.slices = slices
        self.in_shape = in_shape

    def __forward__(self, gy):
        self.gy = gy
        gx = np.zeros(self.in_shape, dtype=gy.dtype)
        snp.add_at(gx, self.slices, gy) # gyをgxのslices位置に埋める
        return gx

    def __backward__(self, ggx):
        gy = self.gy
        return getitem(ggx, self.slices) * ones(gy)

def getitem(x, slices):
    return GetItem(slices)(x)

class Reshape(HDFunction):
    def __init__(self, *shape):
        super().__init__()
        if len(shape) > 1:
            self.shape = shape
        else: # もともとタプル
            self.shape, = shape 
        
    def __forward__(self, x):
        self.x = x
        y = np.reshape(x, self.shape)
        return y

    def __backward__(self, gy):
        x = self.x
        gx = reshape(gy, np.shape(x))
        return gx * ones(x)

def reshape(x, *shape):
    return Reshape(*shape)(x)

class Transpose(HDFunction):
    def __init__(self, *axes):
        super().__init__()
        if axes is None:
            self.axes  = (1, 0)
        elif len(axes) == 0:
            self.axes  = (1, 0)
        elif len(axes) == 1:
            self.axes, = axes
        else:
            self.axes  = axes
        #if self.axes is None:
        #    self.raxes = None
        #    return
        axes = np.array(self.axes)
        # 負の軸番号を正規化してから逆置換を求める。
        self.raxes = np.argsort(axes % axes.size).tolist()
        
    def __forward__(self, x):
        self.x = x
        y = np.transpose(x, self.axes)
        return y

    def __backward__(self, gy):
        x = self.x
        gx = transpose(gy, self.raxes)                
        return gx * ones(x)

def transpose(x, *axes):
    return Transpose(*axes)(x)

class Transpose_s(HDFunction):
    """ nucleusと自身でVariable.Tに使う """
    def __forward__(self, x):
        self.x = x
        y = np.transpose(x)
        return y

    def __backward__(self, gy):
        x = self.x
        gx = transpose_s(gy)
        return gx * ones(x)

def transpose_s(x):
    return Transpose_s()(x)

class Dot(HDFunction):
    def __forward__(self, x, w):
        """
        以下の場合があり、backwardで配慮が必要
        単なるスカラ積(x.ndim==w.ndim==0)->スカラ
        ベクトルのスカラ積(x.ndim==1, w.ndim==0 ないし x.ndim==0, w.ndim==1)->ベクトル
        行列のスカラ積(x.ndim>1, w.ndim==0 ないし x.ndim==0, w.ndim>1)->行列
        ベクトルの内積(x.ndim==w.ndim==1)->スカラ
        行列積(x.ndim>1, w.ndim>1)->行列
        
        """
        self.x, self.w = x, w
        y = np.dot(x, w)
        return y

    def __backward__(self, gy):
        x, w = self.x, self.w
        x_shape = np.shape(x)
        w_shape = np.shape(w)
        if x.ndim==2 and w.ndim==2:
            gx = dot(gy, w.transpose())
            gw = dot(x.transpose(), gy)
            return gx * ones(self.x), gw * ones(self.w)
        if x.ndim==2 and w.ndim==1:
            w  = w.reshape(-1, 1)
            gy = gy.reshape(-1, 1)
            gx = dot(gy, w.transpose())
            gw = dot(x.transpose(), gy)
            gw = gw.reshape(*w_shape)
            return gx * ones(self.x), gw * ones(self.w)
        if x.ndim==2 and w.ndim==0:
            gx = gy * w
            gw = dot(x.reshape(-1), gy.reshape(-1))
            return gx * ones(self.x), gw * ones(self.w)
        if x.ndim==1 and w.ndim==2:
            x  = x.reshape(1, -1)
            gy = gy.reshape(1, -1)
            gx = dot(gy, w.transpose())
            gw = dot(x.transpose(), gy)
            gx = gx.reshape(*x_shape)
            return gx * ones(self.x), gw * ones(self.w)
        if x.ndim==1 and w.ndim==1:
            gx = dot(gy, w)
            gw = dot(x, gy)
            return gx * ones(self.x), gw * ones(self.w)
        if x.ndim==1 and w.ndim==0:
            gx = gy * w
            gw = dot(x, gy)
            return gx * ones(self.x), gw * ones(self.w)
        if x.ndim==0 and w.ndim==2:
            gx = dot(gy.reshape(-1), w.reshape(-1))
            gw = x * gy
            return gx * ones(self.x), gw * ones(self.w)
        if x.ndim==0 and w.ndim==1:
            gx = dot(gy, w)
            gw = x * gy
            return gx * ones(self.x), gw * ones(self.w)
        if x.ndim==0 and w.ndim==0:
            gx = gy * w
            gw = x * gy
            return gx * ones(self.x), gw * ones(self.w)

        raise ValueError(
            f'Unsupported dimensions for Dot backward: '
            f'x.shape={x.shape}, w.shape={w.shape}'
        )

def dot(x, w):
    return Dot()(x, w)

           
class MatMul(HDFunction):
    def __forward__(self, x0, x1):
        self.x0, self.x1 = x0, x1
        y = snp.matmul(x0, x1)
        return y

    def __backward__(self, gy):
        x0, x1 = self.x0, self.x1

        # matrix @ matrix
        if x0.ndim > 1 and x1.ndim > 1:
            x0T = transpose_s(x0) if x0.ndim <= 2 \
                  else transpose(x0, (*range(x0.ndim)[:-2], -1, -2))
            x1T = transpose_s(x1) if x1.ndim <= 2 \
                  else transpose(x1, (*range(x1.ndim)[:-2], -1, -2))

            gx0 = matmul(gy, x1T)
            gx1 = matmul(x0T, gy)

            gx0 = sum_to(gx0, np.shape(x0)) * ones(x0)
            gx1 = sum_to(gx1, np.shape(x1)) * ones(x1)
            return gx0, gx1

        # vector @ vector
        if x0.ndim == 1 and x1.ndim == 1:
            gx0 = gy * x1
            gx1 = gy * x0
            return gx0 * ones(x0), gx1 * ones(x1)

        # vector @ matrix
        if x0.ndim == 1 and x1.ndim > 1:
            x0r = x0.reshape(1, -1)

            x1T = transpose_s(x1) if x1.ndim <= 2 \
                  else transpose(x1, (*range(x1.ndim)[:-2], -1, -2))

            # (..., M) -> (..., 1, M)
            gy_r = gy.reshape(*gy.shape[:-1], 1, gy.shape[-1])

            gx0 = matmul(gy_r, x1T)       # (..., 1, K)
            gx0 = gx0.reshape(*gx0.shape[:-2], gx0.shape[-1])

            gx1 = matmul(x0r.transpose(), gy_r)  # (..., K, M)

            gx0 = sum_to(gx0, np.shape(x0)) * ones(x0)
            gx1 = sum_to(gx1, np.shape(x1)) * ones(x1)
            return gx0, gx1

        # matrix @ vector
        if x0.ndim > 1 and x1.ndim == 1:
            x0T = transpose_s(x0) if x0.ndim <= 2 \
                  else transpose(x0, (*range(x0.ndim)[:-2], -1, -2))

            x1r = x1.reshape(1, -1)

            # (..., N) -> (..., N, 1)
            gy_r = gy.reshape(*gy.shape, 1)

            gx0 = matmul(gy_r, x1r)       # (..., N, K)

            gx1 = matmul(x0T, gy_r)       # (..., K, 1)
            gx1 = gx1.reshape(*gx1.shape[:-1])

            gx0 = sum_to(gx0, np.shape(x0)) * ones(x0)
            gx1 = sum_to(gx1, np.shape(x1)) * ones(x1)
            return gx0, gx1

        raise ValueError(
            f'Unsupported dimensions for MatMul backward: '
            f'x0.shape={x0.shape}, x1.shape={x1.shape}'
        )
     
def matmul(x0, x1):
    return MatMul()(x0, x1)

class DotLinear(HDFunction):
    def __forward__(self, x, w, b):
        """
        以下の場合があり、backwardで配慮が必要
        単なるスカラ積(x.ndim==w.ndim==0)->スカラ
        ベクトルのスカラ積(x.ndim==1, w.ndim==0 ないし x.ndim==0, w.ndim==1)->ベクトル
        行列のスカラ積(x.ndim>1, w.ndim==0 ないし x.ndim==0, w.ndim>1)->行列
        ベクトルの内積(x.ndim==w.ndim==1)->スカラ
        行列積(x.ndim>1, w.ndim>1)->行列
        
        """
        self.x, self.w, self.b = x, w, b
        y = np.dot(x, w)
        self.dot_dim = y.ndim
        y += b
        self.y_shape = np.shape(y)
        return y

    def __backward__(self, gy):
        x, w, b = self.x, self.w, self.b
        y_shape = self.y_shape
        x_shape = np.shape(x)
        w_shape = np.shape(w)
        b_shape = np.shape(b)
        gb = gy if y_shape==b_shape else SumTo(b_shape)(gy)

        if x.ndim>1 and w.ndim>1:
            gx = dot(gy, w.transpose())
            gw = dot(x.transpose(), gy)
            return gx * ones(self.x), gw * ones(self.w), gb * ones(self.b)
        if x.ndim>1 and w.ndim==1:
            w  = w.reshape(-1, 1)
            gy = gy.reshape(-1, 1)
            gx = dot(gy, w.transpose())
            gw = dot(x.transpose(), gy)
            gw = gw.reshape(*w_shape)
            return gx * ones(self.x), gw * ones(self.w), gb * ones(self.b)
        if x.ndim>1 and w.ndim==0:
            gx = gy * w
            gw = dot(x.reshape(-1), gy.reshape(-1))
            return gx * ones(self.x), gw * ones(self.w), gb * ones(self.b)
        if x.ndim==1 and w.ndim>1:
            x  = x.reshape(1, -1)
            gy = gy.reshape(1, -1)
            gx = dot(gy, w.transpose())
            gw = dot(x.transpose(), gy)
            gx = gx.reshape(*x_shape)
            return gx * ones(self.x), gw * ones(self.w), gb * ones(self.b)
        if x.ndim==1 and w.ndim==1:
            if self.dot_dim < len(y_shape) and len(y_shape)==1 and y_shape[0]==1:
                # forwardの際に+bでスカラがarrayになった場合
                gy = gy[0]
            gx = dot(gy, w)
            gw = dot(x, gy)
            return gx * ones(self.x), gw * ones(self.w), gb * ones(self.b)
        if x.ndim==1 and w.ndim==0:
            gx = gy * w
            gw = dot(x, gy)
            return gx * ones(self.x), gw * ones(self.w), gb * ones(self.b)
        if x.ndim==0 and w.ndim>1:
            gx = dot(gy.reshape(-1), w.reshape(-1))
            gw = x * gy
            return gx * ones(self.x), gw * ones(self.w), gb * ones(self.b)
        if x.ndim==0 and w.ndim==1:
            gx = dot(gy, w)
            gw = x * gy
            return gx * ones(self.x), gw * ones(self.w), gb * ones(self.b)
        if x.ndim==0 and w.ndim==0:
            gx = gy * w
            gw = x * gy
            return gx * ones(self.x), gw * ones(self.w), gb * ones(self.b)
        raise Exception('Cant handle the case.')
        

class DotLinearz(HDFunction):
    def __forward__(self, x, w, b):
        self.x, self.w, self.b = x, w, b
        y = np.dot(x, w) + b
        self.y_shape = np.shape(y)
        return y

    def __backward__(self, gy):
        x, w, b = self.x, self.w, self.b
        y_shape = self.y_shape
        x_shape = np.shape(x)
        w_shape = np.shape(w)
        if w.ndim == 1 and x.ndim >= 1:
            w  = w.reshape(-1, 1)
            gy = gy.reshape(-1, 1)
        if x.ndim == 1 and w.ndim >= 1:
            x  = x.reshape(1, -1)
            gy = gy.reshape(1, -1)
        #print('x', x.shape, x_shape, 'w', w.shape, w_shape, 'b', b.shape, 'gy', gy.shape)    
        gx = dot(gy, w.transpose())
        gw = dot(x.transpose(), gy)
        if x.ndim >= 1:
            gx = gx.reshape(*x_shape)
        if w.ndim >= 1:
            gw = gw.reshape(*w_shape)
        elif w.ndim == 0 and gw.ndim > 1: # 仮処置20240417
            gw = gw[0, 0]
        b_shape = np.shape(b)
        gb = gy if y_shape==b_shape else SumTo(b_shape)(gy)
        return gx * ones(self.x), gw * ones(self.w), gb * ones(self.b)

def dot_linear(x, w, b):
    return DotLinear()(x, w, b)

class HadamardLinear(HDFunction):
    def __forward__(self, x, w, b):
        self.x, self.w, self.b = x, w, b
        y = x * w + b
        self.y_shape = np.shape(y)
        return y

    def __backward__(self, gy):
        x, w, b = self.x, self.w, self.b
        y_shape = self.y_shape
        gx = gy * w
        gw = gy * x
        b_shape = np.shape(b)
        gb = gy if y_shape==b_shape else SumTo(b_shape)(gy)
        return gx * ones(x), gw * ones(w), gb * ones(b)

def hadamard_linear(x, w, b):
    return HadamardLinear()(x, w, b)
     
class Flatten(HDFunction):
    """ 軸0はバッチとし、それ以下の軸を平坦化 """
    def __forward__(self, x):
        self.x = x
        return np.reshape(x, (x.shape[0], -1))

    def __backward__(self, gy):
        x = self.x
        gx = gy.reshape(np.shape(x))
        return gx * ones(x)

def normalize(x, axis=None, eps=1e-12):
    mu = mean(x, axis=axis, keepdims=True)
    sigma = std(x, axis=axis, keepdims=True)
    z = x - mu
    y = z / (sigma + eps)
    mask = sigma < eps
    z.name ='x - mu'
    mu.name = 'mu'
    sigma.name = 'sigma'
    mask.name = 'mask'
    return y * (1 - mask) + x * mask

def normalize_bkup(x, axis=None):
    mu  = mean(x, axis, keepdims=True)
    varx = var(x, axis, keepdims=True)
    std = sqrt(varx)
    x_minus_mu = sub(x, mu)
    div = Div(1e-7)
    y = div(x_minus_mu, std)
    return y 

class Normalize(HDFunction):
    """ 平均0標準偏差1にする標準化(正規化の一種) """
    def __init__(self, axis=None):
        super().__init__()
        self.mean = Mean(axis, keepdims=True)
        self.std  = Std(axis, keepdims=True)
        self.sub  = Sub()
        self.div  = Div()
    
    def __forward__(self, x):
        mu  = self.mean(x)
        std = self.std(x)
        z = self.sub(x, mu)
        y = self.div(z, std)
        return y
   
    def __backward__(self, gy):
        gz, dstd = self.div.backward(gy)
        gx0, dmu = self.sub.backward(gz)
        gx1 = self.mean.backward(dmu)
        gx2 = self.std.backward(dstd)
        gx = gx0 + gx1 + gx2
        return gx

class Standardize(Normalize):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

class L2Normalize(HDFunction):
    """ L2ノーマライゼーション """
    def __init__(self, axis=None):
        super().__init__()
        self.root_sum_square = RootSumSquare(axis=axis, keepdims=True)
        self.div = Div()
    
    def __forward__(self, x):
        l2n = self.root_sum_square.forward(x)
        y = self.div.forward(x, l2n)
        return y
   
    def __backward__(self, gy):
        gx0, gl2n = self.div.backward(gy)
        gx1 = self.root_sum_square.backward(gl2n)
        gx = gx0 + gx1
        return gx

class Concatenate(HDFunction):
    """ 複数の入力を、既存の指定軸に沿って結合する """
    def __init__(self, axis=0):
        super().__init__()
        self.axis = axis

    def __forward__(self, *xs):
        self.xs = tuple(x for x in xs)
        y = snp.concatenate(xs, axis=self.axis)
        self.y_shape = np.shape(y)
        return y

    def __backward__(self, gy):
        axis = self.axis
        if axis < 0:
            axis += len(self.y_shape)

        sections = []
        stop = 0

        for x in self.xs[:-1]:
            stop += x.shape[axis]
            sections.append(stop)

        gxs = split(gy, sections, axis=axis)
        return tuple(gx * ones(x) for gx, x in zip(gxs, self.xs))

def concatenate(xs, axis=0):
    return Concatenate(axis)(*xs)


class Split(HDFunction):
    """ 入力を、指定軸に沿って複数に分割する """
    def __init__(self, indices_or_sections, axis=0):
        super().__init__()
        self.indices_or_sections = indices_or_sections
        self.axis = axis

    def __forward__(self, x):
        self.x = x
        return snp.split(x, self.indices_or_sections, axis=self.axis)

    def __backward__(self, *gys):
        x = self.x
        return concatenate(gys, axis=self.axis) * ones(x)


def split(x, indices_or_sections, axis=0):
    return Split(indices_or_sections, axis)(x)


class Stack(HDFunction):
    """ 複数の同形状入力を、新しい指定軸に沿って積み重ねる """
    def __init__(self, axis=0):
        super().__init__()
        self.axis = axis

    def __forward__(self, *xs):
        self.xs = tuple(xs)
        return snp.stack(xs, axis=self.axis)

    def __backward__(self, gy):
        gxs = unstack(gy, axis=self.axis)
        return tuple(gx * ones(x) for gx, x in zip(gxs, self.xs))


def stack(xs, axis=0):
    return Stack(axis)(*xs)


class Unstack(HDFunction):
    """ 入力を指定軸に沿って分解し、その軸を除いた複数の出力を返す """
    def __init__(self, axis=0):
        super().__init__()
        self.axis = axis

    def __forward__(self, x):
        self.x = x
        return tuple(snp.moveaxis(x, self.axis, 0))

    def __backward__(self, *gys):
        x = self.x
        return stack(gys, axis=self.axis) * ones(x)


def unstack(x, axis=0):
    return Unstack(axis)(x)


def _along_axis_index(indices, axis, input_shape, output_shape):
    """
    AlongAxis操作のScatterAdd用index tupleを作る。

    indicesは出力形状へbroadcastする。
    input側でbroadcastされた軸の座標は0とする。
    """
    indices = snp.broadcast_to(indices, output_shape)
    ndim = len(input_shape)
    index = []

    for i, size in enumerate(output_shape):
        if i == axis:
            index.append(indices)

        elif input_shape[i] == 1:
            index.append(0)

        else:
            shape = [1] * ndim
            shape[i] = size

            index.append(np.arange(size).reshape(shape))

    return tuple(index)


class TakeAlongAxisPrimitive(HDFunction):
    """
    指定軸に沿ってindicesで指定された要素を取り出すPrimitive

    indicesとaxisは微分対象外。
    整数axisのみを扱う。
    """
    def __init__(self, indices, axis=-1):
        super().__init__()
        self.indices = np.asarray(indices)
        self.axis = axis

    def __forward__(self, x):
        self.x = x
        y = np.take_along_axis(x, self.indices, axis=self.axis)
        return y

    def __backward__(self, gy):
        x = self.x
        axis = self.axis
        if axis < 0:
            axis += x.ndim
        gx = ScatterAddAlongAxisPrimitive(self.indices, x.shape, axis=axis)(gy)
        return gx * ones(x)

class ScatterAddAlongAxisPrimitive(HDFunction):
    """
    xをindicesで指定されたaxis上の位置へ加算配置するPrimitive

    重複するindexには値を累積する。
    TakeAlongAxisPrimitiveの随伴演算。
    整数axisのみを扱う。
    """
    def __init__(self, indices, output_shape, axis=-1):
        super().__init__()
        self.indices = np.asarray(indices)
        self.output_shape = tuple(output_shape)
        self.axis = axis

    def __forward__(self, x):
        self.x = x
        y = np.zeros(self.output_shape, dtype=Config.dtype)

        if x.ndim != y.ndim:
            raise ValueError(
                "x and output must have the same number of dimensions"
            )

        axis = self.axis
        if axis < 0:
            axis += x.ndim

        if axis < 0 or axis >= x.ndim:
            raise ValueError(
                f"axis {self.axis} is out of bounds for array "
                f"of dimension {x.ndim}"
            )

        for i, size in enumerate(x.shape):
            if i != axis and y.shape[i] not in (1, size):
                raise ValueError(
                    "x and output shapes must match outside axis, "
                    "except where the output size is 1"
                )
        index = _along_axis_index(self.indices, axis, y.shape, x.shape)
        snp.add_at(y, index, x)
        self.axis = axis
        return y

    def __backward__(self, gy):
        x = self.x
        indices = snp.broadcast_to(self.indices, x.shape)
        gx = TakeAlongAxisPrimitive(indices, axis=self.axis)(gy)
        return gx * ones(x)


class TakeAlongAxis:
    """
    指定軸に沿ってindicesで指定された要素を取り出す。

    axis=Noneの場合は、入力を1次元化したうえで
    TakeAlongAxisprimitive(axis=0)を適用する。
    """
    def __init__(self, indices, axis=-1):
        self.indices = np.asarray(indices)
        self.axis = axis

        if axis is None:
            self.reshape = Reshape((-1,))
            self.primitive = TakeAlongAxisPrimitive(self.indices, axis=0)
        else:
            self.primitive = TakeAlongAxisPrimitive(self.indices, axis=axis)

    def forward(self, x):
        if self.axis is None:
            x = self.reshape.forward(x)
        return self.primitive.forward(x)

    def backward(self, gy):
        gx = self.primitive.backward(gy)
        if self.axis is None:
            gx = self.reshape.backward(gx)
        return gx

    def __call__(self, x):
        return self.forward(x)


def take_along_axis(x, indices, axis=-1):
    return TakeAlongAxis(indices, axis)(x)

class ScatterAddAlongAxis:
    """
    xをindicesで指定されたaxis上の位置へ加算配置する。

    axis=Noneの場合は、1次元の出力へ加算配置したうえで
    output_shapeへreshapeする。
    """
    def __init__(self, indices, output_shape, axis=-1):
        self.indices = np.asarray(indices)
        self.output_shape = tuple(output_shape)
        self.axis = axis

        if axis is None:
            size = 1
            for s in self.output_shape:
                size *= s
            flat_shape = (size,)
            self.primitive = ScatterAddAlongAxisPrimitive(self.indices, flat_shape, axis=0)
            self.reshape = Reshape(self.output_shape)
        else:
            self.primitive = ScatterAddAlongAxisPrimitive(self.indices, self.output_shape, axis=axis)

    def forward(self, x):
        y = self.primitive.forward(x)
        if self.axis is None:
            y = self.reshape.forward(y)
        return y

    def backward(self, gy):
        if self.axis is None:
            gy = self.reshape.backward(gy)
        return self.primitive.backward(gy)

    def __call__(self, x):
        return self.forward(x)


def scatter_add_along_axis(x, indices, output_shape, axis=-1):
    return ScatterAddAlongAxis(indices, output_shape, axis)(x)


##########################################################################
# 以下、数学的に不正確で制約があるが、デバグ用に簡略化した定義 : 20230303 A.I.
##########################################################################

class AddSimple(HDFunction):
    """ デバグ用 """
    def __forward__(self, x0, x1):
        y = x0 + x1
        return y

    def __backward__(self, gy):
        self.assign0 = Assign()
        self.assign1 = Assign()
        gx0 = self.assign0(gy)
        gx1 = self.assign1(gy)
        return gx0, gx1

class MulSimple(HDFunction):
    """ デバグ用 """
    def __forward__(self, x0, x1):
        self.x0, self.x1 = x0, x1
        y = x0 * x1
        return y

    def __backward__(self, gy):
        x0, x1 = self.x0, self.x1
        gx0 = muls(gy, x1)
        gx1 = muls(gy, x0)
        return gx0, gx1

def muls(x0, x1):
    return MulSimple()(x0, x1)


class PowSimple(HDFunction):
    """ デバグ用 """
    def __init__(self, c):
        super().__init__()
        self.c = c
    
    def __forward__(self, x):
        self.x = x
        y = x ** self.c
        return y

    def __backward__(self, gy):
        x = self.x
        c  = self.c
        gx = muls(gy, muls(c, pows(x, c - 1))) # gy * c * x ** (c - 1)
        return gx

def pows(x, c):
    return PowSimple(c)(x)

class SquareSimple(HDFunction):
    """ デバグ用 """
    def __forward__(self, x):
        self.x = x
        y = x ** 2
        return y 

    def __backward__(self, gy):
        x = self.x
        gx = muls(gy, muls(2, x)) # gy * 2 * x
        return gx

def squares(x):
    return SquareSimple()(x)


class DivSimple(HDFunction):
    """ デバグ用 """
    def __init__(self, epsilon=0.0):
        self.epsilon = epsilon
        
    def __forward__(self, x0, x1):
        self.x0, self.x1 = x0, x1
        y = x0 / (x1 + self.epsilon)
        return y

    def __backward__(self, gy):
        x0, x1 = self.x0, self.x1
        gx0 = divs(gy, x1)
        gx1 = negs(divs(muls(gy, x0), squares(x1)))
        return gx0, gx1

def divs(x0, x1):
    return DivSimple()(x0, x1)

class NegSimple(HDFunction):
    """ デバグ用 """
    def __forward__(self, x):
        return -x

    def __backward__(self, gy):
        return negs(gy)

def negs(x):
    return NegSimple()(x)



############################################ 
# 以下、__forward__のみの定義 
############################################

class Step(HDFunction):
    def __init__(self, c=0):
        super().__init__()
        self.c = c
        
    def __forward__(self, x):
        return np.where(x <= self.c, 0, 1)

    def __backward__(self, gy):
        raise NotImplementedError('unable to get differential of '+self.__class__.__name__)

def step(x, c=0):
    return Step(c)(x)

class Equal(HDFunction):
    def __forward__(self, x0, x1):
        return x0 == x1

def equal(x0, x1):
    return Equal()(x0, x1)

class GreaterThan(HDFunction):
    def __forward__(self, x0, x1):
        return x0 > x1

def greater_than(x0, x1):
    return GreaterThan()(x0, x1)

class GreaterThanOrEqual(HDFunction):
    def __forward__(self, x0, x1):
        return x0 >= x1

def greater_than_or_equal(x0, x1):
    return GreaterThanOrEqual()(x0, x1)

class LessThan(HDFunction):
    def __forward__(self, x0, x1):
        return x0 < x1

def less_than(x0, x1):
    return LessThan()(x0, x1)

class LessThanOrEqual(HDFunction):
    def __forward__(self, x0, x1):
        return x0 <= x1

def less_than_or_equal(x0, x1):
    return LessThanOrEqual()(x0, x1)

class Argmax(HDFunction):
    def __init__(self, axis=None, keepdims=False):
        super().__init__()
        self.axis = axis
        self.keepdims = keepdims

    def __forward__(self, x):
        return np.argmax(x, axis=self.axis, keepdims=self.keepdims)

class Argmin(Argmax):
    def __forward__(self, x):
        return np.argmin(x, axis=self.axis, keepdims=self.keepdims)

class Argsort(HDFunction):
    def __init__(self, axis=None):
        super().__init__()
        self.axis = axis

    def __forward__(self, x):
        return np.argsort(x, axis=self.axis)

def argmax(x, axis=None, keepdims=False):
    return Argmax(axis, keepdims)(x)

def argmin(x, axis=None, keepdims=False):
    return Argmin(axis, keepdims)(x)
    
def argsort(x, axis=None):
    return Argsort(axis)(x)

#######################################################
# OperatorOverload
#######################################################
class OverloadContents:
    def save(self):
        HDArray.original_neg  = HDArray.__neg__
        HDArray.original_add  = HDArray.__add__
        HDArray.original_radd = HDArray.__radd__
        HDArray.original_sub  = HDArray.__sub__
        HDArray.original_rsub = HDArray.__rsub__
        HDArray.original_mul  = HDArray.__mul__
        HDArray.original_rmul = HDArray.__rmul__
        HDArray.original_div  = HDArray.__truediv__
        HDArray.original_rdiv = HDArray.__rtruediv__
        HDArray.original_pow  = HDArray.__pow__
        HDArray.original_rpow = HDArray.__rpow__
        HDArray.original_getitem = HDArray.__getitem__
        HDArray.original_equal = HDArray.__eq__
        HDArray.original_gt    = HDArray.__gt__
        HDArray.original_ge    = HDArray.__ge__
        HDArray.original_lt    = HDArray.__lt__
        HDArray.original_le    = HDArray.__le__

        HDArray.original_reshape = HDArray.reshape
        HDArray.original_transpose = HDArray.transpose
        HDArray.original_mean = HDArray.mean
        HDArray.original_sum  = HDArray.sum
        HDArray.original_var  = HDArray.var
        HDArray.original_std  = HDArray.std

    def overload(self):
        HDArray.__neg__  = neg 
        HDArray.__add__  = add 
        HDArray.__radd__ = add 
        HDArray.__sub__  = sub 
        HDArray.__rsub__ = rsub 
        HDArray.__mul__  = mul
        HDArray.__rmul__ = mul
        HDArray.__truediv__  = div 
        HDArray.__rtruediv__ = rdiv 
        HDArray.__pow__  = pow 
        HDArray.__rpow__ = exp
        HDArray.__getitem__ = getitem 
        HDArray.__eq__ = equal
        HDArray.__gt__ = greater_than
        HDArray.__ge__ = greater_than_or_equal
        HDArray.__lt__ = less_than
        HDArray.__le__ = less_than_or_equal

        HDArray.reshape = reshape
        HDArray.transpose = transpose
        HDArray.mean = mean
        HDArray.sum  = sum
        HDArray.var  = var
        HDArray.std  = std

    def recover(self):
        HDArray.__neg__  = HDArray.original_neg 
        HDArray.__add__  = HDArray.original_add 
        HDArray.__radd__ = HDArray.original_radd
        HDArray.__sub__  = HDArray.original_sub
        HDArray.__rsub__ = HDArray.original_rsub
        HDArray.__mul__  = HDArray.original_mul
        HDArray.__rmul__ = HDArray.original_rmul 
        HDArray.__truediv__  = HDArray.original_div
        HDArray.__rtruediv__ = HDArray.original_rdiv
        HDArray.__pow__  = HDArray.original_pow
        HDArray.__rpow__ = HDArray.original_rpow
        HDArray.__getitem__ = HDArray.original_getitem
        HDArray.__eq__  = HDArray.original_equal
        HDArray.__gt__  = HDArray.original_gt
        HDArray.__ge__  = HDArray.original_ge
        HDArray.__lt__  = HDArray.original_lt
        HDArray.__le__  = HDArray.original_le

        HDArray.reshape = HDArray.original_reshape
        HDArray.transpose = HDArray.original_transpose
        HDArray.mean = HDArray.original_mean
        HDArray.sum  = HDArray.original_sum
        HDArray.var  = HDArray.original_var
        HDArray.std  = HDArray.original_std

### test sum, mean ###
if __name__=='__main__':
    print('\n#### all cast ####')
    import inspect
    import sys
    current_module = sys.modules[__name__]
    classes = map(lambda x:x[0],inspect.getmembers(current_module,inspect.isclass))
    classes = list(classes)
    print(classes)
    
    #
    from pyaino.nucleus import CompositFunction 
    import matplotlib.pyplot as plt
    print('基本関数のテスト')

    set_higher_derivative(True)    

    #"""#
    print('オペランドが１つで１回微分だけの関数')
    functions = Abs, 
    x = HDArray(np.linspace(-4, 4))

    for f in functions:
        func = f()
        print('test ', func.__class__.__name__)
        y = func(x)
        #gx = func.backward()
        y.backtrace(create_graph=True)
        gx = x.grad
        plt.plot(x.tolist(), y.tolist())
        plt.plot(x.tolist(), gx.tolist())
        plt.show()

    print('オペランドが１つで高階微分可能な関数')
    functions = Zeros, Ones, Assign, Sin, Cos, Square, Sqrt, Exp, Pow, Log
    x = HDArray(np.linspace(-4, 4))

    for f in functions:
        func = f()
        print('test ', func.__class__.__name__)
        y = func(x)
        #gx = func.backward()
        y.backtrace(create_graph=True)
        gx = x.grad
        gx.backtrace()
        g2x = x.grad
        plt.plot(x.tolist(), y.tolist())
        plt.plot(x.tolist(), gx.tolist())
        plt.plot(x.tolist(), g2x.tolist())
        plt.show()

    print('オペランドが１つの関数 拡張')
    functions = Exp, Pow, Log
    
    x = HDArray(np.linspace(-4, 4))
    a = 3

    for f in functions:
        func = f(a)
        print('test ', func.__class__.__name__)
        y = func(x)
        y.backtrace(create_graph=True)
        gx = x.grad
        gx.backtrace()
        g2x = x.grad
        plt.plot(x.tolist(), y.tolist())
        plt.plot(x.tolist(), gx.tolist())
        plt.plot(x.tolist(), g2x.tolist())
        plt.show()

    print('オペランドが2つの関数')
    functions = Add, Sub, Mul, Div
    x0 = HDArray(np.linspace(-4, 4)) 
    x1 = HDArray(np.linspace(4, -4))
    
    for f in functions:
        func = f()
        print('test ', func.__class__.__name__)
        y = func(x0, x1)

        y.backtrace(create_graph=True)
        gx0, gx1 = x0.grad, x1.grad
        gx0 = x0.grad
        gx1 = x1.grad
        gx0.backtrace(create_graph=True)
        gx0x0 = x0.grad
        gx0x1 = x1.grad
        
        gx1.backtrace(create_graph=True)
        gx1x0 = x0.grad
        gx1x1 = x1.grad
        
        plt.plot(x0.tolist(), label='x0')
        plt.plot(x1.tolist(), label='x1')
        plt.plot(y.tolist(), label='y')
        plt.plot(gx0.tolist(), label='gx0')
        plt.plot(gx1.tolist(), label='gx1')
        plt.plot(gx0x0.tolist(), label='gx0x0')
        plt.plot(gx0x1.tolist(), label='gx0x1')
        plt.plot(gx1x0.tolist(), label='gx1x0')
        plt.plot(gx1x1.tolist(), label='gx1x1')
        plt.legend()
        plt.show()

    set_higher_derivative(False)    
        
       
    #"""#
    print('そのほかの関数のテスト')
    functions = Transpose, Transpose_s, Flatten, Max, Min
    x = np.arange(12).reshape(3,4)
    print(x)
    for f in functions:
        func = f()
        print('test ', func.__class__.__name__)
        y = func(x)
        print(y)
        gx = func.backward()
        print(gx)
    #"""#
        
    print('そのほかの関数のテスト2')
    set_higher_derivative(True)
    a = HDArray(np.arange(12).reshape(3,4))
    print('a =', a)

    print('-- test reshape --')
    #b = a.reshape(4, 3)
    b = reshape(a, (4, 3)) 
    print('b =', b)
    b.backtrace()
    print('gb =', b.grad)
    print('ga =', a.grad)

    print('-- test transpose --')
    c = transpose(a, (1, 0))
    print('c = a.T =', c)
    c.backtrace()
    print('gc =', c.grad)
    print('ga =', a.grad)
    
    print('-- test var --')
    b = var(a, axis=1)
    print('b =', b)
    b.backtrace()
    print('gb =', b.grad)
    print('ga =', a.grad)

    print('-- test normalize --')
    c = normalize(a, axis=0)
    print('c =', c)
    c.backtrace()
    print('gb =', c.grad)
    print('ga =', a.grad)

    #'''#
    a = HDArray(np.arange(12).reshape(3,4))
    print('a =', a)

    cases = (sum, mean, max, min)
    for case in cases:
        print('-- test', case.__name__, '--')
        b = case(a, axis=1)
        print('b =', b)
        b.backtrace()
        print('gb =', b.grad)
        print('ga =', a.grad)


    #"""#
    print('基本関数の組み合わせのテスト')
    set_higher_derivative(False)
    functions = (Normalize, L2Normalize)
    x = np.random.rand(10)

    for f in functions:
        func = f()
        print('test ', func.__class__.__name__)

        y = func.forward(x)
        print(x.shape, y.shape)
        gy = np.arange(0, y.size) #np.random.rand(y.data.size)
        gy = gy[::-1]
        gx = func.backward(gy)

        print(type(x), type(y), type(gy), type(gx))

        plt.plot(x.tolist(), y.tolist())
        plt.plot(x.tolist(), gx.tolist())
        plt.plot(x.tolist(), gy.tolist())
        plt.grid()
        plt.show()

    print('基本関数の組み合わせのテスト2 backtrace')
    functions = (Normalize, L2Normalize)
    set_higher_derivative(True)

    for f in functions:
        func = f()
        print('test ', func.__class__.__name__)

        y = func.forward(x)
        print(x.shape, y.shape)
        gy = np.arange(0, y.size) #np.random.rand(y.data.size)
        gy = gy[::-1]
        #func.outputs[0].grad = gy # 対象の出力に勾配を設定
        y.backtrace(gy)
        gx = func.inputs[0].grad

        print(type(x), type(y), type(gx))

        plt.plot(x.tolist(), y.tolist())
        plt.plot(x.tolist(), gx.tolist())
        plt.plot(x.tolist(), gy.tolist())
        plt.grid()
        plt.show()

    set_higher_derivative(False)

    print('基本関数でnormalize')
    set_higher_derivative(True)
    print('test normalize')

    x = HDArray(np.random.rand(10))

    y = normalize(x)
    print(x.shape, y.shape)
    gy = np.arange(0, y.size).astype(Config.dtype) # 20250130AI
    gy = gy[::-1]
    y.backtrace(gy)
    gx = x.grad

    print(type(x), type(y), type(gx))

    plt.plot(x.tolist(), y.tolist())
    plt.plot(x.tolist(), gx.tolist())
    plt.plot(x.tolist(), gy.tolist())
    plt.grid()
    plt.show()

    set_higher_derivative(False)

    #"""#

    #'''#
    #'''#
    print('合成関数の検証(例としてsigmoid関数を取り上げる)')
    class SigmoidComposit(CompositFunction):
        def _forward(self, x):
            y = div(1, add(1, exp(neg(x))))
            return y

    x = np.linspace(-5, 5, 10)

    sigmoid = SigmoidComposit()
    y = sigmoid.forward(x)
    gx = sigmoid.backward()

    plt.plot(x.tolist(), y.tolist())
    plt.plot(x.tolist(), gx.tolist())
    plt.show()

    #'''#
    print('合成関数の検証(例としてsigmoid関数を演算子オーバーロードで)')
    #'''#
    #'''#
    class SigmoidComposit(CompositFunction):
        def _forward(self, x):
            y = 1 / (1 + np.e**(-x))            
            return y

    x = np.linspace(-5, 5, 10)

    sigmoid = SigmoidComposit()
    y = sigmoid.forward(x)
    gx = sigmoid.backward(); print(type(gx))

    plt.plot(x.tolist(), y.tolist())
    plt.plot(x.tolist(), gx.tolist())
    plt.show()

    #'''#
    #'''#
    print('合成関数の検証(例としてtan関数を取り上げる)')
    class TanComposit(CompositFunction):
        def _forward(self, x):
            sinx, cosx = sin_cos(x)
            return div(sinx, cosx) 

    x = np.linspace(-1, 1, 10)

    tan = TanComposit()
    y = tan.forward(x)
    gx = tan.backward()
             
    plt.plot(x.tolist(), y.tolist())
    plt.plot(x.tolist(), gx.tolist())
    plt.show()

    #'''#
    #'''#
    print('合成関数の検証(例としてnormalize関数を取り上げる)')
    class NormalizeComposit(CompositFunction):
        def _forward(self, x, axis=None, keepdims=False):
            mu  = mean(x, axis, keepdims)
            std = sqrt(var(x, axis, keepdims))
            std = add(std, 1e-12)
            y   = div(sub(x, mu), std)
            return y

    x = np.random.rand(10)

    normalize_composit = NormalizeComposit()
    y = normalize_composit.forward(x)
    gy = np.arange(0, y.size) #np.random.rand(y.data.size)
    gy = gy[::-1]
    gx = normalize_composit.backward(gy)

    plt.plot(x.tolist(), y.tolist())
    plt.plot(x.tolist(), gx.tolist())
    plt.plot(x.tolist(), gy.tolist())
    plt.grid()
    plt.show()

    #'''#

    print('追加の検証～演算子オーバーロード')

    set_higher_derivative(True)
    Config.enable_debug_print=True

    x = HDArray(np.linspace(-2, 2, 5))
    print(type(x))

    print('うまく行く')
    y = 3*x**2 + x
    gy = np.ones_like(y) # gyを明示的に与える
    y.backtrace(gy)#, create_graph=True)
   
    plt.plot(x.tolist(), y.tolist(), label="y=f(x)")
    plt.plot(x.tolist(), x.grad.tolist(), label="y'")
    plt.legend()#loc='lower right')
    plt.show()

    print('これもうまく行く(Funcionsではうまく行かない)')
    y = 2*x**2 + x
    y.backtrace()#create_graph=True) # gyを指定しない
    
    plt.plot(x.tolist(), y.tolist(), label="y=f(x)")
    plt.plot(x.tolist(), x.grad.tolist(), label="y'")
    plt.legend()#loc='lower right')
    plt.show()

    print('テンソル操作の関数のテスト')
    x = np.arange(24).reshape(2,3,4)
    a = (4,2,3)
    func = Reshape(a)
    print('test ', func.__class__.__name__, x.shape, '->', a)
    y = func(x)  
    gx = func.backward()
    
    print(x)
    print(y)
    print(gx)
    
    func = Reshape(4,2,3)
    print('test ', func.__class__.__name__, x.shape, '->', a)
    y = func(x)  
    gx = func.backward()
    
    print(x)
    print(y)
    print(gx)

    a = (2,0,1)
    func = Transpose(a)
    print('test ', func.__class__.__name__, x.shape, ':', a)
    y = func(x)  
    gx = func.backward()
    
    print(x)
    print(y)
    print(gx)

    func = Transpose(2,0,1)
    print('test ', func.__class__.__name__, x.shape, ':', a)
    y = func(x)  
    gx = func.backward()
    
    print(x)
    print(y)
    print(gx)

    x = x.reshape(6,4) 
    func = Transpose()
    print('test ', func.__class__.__name__, x.shape, ':', a)
    y = func(x)  
    gx = func.backward()
    
    print(x)
    print(y)
    print(gx)

    x0 = np.arange(12).reshape(3, 4)
    x1 = np.arange(12).reshape(4, 3)
    func = Dot()
    print('test ', func.__class__.__name__, x0.shape, x1.shape)
    y = func(x0, x1)
    gx0, gx1 = func.backward()
    
    print(x0)
    print(x1)
    print(y)
    print(gx0)
    print(gx1)
    
    x0 = np.arange(24).reshape(2, 3, 4)
    x1 = np.arange(24).reshape(2, 4, 3)
    func = MatMul()
    print('test ', func.__class__.__name__, x0.shape, x1.shape)
    y = func(x0, x1)
    gx0, gx1 = func.backward()
    
    print(x0)
    print(x1)
    print(y)
    print(gx0)
    print(gx1)
    
    print('そのほかの関数のテスト4')
    func1 = Split(3)
    print('test ', func1.__class__.__name__)
    x = np.arange(3*2*4, dtype=np.float32).reshape(3,2,4)
    ys = func1(x)
    print(ys)
    gx = func1.backward()
    print(gx)
    func2 = Concatenate()
    print('test ', func2.__class__.__name__)
    z = func2(*ys)
    print(z)
    gys = func2.backward()
    print(gys)


    print("reshape   =", snp.reshape, getattr(snp.reshape, "__module__", None))
    print("transpose =", snp.transpose, getattr(snp.transpose, "__module__", None))
    print("broadcast_to =", snp.broadcast_to, getattr(snp.broadcast_to, "__module__", None))
    print("expand_dims  =", snp.expand_dims, getattr(snp.expand_dims, "__module__", None))
    Config.enable_debug_print=False
    set_higher_derivative(False)

    
    
    print('\n========================================')
    print('ensure_graph_ready removal test')
    print('========================================')

    set_higher_derivative(True)


    # ------------------------------------------------------------
    # helper
    # ------------------------------------------------------------
    def check_close(name, actual, expected, rtol=1e-5, atol=1e-6):
        ok = np.allclose(actual, expected, rtol=rtol, atol=atol)
        print(f'{name:32s}:', bool(ok))
        if not ok:
            print('  actual  =', actual)
            print('  expected=', expected)
        assert ok, name


    def check_shape(name, actual, expected):
        ok = np.shape(actual) == expected
        print(f'{name:32s}:', ok, np.shape(actual))
        assert ok, name


    # ------------------------------------------------------------
    # 1. Ones / Zeros
    #    scalar, 0-dim array, HDArray scalar, vector
    # ------------------------------------------------------------
    print('\n--- Ones / Zeros scalar compatibility ---')

    cases = (
        ('python scalar', 2, ()),
        ('0-dim array',   np.array(2), ()),
        ('HDArray scalar', HDArray(np.array(2)), ()),
        ('vector',        np.arange(3), (3,)),
    )

    for name, x, shape in cases:
        y1 = ones(x)
        y0 = zeros(x)

        check_shape('ones  ' + name, y1, shape)
        check_shape('zeros ' + name, y0, shape)

        check_close('ones value  ' + name,
                    y1, np.ones(shape, dtype=Config.dtype))
        check_close('zeros value ' + name,
                    y0, np.zeros(shape, dtype=Config.dtype))


    # ------------------------------------------------------------
    # 2. raw scalar operand
    #    scalar が左右どちら側に入ってもよいこと
    # ------------------------------------------------------------
    print('\n--- raw scalar operand / 2nd derivative ---')

    def test_second_derivative(name, make_y, expected_g1, expected_g2):
        x = HDArray(np.array([-1.5, -0.5, 0.5, 1.5],
                             dtype=Config.dtype))

        y = make_y(x)

        # first derivative
        y.backtrace()
        gx = x.grad
        check_close(name + ' 1st', gx, expected_g1(x))

        # stale grad を除去して second derivative
        x.grad = None
        gx.backtrace()
        g2x = x.grad
        check_close(name + ' 2nd', g2x, expected_g2(x))


    test_second_derivative(
        '2 * x',
        lambda x: 2 * x,
        lambda x: np.ones_like(x) * 2,
        lambda x: np.zeros_like(x),
    )

    test_second_derivative(
        'x * 2',
        lambda x: x * 2,
        lambda x: np.ones_like(x) * 2,
        lambda x: np.zeros_like(x),
    )

    test_second_derivative(
        '2 + x',
        lambda x: 2 + x,
        lambda x: np.ones_like(x),
        lambda x: np.zeros_like(x),
    )

    test_second_derivative(
        'x + 2',
        lambda x: x + 2,
        lambda x: np.ones_like(x),
        lambda x: np.zeros_like(x),
    )

    test_second_derivative(
        '2 - x',
        lambda x: 2 - x,
        lambda x: -np.ones_like(x),
        lambda x: np.zeros_like(x),
    )

    test_second_derivative(
        'x - 2',
        lambda x: x - 2,
        lambda x: np.ones_like(x),
        lambda x: np.zeros_like(x),
    )

    test_second_derivative(
        'x / 2',
        lambda x: x / 2,
        lambda x: np.ones_like(x) * 0.5,
        lambda x: np.zeros_like(x),
    )


    # ------------------------------------------------------------
    # 3. Square
    # ------------------------------------------------------------
    print('\n--- Square / higher derivative ---')

    x = HDArray(np.array([-2.0, -1.0, 0.5, 2.0],
                         dtype=Config.dtype))

    y = square(x)

    y.backtrace()
    gx = x.grad
    check_close('Square 1st', gx, 2 * x)

    x.grad = None
    gx.backtrace()
    g2x = x.grad
    check_close('Square 2nd', g2x, np.ones_like(x) * 2)


    # ------------------------------------------------------------
    # 4. Exp
    #    3階まで確認
    # ------------------------------------------------------------
    print('\n--- Exp / 3rd derivative ---')

    x = HDArray(np.array([-1.0, -0.3, 0.2, 1.0],
                         dtype=Config.dtype))

    y = exp(x)
    expected = np.exp(x)

    y.backtrace()
    gx = x.grad
    check_close('Exp 1st', gx, expected)

    x.grad = None
    gx.backtrace()
    g2x = x.grad
    check_close('Exp 2nd', g2x, expected)

    x.grad = None
    g2x.backtrace()
    g3x = x.grad
    check_close('Exp 3rd', g3x, expected)


    # ------------------------------------------------------------
    # 5. normalize
    #    値そのものより、2階の graph が正常に辿れることを確認
    # ------------------------------------------------------------
    print('\n--- normalize / higher derivative graph ---')

    x = HDArray(
        np.array([
            [1.0,  2.0, 3.0],
            [2.0,  4.0, 5.0],
            [4.0,  5.0, 9.0],
        ], dtype=Config.dtype)
    )

    y = Normalize(axis=0)(x)

    # 対称性で勾配が消えないよう、非一様な gy を使う
    gy = np.arange(y.size, dtype=Config.dtype).reshape(y.shape) + 1

    y.backtrace(gy)
    gx = x.grad

    print('Normalize 1st shape          :', np.shape(gx))
    assert np.shape(gx) == np.shape(x)
    assert np.all(np.isfinite(gx))

    # 二階微分
    x.grad = None

    gg = np.arange(gx.size, dtype=Config.dtype).reshape(gx.shape) + 1
    gx.backtrace(gg)

    g2x = x.grad

    print('Normalize 2nd shape          :', np.shape(g2x))
    assert np.shape(g2x) == np.shape(x)
    assert np.all(np.isfinite(g2x))


    # ------------------------------------------------------------
    # 6. local state が raw operand のままであること
    # ------------------------------------------------------------
    print('\n--- HDF local operand identity ---')

    x = HDArray(np.arange(4, dtype=Config.dtype))

    func = Mul()
    y = func(x, 2)

    print('func.x0 is x                 :', func.x0 is x)
    print('func.x1 type                 :', type(func.x1))
    print('func.x1 value                :', func.x1)

    assert func.x0 is x
    assert not isinstance(func.x1, HDArray)
    assert func.x1 == 2


    set_higher_derivative(False)

    print('\n========================================')
    print('ALL ensure_graph_ready removal tests PASSED')
    print('========================================')
