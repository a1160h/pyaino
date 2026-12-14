# stems_blocks_heads
# 20261214 A.Inoue

from pyaino.Config import *
from pyaino import nucleus
from pyaino import Neuron as nn
from pyaino import Functions as F
from pyaino import Activators as A
from pyaino import LossFunctions as lf
from pyaino import common_function as cf

class Stem:
    def __init__(self, stem_type, emb_dim, **kwargs):
        Norm = nn.RMSNormalization if kwargs.get('rms', False) \
                                   else nn.LayerNormalization

        if stem_type == 'NormFFN':
            self.norm = Norm(**kwargs)
            self.transform = FeedForward(emb_dim, **kwargs)
        elif stem_type == 'NormCCFF':
            self.norm = Norm(**kwargs)
            self.transform = CausalConvFeedForward(emb_dim, **kwargs)
        elif stem_type == 'NormLinear':
            self.norm = Norm(**kwargs)
            self.transform = nn.LinearLayer(
                emb_dim, emb_dim, matmul=True, **kwargs)
        elif stem_type == 'SimpleNormLinear':
            self.norm = nn.LayerNormalization(axis=-1, scale_and_bias=False)
            self.transform = nn.LinearLayer(
                emb_dim, emb_dim, matmul=True, **kwargs)
        elif stem_type == 'Linear':
            self.norm = None
            self.transform = nn.LinearLayer(
                emb_dim, emb_dim, matmul=True, **kwargs)
        else:
            raise ValueError(f'Unknown stem type: {stem_type}')

    def reset_cache(self):
        if hasattr(self.transform, 'reset_cache'):
            self.transform.reset_cache()

    def forward(self, x, **kwargs):
        if self.norm is not None:
            x = self.norm.forward(x, train=kwargs.get('train', False))
        return self.transform.forward(x, **kwargs)

    def backward(self, gy, flush=True):
        gx = self.transform.backward(gy, flush=flush)
        if self.norm is not None:
            gx = self.norm.backward(gx, flush=flush)
        return gx

    def update(self, **kwargs):
        if self.norm is not None:
            self.norm.update(**kwargs)
        self.transform.update(**kwargs)
        

class FeedForward_bkup: 
    """ a simple linear layer followed bu a non-linearity """

    def __init__(self, emb_dim=64, expansion=4, activate='Mish', **kwargs):
        activator = cf.eval_in_module(activate, A)
        self.net = nn.Sequential(
              nn.LinearLayer(emb_dim, emb_dim*expansion, matmul=True, **kwargs),
              activator, # オリジナルはReLU
              nn.LinearLayer(emb_dim*expansion, emb_dim, matmul=True, **kwargs),
              nn.Dropout(),
              )

    def forward(self, x, dropout=0.0):
        y = self.net.forward(x, dropout=dropout)
        return y

    def backward(self, gy=None, flush=True):
        if gy is None:
            gy = np.ones_like(self.y)
        gx = self.net.backward(gy, flush=flush)    
        return gx

    def update(self, **kwargs):
        self.net.update(**kwargs)

class FeedForward(nucleus.Function): 
    """ 遅延初期化対応 FFN (a simple linear layer followed by a non-linearity) """
    def __init__(self, emb_dim=None, intermediate=None, expansion=4,
                 activate='Mish', **kwargs):
        super().__init__()
        self.config = emb_dim, intermediate, expansion
        self.linear_i = nn.LinearLayer(matmul=True, **kwargs)
        self.act = cf.eval_in_module(activate, A)
        self.linear_o = nn.LinearLayer(matmul=True, **kwargs)
        if emb_dim is not None and intermediate is not None:
            self.linear_i.config = emb_dim, intermediate
            self.linear_o.config = intermediate, emb_dim
        self.DO = nn.Dropout()

    def fix_configuration(self, shape):
        emb_dim, intermediate, expansion = self.config
        if emb_dim is None:
            emb_dim = shape[-1]
        elif emb_dim != shape[-1]:
            raise Exception(
                'Data shape mismatch with configuration.', self.__class__.__name__)
        if intermediate is None:
            intermediate = int(emb_dim * expansion)
        self.config = emb_dim, intermediate, expansion
        self.linear_i.config = emb_dim, intermediate
        self.linear_o.config = intermediate, emb_dim
        print(self.__class__.__name__, 'fix_configuration', shape, self.config)

    def __forward__(self, x, **kwargs):
        dropout = kwargs.pop('dropout', 0.0)
        if None in self.config:
            self.fix_configuration(x.shape)
        y = self.linear_i.forward(x, **kwargs)
        y = self.act.forward(y)
        y = self.linear_o.forward(y, **kwargs)
        y = self.DO.forward(y, dropout=dropout)
        return y
        
    def __backward__(self, gy, flush=True):
        gx = self.DO.backward(gy)
        gx = self.linear_o.backward(gx, flush=flush)
        gx = self.act.backward(gx)
        gx = self.linear_i.backward(gx, flush=flush)
        return gx

    def update(self, **kwargs):
        self.linear_i.update(**kwargs)
        self.linear_o.update(**kwargs)

class SwiGLU(nucleus.Function):
    """
    ゲート付き FFN(Llama/QwenのMLP) y = down(SiLU(gate(x)) * up(x))
    
    遅延初期化対応
    """

    def __init__(self, emb_dim=None, intermediate=None, expansion=4, **kwargs):
        super().__init__()
        self.config = emb_dim, intermediate, expansion
        kwargs.setdefault('optimize', 'AdamT')
        kwargs.setdefault('bias',       False)
        print('Initialize', self.__class__.__name__, self.config, kwargs)
        self.linear_g = nn.LinearLayer(matmul=True, **kwargs)
        self.linear_i = nn.LinearLayer(matmul=True, **kwargs)
        self.linear_o = nn.LinearLayer(matmul=True, **kwargs)
        if emb_dim is not None and intermediate is not None:
            self.linear_g.config = emb_dim, intermediate
            self.linear_i.config = emb_dim, intermediate
            self.linear_o.config = intermediate, emb_dim
        self.act = A.Swish()
        self.DO = nn.Dropout()

    def fix_configuration(self, shape):
        emb_dim, intermediate, expansion = self.config
        if emb_dim is None:
            emb_dim = shape[-1]
        elif emb_dim != shape[-1]:
            raise Exception('Data shape mismatch with configuration.',
                            self.__class__.__name__)
        if intermediate is None:
            intermediate = int(emb_dim * expansion)
        self.config = emb_dim, intermediate, expansion
        self.linear_g.config = emb_dim, intermediate
        self.linear_i.config = emb_dim, intermediate
        self.linear_o.config = intermediate, emb_dim
        print(self.__class__.__name__, 'fix_configuration', shape, self.config)

    def __forward__(self, x, **kwargs):
        dropout = kwargs.pop('dropout', 0.0)
        if None in self.config or None in self.linear_g.config:
            self.fix_configuration(x.shape)
        gate = self.act.forward(self.linear_g.forward(x, **kwargs))
        up = self.linear_i.forward(x, **kwargs)
        self.gate = gate
        self.up = up
        y = self.linear_o.forward(gate * up, **kwargs)
        y = self.DO.forward(y, dropout=dropout)
        return y

    def __backward__(self, gy, flush=True):
        gy = self.DO.backward(gy)
        gprod = self.linear_o.backward(gy, flush=flush)
        ggate = gprod * self.up
        gup = gprod * self.gate
        gx = self.linear_i.backward(gup, flush=flush)
        ggate = self.act.backward(ggate)
        gx = gx + self.linear_g.backward(ggate, flush=flush)
        return gx

    def update(self, **kwargs):
        self.linear_g.update(**kwargs)
        self.linear_i.update(**kwargs)
        self.linear_o.update(**kwargs)

class CausalConvFeedForward2(nucleus.Function):
    """ Causal Conv を持つ FeedForward """
        # Conv1dLayer(M, Fw, stride, pad)causal padding は外側で左側だけに行うので pad=0

    def __init__(self, emb_dim=None, intermediate=None, expansion=1,
                 kernel_size=3, activate='Mish', **kwargs):
        super().__init__()
        self.config = emb_dim, intermediate, expansion
        self.kernel_size = kernel_size
        self.conv0 = nn.Conv1dLayer(intermediate, kernel_size, 1, 0, **kwargs)
        self.act0 = cf.eval_in_module(activate, A)
        self.conv1 = nn.Conv1dLayer(intermediate, kernel_size, 1, 0, **kwargs)
        self.act1 = cf.eval_in_module(activate, A)
        self.linear_o = nn.LinearLayer(matmul=True, **kwargs)
        self.DO = nn.Dropout()
        if emb_dim is not None and intermediate is not None:
            self.linear_o.config = intermediate, emb_dim
            #self.conv.config = None, None, intermediate, kernel_size, 1, 0, None

    def fix_configuration(self, shape):
        emb_dim, intermediate, expansion = self.config
        if emb_dim is None:
            emb_dim = shape[-1]
        elif emb_dim != shape[-1]:
            raise Exception(
                'Data shape mismatch with configuration.', self.__class__.__name__)
        if intermediate is None:
            intermediate = int(emb_dim * expansion)

        self.config = emb_dim, intermediate, expansion
        # C は Conv1dLayer.fix_configuration() が入力 shape=(B,C,T) から決める
        self.conv0.config = None, None, intermediate, self.kernel_size, 1, 0, None
        self.conv1.config = None, None, intermediate, self.kernel_size, 1, 0, None
        self.linear_o.config = intermediate, emb_dim

        print(self.__class__.__name__,
            'fix_configuration', shape, self.config, 'kernel_size', self.kernel_size)

    def __forward__(self, x, **kwargs):
        dropout = kwargs.pop('dropout', 0.0)
        if None in self.config or self.config[0] != x.shape[-1]:
            self.fix_configuration(x.shape)
            
        y = x.transpose(0, 2, 1)        # (B,T,H) -> (B,H,T)
        pad = self.kernel_size - 1      # causal padding
        if pad > 0:
            y = np.pad(y, ((0, 0), (0, 0), (pad, 0)))
        y = self.conv0.forward(y, **kwargs)        # (B,H,T+pad) -> (B,H,T)
        y = self.act0.forward(y)
        if pad > 0:
            y = np.pad(y, ((0, 0), (0, 0), (pad, 0)))
        y = self.conv1.forward(y, **kwargs)        # (B,H,T+pad) -> (B,H,T)
        y = self.act1.forward(y)
        y = y.transpose(0, 2, 1)        # (B,H,T) -> (B,T,H)
        y = self.linear_o.forward(y, **kwargs)    # (B,T,H) -> (B,T,H)
        y = self.DO.forward(y, dropout=dropout)
        return y


    def __backward__(self, gy, flush=True):
        gx = self.DO.backward(gy)
        gx = self.linear_o.backward(gx, flush=flush) # (B,T,H) -> (B,T,H)
        gx = gx.transpose(0, 2, 1)      # (B,T,H) -> (B,H,T) 
        gx = self.act1.backward(gx)
        gx = self.conv1.backward(gx, flush=flush)     # (B,H,T) -> (B,H,T+pad)
        pad = self.kernel_size - 1
        if pad > 0:
            gx = gx[:, :, pad:]
        gx = self.act0.backward(gx)
        gx = self.conv0.backward(gx, flush=flush)     # (B,H,T) -> (B,H,T+pad)
        pad = self.kernel_size - 1
        if pad > 0:
            gx = gx[:, :, pad:]
        gx = gx.transpose(0, 2, 1)      # (B,H,T) -> (B,T,H)
        return gx

    def update(self, **kwargs):
        self.conv0.update(**kwargs)
        self.conv1.update(**kwargs)
        self.linear_o.update(**kwargs)

class CausalConvFeedForward(nucleus.Function):
    """ Causal Conv を持つ FeedForward """
        # Conv1dLayer(M, Fw, stride, pad)causal padding は外側で左側だけに行うので pad=0

    def __init__(self, emb_dim=None, intermediate=None, expansion=4,
                 kernel_size=3, activate='Mish', **kwargs):
        super().__init__()
        self.config = emb_dim, intermediate, expansion
        self.kernel_size = kernel_size
        self.cache = None
        self.use_cache = False
        self.conv = nn.Conv1dLayer(intermediate, kernel_size, 1, 0, **kwargs)
        self.act = cf.eval_in_module(activate, A)
        self.linear_o = nn.LinearLayer(matmul=True, **kwargs)
        self.DO = nn.Dropout()
        if emb_dim is not None and intermediate is not None:
            self.linear_o.config = intermediate, emb_dim
            #self.conv.config = None, None, intermediate, kernel_size, 1, 0, None

    def fix_configuration(self, shape):
        emb_dim, intermediate, expansion = self.config
        if emb_dim is None:
            emb_dim = shape[-1]
        elif emb_dim != shape[-1]:
            raise Exception(
                'Data shape mismatch with configuration.', self.__class__.__name__)
        if intermediate is None:
            intermediate = int(emb_dim * expansion)

        self.config = emb_dim, intermediate, expansion
        # C は Conv1dLayer.fix_configuration() が入力 shape=(B,C,T) から決める
        self.conv.config = None, None, intermediate, self.kernel_size, 1, 0, None
        self.linear_o.config = intermediate, emb_dim

        print(self.__class__.__name__,
            'fix_configuration', shape, self.config, 'kernel_size', self.kernel_size)

    def reset_cache(self):
        self.cache = None

    def __forward__(self, x, **kwargs):
        dropout = kwargs.pop('dropout', 0.0)
        self.use_cache = kwargs.pop('use_cache', False)
        if None in self.config:
            self.fix_configuration(x.shape)
            
        y = x.transpose(0, 2, 1)        # (B,T,H) -> (B,H,T)

        pad = self.kernel_size - 1
        if self.use_cache and self.cache is not None:
            y = np.concatenate((self.cache, y), axis=-1)
        elif pad > 0:
            y = np.pad(y, ((0, 0), (0, 0), (pad, 0)))

        if self.use_cache and pad > 0:
            self.cache = y[:, :, -pad:].copy()

        y = self.conv.forward(y, **kwargs)        # (B,H,T+pad) -> (B,H,T)
        y = self.act.forward(y)
        y = y.transpose(0, 2, 1)        # (B,H,T) -> (B,T,H)

        y = self.linear_o.forward(y, **kwargs)    # (B,T,H) -> (B,T,H)
        y = self.DO.forward(y, dropout=dropout)
        return y


    def __backward__(self, gy, flush=True):
        if self.use_cache:
            raise RuntimeError("CCFF cache does not support backward")
        gx = self.DO.backward(gy)
        gx = self.linear_o.backward(gx, flush=flush) # (B,T,H) -> (B,T,H)
        
        gx = gx.transpose(0, 2, 1)      # (B,T,H) -> (B,H,T) 
        gx = self.act.backward(gx)
        gx = self.conv.backward(gx, flush=flush)     # (B,H,T) -> (B,H,T+pad)
        pad = self.kernel_size - 1
        if pad > 0:
            gx = gx[:, :, pad:]
        gx = gx.transpose(0, 2, 1)      # (B,H,T) -> (B,T,H)

        return gx

    def update(self, **kwargs):
        self.conv.update(**kwargs)
        self.linear_o.update(**kwargs)

class CausalConvFeedForward_bkup(nucleus.Function):
    """ Causal Conv をボトルネック部に持つ FeedForward """

    def __init__(self, emb_dim=None, intermediate=None, expansion=4,
                 kernel_size=3, activate='Mish', **kwargs):
        super().__init__()
        self.config = emb_dim, intermediate, expansion
        self.kernel_size = kernel_size
        self.linear_i = nn.LinearLayer(matmul=True, **kwargs)
        # Conv1dLayer(M, Fw, stride, pad)causal padding は外側で左側だけに行うので pad=0
        self.conv = nn.Conv1dLayer(intermediate, kernel_size, 1, 0, **kwargs)
        self.act = cf.eval_in_module(activate, A)
        self.linear_o = nn.LinearLayer(matmul=True, **kwargs)
        self.DO = nn.Dropout()
        if emb_dim is not None and intermediate is not None:
            self.linear_i.config = emb_dim, intermediate
            self.linear_o.config = intermediate, emb_dim
            #self.conv.config = None, None, intermediate, kernel_size, 1, 0, None

    def fix_configuration(self, shape):
        emb_dim, intermediate, expansion = self.config
        if emb_dim is None:
            emb_dim = shape[-1]
        elif emb_dim != shape[-1]:
            raise Exception(
                'Data shape mismatch with configuration.', self.__class__.__name__)
        if intermediate is None:
            intermediate = int(emb_dim * expansion)

        self.config = emb_dim, intermediate, expansion
        self.linear_i.config = emb_dim, intermediate
        # C は Conv1dLayer.fix_configuration() が入力 shape=(B,C,T) から決める
        self.conv.config = None, None, intermediate, self.kernel_size, 1, 0, None
        self.linear_o.config = intermediate, emb_dim

        print(self.__class__.__name__,
            'fix_configuration', shape, self.config, 'kernel_size', self.kernel_size)

    def __forward__(self, x, *, dropout=0.0):
        if None in self.config:
            self.fix_configuration(x.shape)
        y = self.linear_i.forward(x)    # (B,T,H) -> (B,T,I)

        y = y.transpose(0, 2, 1)        # (B,T,I) -> (B,I,T)
        pad = self.kernel_size - 1      # causal padding
        if pad > 0:
            y = np.pad(y, ((0, 0), (0, 0), (pad, 0)))
        y = self.conv.forward(y)        # (B,I,T+pad) -> (B,I,T)
        y = y.transpose(0, 2, 1)        # (B,I,T) -> (B,T,I)
        y = self.act.forward(y)

        y = self.linear_o.forward(y)    # (B,T,I) -> (B,T,H)
        y = self.DO.forward(y, dropout=dropout)
        return y


    def __backward__(self, gy, flush=True):
        gx = self.DO.backward(gy)
        gx = self.linear_o.backward(gx, flush=flush) # (B,T,H) -> (B,T,I)
        
        gx = self.act.backward(gx)
        gx = gx.transpose(0, 2, 1)      # (B,T,I) -> (B,I,T) 
        gx = self.conv.backward(gx, flush=flush)     # (B,I,T) -> (B,I,T+pad)
        pad = self.kernel_size - 1
        if pad > 0:
            gx = gx[:, :, pad:]
        gx = gx.transpose(0, 2, 1)      # (B,I,T) -> (B,T,I)

        gx = self.linear_i.backward(gx, flush=flush)
        return gx

    def update(self, **kwargs):
        self.linear_i.update(**kwargs)
        self.conv.update(**kwargs)
        self.linear_o.update(**kwargs)


class TransformerBlock(nucleus.Function):
    """ Transformer block: communication followed by computation """

    def __init__(self, emb_dim=64, n_head=4, causality=None, proj=False, ffwd='ffn',
                 intermediate=None, expansion=4, rms=False, activate='Mish',
                 head_dim=None, **kwargs):
        super().__init__()

        # SelfAttention resolves head_dim when None, including the GQA case.
        self.sa = nn.MultiHeadSelfAttention(
            emb_dim, head_dim, n_head, causality=causality, **kwargs)

        if ffwd == 'ffn':
            self.ffwd = FeedForward(
                emb_dim, intermediate, expansion, activate=activate, **kwargs)
        elif ffwd == 'swiglu':
            # Preserve legacy activate='Mish' semantics. For Qwen3 use activate=None.
            self.ffwd = SwiGLU(
                emb_dim, intermediate, expansion, activate=activate, **kwargs)
        elif ffwd == 'ccff':
            self.ffwd = CausalConvFeedForward(
                emb_dim, intermediate, expansion, activate=activate, **kwargs)
        else:
            raise NotImplementedError(
                'Unsupported feed-forward type.', self.__class__.__name__, 'ffwd:', ffwd)

        Norm = nn.RMSNormalization if rms else nn.LayerNormalization
        self.ln1 = Norm(**kwargs)
        self.ln2 = Norm(**kwargs)

        # Optional vector injection; preserve existing behavior and defaults.
        if proj:
            self.proj = nn.LinearLayer(emb_dim, **kwargs)
        else:
            self.proj = None
        self.proj_used = False
            
    def reset_cache(self):
        self.sa.reset_cache()
        if hasattr(self.ffwd, 'reset_cache'):
            self.ffwd.reset_cache()

    def get_cache_length(self):
        return self.sa.kv_cache.length

    def __forward__(self, x, v=None, **kwargs):
        self.proj_used = False

        z = self.ln1.forward(x, train=kwargs.get('train', False))
        z = self.sa.forward(z, **kwargs)

        z += x # res接続
        if (self.proj is not None) and (v is not None): # timeやlabelのmlpからの注入口
            u = self.proj(v, train=kwargs.get('train', False))                            # projで形状を合わせて
            z += u[:,None,:]                            # 加算注入
            self.proj_used = True 

        y = self.ln2.forward(z, train=kwargs.get('train', False))
        y = self.ffwd.forward(y, **kwargs)
        y += z # res接続
        self.y = y
        return y

    def __forward__bkup(self, x, v=None, mask=None, dropout=0.0):
        """ インプレース更新をしない """
        self.proj_used = False

        z = self.ln1.forward(x)
        z = self.sa.forward(z, mask=mask, dropout=dropout)

        if (self.proj is not None) and (v is not None): # timeやlabelのmlpからの注入口
            u = self.proj(v)                            # projで形状を合わせて
            z = x + z + u[:,None,:]                     # 加算注入
            self.proj_used = True
        else:
            z = x + z

        y = self.ln2.forward(z)
        y = self.ffwd.forward(y, dropout=dropout)
        y = z + y
        self.y = y
        return y

    def __backward__(self, gy, flush=True):
        gz = self.ffwd.backward(gy, flush=flush)     
        gz = self.ln2.backward(gz, flush=flush)      
        gz += gy                        

        if self.proj_used:
            gu = np.sum(gz, axis=1)     # u[:,None,:]として足し込んでいるのでsumで戻す
            gv = self.proj.backward(gu, flush=flush)
        else:
            gv = None

        gx = self.sa.backward(gz, flush=flush)
        gx = self.ln1.backward(gx, flush=flush)
        gx += gz

        if not self.proj_used:
            return gx
        return gx, gv

    def update(self, **kwargs):
        self.sa.update(**kwargs)

        if self.proj is not None and self.proj_used:
            self.proj.update(**kwargs)

        self.ffwd.update(**kwargs)
        self.ln1.update(**kwargs)
        self.ln2.update(**kwargs)


class ConvBlock(nucleus.Function):
    """
    加算注入されるベクトル入力を備え残差接続可能な基本構成のConvBlock
    - in_ch  -> out_ch (3x3)
    - out_ch -> out_ch (3x3)
    """
    def __init__(self, out_ch, stride=1, proj=False, 
                 residual=False, attention=False, pre_activation=False, 
                 **kwargs):
        super().__init__()
        print('__init__', self.__class__.__name__, out_ch, stride, kwargs)
        self.out_ch = out_ch
        # Conv 本体（非bottleneck 構造）
        activate = kwargs.pop('activate', 'ReLU')
        self.convs = [
            nn.Conv2dLayer(out_ch, 3, stride, 1,
                           activate=activate, pre_activation=pre_activation,
                           **kwargs),
            nn.Conv2dLayer(out_ch, 3, 1, 1,
                           activate=activate, pre_activation=pre_activation,
                           residual=residual, # 残差接続の注入点
                           **kwargs)
            ]
        n_head = max(out_ch//32, 1) 
        self.n_head = n_head
        
        # embedding からのベクトル加算用
        if proj:
            self.proj = nn.LinearLayer(out_ch, **kwargs) # 出力幅未定
        else:
            self.proj = None
        self.proj_used = False
        self.residual = residual      # 残差接続の有無 
        if residual:    
            self.shortcut = nn.Conv2dLayer(out_ch, 1, stride, 0, **kwargs)
        self.shortcut_used = False    
        if attention:
            self.attn = nn.SpatialSelfAttention(n_head=n_head, **kwargs)
        else:
            self.attn = None
    
    def __forward__(self, x, v=None, **kwargs):
        kwargs.setdefault('train', True)
        in_ch = x.shape[1]
        self.proj_used = False
        self.shortcut_used=False 
        y = self.convs[0](x, **kwargs)
        if (self.proj is not None) and (v is not None): # timeやlabelのmlpからの注入口
            z = self.proj(v, **kwargs)               # projで形状を合わせて
            y = y + z[:,:,None,None]                    # 加算注入
            self.proj_used = True
        if self.attn is not None:
            y = self.attn(y, **kwargs)                            # attentionを挿入
        if self.residual:
            if in_ch == self.out_ch:
                y = self.convs[1](y, x, **kwargs)    # resはx直結
            else:
                r = self.shortcut(x, **kwargs)
                y = self.convs[1](y, r, **kwargs)    # resはshortcut経由
                self.shortcut_used = True               # update有無のフラグ
        else:
            y = self.convs[1](y, **kwargs)
        return y
        
    def __backward__(self, gy, flush=True):
        # convs[1] 側
        if self.residual:
            gy, gr = self.convs[1].backward(gy, flush=flush)

            if self.shortcut_used:
                gx = self.shortcut.backward(gr, flush=flush)
            else:
                gx = gr
        else:
            gy = self.convs[1].backward(gy, flush=flush)
            gx = 0

        # attention
        if self.attn is not None:
            gy = self.attn.backward(gy, flush=flush)

        # time / label projection injection
        if self.proj_used:
            gz = gy.sum(axis=(2, 3))
            gv = self.proj.backward(gz, flush=flush)
        else:
            gv = None

        # convs[0]
        gx = self.convs[0].backward(gy, flush=flush) + gx

        if self.proj_used:
            return gx, gv
        else:
            return gx
    

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def update(self, eta=0.001, **kwargs):
        if self.proj is not None and self.proj_used:
            self.proj.update(eta=eta, **kwargs)
        if self.attn is not None:     
            self.attn.update(eta=eta, **kwargs)    
        for conv in self.convs:
            conv.update(eta=eta, **kwargs)
        if self.residual and self.shortcut_used:
            self.shortcut.update(eta=eta, **kwargs)
            
        
class ConvBlockBottleneck(ConvBlock):
    """
    1x1 Conv を使ったボトルネック型 ConvBlock
    - in_ch  -> mid_ch (1x1)
    - mid_ch -> mid_ch (3x3)
    - SpatialSelfAttention
    - mid_ch -> out_ch (1x1)
    """
    def __init__(self, out_ch, stride=1, proj=False, bottleneck_ratio=0.5, min_mid_ch=16,
                 residual=False, attention=False, pre_activation=False,
                 **kwargs):
        nucleus.Function.__init__(self)
        print('__init__', self.__class__.__name__, out_ch,
              proj, bottleneck_ratio, min_mid_ch, kwargs)
        self.out_ch = out_ch
       
        # mid_ch を下限を設けて決定(in_chとout_chの両方を見る)
        mid_ch = max(int(out_ch * bottleneck_ratio), min_mid_ch)

        # Conv 本体（bottleneck 構造）
        activate = kwargs.pop('activate', 'ReLU')
        if pre_activation:
            activates = activate, activate, activate
        else: # 通常は3段目は直出力(残差接続の接続点)
            activates = activate, activate, None
        self.convs = [
            nn.Conv2dLayer(mid_ch, 1, 1, 0,# 1x1: in_ch  -> mid_ch
                           activate=activates[0], pre_activation=pre_activation,
                           **kwargs), 
            nn.Conv2dLayer(mid_ch, 3, stride, 1,# 3x3: mid_ch -> mid_ch（padding=1 前提）
                           activate=activates[1], pre_activation=pre_activation,
                           **kwargs), 
            nn.Conv2dLayer(out_ch, 1, 1, 0,# 1x1: mid_ch -> out_ch
                           activate=activates[2], pre_activation=pre_activation,
                           residual=residual, # 残差接続の注入点
                           **kwargs),
            ]
        n_head = max(mid_ch//32, 1)
        self.n_head = n_head
        # embedding からのベクトル加算用
        if proj:
            self.proj = nn.LinearLayer(mid_ch, **kwargs)
        else:
            self.proj = None
        self.proj_used = False      
        self.residual = residual
        if residual:
            self.shortcut = nn.Conv2dLayer(out_ch, 1, stride, 0, **kwargs)
        self.shortcut_used = False    
        if attention:
            self.attn = nn.SpatialSelfAttention(n_head=n_head, **kwargs)
        else:
            self.attn = None

    def __forward__(self, x, v=None, **kwargs):
        kwargs.setdefault('train', True)
        in_ch = x.shape[1]
        self.proj_used = False
        self.shortcut_used=False 
        y = self.convs[0](x, **kwargs)
        y = self.convs[1](y, **kwargs)
        if (self.proj is not None) and (v is not None): # timeやlabelのmlpからの注入口
            z = self.proj(v, **kwargs)               # projで形状を合わせて
            y = y + z[:,:,None,None]                    # 加算注入
            self.proj_used = True  
        if self.attn is not None:
            y = self.attn(y, **kwargs)                            # attentionを挿入
        if self.residual:
            if in_ch == self.out_ch:
                y = self.convs[2](y, x, **kwargs)    # resはx直結
            else:
                r = self.shortcut(x, **kwargs)
                y = self.convs[2](y, r, **kwargs)    # resはshortcut経由
                self.shortcut_used = True               # update有無のフラグ
        else:
            y = self.convs[2](y, **kwargs)
        return y


    def __backward__(self, gy, flush=True):
        # convs[2] 側
        if self.residual:
            gy, gr = self.convs[2].backward(gy, flush=flush)

            if self.shortcut_used:
                gx = self.shortcut.backward(gr, flush=flush)
            else:
                gx = gr
        else:
            gy = self.convs[2].backward(gy, flush=flush)
            gx = 0

        # attention
        if self.attn is not None:
            gy = self.attn.backward(gy, flush=flush)

        # time / label projection injection
        if self.proj_used:
            gz = gy.sum(axis=(2, 3))
            gv = self.proj.backward(gz, flush=flush)
        else:
            gv = None

        # convs[1] -> convs[0]
        gy = self.convs[1].backward(gy, flush=flush)
        gx = self.convs[0].backward(gy, flush=flush) + gx

        if self.proj_used:
            return gx, gv
        else:
            return gx
    


# VAEの構成
class MyVAE:
    def __init__(self, encoder, sampling, decoder, loss_function,
                 alpha=1.0, **kwargs):
        self.encoder  = encoder
        self.sampling = sampling
        self.decoder  = decoder
        self.loss_function = loss_function
        self.alpha = alpha # 画像と潜在変数のスケール合わせ

    def forward(self, x, **kwargs):
        e = self.encoder(x)
        s = self.sampling(e)
        if isinstance(s, (tuple, list)):
            z, kll, mi = s
        else:
            z = s; kll = 0; mi = 0
        #print('###', e.shape, z.shape)    
        y = self.decoder(z)
        
        l = self.loss_function(y, x)
        return y, l*self.alpha, kll, mi

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def update(self, eta=0.0, **kwargs):
        self.encoder.update(eta=eta, **kwargs)
        self.decoder.update(eta=eta, **kwargs)

    def analize(self, U, Z):
        mu, log_var = np.split(U, 2, axis=1)
        sigma = np.exp(0.5 * log_var)
        print(f"           mean    std     min     max")
        print(f"mu     : {mu.mean():7.4f} {mu.std():7.4f} {mu.min():7.4f} {mu.max():7.4f}")
        print(f"logvar : {log_var.mean():7.4f} {log_var.std():7.4f} {log_var.min():7.4f} {log_var.max():7.4f}")
        print(f"sigma  : {sigma.mean():7.4f} {sigma.std():7.4f} {sigma.min():7.4f} {sigma.max():7.4f}")
        print(f"z      : {Z.mean():7.4f} {Z.std():7.4f} {Z.min():7.4f} {Z.max():7.4f}")

class ImageHead:
    def __init__(self, C=3, alpha=0.1, beta=0.1,
                 activate='Sigmoid', hl_act='Mish', **kwargs):
        self.C = C 
        self.alpha = alpha
        self.beta = beta
        # cnn_refine, mlp_refineの各層は遅延初期化
        self.cnn_refine = nn.Sequential(
            nn.Conv2dLayer(None, 3, 1, activate=hl_act, **kwargs),
            nn.Conv2dLayer(None, 3, 1, activate=hl_act, **kwargs),
        )
        self.conv = nn.Conv2dLayer(C, 1, 1, 0, activate=None, **kwargs)
        self.mlp_refine = nn.Sequential(
            nn.NeuronLayer(None, full_connection=True, activate=hl_act, **kwargs),
            nn.NeuronLayer(None, activate=None, **kwargs),
            F.Reshape(),
        )
        self.act = cf.eval_in_module(activate, A)
        self.init_flag = False

    def fix_configuration(self, shape):
        """ 遅延初期化のために無理やり.configを上書きする """
        # cf.load_parameters() が forward 前にも下層へ到達できるよう、
        # 層オブジェクト自体は __init__ で生成し、
        # shape だけを初回 forward で補完する。
        B, M, Ih, Iw = shape
        C = self.C
        # Conv2dLayer.config = C,Ih,Iw,M,Fh,Fw,Sh,Sw,pad,Oh,Ow
        work_config = list(self.cnn_refine.layers[0].config)
        work_config[3] = M
        self.cnn_refine.layers[0].config = tuple(work_config)
        work_config = list(self.cnn_refine.layers[1].config)
        work_config[3] = M
        self.cnn_refine.layers[1].config = tuple(work_config)
        # NeuronLayer.config = m, n
        self.mlp_refine.layers[0].config = None, M*4, 
        self.mlp_refine.layers[1].config = None, C*Ih*Iw
        self.mlp_refine.layers[2].shape = -1,C,Ih,Iw
        self.init_flag = True

    def forward(self, x):
        if not self.init_flag:
            self.fix_configuration(x.shape)
        if self.beta > 0:
            h = x + self.beta * self.cnn_refine(x)
        else:
            h = x
        y_base = self.conv(h)
        if self.alpha == 0:
            return self.act(y_base)
        y = self.mlp_refine(y_base)
        y = y_base + self.alpha * y
        return self.act(y)

    def update(self, eta=0.001):
        if self.beta != 0:
            self.cnn_refine.update(eta=eta)
        self.conv.update(eta=eta)
        if self.alpha != 0:
            self.mlp_refine.update(eta=eta)

class ClassificationHead:
    def __init__(self, classes=10, **kwargs):
        options_for_hidden = {'batchnorm'  : kwargs.pop('batchnorm',  False), 
                              'layernorm'  : kwargs.pop('layernorm',  False),
                              'normaffine' : kwargs.pop('normaffine', False),
                              'optimize'   : kwargs.get('optimize',   'SGD'),
                              'w_decay'    : kwargs.get('w_decay',      0.0),
                              'activate'   : kwargs.pop('activate',  'ReLU'),
                              }

        options_for_output = {'activate'   : kwargs.pop('ol_act', 'Softmax'),
                              'optimize'   : kwargs.pop('optimize',   'SGD'),
                              'w_decay'    : kwargs.pop('w_decay',      0.0),
                              }
        
        self.net = [nn.GlobalAveragePooling(   **options_for_hidden),
                    nn.NeuronLayer(classes,    **options_for_output),
                    ]
        self.loss_function = lf.CrossEntropyError()

    def forward(self, x, t=None, **kwargs):
        kwargs.setdefault('train', True)
        y = self.net[0](x, **kwargs) 
        y = self.net[1](y, train=kwargs.get('train', True))  
        if t is None:
            return y
        l = self.loss_function(y, t)            
        return y, l  

    def update(self, **kwargs):
        self.net[1].update(**kwargs)

class LmHead_bkup:
    """ 言語モデル用のHead """
    # 隠れ状態を語彙サイズのベクトルに変換,unifyに従い最終LN～最終層～損失関数を構築
    def __init__(self, emb_dim, vocab_size, matmul=True, unify=True, rms=False, 
                       tile_size=200, ignore=-1, **kwargs):
        kwargs.setdefault('optimize', 'AdamT')
        if rms:
            self.ln_f = nn.RMSNormalization(**kwargs)
        else:
            self.ln_f = nn.LayerNormalization(**kwargs)
        if unify: # 損失関数までの一体処理
            self.linear_layer = nn.LinearLayerCrossEntropy(
                emb_dim, vocab_size, matmul=matmul, tile_size=tile_size,
                **kwargs)
        else:     # 機能別処理
            self.linear_layer = nn.LinearLayer(
                emb_dim, vocab_size, matmul=matmul, **kwargs)
            self.loss_function = lf.CrossEntropyErrorForLogits(
                ignore=ignore,
                reduction='mean', # 1token 当たりの平均 negative log likelihood
                )
        self.unify = unify

    def forward(self, x, targets=None, **kwargs):
        x = self.ln_f(x, train=kwargs.get('train', False))
        if self.unify:
            y = self.linear_layer(x, targets, **kwargs) # logits.shape=(B,T,vocab_size)
            return y # (max_index, max_logit) if targets is None else (max_index, loss) 
        logits = self.linear_layer(x, **kwargs) # logits.shape=(B,T,vocab_size)
        if targets is None:
            return logits
        loss = self.loss_function(logits, targets)
        return logits, loss
        
    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def backward(self, gy=None, flush=True):
        if self.unify:
            gx = self.linear_layer.backward(flush=flush)
        else:
            if gy is None: # gyが指定されない場合は損失関数から得る
                gy = self.loss_function.backward()
            gx = self.linear_layer.backward(gy, flush=flush)
        gx = self.ln_f.backward(gx, flush=flush)
        return gx     

    def update(self, **kwargs):
        self.ln_f.update(**kwargs)
        self.linear_layer.update(**kwargs)

    def accommodate(self):
        self.linear_layer.accommodate()



class LmHead:
    """ 言語モデル用のHead（学習時のインターフェースを統一） """
    def __init__(self, emb_dim, vocab_size, matmul=True, unify=False, rms=False,
                       ignore=-1, **kwargs):
        kwargs.setdefault('optimize', 'AdamT')
        tile_size = kwargs.pop('tile_size', 1000 if vocab_size > 1000 else None)
        if rms:
            self.ln_f = nn.RMSNormalization(**kwargs)
        else:
            self.ln_f = nn.LayerNormalization(**kwargs)
        if unify: # 損失関数までの一体処理
            self.linear_layer = nn.LinearLayerCrossEntropy(
                emb_dim, vocab_size, matmul=matmul, tile_size=tile_size,
                **kwargs)
        else:     # 機能別処理
            self.linear_layer = nn.LinearLayer(
                emb_dim, vocab_size, matmul=matmul, **kwargs)
            self.loss_function = lf.CrossEntropyErrorForLogits(
                ignore=ignore,
                reduction='mean', # 1token 当たりの平均 negative log likelihood
                )
            self.softmax = A.Softmax()
        self.unify = unify

    def forward(self, x, targets=None, **kwargs):
        if not self.unify and targets is None and kwargs.get('q') is not None:
            raise NotImplementedError('Knowledge distillation requires unify=True.')
        x = self.ln_f(x, train=kwargs.get('train', False))
        if self.unify:
            return self.linear_layer(x, targets, **kwargs)
        logits = self.linear_layer(x, **kwargs)
        if targets is None:
            return logits
        loss = self.loss_function(logits, targets)
        return logits, loss

    def predict(self, x, stochastic=False, beta=2, skip_ids=None,
                top_k=None, top_p=None, **kwargs):
        x = self.ln_f(x, train=False)
        if self.unify:
            max_index, _ = self.linear_layer(x, **kwargs)
            return max_index
        logits = self.linear_layer(x, **kwargs)
        probs = self.softmax(logits).reshape(-1)
        if skip_ids is not None:
            probs[skip_ids] = 0
            probs /= probs.sum()
        return cf.select_category(probs, stochastic, beta,  top_k=top_k, top_p=top_p)
    
    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def backward(self, gy=None, flush=True):
        if self.unify:
            if gy is not None: # uniyの場合には勾配の入り口が無い
                raise ValueError('LmHeadWithLoss derives gradients from its loss.')
            gx = self.linear_layer.backward(flush=flush)
        else:
            if gy is None:
                gy = self.loss_function.backward()
            gx = self.linear_layer.backward(gy, flush=flush)
        gx = self.ln_f.backward(gx, flush=flush)
        return gx

    def update(self, **kwargs):
        self.ln_f.update(**kwargs)
        self.linear_layer.update(**kwargs)

    def accommodate(self):
        self.linear_layer.accommodate()

    def select_next(self, y, stochastic=False, beta=2, skip_ids=None):
        """ 生成時の従来のトークン選択。生成インターフェースの統合は別途。 """
        if self.unify:
            max_index, _ = y
            return max_index[:, -1]
        logits = y
        probs = self.softmax(logits[:, -1, :]).reshape(-1)
        if skip_ids is not None:
            probs[skip_ids] = 0
            probs /= probs.sum()
        return cf.select_category(probs, stochastic, beta)


class TransformerBlock_bkup: # 使わなくなった20260616AI
    """ Transformer block: communication followed by computation """

    def __init__(self, emb_dim=64, n_head=4, block_size=500, rms=False,
                  causality=None, activate='Mish', **kwargs):
        # emb_dim: embedding dimension, n_head: the number of heads we'd like
        self.sa = nn.MultiHeadSelfAttention(
            emb_dim, emb_dim//n_head, n_head, causality=causality, **kwargs) # entropy制御はkwargsで指定
        #self.ffwd = FeedForward(emb_dim, n_head, **kwargs)
        #self.ln1 = nn.Normalization(axis=-1, mask_enable=True) # layer normalization
        #self.ln2 = nn.Normalization(axis=-1, mask_enable=True) # layer normalization
        self.ffwd = nn.Sequential(
            nn.NeuronLayer(emb_dim, emb_dim*n_head, matmul=True, activate=activate, **kwargs),
            nn.NeuronLayer(emb_dim*n_head, emb_dim, matmul=True, dropout=True, **kwargs),
            )
        if rms:
            self.ln1 = nn.RMSNormalization(**kwargs)
            self.ln2 = nn.RMSNormalization(**kwargs)
        else:    
            self.ln1 = nn.LayerNormalization(**kwargs) # 20250515AI
            self.ln2 = nn.LayerNormalization(**kwargs) # 20250515AI
            
    def forward(self, x, mask=None, dropout=0.0):
        z = self.ln1.forward(x)
        z = self.sa.forward(z, mask=mask, dropout=dropout)
        #z += x # 自動微分で問題 20250528AI
        z = z + x
        y = self.ln2.forward(z)
        y = self.ffwd.forward(y, dropout=dropout)
        #y += z # 自動微分で問題 20250528AI
        y = y + z
        self.y = y
        return y

    def backward(self, gy=None, flush=True):
        if gy is None:
            gy = np.ones_like(self.y)
        gz = self.ffwd.backward(gy, flush=flush)
        gz = self.ln2.backward(gz, flush=flush)
        gz += gy
        gx = self.sa.backward(gz, flush=flush)
        gx = self.ln1.backward(gx, flush=flush)
        gx += gz
        return gx

    def update(self, **kwargs):
        self.sa.update(**kwargs)
        self.ffwd.update(**kwargs)
        self.ln1.update(**kwargs)
        self.ln2.update(**kwargs)




