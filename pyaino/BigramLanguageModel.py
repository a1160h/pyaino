# BigramLanguageModel
# 20261217 A.Inoue

from pyaino.Config import *
#set_np('numpy'); np=Config.np
from pyaino import Neuron as nn
from pyaino import stems_blocks_heads as sbh
from pyaino import common_function as cf
import copy
import matplotlib.pyplot as plt

class ModelBase:
    """ 共通ベース """
    def __init__(self, vocab_size=10000, block_size=500, emb_dim=64, n_layer=4, n_head=4,
                 **kwargs):
        self.emb_dim = emb_dim
        stem_type = kwargs.pop('stem',  None)
        self.ffwd = kwargs.get('ffwd', 'ffn')
        self.tied = kwargs.pop('tie_weights', False)
        positional_embedding = kwargs.pop('positional_embedding', True)
        self.sliding_window  = kwargs.pop('sliding_window',       True)
        self.cache_available = bool(kwargs.get('kv_cache', False))
        kwargs.setdefault('optimize', 'AdamT')
        kwargs.setdefault('w_decay',    0.001)
        self.kwargs = kwargs

        # -- Embedding -------------------------------------------------
        if positional_embedding: # RoPEとは排他
            self.embed = nn.PositionalEmbedding(
                          vocab_size, block_size, emb_dim, **kwargs)
        else:
            self.embed = nn.Embedding(vocab_size, emb_dim, **kwargs)

        # -- Stem ------------------------------------------------------
        self.stem = sbh.Stem(stem_type, emb_dim, **kwargs) if stem_type else None

        # -- Transformer blocks ----------------------------------------
        self.blocks = nn.Sequential(
            *[sbh.TransformerBlock(emb_dim, n_head, causality='tri', **kwargs)
              for _ in range(n_layer)]
            )

        # -- Lm Head ---------------------------------------------------
        head_kwargs = dict(kwargs, bias=False, scale=False) if self.tied else kwargs
        self.lm_head = sbh.LmHead(emb_dim, vocab_size, **head_kwargs)

        # -- others ---------------------------------------------------
        self.block_size = block_size
        self.vocab_size = vocab_size
        self.memory = None

    @property
    def token_embed(self): # 常にtoken_embeddingにアクセス
        if isinstance(self.embed, nn.PositionalEmbedding):
            return self.embed.token_embedding
        return self.embed

    def forward(self, idx, targets=None, **kwargs):
        z = self.embed.forward(idx, offset=0)
        if self.stem is not None:
            z = self.stem.forward(z, **kwargs) + z
        z = self.blocks.forward(z, offset=0, **kwargs)
        if self.tied:
            self.tie_weights()
        y = self.lm_head(z, targets, **kwargs) # 学習時は(prediction, loss)
        return y

    def backward(self, gy=None, flush=True):
        gx = self.lm_head.backward(gy, flush=flush)
        gx = self.blocks.backward(gx, flush=flush)
        if self.stem is not None:
            gx = self.stem.backward(gx, flush=flush) + gx
        self.embed.backward(gx, flush=flush)
       
    def tie_weights(self):
        w = self.token_embed.parameters.w
        self.lm_head.linear_layer.parameters.w = w.T

    def merge_tied_gradient(self):
        head = self.lm_head.linear_layer
        self.token_embed.parameters.grad_w += head.parameters.grad_w.T
    
    def update(self, **kwargs):
        if self.tied:
            self.merge_tied_gradient()
        self.embed.update(**kwargs)
        if self.stem is not None:
            self.stem.update(**kwargs)
        self.blocks.update(**kwargs)
        if self.tied:
            self.lm_head.ln_f.update(**kwargs)
        else:
            self.lm_head.update(**kwargs)

    def reset_memory(self):
        self.memory = None

    def accommodate(self):
        """モデルのEmbeddingと出力層を現在の語彙数へ拡張する。"""
        self.embed.accommodate()
        if self.tied:
            self.lm_head.linear_layer.config = self.token_embed.config[::-1]
            self.tie_weights()
        else:
            self.lm_head.accommodate()
        self.vocab_size = self.token_embed.config[0]

    def reset_cache(self):
        if self.stem is not None:
            self.stem.reset_cache()
        for bl in self.blocks.layers:
            bl.reset_cache()

    def get_cache_length(self):
        if not self.blocks.layers:
            return 0
        return self.blocks.layers[0].get_cache_length()

    def predict(self, idx, stochastic=False, beta=2, skip_ids=None,
                top_k=None, top_p=None, offset=0, **kwargs):
        """ トークン列から次の1トークンを予測 """
        z = self.embed.forward(idx, offset=offset)
        if self.stem is not None:
            z = self.stem.forward(z, **kwargs) + z
        z = self.blocks.forward(z, offset=offset, use_regularizer=False, **kwargs)
        if self.tied:
            self.tie_weights()
        next_idx = self.lm_head.predict(z[:, -1:, :],
                       stochastic, beta, skip_ids, top_k=top_k, top_p=top_p)
        return next_idx.reshape(-1)

    def generate(self, seed, max_tokens=1000,
                 stochastic=False, beta=2, skip_ids=None, end_ids=None,
                 memory_size=None, flush=True, use_cache=None,
                 top_k=None, top_p=None):
        """
        seedに続くトークンを生成し、seedを含む系列を返す。
        sliding_window=Trueでは各予測の前にmemoryを末尾memory_size個に絞る。
        positionは生成開始時の履歴先頭を0とした現在のmemory先頭位置。
        offsetは同じ基準で表した今回の入力の先頭位置。
        
        """
        if not isinstance(seed, np.ndarray):
            seed = np.array(seed)
        if memory_size is None:
            memory_size = self.block_size
        if flush:
            self.reset_memory()
        if self.memory is None:
            self.memory = seed.copy()
        else:    
            self.memory = np.concatenate((self.memory, seed))

        gen_data = seed.copy()
        position = 0                                    # 先頭の位置 

        cache_active = use_cache and self.cache_available
        if self.cache_available:
            self.reset_cache()

        for i in range(max_tokens - len(seed)):
            if self.sliding_window and len(self.memory) > memory_size: # 窓の移動　
                position += (len(self.memory) - memory_size) # 初回以外は+1
                self.memory = self.memory[-memory_size:] # 窓の大きさ一定

            # position は memory の先頭位置。offset は今回入力する系列の先頭位置。
            # Attention内部の因果マスクには、別途 Tk - Tq が使われる。
            if cache_active and i > 0:
                idx = self.memory[-1:].reshape(1, -1)    # 末尾の一つ
                offset = position + len(self.memory) - 1 # 末尾の位置
            else:
                idx = self.memory.reshape(1, -1)         # 先頭から末尾まで
                offset = position                        # 先頭の位置

            next_idx = self.predict(idx, stochastic, beta, skip_ids,
                                    top_k=top_k, top_p=top_p,
                                    use_cache=cache_active, offset=offset)
            gen_data    = np.concatenate((gen_data,    next_idx)) 
            self.memory = np.concatenate((self.memory, next_idx))
            # next_idxは1要素配列 end_idが出現したら打切り
            if end_ids is not None and next_idx[0] in end_ids:
                break

        if self.cache_available:
            self.reset_cache()

        return gen_data
  
    def get_sa_records(self, flatten=True):
        layer_records = []
        for bl in self.blocks.layers:
            regularizer = bl.sa.attention.regularizer
            if regularizer is not None:
                layer_records.append(regularizer.get_records())

        if not layer_records:
            return []

        n_record = max(len(records) for records in layer_records)
        sa_records = []

        for i in range(n_record):
            records = []

            for layer_record in layer_records:
                if i >= len(layer_record) or len(layer_record[i]) == 0:
                    continue

                record = np.array(layer_record[i])
                if flatten:
                    record = record.reshape(record.shape[0], -1)
                records.append(record)

            if not records:
                sa_records.append(None)
            elif flatten:
                sa_records.append(np.concatenate(records, axis=1))
            else:
                sa_records.append(np.array(records))

        return sa_records

class BigramLanguageModel(ModelBase):
    """ GPT：基本の構成（Embedding → Blocks → lm_head） """
    pass

class BigramLanguageModel2(ModelBase):
    """ GPT2：Embedding と最初の Block の間に LayerNorm + 2層FFN を挿入 """
    def __init__(self, *args, **kwargs):
        kwargs.setdefault('stem', 'NormFFN')
        super().__init__(*args, **kwargs)

class BigramLanguageModel2a(ModelBase):
    """ GPT2：Embedding と最初の Block の間に LayerNorm + 2層FFN を挿入 """
    def __init__(self, *args, **kwargs):
        kwargs.setdefault('stem', 'NormCCFF')
        super().__init__(*args, **kwargs)

class BigramLanguageModel3(BigramLanguageModel2):
    """ GPT3：Embedding と最初の Block の間に LayerNorm + 単層LinearLayer を挿入 """
    def __init__(self, *args, **kwargs):
        kwargs.setdefault('stem', 'NormLinear')
        super().__init__(*args, **kwargs)
   
class BigramLanguageModel4(BigramLanguageModel2):
    """ GPT4：Embedding と最初の Block の間に 簡易LN + 単層LinearLayer を挿入 """
    def __init__(self, *args, **kwargs):
        kwargs.setdefault('stem', 'SimpleNormLinear')
        super().__init__(*args, **kwargs)

class BigramLanguageModel5(ModelBase):
    """ GPT5：Embedding と最初の Block の間に単層LinearLayer を挿入 """
    def __init__(self, *args, **kwargs):
        kwargs.setdefault('stem', 'Linear')
        super().__init__(*args, **kwargs)

class QwenModel(ModelBase):
    """Qwen3構成。"""
    def __init__(self, *args, **kwargs):
        model_settings = dict(
            vocab_size=151936, block_size=40960, emb_dim=1024,
            n_layer=28, n_head=(16, 8), head_dim=128,
            intermediate=3072, unify=True,
            ffwd='swiglu', activate=None,
            rms=True, scale_and_bias='scale', eps=1e-6,
            positional_embedding=False, rope=True,
            rope_mode='half', rope_base=1e6,
            qk_norm=True, qk_norm_eps=1e-6,
            io_bias=(False, False), bias=False, scale=False,
            kv_cache=True, sliding_window=False, tie_weights=True,
        )

        # 位置引数もmodel_settingsに組み込む
        names = ('vocab_size', 'block_size', 'emb_dim', 'n_layer', 'n_head',
                 'unify', 'ffwd', 'intermediate')

        model_settings.update(zip(names, args))
        model_settings.update(kwargs)

        super().__init__(**model_settings)
        

def graph_plus(error_record=None, entropy_record=None, kldjsd_record=None,
               entropy_offset=0, kldjsd_offset=0, ncols=4, ylim=None, kldjsd='kld'):
    xmin = 0; xmax = None
    if error_record is not None:
        plt.plot(np.array(error_record).tolist(), label='error')
        xmax = len(error_record)

    if entropy_record is not None:
        entropy_recordn = np.array(entropy_record) + entropy_offset
        if xmax is None:
            xmax = len(entropy_record)
        if entropy_offset!=0:
            plt.hlines(entropy_offset, xmin, xmax, color='gray', label='entropy_offset')

        plt.plot(entropy_recordn.tolist(), label='entropy')

        if kldjsd_record is None: # entropy飲みの場合だけ表示
            entropy_std = np.std(entropy_recordn, axis=-1) + entropy_offset
            entropy_range = np.max(entropy_recordn, axis=-1) \
                          - np.min(entropy_recordn, axis=-1) \
                          + entropy_offset
            plt.plot(entropy_std.tolist(), label='std')
            plt.plot(entropy_range.tolist(), label='range')
    
    if kldjsd_record is not None:
        kldjsd_recordn = np.array(kldjsd_record) + kldjsd_offset
        if kldjsd == 'kld':
            labelo = 'kld_offset'
            label  = 'KLD'
        else:
            labelo = 'jsd_offset'
            label = 'JSD'
         
        if xmax is None:
            xmax = len(kldjsd_record)
        if kldjsd_offset!=0:
            plt.hlines(kldjsd_offset, xmin, xmax, color='gray', label=labelo)
        plt.plot(kldjsd_recordn.tolist(), label=label, linestyle='--')

    #plt.legend(bbox_to_anchor=(0, -0.1), loc='upper left', borderaxespad=0)
    if ylim is not None:
        plt.ylim(ylim)
    plt.legend(ncols=ncols)
    plt.show()

    
if __name__=='__main__':
    # -- 諸設定 --
    block_size = 7   
    emb_dim = 8
    n_head  = 4         
    n_layer = 1        
    epoch = 301

    # -- 訓練用データ --
    data = list(range(101))
    vocab_size=len(data)

    # -- 時系列に並んだデータ=>入力、その次の１つのデータ=>正解値 --
    input_data, correct_data = cf.arrange_time_data(data, block_size, step=1)
    x = np.array(input_data)
    t = np.array(correct_data)

    # -- 各層の初期化 --
    model = BigramLanguageModel2(vocab_size, block_size, emb_dim, n_layer, n_head,
                                 unify=True,
                                 #ffwd='ccff', 
                                 rms=True,
                                 tie_weights=True,
                                 optimize='AdamT',
                                 regularizer='AttentionRegularizer()',
                                 positional_embedding=False,
                                 rope=True,
                                 w_decay=0.001,
                                 kv_cache=True, 
                                 )
    cf.get_obj_info(model)

    error_record = []
    print('学習を開始')
    for i in range(epoch):
        #print(x.shape, t.shape)
        y, l = model.forward(x, t)
        
        model.backward()
        model.update(eta=0.01)#, g_clip=0.5)
       
        error_record.append(float(l))
        print('Epoch: {:3d} | Error {:9.6f}'.format(i, float(l)))
        if i % 20 == 0:
            #created_data = model.generate(np.arange(10), 20)
            created_data = model.generate(list(range(10)), 20)
            print(created_data.tolist())
            
    sa_records = model.get_sa_records()
    entropy_record = sa_records[0] if len(sa_records) > 0 else None
    if entropy_record is not None:
        cf.graph(entropy_record.tolist())
    cf.graph(error_record)
    error_record = np.array(error_record)
    if entropy_record is not None:
        record = np.concatenate([error_record.reshape(-1,1), entropy_record], axis=1)
        cf.graph(record.tolist())
    print('結果を確認')
    created_data = model.generate(np.arange(10), 101)
    print(created_data.tolist())
    print('Is all correct =', (created_data==np.array(data)).all())

    #cf.get_param_info(model, 'model')
    params = cf.export_parameters(model)
    #print(params.keys())
    entropies = {}
    for k in params.keys():
        if params[k] is not None:
            entropies[k] = cf.get_entropy(params[k])
            print(k, 'entropy =', entropies[k])
        
