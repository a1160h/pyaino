# pyaino nucleus の仕組みと使い方

自動微分の設計・機能仕様・実装解説　｜　2026年12月27日

## はじめに　pyaino の設計思想と nucleus の役割

### 演算部品を組み合わせてモデルを作る

**pyaino は、ニューラルネットワークの主要な演算部品を提供者が用意し、利用者がそれらを自由に組み合わせてモデルを作れるようにすることを目指している。**

例えば、言語モデルを作るとき、入力した単語をどのようにベクトルで表すか、文中の単語どうしの関係をどの層で捉えるか、どの情報を次の層へ渡すかは、モデルを作る人が考えたいことである。pyaino では、こうした試みのために、埋め込みを行う `Embedding` や、系列内の関係を捉える `MultiHeadSelfAttention` などの部品を用意している。

利用者は、普通の Python 関数の中で、ある部品の出力を次の部品に渡す。途中で処理を分けてもよいし、二つの経路を後で合流させてもよい。自動微分を使えば、こうして順伝播の組み合わせを変えるたびに、モデル全体の逆伝播を書き直す必要はない。

### 一つの部品でどこまで引き受けるか

乗算も、多数の演算から成る自己注意機構も、モデルを組み立てる側から見れば、一つの演算部品になり得る。**どこまでを一つの部品にまとめるかは、提供者が決められる。**

提供者は、部品の入力から出力を求める方法と、出力に届いた勾配から入力の勾配を求める方法を対にして用意する。その際には、数値的に安定した計算式を選び、計算にかかる時間や、逆伝播まで値を保存するためのメモリも考慮する。一度その工夫を部品に組み込めば、同じ部品を使うさまざまなモデルで活かせる。pyaino が主要な演算部品を提供側で用意し、充実させていくのは、このためである。

### 二通りの実行方法と nucleus の役割

**nucleus は、個々の演算部品に、順伝播と逆伝播を実行する共通の仕組みを提供する。** その仕組みを担うのが `nucleus.Function` である。部品を組み合わせたときに、誰が部品間の勾配を受け渡すかによって、二通りの使い方がある。

#### define and run での役割

呼び出し元は、順伝播で各部品の `forward()` を呼び、逆伝播でどの部品の `backward()` にどの勾配を渡すかを記述する。同じ変数を複数の経路で使ったときは、各経路から返ってきた勾配を呼び出し元で足し合わせる。

このときも **nucleus は、一つの部品の順伝播と逆伝播を結び付ける仕事をしている。** 例えば、グラフを作らずに `y = f.forward(x)` を実行し、次に `gx = f.backward()` と呼ぶ場合を考えよう。

1. `Function.forward()` は入力を整えて部品の `__forward__()` を呼び、出力の形状を記録して結果を返す。逆伝播の計算に必要な値は、部品自身が保存しておく。
2. `Function.backward()` は、先ほど記録した出力の形状を使って、各要素が 1 の既定勾配を用意する。呼び出し元が勾配を指定した場合は、個数を確認し、必要に応じて形状を合わせる。
3. `Function.backward()` は、こうして用意した勾配を部品の `__backward__()` に渡し、そこで求めた入力勾配を呼び出し元に返す。

この一連の処理には、モデル全体の計算グラフを必要としない。部品の提供者は個々の計算式に集中でき、呼び出し元はどの部品にも共通の手順で順伝播と逆伝播を指示できる。

#### define by run での役割

**個々の部品が持つ逆伝播を、実際に組み立てたモデル全体の逆伝播につなげる。** これが define by run で nucleus がさらに引き受ける仕事である。

順伝播では、`Function` が用意した入出力を `ComputationGraph` が演算部品につなぐ。利用者が出力変数から `backtrace()` を始めると、`ComputationGraph` は記録したつながりを逆に辿り、各部品の `backward()` を呼び、返された入力勾配を変数に登録する。同じ変数に複数の経路から勾配が届けば、今回の走査の中で合算する。

#### 外側と内側で二つの方法を組み合わせる

モデル全体をどちらか一方の方法に統一する必要はない。ある演算部品に着目すると、その部品を使う側を「外側」、部品を構成する演算を実行する側を「内側」として、次の二通りの使い方を考える。

| 外側 | 内側 | 逆伝播の流れ |
|---|---|---|
| define by run | define and run | 外側のグラフ走査が部品の `backward()` を呼び、部品自身が内部の各演算の `backward()` を順に呼ぶ。 |
| define and run | define by run | 外側が `CompositFunction` の `backward()` を明示的に呼び、そこから内部の出力変数を起点に `backtrace()` を実行する。 |

例えば、モデル全体では損失から自動的にグラフを辿り、ある部品の内部では提供者が計算の順序や勾配の合算方法を細かく指定したい場合がある。これが一つ目の組み合わせである。

逆に、各部品の逆伝播を明示的に呼ぶ既存のモデルに、利用者が順伝播だけを記述した関数を組み込みたい場合がある。**この「外側が define and run、内側が define by run」という使い方のために、pyaino は `CompositFunction` を用意している。** 外側はほかの部品と同じように入力勾配を受け取れる。利用者は内部の逆伝播を書かずに済む。第10章で具体例を示す。

この二つの使い方を重ねることもできる。例えば、外側の自動微分で呼ばれた部品が、内部で `CompositFunction.backward()` を明示的に呼ぶ場合である。外側の走査を保ったまま、`CompositFunction` が専用の `ComputationGraph` で内側を辿る。第10章では、この三段の組み合わせと適用条件を具体例で説明する。

### nucleus を構成する四つのクラス

**変数は値と勾配を持つ。関数は入出力を含めて演算を実行する。計算グラフをつなぎ、辿るのは ComputationGraph の仕事である。** この三つの役割を、次の四つのクラスが担う。

- `HDArray` は変数を表す。自分の値、勾配、自分を生成した関数を保持する。
- `Function` は演算部品の基底クラスである。入力を受け取って出力を返し、逆方向には出力の勾配を受け取って入力の勾配を返す。
- `HDFunction` は `Function` を継承する。逆伝播で行う演算も微分の対象にできるよう、式に使う変数とのつながりを保つ。
- `ComputationGraph` は順伝播で変数と関数をつなぐ。逆伝播では出力変数から接続を辿り、各関数に勾配を渡して結果を入力変数に登録する。高階微分では勾配を求めた演算もつなぐ。

たとえば `y = x * x + x` と書いて `y.backtrace()` を実行すると、`x.grad` に微分値が入る。式には `x` が三度出てくる。三つの寄与を足すのは誰か。もう一度 `y.backtrace()` を実行しても、なぜ答えは倍にならないのか。本書では、この式を実際に動かし、変数、関数、グラフの三者がどの時点で何をするかを順に追う。

第1章で式を動かし、第2章で計算グラフの実体を確かめる。第3章では同じ式のどこまでを一つの部品にするかを変え、内部のグラフ処理を省く方法を示す。第8章では、一回目の逆伝播で求めた勾配が次の微分の起点になる仕組みを扱う。実装と照合する際は [nucleus.py](../pyaino/nucleus.py) と [test_nucleus.py](../pyaino/test/test_nucleus.py) を参照されたい。

## 目次

1. [一つの式を動かす](#s1)
2. [四つのクラスと計算グラフの実体](#s2)
3. [二通りの逆伝播と演算部品の書き方](#s3)
4. [HDArray と配列の扱い](#s4)
5. [順伝播とグラフの接続](#s5)
6. [逆伝播の手順と勾配の登録](#s6)
7. [分岐・合流・複数出力](#s7)
8. [高階微分のための計算グラフ](#s8)
9. [参照とメモリの管理](#s9)
10. [通常の関数による組み合わせと CompositFunction](#s10)
11. [演算子の切り替え・設定・補助機能](#s11)
12. [試験と動作の切り分け](#s12)

<a name="s1"></a>

## 1　一つの式を動かす

### 1.1　最初のプログラム

リポジトリを取得し、NumPy を利用できる Python 環境で、`pyaino/` ディレクトリと `README.md` が並ぶリポジトリのルートから実行する。例をファイルに保存する場合も、このディレクトリに置くと同じ版を読み込める。pyaino を導入済みなら、その環境でも実行できる。

ユーザープログラムの冒頭では、基本的に `from pyaino.Config import *` の一行だけでよい。これで `np`、`Config`、`set_derivative` などが使える。`np` は pyaino が選択した NumPy または CuPy を指す。

実行例はそれぞれ新しい Python プロセスで試す。微分モードや演算子の設定が次の例に引き継がれるのを防ぐためである。自分で演算部品を定義するときは、`from pyaino import nucleus` でモジュールを読み込み、基底クラスをモジュール名付きで書く。表示や比較のために、一要素の配列から `.item()` で数値を取り出す。

```python
from pyaino.Config import *

set_derivative(True)

x = np.hdarray([2.0], dtype=Config.dtype)
u = x * x
y = u + x
print(u.item(), y.item())                 # 4.0 6.0

for _ in range(2):
    y.backtrace()
    print(y.grad.item(), u.grad.item(), x.grad.item())  # 1.0 1.0 5.0
    assert x.grad.item() == 5
```

`set_derivative(True)` で通常微分を有効にすると、`np.hdarray` で `HDArray` を作れるようになる。`x` を最初から `HDArray` にしておくと、演算子が pyaino の演算部品を呼び、逆伝播が終わったときに同じ `x` から勾配を読める。`u` は説明のために名前を付けた中間変数である。

### 1.2　数値で追う

順伝播は入力から出力へ値を求める。`x = 2` なら `u = 4`、`y = 6` となる。逆伝播は、各変数をわずかに変えたときの出力の変化率を、出力側から順に求める。ここでは `gx` を ∂y/∂x、`gu` を ∂y/∂u と書く代わりに使う。

| 逆伝播の段階 | 受け取る勾配 | 返す勾配 | 登録後の値 |
|---|---|---|---|
| 起点 y | 省略 | 自分自身による微分は 1 | y.grad = 1 |
| 加算 u + x | gy = 1 | gu = 1、gx = 1 | u.grad = 1、x.grad = 1 |
| 乗算 x × x | gu = 1 | 左の入力へ 2、右の入力へ 2 | x.grad = 1 + 2 + 2 = 5 |

乗算は二つの入力それぞれに対する勾配を返す。左右が同一の変数かどうかは乗算の式を変えない。グラフが入力の順に返り値を受け取り、同じ `x` への寄与を加算する。解析的にも dy/dx = 2x + 1 なので、x = 2 で 5 となる。

2回目は新しい走査である。最初に加算から届いた 1 が以前の 5 を上書きする。その後で同じ走査内の 2 と 2 が加わる。すべての変数の `grad` をあらかじめ消して回る必要はない。

### 1.3　同じ式を define and run で計算する

今度は乗算と加算の部品を自分で呼び出す。前節の三つの寄与をどこで足しているかに注目してほしい。

```python
from pyaino.Config import *

from pyaino import Functions

mul = Functions.Mul()
add = Functions.Add()
x = np.array([2.0], dtype=Config.dtype)

u = mul.forward(x, x)
y = add.forward(u, x)

gu, gx_direct = add.backward()
gx_left, gx_right = mul.backward(gu)
gx = gx_direct + gx_left + gx_right

print(y.item(), gx.item())  # 6.0 5.0
assert y.item() == 6 and gx.item() == 5
```

`add.backward()` に引数がなくても、`nucleus.Function` が加算の出力と同じ形状の既定勾配を用意する。加算から返った `gu` を乗算に渡し、最後に三つの寄与を足すのは、この例では呼び出し元である。勾配は変数 `gx` に得られる。

1.1節では、加算の逆伝播から三つの寄与の合算までの処理を `y.backtrace()` から始まるグラフ走査が引き受け、結果を `x.grad` に登録した。乗算と加算がそれぞれ計算する勾配は、どちらの例でも同じである。

<a name="s2"></a>

## 2　四つのクラスと計算グラフの実体

### 2.1　設計の原則

1. **自動微分の機構は nucleus の中で完結させる。** 個別の演算部品は順伝播の式と、その演算に対する逆伝播の式を持つ。接続、走査、勾配の書き込みを部品ごとに実装しない。
2. **高階微分に固有のコストは高階微分の中に閉じ込める。** 一回微分では逆伝播の数値が得られればよい。さらに微分するときには、その数値がどの演算から生じたかも残す。
3. **共通な処理は共通化し、異なる処理は分ける。** `Function` と `HDFunction` は呼び出し手順を共有する。派生クラスに渡す配列と演算子の扱いは実行目的に合わせて変える。

「基底クラス・派生クラス」は継承関係、「呼び出し元・呼び出し先」は実行時の関係、「生成元の関数・出力変数」はグラフ上の関係を指す。ある関数の中で別の関数を呼んでも、両方が同じグラフのノードになるとは限らない。

### 2.2　四つのクラスの定義と、各インスタンスに残る情報

`class HDArray(np.ndarray)` の `np` は、実行環境に応じて選んだ NumPy または CuPy である。配列そのものに勾配や生成元を記録するので、次の関数に出力変数を渡すだけで、その変数をどこから受け取ったかも伝わる。

`class Function` が定めるのは、一つの演算を実行する手順である。個々の派生クラスは `__forward__()` と `__backward__()` に計算式を書く。`class HDFunction(Function)` はこの手順を継承する。基底クラスは実行する部品が `HDFunction` かどうかによって、派生クラスに渡す配列と演算子の扱いを選ぶ。高階微分に対応する部品では、逆伝播の式にも微分可能な演算を使う。

`class ComputationGraph` の静的メソッドはどの部品にも共通の規則で接続を作る。インスタンスメソッドは、ある変数を起点にどこまで辿り、どこに勾配が届いたかを管理する。

| 主体 | 保持するもの | 仕事 |
|---|---|---|
| `HDArray` | 配列の値、`creator`、`generation`、`grad`、`name` | 変数の状態を保持し、逆伝播の起点になる |
| `Function` | 自分の入出力、形状、世代、個別の演算が必要とする値 | 順伝播と逆伝播を実行し、グラフに接続できる形に入出力を整える |
| `HDFunction` | `Function` と共通の情報、逆伝播の式で使う入力や出力への参照 | 勾配を求める式に元の変数を使い、その依存関係を次の微分に引き継ぐ |
| `ComputationGraph` | `current_func`、`seen_var`、`seen_func` | 関数と変数をつなぎ、走査順を決め、勾配を取り出し、登録する |

**計算グラフの接続規則は共通であり、走査状態はインスタンスごとに独立している。**

接続は変数と関数に記録される。どの関数を辿るかは、起点の変数から決まる。一方、今どの関数を処理しているか、どの変数に勾配が届いたかは、一回の走査に固有の情報である。

| 処理 | 呼び出し先 | 記録する場所 |
|---|---|---|
| すべての部品に共通する接続 | 静的メソッド `ComputationGraph.build_graph(f, inputs, outputs)` | 関数と出力変数の属性 |
| 勾配を求めた演算の接続 | 静的メソッド `ComputationGraph.build_grad_graph(x, gx)` | `x.grad` の世代・生成元と、生成元の出力への弱参照 |
| `HDArray.backtrace()` や `nucleus.gradient()` からの走査 | モジュールに一つ用意した `nucleus.computation_graph` | このインスタンスの `current_func`、`seen_var`、`seen_func` |
| `CompositFunction.backward()` からの内部走査 | 各 `CompositFunction` が持つ `self.graph` | そのインスタンス固有の同じ三属性 |

勾配の値を保持するのは、どの走査でも変数の `grad` である。次の図は第1章の式について、関数と変数のつながりを示す。

```mermaid
flowchart LR
    X(("x = 2<br/>世代 0")) -->|入力 0| M["Mul<br/>世代 0"]
    X -->|入力 1| M
    M --> U(("u = 4<br/>世代 1"))
    U --> A["Add<br/>世代 1"]
    X --> A
    A --> Y(("y = 6<br/>世代 2"))
```

矢印は順伝播の値の流れを表す。逆に辿るとき、`y.creator` から加算へ、加算の `inputs` から `u` と `x` へ、`u.creator` から乗算へ進む。乗算の `inputs` には同じ `x` が二度入る。入力を集合にして重複を除くと、一方の寄与が失われる。

<a name="s3"></a>

## 3　二通りの逆伝播と演算部品の書き方

### 3.1　普通の Python 関数で二乗を定義する

提供された演算部品を組み合わせて使うときは、普通の Python 関数に計算の手順を書けばよい。たとえば、二乗を求める関数の定義は次の二行で済む。

```python
from pyaino.Config import *

def square(x):
    return x * x

a = np.array([2.0], dtype=Config.dtype)
assert square(a).item() == 4

set_derivative(True)
x = np.hdarray(a)
y = square(x)
y.backtrace()
assert x.grad.item() == 4
for creator in y.creator:
    print(type(creator).__name__)  # Mul
```

最初に `square(a)` で通常の配列を二乗する。次に自動微分を有効にし、同じ関数に `HDArray` の `x` を渡す。どちらも実行する式は `x * x` である。

自動微分が有効なとき、`HDArray` 同士の `*` は pyaino の乗算 `Mul` を呼ぶ。実際に `y.creator` を調べると、生成元として `Mul` が登録されている。`y.backtrace()` はこの乗算の逆伝播を使う。利用者は `square()` の微分式を書く必要がない。

複数の演算部品を組み合わせてモデルを作るときも同じである。**関数の中で実行した演算部品が計算グラフを構成する。** 自動微分のために、その関数をクラスにする必要はない。

モデルの設定や学習パラメータを保持したいときは、通常のクラスを使って計算を `forward()` にまとめてもよい。先ほどの二乗を `Square.forward()` に移しても、式が同じ `x * x` なら、出力の生成元は引き続き `Mul` である。

### 3.2　演算部品を提供する側と、組み合わせて使う側

3.1節で利用者が二乗の逆伝播を書かずに済んだのは、乗算の提供者が、二つの入力それぞれに返す勾配をあらかじめ定義していたからである。pyaino では、この分担をモデル全体に広げて考える。

| 担い手 | 引き受けること | 二乗の例 |
|---|---|---|
| 演算部品を組み合わせて使う側 | どの部品をどうつなぐかを決め、普通の Python 関数などに順伝播を書く | 同じ `x` を乗算の両方の入力に渡す |
| 演算部品を提供する側 | 一つの部品の順伝播と局所的な逆伝播を定義し、必要な値を保存する | `Mul` が左右の入力に対する勾配をそれぞれ返す |
| nucleus（この例では define by run） | 各部品の順伝播・逆伝播を実行し、グラフをつないで辿る | 同じ `x` に届いた二つの寄与を合算する |

#### 提供者が部品に組み込む工夫

例えば、語彙の大きな言語モデルでは、すべての単語の予測確率を逆伝播まで保持すると多くのメモリを使う。pyaino の `LinearLayerCrossEntropy` には、語彙を分割して処理し、必要な確率を逆伝播時に再計算する仕組みがある。提供者がこの計算方法を部品に組み込んでおけば、利用者はモデルを作るたびに、分割の手順やそれに対応する逆伝播を自分で書かずに済む。

利用者自身が独自の演算部品を作る場合は、その部品について提供する側の役割も担う。では、普通の Python 関数で組み合わせるだけで済む場合と、自分で逆伝播まで定義する場合を、どう判断すればよいだろうか。

#### nucleus.Function を継承する六つの理由

1. **pyaino に標準装備されていない演算部品を追加する。** 独自の演算に順伝播と逆伝播を定義しておけば、以後は標準の部品と同じようにモデルに組み込める。欲しい関数の名前が pyaino になくても、既存の部品を組み合わせて用が足りるなら、3.1節のように普通の関数でよい。

2. **複数の演算をまとめて、計算グラフを扱う負荷を軽減する。** 細かな演算を一つずつ接続すると、それぞれを逆に辿り、中間変数に勾配を登録する処理が生じる。まとまり全体の逆伝播を定義すれば、外側のグラフはそのまとまりを一つのノードとして扱える。3.4節で、乗算と加算をまとめた場合を比較する。

3. **部品の内部を NumPy／CuPy の標準関数の組み合わせで実装する。** 通常の `nucleus.Function` は、位置引数の `HDArray` を `ndarray` のビューにして `__forward__` に渡す。例えば、軸の入れ替えや集約を `np.transpose` や `np.sum` で記述できる。内部の個々の演算はグラフに残らないので、部品全体の `__backward__` は提供者が書く。こうして一度用意すれば、その部品を使う人は内部の配列操作や微分式を意識せずに済む。

4. **逆伝播に適した計算方法を選ぶ。** 例えば、ソフトマックスの出力を `y`、正解を表す one-hot ベクトルを `t` とする。1標本の交差エントロピー損失を起点とし、初期勾配を 1 とすると、ソフトマックスへの入力に対する勾配は `y - t` になる。二つの演算をまとめると、逆伝播で小さな確率を分母にする途中式を避けられる。バッチ平均を取った場合は標本数で割り、上流から勾配が届く場合はその値も掛ける。

5. **逆伝播に備えて保存する値と、必要になったときに再計算する値を選ぶ。** 例えば pyaino の `Neuron.LinearLayerCrossEntropy` は、出力を分割して処理できる。順伝播で最大値や指数和を保存し、逆伝播で各区画の線形演算をやり直して確率を求める。全区画の確率を保持するメモリを節約するために、再計算の時間を使う。第2項で扱ったノード数とは別に、部品の内部で保持する配列の大きさも選べる。

6. **同じ部品を define and run と define by run の両方で使えるようにする。** 明示的に逆伝播するモデルでは呼び出し元が `f.backward(gy)` を実行し、自動微分を使うモデルでは `ComputationGraph` がその呼び出しを引き受ける。どちらも同じ `__backward__` を使う。3.3節では一つの二乗の定義を両方の方法で使う。

これらの理由は重なり得る。例えば一つの損失関数に複数の演算をまとめれば、グラフの負荷を軽減しながら、逆伝播の計算方法や保存する値も選べる。一方、既存の部品を組み合わせた式に明示的な `backward()` の呼び出し口だけを用意したい場合は、第10章の `CompositFunction` も使える。

### 3.3　二乗そのものを一つの演算部品として定義する

二乗は乗算一つで済むので、ここでは継承によって何が変わるかだけに注目する。

今度は、計算グラフに `Square` 自身を一つのノードとして登録し、逆伝播には自分で定義した二乗の微分式を使いたいとする。そこで `nucleus.Function` を継承する。

`class Square(nucleus.Function):` と書くと、どの仕組みを継承するのかがクラスの定義から読み取れる。ここでは部品の提供者として、二乗の計算式と、その演算に対する逆伝播の式を定義する。`nucleus.Function` はその二つの式を呼び出し、自動微分が有効なときには入出力を整えて `ComputationGraph` に接続を依頼する。

```python
from pyaino.Config import *

# 演算部品の定義
from pyaino import nucleus

class Square(nucleus.Function):
    def __forward__(self, x):
        self.x = x
        return x * x

    def __backward__(self, gy):
        return gy * 2 * self.x

a = np.array([2.0], dtype=Config.dtype)
f = Square()
b = f.forward(a)
ga = f.backward(3)
assert b.item() == 4 and ga.item() == 12

set_derivative(True)

x = np.hdarray(a)
square = Square()
y = square(x)
assert y.creator == {square}
y.backtrace(grad=3)
assert y.item() == 4 and x.grad.item() == 12
```

この例での最初の使い方が **define and run** である。呼び出し元がどの部品の `backward()` をどの順で実行するかを決め、返された勾配を次に渡す。例では上流から 3 が届き、3 × 2 × 2 = 12 が返る。

次の使い方が **define by run** である。順伝播を実行したときに接続が残り、`y.backtrace(grad=3)` がその接続を逆に辿る。勾配を計算する `Square.__backward__()` は両方で同じである。

### 3.4　複数の演算を一つのノードにまとめる

第1章の `y = x * x + x` に戻ろう。式を普通の関数にまとめると、呼び出し側には一行で書ける。グラフには乗算と加算の二つのノードが残る。この二つをグラフ上でも一つにまとめるには、式全体について入力勾配 `gx = gy * (2 * x + 1)` を定義する。

```python
from pyaino.Config import *

set_derivative(True)

def square_plus_x(x):
    return x * x + x

from pyaino import nucleus

class SquarePlusX(nucleus.Function):
    def __forward__(self, x):
        self.x = x
        return x * x + x

    def __backward__(self, gy):
        return gy * (2 * self.x + 1)

for f in (square_plus_x, SquarePlusX()):
    x = np.hdarray([2.0], dtype=Config.dtype)
    y = f(x)
    y.backtrace()
    print(y.item(), x.grad.item(), len(nucleus.computation_graph.seen_func))
```

| 書き方 | y | x.grad | 今回の走査で発見した関数 |
|---|---:|---:|---|
| 普通の関数 | 6 | 5 | 2個（Mul、Add） |
| nucleus.Function の派生クラス | 6 | 5 | 1個（SquarePlusX） |

第1章では加算から中間変数 `u` に勾配を渡し、乗算の逆伝播を行い、`x` に届いた三つの寄与を合算した。ここでは `SquarePlusX` が合算済みの入力勾配を一度で返す。グラフ側では `u` の接続も勾配の登録も要らない。

順伝播で乗算と加算を行うことは同じであり、数値計算の途中で一時配列が必要になることもある。この例で確認したのはグラフが扱う関数の数である。実際にどれだけ時間やメモリを節約できるかは、対象の処理で測定する。

### 3.5　内蔵する部品をそのまま使い、上位モジュールを一つのノードにする

前節の `SquarePlusX` は、逆伝播の式を自分で計算した。では、乗算と加算にそれぞれ用意されている逆伝播を利用しながら、全体を一つのノードにできるだろうか。

`Mul` と `Add` を内蔵する `Block` を `nucleus.Function` の派生クラスとして定義する。`Block` を使う側は `y = block(x)` と書き、部品を提供する側は `Block.__backward__()` に内蔵する二つの部品の呼び出し順と勾配の合算を書く。

```python
from pyaino.Config import *

set_derivative(True)
from pyaino import nucleus
from pyaino import Functions as F

class Block(nucleus.Function):
    def __init__(self):
        super().__init__()
        self.mul = F.Mul()
        self.add = F.Add()

    def __forward__(self, x):
        u = self.mul(x, x)
        return self.add(u, x)

    def __backward__(self, gy):
        gu, direct = self.add.backward(gy)
        left, right = self.mul.backward(gu)
        return direct + left + right

def expression(x):
    return x * x + x

block = Block()
graph = nucleus.computation_graph
for operation, expected in [(expression, (2, 3)), (block, (1, 2))]:
    x = np.hdarray([2.0], dtype=Config.dtype)
    y = operation(x)
    y.backtrace()
    counts = len(graph.seen_func), len(graph.seen_var)
    print(y.item(), x.grad.item(), counts)
    assert (y.item(), x.grad.item()) == (6, 5)
    assert counts == expected

assert block.graph_exist
assert not block.mul.graph_exist and not block.add.graph_exist
```

| 外側の走査で確認できるもの | `expression(x)` | `block(x)` |
|---|---|---|
| 発見した関数 | `Add`、`Mul` | `Block` |
| 勾配を登録した変数 | `y`、`u`、`x` | `y`、`x` |
| `x` への寄与 1、2、2 を足す場所 | `ComputationGraph.set_input_grads()` | `Block.__backward__()` |

**順伝播で、どこまでを記録するか。** `block(x)` の入口ではグラフ生成が有効である。`Function.forward()` は `x` と記憶領域を共有する `ndarray` のビューを用意し、`Block.__forward__()` の実行中だけ `create_graph` を偽にする。内蔵する `Mul` と `Add` もそれぞれ `forward()` を実行する。出力形状と逆伝播に使う値を保存したところで数値を返すので、内部の `u` をグラフ用の変数に包む処理も、二つの関数をつなぐ処理も省ける。`Block.__forward__()` から戻ると外側の設定に戻り、元の `x` と `Block` と出力 `y` がつながる。

**逆伝播で、どこからを部品に任せるか。** 外側の走査は `y` から `Block` を見つけ、`block.backward(gy)` を呼ぶ。`gy = 1` のとき、加算が返す `gu` と `direct` はともに 1、乗算が返す `left` と `right` はともに 2 である。`Block` が合計 5 を返すので、外側はそれを一度だけ `x` に登録する。`gu` は次の呼び出しに直接渡せばよい。外側の走査が `u.grad` を管理したり、次に実行する関数として `Mul` を探したりする必要はない。

**何を節約できるか。** 内部の中間変数に付けるグラフ情報、各ノードの入出力参照、中間勾配を登録するためのコピーを省ける。走査候補の管理、世代による実行順の選択、勾配の取り出しと登録も外側の一ノード分で済む。内蔵する部品の演算、重み、逆伝播用に保存する値、計算途中の配列は引き続き必要である。表の件数はグラフが扱う対象を数えたもので、メモリ使用量や実行時間の比率を表すものではない。

実際の例が [Neuron.py](../pyaino/Neuron.py) の `SelfAttention(Function)` である。順伝播で `self.attention.forward(q, k, v, **kwargs)` を呼び、逆伝播で `gq, gk, gv = self.attention.backward(gx)` として三つの勾配を受け取る。`MultiHeadSelfAttention` は `SelfAttention` を継承する。モデルを組み立てる側は、注意機構の内部で三つの勾配をどう受け渡すかを意識せず、この上位モジュールを一つの部品としてつなげられる。

この構成では、外側が define by run、内側が define and run である。上位モジュールを普通の Python 関数にまとめただけなら、内部で実行した個々の演算がグラフに残る。どこまでの逆伝播を提供者が引き受けるかが、外側のグラフが扱う単位を決める。

### 3.6　部品を提供するときの約束

- `f(x)` は `f.__call__(x)` を経て `f.forward(x)` へ進む。通常、派生クラスは `__forward__` と `__backward__` を定義する。独自の初期化が必要なら、派生クラスで固有の引数を受け取り、基底クラスには引数を渡さず `super().__init__()` を呼ぶ。
- `__forward__` は順伝播の結果を返す。後で必要になる入力や出力は `self.x`、`self.y` などに保存する。二乗では入力だけで足りる。
- `__backward__` は出力の並びに対応する勾配を受け、位置入力の並びに対応する勾配を返す。ブロードキャストした入力には、その入力の形状へ寄与を集約して返す。勾配を返さない位置には `None` を置く。
- `self.inputs`、`self.outputs` は基底クラスが管理する。部品が自分の計算に必要な値を保存しておけば、グラフの弱参照を解決する手順を個々の部品に持ち込まずに済む。自動微分を使わない ufiesia と演算定義を共有しやすい理由もここにある。
- 逆伝播前に同じ `f` で順伝播をやり直すと、前の入出力や `self.x` が置き換わる。一つの式の異なる箇所に同じ演算を置くときは、各回に別のインスタンスを作る。`Square()(x)` の最初の括弧が生成、次の括弧が実行である。

基底の `__forward__` は未実装なら `NotImplementedError` を送出する。基底の `__backward__` には警告を出して保存入力からゼロ勾配を作る処理がある。順伝播の式から局所微分式が自動生成されるわけではない。順伝播だけを記述したいときは第10章の方法を使う。

<a name="s4"></a>

## 4　HDArray と配列の扱い

### 4.1　変数を作る

`HDArray(data, dtype=None)` は `np.ndarray` の派生クラスで、`__new__` が `np.asarray(data, dtype=dtype)` の結果を `view(cls)` で `HDArray` として見せる。配列の形状や型は通常どおり `shape`、`dtype` で調べられる。各変数には次の属性が加わる。

| 属性 | 初期値 | 用途 |
|---|---|---|
| `generation` | 0 | グラフ上の世代。出力は生成元の関数より一世代先になる |
| `creator` | 空の集合 | 自分を生成した関数。通常の出力では一つ、勾配の合流時には複数の生成元を保持し得る |
| `grad` | `None` | その変数に最後に設定された勾配。今回の走査で有効かは `seen_var` で判定する |
| `name` | `None` | 表示用の名前。変数の同一性の判定には使わない |

`reset()` は上の四属性をすべて初期値に戻し、配列の値はそのまま残す。途中の変数に使うと生成元まで消える。勾配だけを消したい場合に使うと、そこから先の走査が途切れる。

### 4.2　同じ値、同じ記憶領域、同じ変数

`x.view(np.ndarray)` は、配列の格納領域を共有する別の Python オブジェクトを作る。ここでいう「変換」はデータの全要素を複製する処理ではない。次の例は、通常の `Function` の内側と外側で何が同じかを確認する。

```python
from pyaino.Config import *

# 演算部品の定義
from pyaino import nucleus

class Probe(nucleus.Function):
    def __forward__(self, x):
        self.x = x
        return x * x

    def __backward__(self, gy):
        return 2 * self.x * gy

set_derivative(True)

x = np.hdarray([2.0], dtype=Config.dtype)
f = Probe()
y = f(x)
assert f.inputs[0] is x
assert f.x is not x and type(f.x) is np.ndarray
assert f.outputs[0]() is y
assert f in y.creator
y.backtrace()
assert x.grad.item() == 4
```

`f.x` は演算が保存した入力のビュー、`f.inputs[0]` はグラフを辿るための変数である。双方から同じ記憶領域が見えるので、一方の要素を書き換えるともう一方にも反映される。逆伝播に必要な値を後から変更する部品は、必要な時点で明示的にコピーを保存する。型変換や CPU と GPU の間の移動を伴う配列生成では、別途コピーが生じ得る。

### 4.3　数値を計算する場所と接続を残す場所

`HDArray` には、演算子を pyaino の関数に結び付ける役割もある。`x * x` をグラフの一部にしたいときは、対応するオーバーロードが有効な状態で `HDArray` に対して演算する。一方、部品の局所計算で使う積は、その部品の `__backward__` が微分を引き受ける。第11.2節で、演算子の切り替えと状態 ID を乗算の例で説明する。

通常の `Function` は位置引数の `HDArray` を `ndarray` のビューにしてから演算する。キーワード引数やインスタンス属性の中身までは変換しない。そこから `HDArray` が入れば、演算子が働く可能性はある。

`HDFunction` の順伝播では演算子の置き換えを停止しても配列の型は残る。集約や軸の操作で NumPy や CuPy が配列メソッドを呼ぶ際、引数の渡し方が pyaino 側と合わないことがある。こうした箇所では [safe_np.py](../pyaino/safe_np.py) を通して数値演算を行う。たとえば、`sum` で数値だけを集約する場合と、集約の操作自体を次の微分で辿る場合とでは、必要な情報が異なる。

判断の目安は「この演算そのものを、次の微分で辿る必要があるか」である。辿る演算には微分対応の部品を使う。数値だけ欲しい箇所では通常の配列演算を使い、配列の型やバックエンドの差を吸収する必要があれば `safe_np` を使う。

<a name="s5"></a>

## 5　順伝播とグラフの接続

### 5.1　`Function.forward(*inputs, **kwargs)` の処理順

1. `self.reset_io()` で入出力に関する状態を初期化する。続いて、呼び出された時点の `Config.in_forward` と `Config.in_backward` を `called_in_forward`、`called_in_backward` に記録する。
2. 位置引数が一個のリストまたはタプルなら、警告して中身を位置入力として展開する。`**kwargs` は演算には渡すが、自動的にグラフの入力には加えない。
3. 別の順伝播の中で呼ばれた場合は、属性辞書を浅くコピーしておく。演算後にどの属性が入出力を保持したかを調べるためである。
4. `in_forward=True` の範囲で `__forward__` を呼ぶ。通常の `Function` は `HDArray` の位置入力をビューにし、内部では `create_graph=False` とする。`HDFunction` は元の位置入力を渡し、演算子オーバーロードを一時停止する。
5. 呼び出し時の設定に戻り、必要なら入出力の別名を記録する。生の結果 `ys` をタプルに揃え、`output_shapes` を保存する。配列以外の形状は `()` とする。
6. 外側の `Config.create_graph` が無効ならここで返す。有効なら次節の手順で接続する。

単一出力では中身を一つ返す。複数出力では、グラフを作らない経路はタプル、作る経路はリストを返す。どちらも `y, z = f(x)` と展開できる。

**なぜインスタンスの生成時にも、順伝播のたびにも初期化するのか。** コンストラクタは、まだ一度も演算していない部品の状態を定める。順伝播の冒頭では、同じ部品をもう一度使うために前回の入出力への参照を外す。どちらも同じ初期状態から始められるよう、共通の処理を `reset_io()` にまとめている。

例えば、グラフを作った直後に、同じ部品をグラフを作らずに使うとする。今回の順伝播は手順6で終了するため、前回の `inputs` や `outputs` を新しい参照で上書きする機会がない。入口で初期化しておけば、前回の接続を今回のものと取り違えずに済む。ほかに参照がなければ、以前の配列の領域を CuPy のメモリプールでより早く再利用できる。

一方、前回の逆伝播に必要な情報も更新される。二つの演算を別々のノードとして残す必要があれば、それぞれに別のインスタンスを使う。第11章に初期化の対象を示す。

### 5.2　入力を揃え、出力を作り、接続してから保持する

グラフを作る経路の主要部を示す。入力を揃える行だけを説明のために省略した。

```python
# Function.forward 内の抜粋。self.inputs はこの直前で確定している。
outputs = [HDArray(y) for y in ys]
ComputationGraph.build_graph(self, self.inputs, outputs)
if isinstance(self, HDFunction):
    self.replace_output_aliases(ys, outputs, inputs)
self.outputs = [weakref.ref(y) for y in outputs]
if Config.preserve_weakref_obj:
    self.outputs_copy = outputs.copy()
```

**入力**　元の位置入力から `self.inputs` を作る。`None` と `generation` を持つ `HDArray` はそのまま保持し、ほかは `HDArray(x)` で包む。通常の演算で使ったビューから元の変数を作り直すと、同一性や以前の接続を失う。そこで元の引数を使う。`ndarray` を渡した場合、勾配属性を持つのは内部で作った変数である。

**出力**　配列演算の結果は型が `HDArray` でも、`generation` や `creator` が整っているとは限らない。生の出力 `ys` から、属性を初期化した出力変数 `outputs` を用意する。値の格納領域を共有できる場合でも、出力変数としての属性は新たに持つ。

**接続**　`build_graph` は `@staticmethod` を付けて定義している。呼び出しの第1引数 `self` は順伝播を実行した `Function` 自身であり、定義側の引数 `f` に当たる。接続に走査状態は使わないので、`ComputationGraph` のインスタンスを指定する必要はない。

`ComputationGraph.build_graph(f, inputs, outputs)` は、実体のままの入出力を受け取る。

1. `f.generation` を 0 にする。各入力について `None` を飛ばし、`assert_graph_ready(x)` で確認しながら世代の最大値を求める。対象となる入力がなければ 0 のままである。
2. 出力を一つずつ `assert_graph_ready(y)` で確認し、`y.generation = f.generation + 1` として `y.creator` に `f` を加える。
3. 接続を終えると `f.graph_exist` を真にする。呼び出し元は更新された関数と変数をそのまま使う。

静的メソッド `assert_graph_ready` は、対象が `HDArray` でなければ `TypeError`、`generation` または `creator` が欠けていれば `RuntimeError` を送出する。検査と接続を順に行うので、途中で例外になれば、そこまでの処理結果は残る。

**保持**　必要な出力の別名を揃えた後、関数が持つ出力参照を弱参照にする。利用者には実体を返す。接続処理は関数が出力をどう保持するかを知る必要がない。これが三引数で接続する理由である。

### 5.3　世代を付ける理由

`u = x * x` が世代1、`y = u + x` が世代2である。加算には世代1と0の入力が来るので、関数の世代は大きい方の1になる。逆伝播では加算を先に処理してから世代0の乗算に進む。経路の長さが異なる場合でも、合流先の生成元を実行する前に、出力側にある各経路の勾配が届くようにするためである。

<a name="s6"></a>

## 6　逆伝播の手順と勾配の登録

### 6.1　入口と返り値

| 呼び出し | 起点の勾配 | 結果の受け取り方 |
|---|---|---|
| `y.backtrace(grad=None, create_graph=False)` | 省略時は全要素に 1 | 戻り値は `None`。各変数の `grad` を読む |
| `computation_graph.backtrace(y, grad=None, create_graph=False)` | 同上 | 変数側から委譲される本体。`computation_graph(y, ...)` も同じ |
| `nucleus.gradient(y, x, create_graph=True)` | 既定値 | 走査後の `x.grad` を返す。`x` は走査の停止位置を指定しない |
| `f.backward(*gys, **kwargs)` | 省略時は各出力形状に 1 | 個別の関数が計算した入力勾配を返す。この呼び出し自体はグラフを走査しない |

出力がベクトルのときは、出力勾配を重みとして入力側に伝える。たとえば `y = x * x`、`x = [2, 3]` で既定の重みなら `[4, 6]`、重みを `[1, 0]` にすれば `[4, 0]` となる。一回の呼び出しでヤコビ行列の全成分が返るわけではない。

`HDArray.set_grad(grad=None, default=1.0)` は、同じ形状の配列を受け付ける。省略時の `default` または Python の整数・浮動小数点数は `Config.dtype` で配列にし、起点と同じ形状へ広げる。形の異なる配列などは例外になる。グラフ生成中は必要に応じて勾配を `HDArray` にする。`grad=None` でも毎回設定する。

### 6.2　ComputationGraph.backtrace の一巡

以下の `current_func`、`seen_var`、`seen_func` はすべて、今回 `backtrace()` を呼び出したインスタンスの属性である。

1. そのインスタンスの `current_func` が設定されていれば `RuntimeError` を送出する。この判定を先に置くため、同じ起点で再入を試みても進行中の勾配や集合を変更しない。
2. `seen_var` と `seen_func` を空にする。走査中の `Config.create_graph` は引数 `create_graph` と `Config.higher_derivative` の論理和とする。起点の世代属性を確認し、`set_grad` が成功してから起点の ID を登録する。
3. 起点の `creator` を作業用集合 `funcs` に写す。発見した関数の ID を `seen_func` に残す。生成元のない変数なら、起点の勾配を設定しただけで終わる。
4. `funcs` から世代が最大の関数 `f` を取り出し、`current_func` に設定する。同世代の関数の実行順は指定しない。
5. `get_grads(f)` で出力順に勾配を並べ、`gxs = f.backward(*gys)` を実行する。`gxs` が `None` でなく `f.graph_exist` が真なら、`set_input_grads(f, as_tuple(gxs))` で入力に登録する。
6. `f.inputs` のうち `None` を除き、今回勾配を登録した変数の生成元を `funcs` に加える。発見した ID も記録し、候補が尽きるまで手順4に戻る。
7. 正常に走査を終えると `current_func` を `None` に戻す。二つの集合は次の走査開始まで残す。

**走査が途中で止まったとき。** 手順4で `current_func` を設定した後に例外が起きると、処理中の関数と、その時点の二つの集合が残る。例外は呼び出し元へ伝わり、`using_config` の範囲を抜けると `Config.create_graph` は元に戻る。関数が残っている同じインスタンスで再び走査を始めようとすると、手順1で拒否される。このため起点の勾配と走査記録を保ったまま、停止した関数の入力や出力を調べられる。起点の勾配の形状が合わないなど、手順4に入る前の失敗では `current_func` は未設定である。

| 状態 | 何を表すか | 読むときの注意 |
|---|---|---|
| `current_func` | 走査が現在処理している関数オブジェクト | その中で他の部品を直接呼んでも指す先は変わらない |
| `seen_var` | 今回、勾配を登録した変数の ID。起点を含む | 値がゼロの勾配も登録される |
| `seen_func` | 今回発見した関数の ID | 発見順や完了を示さない。実行候補はローカルの `funcs` が持つ |

集合に残すのは Python の `id` で、オブジェクトへの強参照は増えない。生存中の変数との照合に使う。過去の走査をまたぐ恒久的な識別番号には使えない。

### 6.3　Function.backward が受け持つこと

引数があれば `fix_grads(gys)` が出力数との一致を確認する。形が合う配列はそのまま使い、ほかは `asndarray` を経て出力形状にブロードキャストする。引数が一つもなければ `get_default_grads(default=1)` が `output_shapes` ごとに既定勾配を作る。

通常の部品は `HDArray` の出力勾配を `ndarray` のビューにし、`HDFunction` はそのまま渡す。`in_backward=True` の範囲で `__backward__` を実行し、必要な参照を解放して返す。グラフから呼ばれるときも勾配は明示的に届くので、`current_func is self` を調べる必要がない。

たとえば Attention の逆伝播中に正則化部品が `regularizer.backward()` と呼ばれれば、その部品は自分の出力形状に対する既定勾配を使える。外側のグラフが走査中というだけで、内部の部品までグラフから勾配を読みに行くことはない。

<a name="s7"></a>

## 7　分岐・合流・複数出力

### 7.1　届かなかった勾配と、届いたゼロ

`set_input_grads(f, gxs)` は `zip(f.inputs, gxs)` で各入力とその勾配を対応させる。`gx is None` ならその組を飛ばす。一方、数値が 0 の配列は有効な勾配である。初回ならゼロを登録し、前回の値を上書きする。

| 今回の状態 | 届いたもの | 処理 |
|---|---|---|
| 未登録 | 配列 `gx` | `gx.copy()` を基に `x.grad` を設定し、`id(x)` を追加する |
| 登録済み | 配列 `gx` | `x.grad += gx` で合流させる |
| 未登録 | `None` | 登録せず、この入力から生成元を辿らない |
| 登録済み | `None` | 他の経路で登録した勾配を保つ |

初回にコピーするのは、二つの入力に同じ勾配配列が返ることがあるためである。一方の入力に後で加算しても、他方の勾配まで変えてはいけない。

`get_grads(f)` は逆向きの受け渡しを担う。`f.outputs` と `f.output_shapes` を対応させ、弱参照なら実体を取り出す。生きていて今回登録済みなら `y.grad` を読み、それ以外は保存形状と `Config.dtype` でゼロ配列を作る。出力の一部を使わない場合も、`__backward__` の引数の数と順序は保たれる。

### 7.2　一度の順伝播、四回の逆伝播

```python
from pyaino.Config import *

# 演算部品の定義
from pyaino import nucleus

class TwoOutputs(nucleus.Function):
    def __forward__(self, x):
        return 2 * x, 3 * x

    def __backward__(self, gy, gz):
        self.received = (gy.item(), gz.item())
        return 2 * gy + 3 * gz

set_derivative(True)

x = np.hdarray([2.0], dtype=Config.dtype)
f = TwoOutputs()
y, z = f(x)
for root, expected in [(y, 2), (z, 3), (y, 2), (y + z, 5)]:
    root.backtrace()
    print(f.received, x.grad.item())
    assert x.grad.item() == expected
```

| 起点 | f に渡る (gy, gz) | x.grad | 理由 |
|---|---|---:|---|
| y | (1, 0) | 2 | y のみに起点の勾配がある |
| z | (0, 1) | 3 | y.grad が残っていても今回は未登録 |
| y | (1, 0) | 2 | z.grad も同様に今回の対象外 |
| y + z | (1, 1) | 5 | 加算から両方の出力へ今回の勾配が届く |

ここで `y` と `z` は同じ関数の出力である。`y` から始めても、その関数には二つの勾配が必要になる。使わない出力の勾配を読むかどうかを `grad is not None` だけで決めると、2行目と3行目も 5 になってしまう。`seen_var` は、書き込みの初回判定と読み出しの有効性判定の両方に使われる。

**注意**　今回到達しなかった変数の `grad` は、以前の値のまま残り得る。内部状態を調べるときは `from pyaino import nucleus` として、通常の走査直後に `id(x) in nucleus.computation_graph.seen_var` を調べる。`CompositFunction` のインスタンス `f` が内部で走査した場合は、内部入力について `id(f.inputs[0]) in f.graph.seen_var` のように調べる。`nucleus.gradient(y, x)` 自体は到達性を検査せず `x.grad` を返す。たとえば無関係な変数の勾配が自動的にゼロになると仮定してはいけない。

### 7.3　何を合算したいか

- 同じ目的関数の各経路から届く寄与は、一回の走査で合算する。例の最後の行が該当する。
- 出力ごとの微分値を個別に欲しい場合は、一回ごとに `gx_y = x.grad.copy()` などで値を保存する。次回の走査で `x.grad` は置き換わる。
- 別々の走査で共有する変数に、前回分を自動的に足し続ける仕様は設けていない。各層の `flush=False` による学習パラメータ勾配の取り扱いは、その層の実装で決まる。
- 例のように繰り返し逆伝播できるかは、部品が逆伝播に必要な状態を保持しているかにも依存する。内部で呼び出された通常部品の参照解放については第9章を参照。

<a name="s8"></a>

## 8　高階微分のための計算グラフ

### 8.1　微分して得た値を、さらに微分する

> **注意　数値微分と自動微分の違い**
>
> 数値微分では、たとえば配列に並んだ値の差分から、各軸に沿った変化率を近似する。
>
> pyaino の `nucleus.gradient(y, x)` は、`y` を起点に計算グラフを逆に辿り、`x` に対する勾配を自動計算する。たとえば `y` がスカラーの損失、`x` がその計算に使った重みであれば、誤差逆伝播によって ∂y/∂x が得られる。

```python
from pyaino.Config import *

set_higher_derivative(True)

x = np.hdarray([2.0], dtype=Config.dtype)
y = x * x

from pyaino import nucleus

gx = nucleus.gradient(y, x)
assert gx.item() == 4 and gx.creator
ggx = nucleus.gradient(gx, x)
assert ggx.item() == 2
print(y.item(), gx.item(), ggx.item())  # 4.0 4.0 2.0
```

一回目に必要なのは y = x² を作った演算である。二回目に必要なのは gx = 2x を作った演算である。`gx` の値 4 だけでは、4 が定数か x に依存する値かを判断できない。逆伝播で行った演算から `x` へ戻れる接続を残す理由がここにある。

### 8.2　Function と HDFunction の実行条件

`HDFunction` のクラス本体は `pass` である。型が `HDFunction` かどうかを共通の `forward` と `backward` が判定する。派生クラスが定義する局所微分式も、高階微分に対応した演算で記述する必要がある。

| 段階 | 通常の Function | HDFunction |
|---|---|---|
| `__forward__` に渡す位置入力 | `HDArray` は `ndarray` のビューにする | 元の入力を渡す |
| 順伝播の内部 | グラフ生成を一時停止する | 演算子の置き換えを一時停止する |
| グラフ生成時の出力 | 出力変数を作って接続する | 同じ接続後、保存した出力の別名も揃える |
| `__backward__` に渡す勾配 | `HDArray` は `ndarray` のビューにする | 形が一致する `HDArray` を維持する |
| 逆伝播の式 | 数値として計算できる | さらに辿る演算を HDFunction と HDArray で実行する |

`create_graph` はその時点の演算を記録するかを制御する。`y.backtrace(create_graph=True)` と書いても、通常の `Function` の `__backward__` で既に数値として計算された式を後から復元することはできない。高階微分では順伝播を始める前にモードと部品を選ぶ。

### 8.3　勾配の値を集め、その値を求めた演算をつなぐ

第1章の `y = x * x + x` を高階微分の設定で計算してみよう。`x = 2` なら一階微分は `1 + 2 + 2 = 5` である。次に求めたいのは、この 5 が `x` の変化に応じてどう変わるかである。加算から直接届く 1 は変化しない。乗算の二つの入力から届く項は、それぞれ `x` が 1 増えると 1 増える。したがって二階微分は 2 になる。

ここで、ある一つの入力位置について `backward()` が返した勾配を `gx`、すべての経路から `x` に届いた勾配の登録先を `x.grad` と書き分ける。

**値を集めるのは `set_input_grads()` である。** `gx is None` ならその位置を飛ばす。初回は `gx.copy()` を使い、グラフ生成中なら `HDArray(gx.copy())` を `x.grad` とする。以降は `x.grad += gx` で足し込む。最初に届く `gx` が通常の `ndarray` でも、グラフ生成中の登録先には後から生成元を追加できる。

**勾配の計算グラフをつなぐのは `build_grad_graph()` である。** 値の登録後、`Config.create_graph` が真で、かつ届いた `gx` が `HDArray` のときに、静的メソッド `ComputationGraph.build_grad_graph(x, gx)` を呼ぶ。

1. `assert_graph_ready` で登録先 `x.grad` と、届いた `gx` の両方を確認する。
2. `x.grad.generation` と `gx.generation` の大きい方を登録先の世代とする。生成元が空でも世代は反映する。
3. `gx.creator` に生成元があれば、`x.grad.creator` に加える。別の経路から届いた生成元も残る。
4. 各生成元が持つ `outputs` のうち、`gx` 自身を指す弱参照だけを `x.grad` への弱参照に差し替える。

#### なぜ、生成元から出力へ向かう参照まで揃えるのか

二回目の逆伝播は `x.grad` を起点にする。まず `x.grad.creator` から、勾配を計算した関数を見つける。次に `get_grads()` がその関数の `outputs` を読み、各出力に今回届いた勾配を取り出す。ここで二つの向きの接続が必要になる。

| 二回目の走査で行うこと | 参照する情報 |
|---|---|
| 登録先から生成元 `gxc` を見つける | `x.grad.creator` |
| `gxc` から勾配が届いた出力を見つける | `gxc.outputs` の該当位置の弱参照 |

コピーや加算を経た `x.grad` と、もとの `gx` は別のオブジェクトである。`gxc.outputs` が `gx` を指したままなら、`x.grad` に設定した初期勾配を、その位置から読み出せない。そこで、出力の位置を保って参照先を揃える。たとえば二出力の関数の第2出力が `gx` なら、第2出力だけを差し替える。第1出力の弱参照は、参照先が既に解放されていてもその位置に残す。これで `backward(*gys)` の引数の並びが保たれる。

### 8.4　通常の部品と高階微分用の部品を同じ式で使う

`y = x² + 3x` のうち、二乗には `HDFunction` の部品を使い、3倍には通常の `Function` を使う。3倍の部品が返す勾配は `3 * gy` である。ここでは `gy = 1` なので、この項は `x` に依存しない。

```python
from pyaino.Config import *

set_higher_derivative(True)
from pyaino import nucleus
from pyaino import HDFunctions as H

class Triple(nucleus.Function):
    def __forward__(self, x):
        return 3 * x

    def __backward__(self, gy):
        return 3 * gy

x = np.hdarray([2.0], dtype=Config.dtype)
y = H.square(x) + Triple()(x)
gx = nucleus.gradient(y, x)
assert gx.item() == 7
ggx = nucleus.gradient(gx, x)
assert ggx.item() == 2
print(y.item(), gx.item(), ggx.item())  # 10.0 7.0 2.0
```

一回目には二乗から 4、3倍から 3 が届く。どちらが先に届いても合計は 7 である。通常の `ndarray` で届いた 3 は加算に参加する。二乗の項からは `2x` を計算した演算も引き継ぐ。二回目にはその演算を辿って 2 が得られる。

**この例で正しい二階微分を得られる条件に注意したい。** 例えば通常の `Function` に二乗を任せると、そこで数値として返した `2x` は `x` に依存していても、その依存関係を辿れない。高階微分が必要な経路では、逆伝播の式が微分対象にどう依存するかを見て部品を選ぶ。

### 8.5　順伝播を ndarray 化できる範囲

`HDFunction` の `__forward__` でも、内部の数値計算を `ndarray` に委ねる設計は可能である。外側で入力の `HDArray` を保持し、出力を変数として接続し、逆伝播の式が必要な変数を参照できることが条件になる。現行版は元の入力を渡す。

たとえば `self.x` に数値ビューだけを保存し、逆伝播でそれを掛けても、その経路で元の `x` への微分可能な接続は得られない。内部で別の `HDFunction` を呼ぶ場合も、既に `ndarray` になった引数から元の入力への経路を復元できない。この方式では、その内部接続に依存する高階微分は扱えない。利用者が普通の Python 関数で複数の部品をつなぐ場合は、部品間で `HDArray` を渡せる。

<a name="s9"></a>

## 9　参照とメモリの管理

### 9.1　出力を弱参照にする理由

出力変数 `y` の `creator` は関数 `f` を保持する。`f` は逆伝播のために入力を保持する。ここで `f` が `y` も強く保持すると、両者が互いを保持する循環が生じる。そこで `f.outputs` には `weakref.ref(y)` を置く。

- `f.outputs[0]` は弱参照オブジェクトである。`f.outputs[0]()` と呼ぶと、生きていれば `y`、解放済みなら `None` が返る。
- `output_shapes` は順伝播の時点で別に保存する。一部の出力が解放されても、逆伝播に渡すゼロ勾配の形が分かる。
- `Config.preserve_weakref_obj` が真なら `outputs_copy` に出力リストの浅いコピーを保持する。増えるのは参照で、配列データを一式コピーする処理ではない。ほかの属性が出力を保持している場合も、その出力は生き続ける。

### 9.2　同じ配列を別の属性から参照している場合

`self.y = y` として `return y` したとき、同じオブジェクトに二つの呼び名がある。この別名に対して、目的の異なる二つの処理がある。

| 観点 | `record_io_aliases` と `release_io_aliases` | `replace_output_aliases` |
|---|---|---|
| 目的 | 内部の演算が保持した入出力を逆伝播後に手放す | 高階微分で使う保存出力をグラフ上の変数に揃える |
| 対象 | 別の順伝播の中で新たに、または変更して保存した入出力への直接参照 | グラフを作る HDFunction が属性に保持した生の出力への直接参照 |
| 時点 | 順伝播後に属性名を記録し、内部の通常部品の逆伝播後に解放 | グラフ接続の直後、出力の弱参照化の前 |
| 結果 | 対象属性を `None` にし、`io_aliases` を空にする | 対象属性が接続済みの出力を指す |

記録では、呼び出し前と同じオブジェクトを指し続ける属性を除き、入出力配列との `is` による一致を調べる。内容の一致やメモリの共有だけでは該当しない。リストなどの内部を再帰的に探す処理もない。内部呼び出しの `HDFunction` でも記録は行われ得るが、通常部品と同じ逆伝播後の解放処理は行わない。

### 9.3　なぜ差し替えに三つの引数が要るか

たとえば自然指数関数では順伝播で `y = exp(x)` を求め、逆伝播で `gy * y` を使う。`HDFunctions.Exp` は出力を `self.y` に保存する。数値が同じでも、保存した生の出力に生成元がなければ、さらに微分するときに `y` から `x` へ戻れない。

- `raw_outputs`（`ys`）は、どの属性が演算直後の値を指しているかを識別する。
- `outputs` は、その属性をどの接続済み変数に差し替えるかを示す。
- `inputs` は、入力自体を返した場合に入力側の保存参照まで書き換えるのを防ぐ。

ここで参照先を変えるのは、個別の演算部品が保存した値とグラフ上の出力を一致させるためである。第8章の `build_grad_graph()` は、同様の問題を逆伝播で生成された勾配の側で扱う。

<a name="s10"></a>

## 10　通常の関数による組み合わせと CompositFunction

### 10.1　外側は define and run、内側は define by run

たとえば `u = x * x` に続いて `u * 2` を計算したい。自動微分を使うモデルでは、普通の Python 関数に二行書くだけでよい。呼び出しのたびに使われた乗算がグラフのノードになる。Python 関数の境界に新しいノードを設ける必要はない。

一方、周囲のモジュールが順伝播と逆伝播を明示的に呼ぶ構成では、同じ計算にも `backward` の呼び出し口が必要になる。`CompositFunction` は、この用途のために内部の順伝播で作ったグラフを利用する。クラス名は実装の綴りに合わせた。

```python
from pyaino.Config import *

def twice_square(x):
    u = x * x
    return u * 2

set_derivative(True)

x = np.hdarray([2.0], dtype=Config.dtype)
y = twice_square(x)
y.backtrace()
assert y.item() == 8 and x.grad.item() == 8

# 同じ計算を、逆伝播を明示的に呼べる部品にする。
from pyaino import nucleus

class TwiceSquare(nucleus.CompositFunction):
    def _forward(self, x):
        return twice_square(x)

with using_config('create_graph', False):
    f = TwiceSquare()
    a = np.array([2.0], dtype=Config.dtype)
    b = f.forward(a)
    ga = f.backward(1)
    assert b.item() == 8 and ga.item() == 8
```

後半の例で、外側が明示的に指示するのは `b = f.forward(a)` と `ga = f.backward(1)` の二つである。ここが define and run に当たる。

一方、`TwiceSquare` に定義したのは `_forward()` だけである。`CompositFunction.forward()` は内部でグラフ生成を一時的に有効にし、二つの乗算をつないだ出力変数を保存する。`CompositFunction.backward(1)` はその変数に初期勾配 1 を与えて逆伝播を始める。ここが define by run に当たる。

まず `u * 2` から `u` に勾配 2 が届く。次に `x * x` の左右から、`x = 2` に対してそれぞれ 4 が届く。内部のグラフがこれを 8 に合算し、`f.backward(1)` が入力勾配を配列として外側に返す。

### 10.2　外側の実行条件で処理が変わる

`CompositFunction` は `Function` とは独立したクラスである。定義するのは、前後に二つずつ下線のある `__forward__` ではなく、先頭に一つだけ下線のある `_forward` である。

| 外側の `Config.create_graph` | `forward(*inputs)` | 逆伝播 |
|---|---|---|
| 真 | 入力を保存したうえで、元の引数で `_forward` を実行し結果を直接返す | 外側の出力から辿る。このモードの `CompositFunction.backward` は `NotImplementedError` を送出する |
| 偽 | 内部用の入力を `HDArray` で揃え、一時的にグラフ生成と演算子を有効にする。内部の出力を保存し、外には `np.array` で値を返す | `backward(*goutputs)` が保存出力から走査し、入力の勾配を配列にして返す |

明示的に逆伝播する経路では、勾配を省略すると各出力について `self.graph.backtrace(y, grad=None)` が呼ばれ、既定勾配が設定される。勾配を指定するなら出力数と合わせる。入力の `grad` が `None` ならゼロ配列が返る。単一の入力勾配はそのまま、複数はリストで返る。

### 10.3　CompositFunction が専用の ComputationGraph を持つ理由

外側のモデルが損失から逆伝播を始め、途中の部品が `CompositFunction.backward()` を呼んだとする。外側の走査は、その部品から入力勾配が返るのを待っている。一方、部品は入力勾配を求めるために、内部の計算グラフを辿る必要がある。

ここで内部の出力 `y` に対して `y.backtrace(grad=gy)` と書くと、呼び出し先は外側でも使っている `nucleus.computation_graph` になる。同じインスタンスは走査中なので、再入の判定で止まる。仮に判定を外しても、次の走査を始めるときに外側の記録を消してしまう。

そこで、`CompositFunction.__init__()` で `self.graph = ComputationGraph()` を一度だけ実行する。`backward()` では保存した出力と勾配の組ごとに **`self.graph.backtrace(y, grad=gy)`** を呼ぶ。新しい走査で初期化されるのは、このインスタンスの集合だけである。外側が待っている間も、外側の `current_func` は処理中の部品を指し続ける。

専用のインスタンスを持つのは走査のためである。順伝播で部品を接続するときは、内外ともに静的メソッド `ComputationGraph.build_graph()` を使う。関数や変数に残した接続を辿るので、内部用の接続規則をもう一つ定義する必要も、グラフ全体を複製する必要もない。

#### 外側から順に define by run、define and run、define by run を使う例

第1章の `y = x * x + x` で、二乗の部分だけを `Block` に任せる。`Block` は内部で `Square` を明示的に呼び出す。`Square` には順伝播だけを定義する。この例では、三つの段階を観察できるよう、簡単な二乗をあえて二つのクラスに分けている。

```python
from pyaino.Config import *

set_derivative(True)
from pyaino import nucleus

class Square(nucleus.CompositFunction):
    def _forward(self, x):
        return x * x

class Block(nucleus.Function):
    def __init__(self):
        super().__init__()
        self.square = Square()

    def __forward__(self, x):
        return self.square.forward(x)

    def __backward__(self, gy):
        return self.square.backward(gy)

block = Block()
for seed, expected in [(1, 5), (3, 15)]:
    x = np.hdarray([2.0], dtype=Config.dtype)
    u = block(x)
    y = u + x
    y.backtrace(grad=seed)
    outer = nucleus.computation_graph
    inner = block.square.graph
    assert outer is not inner
    assert outer.seen_var == {id(y), id(u), id(x)}
    assert len(outer.seen_func) == 2 and len(inner.seen_func) == 1
    assert outer.current_func is None and inner.current_func is None
    assert x.grad.item() == expected
    print(seed, y.item(), x.grad.item())  # 1 6.0 5.0 / 3 6.0 15.0
```

初期勾配が 1 の場合を追う。

| 段階 | 誰が何をするか | 勾配の動き |
|---|---|---|
| 外側の define by run | `nucleus.computation_graph` が加算を逆に辿り、次に `Block.backward()` を呼ぶ | `x` と `u` にそれぞれ 1 が届く |
| 中間の define and run | `Block.__backward__()` が `self.square.backward(gy)` を呼ぶ | `u` に届いた 1 を渡す |
| 内側の define by run | `block.square.graph` が内部の乗算を逆に辿る | 内部入力に 2 と 2 が届き、合計 4 が返る |
| 外側の走査を再開 | `Block` から返った勾配を外側の `x` に加算する | 先に届いた 1 と合わせて 5 になる |

初期勾配が 3 なら、直接の経路から 3、二乗の経路から 12 が届き、合計は 15 になる。内側の走査を終えても外側の `seen_var` に `x` が残っているので、先に届いた勾配を上書きせずに加算できる。

### 10.4　独立するものと、引き続き注意すること

- **再入の判定はインスタンス単位で行う。** 外側が走査中でも、別の待機中のインスタンスで走査を開始できる。処理中の同じインスタンスに再入すると、起点の勾配や集合を変更する前に `RuntimeError` になる。 内部の走査で例外が起きて外側まで伝わると、内側にはそこで処理していた関数、外側には内部走査を呼び出した部品が残る。双方の `current_func` を見ると、どの部品の内部でどの演算が止まったかを区別できる。
- **変数の勾配は変数自身が持つ。** 上の例では、通常の `Block` が `ndarray` のビューを内部へ渡し、`Square` がそれを別の `HDArray` に包む。配列の値を共有していても `grad` は別々である。内外に同一の `HDArray` を直接渡すと、走査用の集合を分けても同じ `grad` に書き込むため、外側の勾配を上書きし得る。
- **内部の計算結果を使い直せるかは、部品の参照管理に依存する。** 第9章のように、内部で呼ばれた通常の部品は逆伝播後に参照を解放することがある。上の例では初期勾配ごとに順伝播から実行している。
- **明示的な逆伝播には実行条件がある。** `Config.create_graph` が真のときは、`CompositFunction.backward()` が `NotImplementedError` を送出する。専用の走査状態を用意しても、この呼び出しが高階微分に対応するわけではない。

#### 複数の出力が入力を共有する場合

明示的に呼んだ `CompositFunction.backward()` は、保存出力ごとに独立した走査を繰り返す。例えば `_forward(x)` が `2 * x, 3 * x` を返す場合、`f.backward(1, 1)` では最初の走査で入力勾配が 2 になり、次の走査で 3 に上書きされる。返るのは 3 で、二つの寄与の合計 5 は得られない。

第7章の `(y + z).backtrace()` では、和を起点とする一回の走査に両方の寄与が含まれる。合計の勾配が目的なら、`_forward()` の中で和を作り、単一の出力として返せば一度に辿れる。

<a name="s11"></a>

## 11　演算子の切り替え・設定・補助機能

### 11.1　モードと一時設定

| 設定・呼び出し | 意味 |
|---|---|
| `Config.np`、`Config.dtype` | 選択した配列ライブラリと既定のデータ型。既存配列の型を一律に変える設定ではない |
| `set_derivative(True)` | 通常微分の設定。標準の呼び出しでは `Functions` の演算子を有効化し、グラフを作る |
| `set_higher_derivative(True)` | 高階微分の設定。`HDFunctions` の演算子を選び、通常微分と高階微分のフラグを立てる |
| `set_create_graph(value, HDF=False)` | 演算子の設定を伴って `create_graph` を変更する |
| `using_config(name, value)` | 指定した属性だけを `with` の範囲で変更し、例外時も元の値へ戻す |
| `in_forward`、`in_backward` | 局所演算が実行されている文脈。別の部品から呼ばれた状況を識別する |
| `preserve_weakref_obj` | 真なら出力の強参照も保持する。グラフの接続規則は同じ |
| `enable_debug_print` | 順伝播、世代、走査などの診断表示を有効にする |

微分を有効にすると、`np.hdarray` で変数を作れる。勾配を求めるときは、`from pyaino import nucleus` でモジュールを読み込み、`nucleus.gradient(y, x)` を呼ぶ。

`HDArray` の基底クラスは `nucleus` の読み込み時に決まる。配列ライブラリや演算子の切り替えを検証するときは、常設試験と同様にプロセスを分けると、先に読み込んだモジュールや設定の影響を切り分けられる。

### 11.2　OperatorOverload と四つの状態 ID

#### 式に書いた乗算が Mul の呼び出しになるまで

第1章では、`x * x` と書くだけで、二つの入力と一つの出力を持つ `Mul` が計算グラフに現れた。このとき Python の乗算と pyaino の演算部品を結び付けるのが `OperatorOverload` である。

`x` が `HDArray` なら、`x * x` の計算には `HDArray.__mul__` が使われる。`set_derivative(True)` で通常微分を有効にすると、`HDArray.__mul__` に `Functions.mul` が割り当てられる。`Functions.mul(x, x)` は `Mul()(x, x)` を実行するので、ここから先は第5章の `Function.forward()` の手順で進む。高階微分では同じ乗算に `HDFunctions.mul` が対応する。

置き換えるのは `HDArray` **クラスのメソッド** である。先に作っておいた `HDArray` にも切り替えが及ぶ。普通の `ndarray` 同士の乗算には、その配列ライブラリの演算が使われる。対象には乗算や加算のほか、添字参照の `__getitem__`、形状を変える `reshape`、集約する `sum` や `mean` などもある。

#### 置き換えを指示する側と、演算の対応を定める側

`nucleus.OperatorOverload(state=True, HDF=False)` の `state` は有効化するか停止するかの指示である。`HDF` は使用する `OverloadContents` を選ぶ。`False` なら [Functions.py](../pyaino/Functions.py)、`True` なら [HDFunctions.py](../pyaino/HDFunctions.py) の定義を使う。

| `OverloadContents` の処理 | 乗算で行うこと |
|---|---|
| `save()` | 元の `HDArray.__mul__` を `HDArray.original_mul` に保存する |
| `overload()` | 選んだモジュールの `mul` を `HDArray.__mul__` に設定する |
| `recover()` | 保存した `HDArray.original_mul` を `HDArray.__mul__` に戻す |

#### ID 0、1、2、3 の読み方

現在の状態を表す整数が `Config.operator_state` である。元のメソッドを保存済みなら 1、置き換えが有効なら 2 として、その和を取ると各 ID の意味が分かる。二進表記では下位の桁が保存の有無、上位の桁が置き換えの有無に対応する。

| ID | 二進表記 | 保存済み | 有効 | 意味 |
|---:|:---:|:---:|:---:|---|
| 0 | `00` | いいえ | いいえ | 初期状態。最初のインスタンス生成時に保存する |
| 1 | `01` | はい | いいえ | 元の演算を使う。再び有効にできる |
| 2 | `10` | いいえ | はい | 戻す先が未保存のため不正。インスタンス生成時に例外となる |
| 3 | `11` | はい | はい | `HDArray` の演算を pyaino の部品に委ねる |

最初に通常微分を有効にすると、`OperatorOverload` の生成時に `save()` で **0 → 1**、続く呼び出しで `overload()` により **1 → 3** と進む。停止すると `recover()` で **3 → 1** となる。保存済みのメソッドはそのまま残るため、以後は **1 と 3 の間** を行き来する。停止中にもう一度停止しても、また有効なときにもう一度有効化しても、ID は変化しない。

**通常微分と高階微分は、どちらも有効時の ID が 3 である。** 3 のまま別の `HDF` を指定しても、`overload()` は再実行されない。同じプロセスで通常微分から高階微分へ移るときは、`set_derivative(False)` でいったん 1 に戻してから `set_higher_derivative(True)` を呼ぶ。逆方向は `set_higher_derivative(False)`、`set_derivative(True)` の順にする。

#### 継続して切り替える場合と、with の中だけ切り替える場合

`OperatorOverload(True)()` の最初の括弧でインスタンスを作り、次の括弧で `__call__()` を実行する。切り替えた状態は呼び出し後も続く。`nucleus.operator_overload()` はこの呼び出しの簡略形である。通常のユーザプログラムでは、微分のモードやグラフ生成の設定も一緒に行う `set_derivative()` または `set_higher_derivative()` を使う。

`with` で使う場合、初回の保存処理を済ませた時点の ID を `self.operator_state` に控え、`__enter__()` で指示を適用する。`__exit__()` は控えておいた ID に従う。例えば 3 から停止した場合は終了時に再び有効にする。既に 1 のところでさらに停止を指定した場合は、終了時にも 1 のままにする。このため、内側で停止を重ねても外側の停止が保たれる。

| 生成直前の ID | `with` での指定 | 実行中 | 終了後 |
|---:|---|---:|---:|
| 3 | `OperatorOverload(False)` | 1 | 3 |
| 1 | `OperatorOverload(False)` | 1 | 1 |
| 1 | `OperatorOverload(True)` | 3 | 1 |
| 3 | `OperatorOverload(True)` | 3 | 3 |
| 0 | `OperatorOverload(False)` | 1 | 1 |
| 0 | `OperatorOverload(True)` | 3 | 1 |

**初回の保存と、一時的な有効化は別々に扱う。** ID 0 から始める場合、まず `save()` で元のメソッドを保存し、ID 1 を復帰先として控える。`with OperatorOverload(True)` に入ると 3、抜けると 1 になる。保存済みのメソッドは次回も使える。第10章の `CompositFunction` を最初に呼び出した場合も、内部の順伝播が終わると通常の配列演算に戻る。続いて `set_higher_derivative(True)` を呼ぶと、ID 1 から `HDFunctions` の演算子が有効になる。

#### 演算子と計算グラフの関係

演算子の置き換えは「`x * x` からどの演算を呼ぶか」を決める。`Config.create_graph` は「呼ばれた部品の入出力をグラフにつなぐか」を決める。二つを別々に扱う理由は、同じ `x * x` でも、実行する場所によって必要な処理が違うからである。

| 実行する場所 | ID の動き | その理由 |
|---|---|---|
| 通常微分での `Function.__forward__()` と `__backward__()` の実装部分 | 3 のまま | 位置入力や出力勾配を `ndarray` のビューにして渡す。内部の乗算は配列演算になる |
| 高階微分での `HDFunction` の `__forward__()` | 3 → 1 → 3 | 元の `HDArray` を保持しながら、内部の演算子による再呼び出しを防ぐ |
| 高階微分での `HDFunction` の `__backward__()` | 3 のまま | `HDArray` に対する乗算などを微分可能な部品で実行し、次の微分に必要な接続を作る |

たとえば `HDFunctions.Mul.__forward__()` の中にも `x0 * x1` と書いてある。ここで乗算を有効にしたまま `HDArray` 同士を掛けると、再び `HDFunctions.Mul` を呼んでしまう。そこで順伝播の数値を求める間は置き換えを止める。逆伝播では、入力に応じて勾配が変わる。その式の乗算を次の微分で辿るために、置き換えを有効にしておく。

次の例は新しい Python プロセスで実行する。停止中にも `Functions.mul` を明示的に呼べば、`create_graph` が真なので `Mul` の接続が作られる。

```python
from pyaino.Config import *

assert Config.operator_state == 0
set_derivative(True)
from pyaino import nucleus
from pyaino import Functions as F

x = np.hdarray([2.0], dtype=Config.dtype)
assert Config.operator_state == 3
assert type(x).__mul__ is F.mul

with nucleus.OperatorOverload(False):
    assert Config.operator_state == 1
    assert type(x).__mul__ is type(x).original_mul
    assert Config.create_graph
    y = F.mul(x, x)
    assert isinstance(next(iter(y.creator)), F.Mul)

assert Config.operator_state == 3
assert type(x).__mul__ is F.mul
y.backtrace()
assert x.grad.item() == 4
set_derivative(False)
assert Config.operator_state == 1
```

### 11.3　Function の初期状態と `reset_io()`

`Function.__init__(self)` は最初に `generation` を 0 にする。派生クラスですでに `config` を定義していればその値を保ち、未定義なら `None` にする。この `config` は層ごとの設定であり、モジュールの `Config` とは別である。最後に `self.reset_io()` を呼ぶ。

次の8属性は、インスタンスを作ったときと、`Function.forward()` に入ったときに同じ値に戻る。

| 属性 | 初期値 | 今回の演算で設定する内容 |
|---|---|---|
| `inputs` | `None` | グラフを作るときに入力変数の実体を保持する |
| `outputs` | `None` | グラフに接続した出力変数への弱参照を保持する |
| `outputs_copy` | `None` | 強参照を残す設定のときに出力リストを浅く複製する |
| `output_shapes` | `None` | グラフ生成の有無にかかわらず出力順に形状を記録する |
| `graph_exist` | `False` | `ComputationGraph.build_graph()` が接続を終えると `True` になる |
| `called_in_forward` | `None` | 初期化直後に呼び出し時の `Config.in_forward` を記録する |
| `called_in_backward` | `None` | 初期化直後に呼び出し時の `Config.in_backward` を記録する |
| `io_aliases` | `()` | 内部呼び出しで保存された入出力の別名属性名を保持する |

`reset_io()` は `config` と `generation` を変更しない。グラフを接続するたびに、関数の世代は `build_graph()` が入力の世代から決める。今回グラフを作ったかどうかは `graph_exist` で確認する。

`io_aliases` を空にする操作は、記録していた属性名を忘れるだけである。記録した属性の参照を外す処理は `release_io_aliases()` が担う。部品が局所計算のために保持する `self.x` などの管理や、変数の勾配の初期化も `reset_io()` の役割には含まれない。

### 11.4　補助処理と互換名

| 名前 | 処理と注意点 |
|---|---|
| `as_tuple(x)` | タプルはそのまま、リストはタプル、それ以外は一要素タプルにする |
| `asndarray(x)` | 選択中の `np.ndarray` ならそのまま返す。派生クラスも該当する。ほかは配列化を試し、必要に応じ `get()` や `tolist()` を使う。HDArray を必ず外す関数ではない |
| `XArray(data)` | 演算子の置き換え対象から外す目的の配列派生クラス。`name` を引き継ぐ。通常の `Function` の現在の受け渡しには `ndarray` ビューを使う |
| `BacktraceGraph`、`backtrace_graph` | それぞれ `ComputationGraph` と `computation_graph` の互換名。同じクラスと同じインスタンスを指す |
| `fix_inconsistent_variable(f, x)` | 想定外の入力を `HDArray` に包み直し、警告と ID の更新を行う補助処理。新しい変数を返すので、元の外部変数の同一性まで回復する保証はない |
| `print_data_class_etc(xs, comment=None)` | 変数の ID、型、値、世代、生成元を表示する |
| `f.generate_dot_graph(var_set=None, verbose=False)` | 関数一つとその入出力の DOT 断片と、記述済み変数の ID 集合を返す。`_dot_var` は変数ラベルを作る。この版の `verbose=True` には未定義の `f` を参照する箇所がある |
| `debug_print()` | `Config.enable_debug_print` が真のときに、順伝播、逆伝播、グラフの接続や走査などの診断情報を表示する |

<a name="s12"></a>

## 12　試験と動作の切り分け

### 12.1　常設試験を実行する

導入済みの pyaino を対象に、IDLE で `pyaino/test/test_nucleus.py` を開いて F5 を押すか、次のいずれかを実行する。`assert` を使うので Python の最適化オプションは付けない。

```console
python -m pyaino.test.test_nucleus
python -m pyaino.test.test_nucleus numpy
python -m pyaino.test.test_nucleus cupy
```

引数を省くと NumPy と導入済みの CuPy が対象になる。最初に `Testing:` の行で、読み込まれた `nucleus.py` を確認する。各組は別プロセスで動く。数値判定の件数とプロセスの終了コードを確認する構成で、画面に結果を出す。

### 12.2　実機での確認結果

常設試験は計74件である。以下の表は Windows 実機で確認した70件を示す。演算子の初回切り替えを調べる4件は別に示す。

Windows 上の Python 3.12.8 で、インストールした pyaino の `test_nucleus.py` を実行した。CuPy の試験には NVIDIA GeForce RTX 2070（CC 7.5）を使用した。

| 試験群 | 主な確認内容 | NumPy 2.2.6 | CuPy 13.3.0 |
|---|---|---:|---:|
| derivative | 通常微分、ビュー、演算子、複合式 | 14/14 | 14/14 |
| higher_derivative | 単独の部品と合成した式の高階微分 | 11/11 | 11/11 |
| state | 走査順、再入、例外時の記録、内部呼び出し | 5/5 | 5/5 |
| backtrace | 独立した走査、合流、起点、単一出力の CompositFunction | 9/9 | 9/9 |
| EntropyDivergence | AttentionCore と PairwiseGap | 1/1 | 1/1 |
| JSDivergence | AttentionCore と PairwiseGap | 1/1 | 1/1 |
| graph | 接続、勾配の授受、登録先、None、二出力の4通り | 9/9 | 9/9 |
| graph_hd | 起点の勾配の同一性、`nucleus.gradient()` の反復 | 2/2 | 2/2 |
| independent | 入出力の検査、独立した走査、入れ子の逆伝播と停止時の記録 | 8/8 | 8/8 |
| grad_graph | 勾配の接続、混在する経路、生成元と複数出力の弱参照 | 10/10 | 10/10 |
| **実機確認分** | | **70/70 PASS** | **70/70 PASS** |

通常部品の順伝播・逆伝播の内側では、どちらも `ndarray`、演算子状態は両方 3 だった。AttentionCore の二組では、どちらの環境でも比較した `gq, gk, gv` の最大絶対差はすべて 0 だった。二組は独立したプロセスで実行しており、同一プロセスで二方式を連続実行した場合の終了時挙動はこの結果に含まない。

#### 演算子の初回切り替えを確認する4件

`operator` と `operator_composite` はそれぞれ新しいプロセスで ID 0 から始める。状態番号と `HDArray.__mul__` の実体の両方を確認する。

| 試験 | 確認すること |
|---|---|
| 初回の有効化 | 最初の `with` を抜けると ID 1 に戻り、元の乗算を使える |
| 入れ子と例外 | 内側の一時停止中に例外が発生しても、内側を抜けると 3、外側を抜けると 1 に戻る |
| 合成関数の初回実行 | `CompositFunction` の内部だけ乗算を有効にし、外側の設定を保って逆伝播できる |
| 高階微分への切り替え | 合成関数の実行後に `HDFunctions.mul` が選ばれ、x = 2 で二乗の一階微分が 4、二階微分が 2 になる |

Python 3.12.16、NumPy 2.3.5 ではこれらを含む74件すべてが合格した。CuPy でのこの4件は未確認である。

#### グラフの接続と独立した走査の試験

上表の `independent` に含まれる8件を以下に示す。

| 試験 | 確認したこと |
|---|---|
| 1　静的メソッドによる接続 | クラスから直接呼べる。入力が世代4なら関数は4、出力は5となり、既存の走査記録は変わらない |
| 2　順伝播からの呼び出し | `Function.forward()` はグローバルなインスタンスを経由せずクラスから接続する |
| 3　別々の合成関数 | 二つの合成関数と通常の走査で、三者の記録が互いに独立している |
| 4　外側でグラフ生成が有効な場合 | 通常の走査で微分でき、専用の走査記録は空のまま。明示的な `backward()` は例外になる |
| 5　分岐と内部走査 | 第10章の例で初期勾配 1 に対して入力勾配 5。内部走査の前後で外側の状態が一致する |
| 6　重み付きの分岐 | 初期勾配 3 に対して入力勾配 15。直接の経路から届いた 3 も残る |
| 7　内部での例外 | 内外の `current_func` にそれぞれ処理中の関数が残り、二組の走査記録を独立に調べられる |
| 8　停止後の再入 | 同じインスタンスへの再入を拒否し、内外の走査記録と勾配を保つ |

#### 勾配の計算グラフを確認する10件

| 試験 | 確認したこと |
|---|---|
| 1・2　生成元のない勾配 | `ndarray` から生成元のない `HDArray` の登録先を作れる。生成元が空の `HDArray` からも世代の最大値を反映する |
| 3・4　接続時の検査 | 登録先 `x.grad` と接続元 `gx` をそれぞれ検査する |
| 5・6　異なる種類の勾配の合流 | 線形の項と二乗の項のどちらを先に登録しても、一階微分が 7、二階微分が 2 になる |
| 7　生成元の合流 | 複数の生成元を登録し、それぞれの出力から登録先を参照できる |
| 8〜10　複数出力 | 第1出力、第2出力の各位置で対象だけを差し替える。他方の参照先が解放済みでも位置を維持する |

### 12.3　想定と違うとき、最初に見る場所

| 症状 | 調べる順序 |
|---|---|
| 出力から入力へ戻れない | 出力の `creator` と `generation`、順伝播時の `create_graph`、元の入力が `HDArray` だったかを確認する |
| 前回の勾配が残って見える | 直後の `seen_var` を見る。未到達と、届いたゼロとを区別する |
| 合流した勾配が小さい | 同じ値を別々の変数で包んでいないか、同じ入力が出るすべての位置に勾配を返したかを確認する |
| 二階微分で経路が途切れる | 一回目の勾配の `creator` と、逆伝播で使った保存入力・出力の同一性を確認する |
| 明示的な逆伝播で形状が合わない | 直前の `output_shapes`、渡した勾配の個数、同一インスタンスの再使用を確認する |
| 走査中に例外になった | `current_func` で停止した関数を特定し、`seen_var` で勾配の到達範囲を調べる。`seen_func` は発見済みの記録である。内部走査があればそちらも確認する |

### 12.4　モデルを組み立てるときの判断

利用者が順伝播の組み合わせを試すときは、まず普通の Python 関数に書く。それだけで、実際に使った部品の逆伝播を `ComputationGraph` がつないでくれる。呼び出し順や合算の方法を部品内で決められるところは、提供者が `Function` にまとめ、外側から一つの演算として扱えるようにする。さらに勾配を微分したい経路には `HDFunction` を使い、逆伝播の式にも必要な接続を残す。

このどの場面でも、`HDArray` が変数を表し、`Function` が入出力を含めて演算を実行し、`ComputationGraph` が計算グラフをつなぎ、辿る。明示的に逆伝播を指示する場合も、グラフに任せる場合も、同じ演算部品の `backward()` に出力勾配を渡せば、入力勾配を受け取れる。
