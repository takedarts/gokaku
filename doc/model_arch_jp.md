# 深層学習モデルの構造の仕様

Gokakuが使用する深層学習モデルの基本構造は以下の通りである。

- 「STEMブロック -> BACKBONEブロック -> HEADブロック」の構造を持つ。
- BACKBONEブロックではResidual構造で構成される`TransformerBlock`を使用する。
- `MultiHeadSelfAttention`は`ATTN_CHANNELS`にチャンネル数を変更して計算を実行する。
- `MultiLayerPerceptron`は`MLP_CHANNELS`にチャンネル数を変更して計算を実行する。
- 特徴量へ適用する学習可能な倍率は、基準値`1`と差分`gamma`を用いて`1 + gamma`とする。

モデルの入力値と出力値の詳細は[model_spec_jp.md](model_spec_jp.md)に記載している。

## 定数とハイパーパラメータ

モデルの入出力に関する定数は以下の通りである。

| 名前 | 値 | 説明 |
| --- | --- | --- |
| `BOARD_SIZE` | `9` | 盤面の一辺の大きさ |
| `MODEL_FEATURE_NUM` | `83` | 盤面情報の特徴量数 |
| `MODEL_INFO_NUM` | `93` | ゲーム情報の特徴量数 |
| `MODEL_POLICY_NUM` | `82` | 1座標あたりの着手方向の数 |
| `MODEL_VALUE_NUM` | `9` | Valueの出力数 |
| `MODEL_FEATURE_SIZE` | `MODEL_FEATURE_NUM * BOARD_SIZE * BOARD_SIZE` | 盤面情報の入力要素数 |
| `MODEL_INFO_SIZE` | `MODEL_INFO_NUM` | ゲーム情報の入力要素数 |

モデルの規模を決めるハイパーパラメータは以下の通りである。

| 名前 | 説明 |
| --- | --- |
| `CHANNELS` | モデル全体のチャンネル数 |
| `BLOCKS` | `TransformerBlock`の個数 |
| `RATIO` | Bottleneck比率 |
| `GROUPS` | `Linear`の計算を分割するグループ数 |

## 内部チャンネル数

内部で使用するチャンネル数は`CHANNELS`と`RATIO`から計算する。

計算式：

```text
ATTN_CHANNELS = max(int(CHANNELS / RATIO), 1)
HEAD_CHANNELS = ATTN_CHANNELS // HEADS
MLP_CHANNELS = max(int(1.5 * CHANNELS / RATIO), 1)
POLICY_CHANNELS = max(int(CHANNELS / 2), 1)
VALUE_CHANNELS = max(int(CHANNELS / 4), 1)
```

Attentionのヘッド数は次の計算式で求める。

```text
if ATTN_CHANNELS % 32 == 0:
    HEADS = ATTN_CHANNELS // 32
else:
    HEADS = 1
```

次の条件を満たさない場合は例外を発生させる。

```text
CHANNELS % GROUPS == 0
ATTN_CHANNELS % GROUPS == 0
MLP_CHANNELS % GROUPS == 0
HEAD_CHANNELS % 4 == 0
```

## モデル全体

### 入力

入力値を盤面情報とゲーム情報へ分割する。

- 入力値の先頭`MODEL_FEATURE_SIZE`個を盤面情報、残りの`MODEL_INFO_SIZE`個をゲーム情報とする。
- 盤面情報の形式は`(batch_size, MODEL_FEATURE_NUM, BOARD_SIZE, BOARD_SIZE)`となる。
- ゲーム情報の形式は`(batch_size, MODEL_INFO_NUM)`となる。

構造：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 1000, "useMaxWidth": false}}}%%
flowchart TD
    input["input: (batch_size, MODEL_FEATURE_SIZE + MODEL_INFO_SIZE)"] --> stem["STEM block"]
    stem --> backbone["BACKBONE block"]
    backbone --> head["HEAD block"]
    head --> output["output: (batch_size, 2 * MODEL_POLICY_NUM * BOARD_SIZE * BOARD_SIZE + MODEL_VALUE_NUM)"]
```

### 計算

計算対象となるTensorの形式はトークン列とする。
- トークン列の形式は`(batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)`となる。

トークンの並び順（`row`と`column`は盤面形式のTensorの第3次元と第4次元の位置を表す）：

```text
token_index = row * BOARD_SIZE + column
row = token_index // BOARD_SIZE
column = token_index % BOARD_SIZE
```

### 出力形式

Policy、ReplyおよびValueを1次元に結合して出力する。
- Policy、Reply、勝率、勝敗の確信度、終了理由は確率で出力する。
- 終局までの手数は実数値で出力する。
- 出力形式は`(batch_size, 2 * MODEL_POLICY_NUM * BOARD_SIZE * BOARD_SIZE + MODEL_VALUE_NUM)`とする。

## `STEM`ブロック

盤面情報とゲーム情報からBACKBONEへ入力するトークン列を作成する。

- 盤面情報へbiasなしの3x3 `Conv2d`を適用する。
- `Conv2d`の出力を`BOARD_SIZE * BOARD_SIZE`個のトークンへ変換する。
- 各トークンの特徴量数は`CHANNELS`とする。
- ゲーム情報へbiasなしの`Linear`を適用する。
- ゲーム情報の特徴量をトークン方向へbroadcastする。
- broadcast後のゲーム情報を盤面トークンへ要素ごとに加算する。
- 出力形式は`(batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)`とする。

構造：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 1000, "useMaxWidth": false}}}%%
flowchart TD
    boardInput["board input: (batch_size, MODEL_FEATURE_NUM, BOARD_SIZE, BOARD_SIZE)"] --> board["Conv2d(MODEL_FEATURE_NUM, CHANNELS, kernel_size=3, padding=1, bias=False)"]
    board --> reshape_to_tokens1["reshape to tokens"]

    infoInput["info input: (batch_size, MODEL_INFO_NUM)"] --> info["Linear(MODEL_INFO_NUM, CHANNELS, bias=False)"]
    info --> reshape_to_tokens2["reshape to tokens"]

    reshape_to_tokens1 --> add["elementwise add"]
    reshape_to_tokens2 --> add
    add --> output["output: (batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)"]
```

## `BACKBONE`ブロック

STEMの出力からHEADへ入力する特徴量を作成する。

- `TransformerBlock`を`BLOCKS`個積み重ねる。
- 各ブロックの入出力形式は`(batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)`とする。

構造：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 1000, "useMaxWidth": false}}}%%
flowchart TD
    input["input: (batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)"] --> block1["TransformerBlock()"]
    block1 --> dots["..."]
    dots --> blockN["TransformerBlock()"]
    blockN --> output["output: (batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)"]
```

### `TransformerBlock`モジュール

MLP、Attention、MLPを組み合わせたResidual構造とする。

- 入力形式は`(batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)`とする。
- 出力形式は`(batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)`とする。
- 前段と後段の`MultiLayerPerceptron`は同じ構造を持ち、パラメータは共有しない。
- 入力を前段の`MultiLayerPerceptron`へ入力する。
- 前段の`MultiLayerPerceptron`の出力を入力へ要素ごとに加算する。
- 加算結果を`MultiHeadSelfAttention`へ入力する。
- `MultiHeadSelfAttention`の出力をAttentionへの入力へ要素ごとに加算する。
- 加算結果を後段の`MultiLayerPerceptron`へ入力する。
- 後段の`MultiLayerPerceptron`の出力を加算結果へ要素ごとに加算する。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 1000, "useMaxWidth": false}}}%%
flowchart TD
    input["input: (batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)"] --> mlp1["MultiLayerPerceptron"]
    input --> add1["elementwise add"]
    mlp1 --> add1
    add1 --> attn["MultiHeadSelfAttention"]
    add1 --> add2["elementwise add"]
    attn --> add2
    add2 --> mlp2["MultiLayerPerceptron"]
    add2 --> add3["elementwise add"]
    mlp2 --> add3
    add3 --> output["output: (batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)"]
```

### `RMSNorm`モジュール

各トークンを最終次元の二乗平均平方根で正規化し、チャンネルごとの倍率を適用する。

- 入出力形式は`(batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)`とする。
- `gamma`は基準倍率`1`からの学習可能な差分とし、形式は`(CHANNELS,)`とする。
- `eps`は`1e-6`とする。
- biasは使用しない。
- Attentionの入力と、前段および後段MLPの入力・出力に適用する。
- 各`RMSNorm`のパラメータは共有しない。

計算式：

```text
normalized = input / sqrt(mean(input ** 2, dim=-1, keepdim=True) + eps)
output = normalized * (1 + gamma)
```

### `MultiHeadSelfAttention`モジュール

トークン列へゲート付きAttentionを適用する。

- 入力形式は`(batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)`とする。
- 出力形式は`(batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)`とする。
- 入力された各トークンへ`RMSNorm`を適用する。
- 独立したbiasなしLinearで`query`、`key`、`value`、`gate`を作成する。
  - `query`、`key`、`value`、`gate`のチャンネル数は`ATTN_CHANNELS`とする。
- `query`、`key`、`value`を`HEADS`個のヘッドへ分割する。
- `query`と`key`へ学習可能な2D Rotary Positional Encodingを適用する。
- 全トークンを対象にscaled dot-product attentionを計算する。
  - `scale`は指定せず、`1 / sqrt(HEAD_CHANNELS)`（デフォルト値）を使用する。
- ヘッドを結合する。
- Attention出力へ`sigmoid(gate)`を要素ごとに乗算する。
- biasなしLinearでチャンネル数を`CHANNELS`へ変換する。
- `GROUPS`で指定された数のグループに分割して計算を実行する。
  - `GROUPS == 1`の場合は`Linear`を用いた通常の計算となる。
  - `GROUPS > 1`の場合は`Conv1d`を用いてグループごとの計算を実行する。
- Attentionの計算の分割は`HEADS`単位で行われる（`GROUPS`は考慮しない）。
- Grouped Query Attention、QK-NormおよびAttention Biasは使用しない。

構造：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 1000, "useMaxWidth": false}}}%%
flowchart TD
    input["input: (batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)"] --> norm["RMSNorm(CHANNELS, eps=1e-6)"]
    norm --> query["Linear(CHANNELS, ATTN_CHANNELS, groups=GROUPS, bias=False)"]
    norm --> key["Linear(CHANNELS, ATTN_CHANNELS, groups=GROUPS, bias=False)"]
    norm --> value["Linear(CHANNELS, ATTN_CHANNELS, groups=GROUPS, bias=False)"]
    norm --> gate["Linear(CHANNELS, ATTN_CHANNELS, groups=GROUPS, bias=False)"]

    query -->|query| head_query["reshape to heads"]
    key -->|key| head_key["reshape to heads"]
    value -->|value| head_value["reshape to heads"]

    head_query --> rope["LearnableRotaryPositionalEncoding2D"]
    head_key --> rope
    rope --> sdpa["scaled dot product attention"]
    head_value --> sdpa
    sdpa --> concat["concatenate heads"]

    gate -->|gate| sigmoid["sigmoid"]
    concat --> multiply["elementwise multiply"]
    sigmoid --> multiply
    multiply --> out["Linear(ATTN_CHANNELS, CHANNELS, groups=GROUPS, bias=False)"]
    out --> output["output: (batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)"]
```

### `LearnableRotaryPositionalEncoding2D`モジュール

2次元のRotary Positional Encodingを学習可能なパラメータを用いて計算する。

- 盤面上の行座標と列座標を使用する。
- `query`と`key`のチャンネルを2個ずつ組にして回転する。
- ヘッドおよびチャンネルの組ごとに、行方向と列方向の周波数を持つ。
- 周波数テンソルの第0要素を列方向、第1要素を行方向とする。

計算式：

```text
angle = row * row_frequency + column * column_frequency
```

### `MultiLayerPerceptron`モジュール

`SwiGLU`構造のMulti-Layer Perceptronとする。

- 入力形式は`(batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)`とする。
- 出力形式は`(batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)`とする。
- 入力されたトークンごとに`RMSNorm`を適用する。
- 2個のbiasなしLinearでチャンネル数`MLP_CHANNELS`の2個の値に変換する。
- 一方の値に`SiLU`を適用し、もう一方の値と要素ごとに乗算する。
- 要素ごとの乗算結果を盤面形式へ変換する。
- biasなしの`3x3 Depthwise Conv2d`を適用する。
- 盤面形式をトークン列へ変換する。
- biasなしLinearでチャンネル数を`CHANNELS`へ戻す。
- Linearの出力へ`RMSNorm`を適用する。
- `GROUPS`で指定された数のグループに分割して計算を実行する。
  - `GROUPS == 1`の場合は`Linear`を用いた通常の計算となる。
  - `GROUPS > 1`の場合は`Conv1d`を用いてグループごとの計算を実行する。
- 最後のLinearの計算はグループごとに分割せずに実行する。

構造：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 1000, "useMaxWidth": false}}}%%
flowchart TD
    input["input: (batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)"] --> norm1["RMSNorm(CHANNELS, eps=1e-6)"]
    norm1 --> value["Linear(CHANNELS, MLP_CHANNELS, groups=GROUPS, bias=False)"]
    norm1 --> gate["Linear(CHANNELS, MLP_CHANNELS, groups=GROUPS, bias=False)"]
    value --> act["SiLU"]
    act --> multiply["elementwise multiply"]
    gate --> multiply
    multiply --> reshape_board["reshape to board"]
    reshape_board --> conv["Depthwise Conv2d(MLP_CHANNELS, MLP_CHANNELS, kernel_size=3, padding=1, groups=MLP_CHANNELS, bias=False)"]
    conv --> reshape_tokens["reshape to tokens"]
    reshape_tokens --> out["Linear(MLP_CHANNELS, CHANNELS, bias=False)"]
    out --> norm2["RMSNorm(CHANNELS, eps=1e-6)"]
    norm2 --> output["output: (batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)"]
```

## `HEAD`ブロック

BACKBONEの出力をPolicy、ReplyおよびValueへ変換する。

- `PolicyHead`と`ValueHead`を使ってPolicy、ReplyおよびValueを作成する。
- 入力形式は`(batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)`とする。
- 入力のトークン列を盤面形式`(batch_size, CHANNELS, BOARD_SIZE, BOARD_SIZE)`へ変換する。
- 盤面形式の入力へ`BatchNorm2d`を適用する。
- `BatchNorm2d`は`affine=False`とし、学習可能なスケールとbiasを持たない。
- 学習可能なスケールとbiasは後続の`FixedScaleBias`で適用する。
- `BatchNorm2d`の出力をトークン列`(batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)`へ変換する。
- トークン列へ`FixedScaleBias`を適用する。
- `FixedScaleBias`の後に活性化関数`GELU`を適用する。
- 処理後の特徴量を`PolicyHead`と`ValueHead`へ入力する。
- `PolicyHead`と`ValueHead`の出力を1次元に結合する。

構造：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 1000, "useMaxWidth": false}}}%%
flowchart TD
    input["input: (batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)"]
    input --> board["reshape to board"]
    board --> norm["BatchNorm2d(CHANNELS, eps=1e-4, affine=False)"]
    norm --> tokens["reshape to tokens"]
    tokens --> scale["FixedScaleBias(CHANNELS, 1 / sqrt(BLOCKS + 1))"]
    scale --> act["GELU"]
    act --> policy["PolicyHead"]
    act --> value["ValueHead"]
    policy --> concat["concatenate"]
    value --> concat
    concat --> output["output: (batch_size, 2 * MODEL_POLICY_NUM * BOARD_SIZE * BOARD_SIZE + MODEL_VALUE_NUM)"]
```

### `FixedScaleBias`モジュール

入力値に固定係数、学習可能な倍率およびbiasを適用する。

- `gamma`はチャンネルごとの基準倍率`1`からの学習可能な差分とする。
- `beta`はチャンネルごとの学習可能なbiasとする。
- `gamma`と`beta`の形式は`(CHANNELS,)`とする。
- `SCALE`は固定係数とし、`1 / sqrt(BLOCKS + 1)`とする。

計算式：

```text
output = input * SCALE * (1 + gamma) + beta
```

### `ChannelBias`モジュール

入力値に学習可能なbiasを適用する。

- `beta`はチャンネルごとの学習可能なbiasとする。

計算式：

```text
output = input + beta
```

### `PolicyHead`モジュール

トークン列の特徴量からPolicyとReplyを作成する。

- 入力形式は`(batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)`とする。
- Policyの形式は`(batch_size, MODEL_POLICY_NUM, BOARD_SIZE * BOARD_SIZE)`とする。
- Replyの形式は`(batch_size, MODEL_POLICY_NUM, BOARD_SIZE * BOARD_SIZE)`とする。
- biasなしLinearでチャンネル数を`POLICY_CHANNELS`に変換する。
- `ChannelBias`と`GELU`を適用する。
- biasなしLinearでチャンネル数を`2 * MODEL_POLICY_NUM`に変換する。
- 出力をPolicyとReplyへ分割し、着手方向、トークンの順に並べ替える。

構造：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 1000, "useMaxWidth": false}}}%%
flowchart TD
    input["input: (batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)"] --> fc["Linear(CHANNELS, POLICY_CHANNELS, bias=False)"]

    fc --> bias["ChannelBias(POLICY_CHANNELS)"]
    bias --> act["GELU"]
    act --> out["Linear(POLICY_CHANNELS, 2 * MODEL_POLICY_NUM, bias=False)"]

    out --> rearrange["reshape and transpose"]
    rearrange --> output["output: (batch_size, 2 * MODEL_POLICY_NUM * BOARD_SIZE * BOARD_SIZE)"]
```

PolicyとReplyの確率を出力する。

- PolicyとReplyの全着手候補（着手方向×トークン）へsoftmaxを適用する。

### `ValueHead`モジュール

トークン列の特徴量からValueを作成する。

- 入力形式は`(batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)`とする。
- 出力形式は`(batch_size, MODEL_VALUE_NUM)`とする。
  - 勝率を1個出力する。
  - 勝敗の確信度を1個出力する。
  - 終局までの手数を1個出力する。
  - 終了理由を6個（後手/先手詰み、先手/後手入玉、千日手、最長手数）出力する。
- biasなしLinearでチャンネル数を`VALUE_CHANNELS`に変換する。
- 変換後の特徴量へ`ChannelBias`と`GELU`を適用する。
- 全トークンの特徴量の平均値を計算する。
- biasありLinearでチャンネル数を`VALUE_CHANNELS`に変換する。
- Linearの出力へ`GELU`を適用する。
- biasありLinearでチャンネル数を`MODEL_VALUE_NUM`に変換する。

構造：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 1000, "useMaxWidth": false}}}%%
flowchart TD
    input["input: (batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)"]
    input --> fc1["Linear(CHANNELS, VALUE_CHANNELS, bias=False)"]
    fc1 --> bias["ChannelBias(VALUE_CHANNELS)"]
    bias --> act1["GELU"]
    act1 --> mean["mean over tokens"]
    mean --> fc2["Linear(VALUE_CHANNELS, VALUE_CHANNELS, bias=True)"]
    fc2 --> act2["GELU"]
    act2 --> out["Linear(VALUE_CHANNELS, MODEL_VALUE_NUM, bias=True)"]
    out --> output["output: (batch_size, MODEL_VALUE_NUM)"]
```

出力値を以下のように変換する。

- 勝率と勝敗の確信度へsigmoidを適用する。
- 終了理由へsoftmaxを適用する。
- 終局までの手数は変換せずに出力する。
