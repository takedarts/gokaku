# Gokaku
[English](./README.md) | [Japanese](./README_JP.md)

## 概要
Gokakuはランダム着手の棋譜からの深層強化学習を用いて作成されたコンピュータ将棋プログラムです。
Gokakuの深層学習モデルは盤面の81マスをそれぞれトークンとして扱うTransformer構造となっています。
各ブロックは学習可能な2次元Rotary Positional Encodingを用いたMulti-Head Self-AttentionとDepthwise Convolutionを含むMLPで構成されており、盤面全体の状況と駒同士の局所的な関係を効率よく把握できる構造となっています。
また、Gokakuの強化学習手順はKatagoやGumbel AlphaZeroを参考にして設計されており、効率よく多くのパターンを学習できるように設計されています。

Gokakuはコンピュータ囲碁プログラム[Maru](https://github.com/takedarts/maru)の兄弟プログラムです。
Gokakuの深層学習モデル・探索アルゴリズム・強化学習手順はMaruと同じ手法を用いています。
棋力向上の経過は[こちらのページ](https://takeda-lab.jp/gokaku/)で確認できます。

Gokakuを実行するためにはモデルファイルが必要です。
GokakuはExportedProgram形式のモデル（`.ep`）か、`src/compile.py`を使ってExportedProgramからコンパイルしたPT2パッケージ（`.pt2`）を使用します。
モデルファイルは[リリースページ](https://github.com/takedarts/gokaku/releases/tag/v2.4)で公開しています。

**注意** Gokaku version 2.4では、出力の形式を含めたモデルの仕様が変更されたため、Gokaku version 2.3以前のモデルは使用できません。

## 実行方法
Gokakuは以下のいずれかの方法で実行できます。
- [ソースファイルからの実行](#ソースファイルからの実行)
- [Dockerを使用した実行](#dockerを使用した実行)

バイナリファイルは提供していないため、ソースファイルからビルドして実行するか、Dockerイメージを使用して実行してください。
ただし、TensorRTを使用してGokakuを実行する場合は、ソースファイルからビルドする必要があります。

**注意** 現在、Windows（Visual Studio）環境ではモデルのコンパイルが正常に完了しない問題があるため、ソースファイルからビルドしたGokakuを実行できません。
Windows環境では[Dockerを使用した実行](#dockerを使用した実行)を利用してください。
そのため、Windows環境ではTensorRTを使用したGokakuの実行はできません。

## ソースファイルからの実行
### ビルド方法
このプログラムの大部分はCythonとC++によって記述されています。
Gokakuを実行するためにはプログラムをビルドして、探索や盤面評価を実行するモジュールを作成する必要があります。

まず、ビルドして実行するために必要となるモジュールをインストールします。
```
pip install numpy cython cmake
```

上記のモジュールに加えて、ビルドと実行のためにPyTorchが必要となります。
環境にインストールされているCUDAのバージョンなどを確認し、実行環境に応じたPyTorchをインストールしてください。
ROCmがインストールされている環境でも、ROCm対応のPyTorchをインストールすることでGokakuを実行できるはずです（ROCm環境での動作検証は行っていません・ROCm環境ではTensorRTを使用できません）。
```
pip install torch
```

TensorRTを使用してGokakuを実行する場合は、Torch-TensorRTもインストールしてください。
Torch-TensorRTがインストールされていない場合は、TensorRTをサポートしないモジュールがビルドされます。
```
pip install torch-tensorrt
```

次に、`src/build.py`を実行してCythonとC++のコードをビルドします。
Linux環境やMacOS環境では`make`が必要となります。
```
python src/build.py
```

コンパイルに成功すると`src/deepshogi/native`にコンパイルされたCythonモジュールが生成されます。

なお、オプション`--clean`を指定して`src/build.py`を実行すると生成されたファイルを削除します。
```
python src/build.py --clean
```

### 実行方法
起動スクリプト`src/run.py`を実行することでGokakuを起動できます。
引数にはExportedProgram形式のモデル（`.ep`）か、`src/compile.py`で作成したPT2パッケージ（`.pt2`）を指定します。
```
python src/run.py <model_file>
```

モデルは最初の`isready`コマンドを受け取ったときに読み込まれます。
ExportedProgramを指定した場合は、このときに実行デバイス向けのコンパイルを行うため、C++コンパイラが必要となり、時間もかかります。
起動のたびにコンパイルしないようにするには、`src/compile.py`で事前にコンパイルしてください（[モデルのコンパイル](#モデルのコンパイル)を参照）。

Gokakuの操作はUSI（Universal Shogi Interface）プロトコルを介して行います。
以下に簡単な操作例を示します。
```
% python src/run.py b10c512-1000.ep
usi
id name Gokaku 2.4
id author Atsushi Takeda
option name Threads type spin default 16 min 1
option name CheckSearchDepth type spin default 21 min 1
option name CheckSearchNode type spin default 20000 min 1
option name CheckNodeDepth type spin default 2 min 0
option name PucbConstantInit type spin default 160 min 0
option name PucbConstantBase type spin default 3200 min 0
option name PucbMinVisitsRate type spin default 0 min 0
option name MaxVisits type spin default 1000000 min 1
option name NyugyokuRule type combo default 27 var 27 var 24
option name DrawTurn type spin default 512 min 1
option name Visits type spin default 50 min 1
option name Extends type spin default 0 min 0
option name Timelimit type spin default 120000 min 0
option name Ponder type check default false
option name MultiPV type spin default 1 min 1
option name Criterion type combo default value var value var visits
option name ResignThreshold type spin default 2 min 0 max 100
option name ResignTurn type spin default 50 min 0
option name InitialTurn type spin default 4 min 0
option name InitialWidth type spin default 16 min 1
option name InitialTemperature type spin default 100 min 0
option name InitialValueDelta type spin default 1 min 0
option name InitialWhiteOnly type check default false
usiok
isready
readyok
usinewgame
go
info multipv 1 nodes 1 score cp -23 pv 3i3h
bestmove 3i3h
```

GokakuはUSIプロトコルに準拠しているため、[ShogiHome](https://sunfish-shogi.github.io/shogihome/)などのUSIプロトコルに対応したGUIのための将棋エンジンとして使用することができます。

起動スクリプトに`--help`オプションを指定すると、指定可能なオプションの一覧が表示されます。
```
python src/run.py --help
```

### モデルのコンパイル
`src/compile.py`を使って、ExportedProgram形式のモデルを実行デバイス向けのPT2パッケージへ事前にコンパイルできます。
```
python src/compile.py <exported-program-file> <pt2-file>
```

バックエンドはオプション`--backend`（`aoti`・`tensorrt`）で選択します。
デフォルトはAOTInductor（`aoti`）です。
`tensorrt`を使用するには、NVIDIA CUDAのGPUを搭載したLinux環境とTorch-TensorRTが必要です。
コンパイル対象のデバイスはオプション`--gpu`で指定します（CPUは`-1`）。
指定しない場合は、CUDA/ROCmのGPU 0、MPSのGPU 0、CPUの順に選択します。
デバイスの種類・GPUランタイム・精度・バッチサイズはPT2パッケージに保存され、`src/run.py`はモデルの読み込み時にそれらを使用するため、Gokakuの起動時に指定する必要はありません。
PT2パッケージは、コンパイルしたときと同じ種類のデバイスとランタイムでのみ使用できます。

作成したPT2パッケージを引数に指定して起動スクリプトを実行することで、Gokakuを起動できます。
```
python src/run.py <pt2-file>
```

バッチ次元を動的にしてexportしたExportedProgramであれば、コンパイル時に任意の精度（`--fp16`）とバッチサイズ（`--batch-size`）を指定できます。
バッチサイズを固定してexportしたExportedProgramの場合は、ExportedProgramに保存された精度とバッチサイズに一致させてください。
以下はGPU 0でTensorRT向けにモデルをコンパイルし、そのモデルを使用してGokakuを起動する例です（コンパイルは1度だけ行います）。
```
python src/compile.py --backend tensorrt --gpu 0 b10c512-1000.ep b10c512-1000.pt2
python src/run.py b10c512-1000.pt2
```

## Dockerを使用した実行

### CUDAを使用できる環境での実行
Gokakuを実行できるDockerイメージが用意されており、これを使用することで簡単にGokakuを実行できます（TensorRTはサポートしていません）。

GPUを使用してDocker版のGokakuを実行するためには、Version 13.2以降のCUDAに対応したNVIDIAドライバとNVIDIA Container Toolkitがインストールされている必要があります。

最初に実行する際にはDockerイメージをダウンロードする必要があります。
CUDAを使用することを想定したDockerイメージ `takedarts/gokaku:v2.4-cuda13.2` は、ダウンロードサイズ（圧縮後のサイズ）が約3.2GBとなっているため、ダウンロードに時間がかかる場合があります。
以下のコマンドを実行して、あらかじめDockerイメージをダウンロードしておくことをおすすめします。
```
docker pull takedarts/gokaku:v2.4-cuda13.2
```

ダウンロードしたDockerイメージで以下のコマンドを実行し、DockerからGPUにアクセスできることを確認してください。
GPUの情報が表示されれば、GPUを使用してDocker版のGokakuを実行できます（Windows環境では、Docker DesktopをインストールしてWSL2バックエンドを有効にする必要があります）。
```
docker run --rm --gpus all takedarts/gokaku:v2.4-cuda13.2 nvidia-smi
```

CUDAを使用できる環境で以下のコマンドを実行することで、GokakuのDockerイメージを実行できます。
```
docker run -iq --rm --gpus all -v .:/workspace takedarts/gokaku:v2.4-cuda13.2 /opt/run.sh <model_file>
```
オプション`--gpus`で使用するGPUを指定し、`-v .:/workspace`でカレントディレクトリをコンテナ内の`/workspace`にマウントします。
モデルファイルをカレントディレクトリ以下に置き、`<model_file>`にそのファイルパスを指定してください。

実行コマンドに続けてオプションを指定することもできます。
実行コマンドに`--help`を指定すると、指定可能なオプションの一覧が表示されます。
```
docker run -iq --rm --gpus all -v .:/workspace takedarts/gokaku:v2.4-cuda13.2 /opt/run.sh --help
```

### CPUでの実行
CPU（AMD64）での実行を想定したDockerイメージ `takedarts/gokaku:v2.4-cpu` も用意されています（ダウンロードサイズは約400MBで、CUDA版よりも小さくなっています）。
CPUで計算を実行する場合は以下のコマンドを実行してください。
```
docker run -iq --rm -v .:/workspace takedarts/gokaku:v2.4-cpu /opt/run.sh <model_file>
```

ARM64アーキテクチャのCPUで実行する場合は `takedarts/gokaku:v2.4-arm` のDockerイメージを使用してください。
```
docker run -iq --rm -v .:/workspace takedarts/gokaku:v2.4-arm /opt/run.sh <model_file>
```

### Dockerイメージでのモデルのコンパイル
ExportedProgram形式のモデル（`.ep`）を指定した場合は、起動するたびにモデルのコンパイルが行われます。
起動のたびにコンパイルしないようにするには、`/opt/compile.sh`を使用して、事前にモデルをPT2パッケージ（`.pt2`）にコンパイルしてください。
```
docker run -iq --rm --gpus all -v .:/workspace takedarts/gokaku:v2.4-cuda13.2 /opt/compile.sh <exported-program-file> <pt2-file>
```

作成したPT2パッケージを引数に指定して、Gokakuを起動できます。
```
docker run -iq --rm --gpus all -v .:/workspace takedarts/gokaku:v2.4-cuda13.2 /opt/run.sh <pt2-file>
```

CPU版とARM版のDockerイメージでも、同様に`/opt/compile.sh`を使用できます（その場合は`--gpus all`を指定する必要はありません）。
`/opt/compile.sh`は`src/compile.py`を実行するスクリプトで、`--fp16`や`--batch-size`などのオプションも指定できます（[モデルのコンパイル](#モデルのコンパイル)を参照）。
ただし、DockerイメージにはTorch-TensorRTが含まれていないため、コンパイルには常にAOTInductorが使用されます。

PT2パッケージは、コンパイルしたときと同じ種類のデバイスでのみ使用できます。
CUDA版のDockerイメージで作成したPT2パッケージはCUDA版で、CPU版やARM版のDockerイメージで作成したPT2パッケージはコンパイルしたときと同じ環境で使用してください。
作成されたPT2パッケージのファイルの所有者は、カレントディレクトリの所有者となります。

## 実行オプション
起動スクリプト`src/run.py`を実行する際に以下のオプションを指定できます。

| オプション                  | 説明                                              | デフォルト値          |
|-----------------------------|---------------------------------------------------|-----------------------|
| `--help`                    | 利用可能なオプション一覧を表示                    |                       |
| `--visits <N>`              | 探索の訪問数（探索木のノード数）                      | 50                    |
| `--extends <N>` | 再探索回数の上限 | 0 |
| `--max-visits <N>` | 探索の最大訪問数 | 1,000,000 |
| `--timelimit <N>`           | 思考時間の上限（秒）                        | 120                   |
| `--criterion <S>`           | 着手を選択する基準（`value`または`visits`）       | `value`               |
| `--ponder`                  | 先読みを有効にする                                | False                 |
| `--resign <R>`              | 投了するときの予想勝率                            | 0.02                  |
| `--min-turn <N>`            | 投了するときの最小ターン数                        | 50                   |
| `--initial-turn <N>`        | ランダムに着手する初期ターン数                    | 4                     |
| `--initial-width <N>`       | ランダムに着手するときの候補手の数                | 16                    |
| `--initial-temperature <N>` | ランダムに着手するときの温度パラメータ            | 1.0                   |
| `--initial-value-delta <R>` | ランダム着手で許容する勝率差 | 0.01 |
| `--initial-white-only` | 後手のみランダム着手を使用 | False |
| `--nyugyoku-rule <N>`       | 入玉ルールの点数（27または24）                    | 27                    |
| `--draw-turn <N>` | 引き分けとする手数 | 512 |
| `--check-search-depth <N>`  | 詰み探索ノードの深さ                              | 21                    |
| `--check-search-node <N>`   | 詰み探索ノードの数                                | 20,000                |
| `--check-node-depth <N>`    | 詰み探索を実行する探索ノードの深さ                | 2                     |
| `--pucb-constant-init <N>`  | PUCBの定数項の初期値                              | 1.6                   |
| `--pucb-constant-base <N>`  | PUCBの定数項の基数                                | 3200.0                |
| `--pucb-min-visits-rate <R>` | PUCBで優先する最低訪問率 | 0.0 |
| `--client-name <S>`         | 表示するクライアント名                            | `Gokaku`              |
| `--client-version <S>`      | 表示するバージョン情報                            | `2.4`                 |
| `--threads <N>`             | 探索に使用するスレッド数                          | 16                    |
| `--gpus <N>`                | 使用するGPUのID（複数指定する場合はコンマ区切り・CPUは-1）。`.ep`は先頭のデバイスでコンパイル | `.ep`は先頭のGPUと同じ機種のすべてのGPU、`.pt2`は適合するすべてのデバイス |
| `--threads-per-gpu <N>`     | GPUごとに使用する推論スレッド数                   | 2                     |
| `--cache-size <N>`          | 推論結果のキャッシュサイズ                        | visits |
| `--verbose`                 | 標準エラー出力へのログ出力を有効にする            | False                 |

### 訪問回数・探索延長・思考時間
- 以下の条件のいずれかを満たした場合に探索は終了します。
  - 訪問数が`--visits`で指定された目標に達した場合
  - 訪問数が`--max-visits`で指定された最大訪問数に達した場合
  - 詰みが発見された場合
  - `--timelimit`で指定された制限時間に達した場合
- 最も多く訪問された子ノードの訪問数が`--visits`で指定された目標の60%を超えた場合は、探索を早期に終了します。
- `--extends N`を指定すると、選択手の勝率が5%より大きく95%未満で、別候補の訪問数が選択手の2/3以上の場合に、最大N回再探索します。
  再探索ごとに目標訪問数を最初の指定値の半分ずつ増やします。
  制限時間が残り1秒未満となった場合は再探索を行いません。
- 探索木は着手後も再利用されます。
- `go`で残り時間が指定された場合は、思考時間から余裕時間を差し引きます。
  余裕時間は秒読みが2秒以上なら2秒、それ以外は10秒です。

## 実行例
モデルファイル`b10c512-1000.ep`を使用してGokakuを起動する場合、以下のコマンドを実行します。
```
python src/run.py b10c512-1000.ep
```

訪問回数を1000回に設定し、思考時間の上限を5秒に設定してGokakuを起動する場合、以下のコマンドを実行します。
```
python src/run.py b10c512-1000.ep --visits 1000 --timelimit 5
```

## テスト
ビルド後に次のコマンドでCPUの盤面・推論・探索テストを実行します。
```
PYTHONPATH=src python -m unittest discover -s src/tests -p '*_test.py' -v
MYPYPATH=src python -m mypy --explicit-package-bases src
```

テストは小さなモデルを生成・コンパイルして使用するため、学習済みモデルやGPUは不要です（CMakeとC++コンパイラは必要です）。
C++のテストはCMakeでビルドされ、Pythonのテストの中で実行されます。
詳しくは[src/tests/README.md](src/tests/README.md)を参照してください。

## その他の実行ファイル

### `src/pnsolver.py`
`src/pnsolver.py`は、PN探索（Proof-Number Search）を使って指定局面の詰み手順を探索するスクリプトです。
モデルファイルは使用しません。
引数には局面をSFEN形式の文字列（盤面・手番・持ち駒・手数）で指定します。
先頭の`position sfen`や`sfen`、末尾の手数は省略できます。
SFEN文字列の引用符は省略できます。
```
python src/pnsolver.py "<sfen>"
```

詰み手順が見つかった場合は、手数と詰み手順をUSI形式で表示します。
オプション`--japanese`を指定すると、詰み手順を日本語の棋譜形式で表示します。
```
% python src/pnsolver.py "8k/9/8P/9/9/9/9/9/K8 b G 1"
Found checkmate move: length=1
G*1b
% python src/pnsolver.py --japanese "8k/9/8P/9/9/9/9/9/K8 b G 1"
1手詰めの手が見つかりました。
１二金
```

| オプション       | 説明                           | デフォルト値 |
|------------------|--------------------------------|--------------|
| `--depth <N>`    | 探索する手順の最大の深さ       | 31           |
| `--nodes <N>`    | 探索ノード数の上限             | 100,000      |
| `--japanese`     | 詰み手順を日本語の棋譜形式で表示 | False        |

### `src/predict.py`
`src/predict.py`は、モデルを使って指定局面を評価するスクリプトです。
引数にはモデルファイル（`.ep`または`.pt2`）と、局面を表すSFEN形式の文字列を指定します。
SFEN文字列の引用符は省略でき、先頭の`position sfen`や`sfen`、末尾の手数も省略できます。
```
python src/predict.py <model_file> <sfen>
```

実行すると、局面、次の手番、先手視点の評価値（-1から1）、終局までの予測手数、すべての合法手のPolicyの値が表示されたます。
Policyの値は、合法手の合計が1になるように正規化され、着手確率が高い順にUSI形式で表示します。
以下は平手の初期局面を評価する例です。
```
python src/predict.py b10c512-1000.ep lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1
```

オプション`--gpus`で使用するGPUのIDを指定できます（複数指定する場合はコンマ区切り・CPUは-1）。

## モデルの仕様
Gokakuが使用する深層学習モデルの入力値と出力値の仕様は[doc/model_spec_jp.md](doc/model_spec_jp.md)に記載しています。
モデルには、盤面情報（83x9x9）とゲーム情報（93）を手番側から見た形で入力します。
モデルは、着手確率（Policy）、次の相手の着手確率（Reply）、勝率・終局までの手数・終了理由（Value）を出力します。
深層学習モデルの構造の仕様は[doc/model_arch_jp.md](doc/model_arch_jp.md)に記載しています。

## ライセンス
Gokaku version 2.2から、ライセンスをMIT Licenseに変更しました。
 - Gokaku version 2.1以前：GPL-3.0 License
 - Gokaku version 2.2以降：MIT License

ただし、cmakeのビルドスクリプトの一部はApache License 2.0で提供されているスクリプトを使用しています。

