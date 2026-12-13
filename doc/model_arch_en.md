# Architecture of the Deep Learning Model

The basic architecture of the deep learning model used by Gokaku is as follows.

- The model has the structure "STEM block -> BACKBONE block -> HEAD block".
- The BACKBONE block uses `TransformerBlock` modules with a residual structure.
- `MultiHeadSelfAttention` performs its computation after changing the number of channels to `ATTN_CHANNELS`.
- `MultiLayerPerceptron` performs its computation after changing the number of channels to `MLP_CHANNELS`.
- The learnable scales applied to features are `1 + gamma`, using the reference value `1` and the difference `gamma`.

The details of the inputs and outputs of the model are described in [model_spec_en.md](model_spec_en.md).

## Constants and Hyperparameters

The constants related to the inputs and outputs of the model are as follows.

| Name | Value | Description |
| --- | --- | --- |
| `BOARD_SIZE` | `9` | Length of one side of the board |
| `MODEL_FEATURE_NUM` | `83` | Number of board information features |
| `MODEL_INFO_NUM` | `93` | Number of game information features |
| `MODEL_POLICY_NUM` | `82` | Number of move directions per square |
| `MODEL_VALUE_NUM` | `9` | Number of value outputs |
| `MODEL_FEATURE_SIZE` | `MODEL_FEATURE_NUM * BOARD_SIZE * BOARD_SIZE` | Number of board information input elements |
| `MODEL_INFO_SIZE` | `MODEL_INFO_NUM` | Number of game information input elements |

The hyperparameters that determine the size of the model are as follows.

| Name | Description |
| --- | --- |
| `CHANNELS` | Number of channels of the whole model |
| `BLOCKS` | Number of `TransformerBlock` modules |
| `RATIO` | Bottleneck ratio |
| `GROUPS` | Number of groups into which `Linear` computations are split |

## Internal Channel Counts

The numbers of channels used internally are computed from `CHANNELS` and `RATIO`.

Formulas:

```text
ATTN_CHANNELS = max(int(CHANNELS / RATIO), 1)
HEAD_CHANNELS = ATTN_CHANNELS // HEADS
MLP_CHANNELS = max(int(1.5 * CHANNELS / RATIO), 1)
POLICY_CHANNELS = max(int(CHANNELS / 2), 1)
VALUE_CHANNELS = max(int(CHANNELS / 4), 1)
```

The number of attention heads is computed by the following formula.

```text
if ATTN_CHANNELS % 32 == 0:
    HEADS = ATTN_CHANNELS // 32
else:
    HEADS = 1
```

An exception is raised if the following conditions are not satisfied.

```text
CHANNELS % GROUPS == 0
ATTN_CHANNELS % GROUPS == 0
MLP_CHANNELS % GROUPS == 0
HEAD_CHANNELS % 4 == 0
```

## Whole Model

### Input

The input is split into board information and game information.

- The first `MODEL_FEATURE_SIZE` elements of the input are the board information, and the remaining `MODEL_INFO_SIZE` elements are the game information.
- The shape of the board information is `(batch_size, MODEL_FEATURE_NUM, BOARD_SIZE, BOARD_SIZE)`.
- The shape of the game information is `(batch_size, MODEL_INFO_NUM)`.

Structure:

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 1000, "useMaxWidth": false}}}%%
flowchart TD
    input["input: (batch_size, MODEL_FEATURE_SIZE + MODEL_INFO_SIZE)"] --> stem["STEM block"]
    stem --> backbone["BACKBONE block"]
    backbone --> head["HEAD block"]
    head --> output["output: (batch_size, 2 * MODEL_POLICY_NUM * BOARD_SIZE * BOARD_SIZE + MODEL_VALUE_NUM)"]
```

### Computation

The tensors to be computed are token sequences.
- The shape of a token sequence is `(batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)`.

Token order (`row` and `column` are the positions along the third and fourth dimensions of the board-shaped tensor):

```text
token_index = row * BOARD_SIZE + column
row = token_index // BOARD_SIZE
column = token_index % BOARD_SIZE
```

### Output Format

Policy, Reply, and Value are concatenated into one dimension and output.
- Policy, Reply, win rate, confidence of the game result, and termination reason are output as probabilities.
- The number of moves until the end of the game is output as a real value.
- The output shape is `(batch_size, 2 * MODEL_POLICY_NUM * BOARD_SIZE * BOARD_SIZE + MODEL_VALUE_NUM)`.

## `STEM` Block

Creates the token sequence fed into the BACKBONE from the board information and the game information.

- A 3x3 `Conv2d` without bias is applied to the board information.
- The output of the `Conv2d` is converted into `BOARD_SIZE * BOARD_SIZE` tokens.
- The number of features of each token is `CHANNELS`.
- A `Linear` without bias is applied to the game information.
- The game information features are broadcast along the token dimension.
- The broadcast game information is added elementwise to the board tokens.
- The output shape is `(batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)`.

Structure:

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

## `BACKBONE` Block

Creates the features fed into the HEAD from the output of the STEM.

- `BLOCKS` `TransformerBlock` modules are stacked.
- The input and output shape of each block is `(batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)`.

Structure:

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 1000, "useMaxWidth": false}}}%%
flowchart TD
    input["input: (batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)"] --> block1["TransformerBlock()"]
    block1 --> dots["..."]
    dots --> blockN["TransformerBlock()"]
    blockN --> output["output: (batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)"]
```

### `TransformerBlock` Module

A residual structure combining an MLP, attention, and another MLP.

- The input shape is `(batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)`.
- The output shape is `(batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)`.
- The first and second `MultiLayerPerceptron` modules have the same structure and do not share parameters.
- The input is fed into the first `MultiLayerPerceptron`.
- The output of the first `MultiLayerPerceptron` is added elementwise to the input.
- The sum is fed into `MultiHeadSelfAttention`.
- The output of `MultiHeadSelfAttention` is added elementwise to the input of the attention.
- The sum is fed into the second `MultiLayerPerceptron`.
- The output of the second `MultiLayerPerceptron` is added elementwise to the sum.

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

### `RMSNorm` Module

Normalizes each token by the root mean square over the last dimension and applies a per-channel scale.

- The input and output shape is `(batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)`.
- `gamma` is a learnable difference from the reference scale `1`, and its shape is `(CHANNELS,)`.
- `eps` is `1e-6`.
- Bias is not used.
- It is applied to the input of the attention and to the inputs and outputs of the first and second MLPs.
- Each `RMSNorm` has its own parameters.

Formulas:

```text
normalized = input / sqrt(mean(input ** 2, dim=-1, keepdim=True) + eps)
output = normalized * (1 + gamma)
```

### `MultiHeadSelfAttention` Module

Applies gated attention to the token sequence.

- The input shape is `(batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)`.
- The output shape is `(batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)`.
- `RMSNorm` is applied to each input token.
- `query`, `key`, `value`, and `gate` are created by independent `Linear` layers without bias.
  - The number of channels of `query`, `key`, `value`, and `gate` is `ATTN_CHANNELS`.
- `query`, `key`, and `value` are split into `HEADS` heads.
- A learnable 2D Rotary Positional Encoding is applied to `query` and `key`.
- Scaled dot-product attention is computed over all tokens.
  - `scale` is not specified, and `1 / sqrt(HEAD_CHANNELS)` (the default value) is used.
- The heads are concatenated.
- The attention output is multiplied elementwise by `sigmoid(gate)`.
- A `Linear` without bias converts the number of channels to `CHANNELS`.
- The computation is split into the number of groups specified by `GROUPS`.
  - When `GROUPS == 1`, the computation is a normal computation using `Linear`.
  - When `GROUPS > 1`, the computation is performed for each group using `Conv1d`.
- The attention computation is split by `HEADS` (`GROUPS` is not taken into account).
- Grouped Query Attention, QK-Norm, and attention bias are not used.

Structure:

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

### `LearnableRotaryPositionalEncoding2D` Module

Computes a two-dimensional Rotary Positional Encoding using learnable parameters.

- The row and column coordinates on the board are used.
- The channels of `query` and `key` are grouped into pairs and rotated.
- Each head and each channel pair has its own row and column frequencies.
- Element 0 of the frequency tensor is the column direction, and element 1 is the row direction.

Formula:

```text
angle = row * row_frequency + column * column_frequency
```

### `MultiLayerPerceptron` Module

A multi-layer perceptron with the `SwiGLU` structure.

- The input shape is `(batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)`.
- The output shape is `(batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)`.
- `RMSNorm` is applied to each input token.
- Two `Linear` layers without bias convert the input into two values with `MLP_CHANNELS` channels.
- `SiLU` is applied to one value, and the result is multiplied elementwise by the other value.
- The result of the elementwise multiplication is converted into the board shape.
- A `3x3 Depthwise Conv2d` without bias is applied.
- The board shape is converted back into a token sequence.
- A `Linear` without bias converts the number of channels back to `CHANNELS`.
- `RMSNorm` is applied to the output of the `Linear`.
- The computation is split into the number of groups specified by `GROUPS`.
  - When `GROUPS == 1`, the computation is a normal computation using `Linear`.
  - When `GROUPS > 1`, the computation is performed for each group using `Conv1d`.
- The last `Linear` is computed without splitting into groups.

Structure:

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

## `HEAD` Block

Converts the output of the BACKBONE into Policy, Reply, and Value.

- Policy, Reply, and Value are created by `PolicyHead` and `ValueHead`.
- The input shape is `(batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)`.
- The input token sequence is converted into the board shape `(batch_size, CHANNELS, BOARD_SIZE, BOARD_SIZE)`.
- `BatchNorm2d` is applied to the board-shaped input.
- `BatchNorm2d` uses `affine=False` and has no learnable scale or bias.
- The learnable scale and bias are applied by the subsequent `FixedScaleBias`.
- The output of `BatchNorm2d` is converted into the token sequence `(batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)`.
- `FixedScaleBias` is applied to the token sequence.
- The activation function `GELU` is applied after `FixedScaleBias`.
- The processed features are fed into `PolicyHead` and `ValueHead`.
- The outputs of `PolicyHead` and `ValueHead` are concatenated into one dimension.

Structure:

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

### `FixedScaleBias` Module

Applies a fixed coefficient, a learnable scale, and a bias to the input.

- `gamma` is a per-channel learnable difference from the reference scale `1`.
- `beta` is a per-channel learnable bias.
- The shape of `gamma` and `beta` is `(CHANNELS,)`.
- `SCALE` is a fixed coefficient equal to `1 / sqrt(BLOCKS + 1)`.

Formula:

```text
output = input * SCALE * (1 + gamma) + beta
```

### `ChannelBias` Module

Applies a learnable bias to the input.

- `beta` is a per-channel learnable bias.

Formula:

```text
output = input + beta
```

### `PolicyHead` Module

Creates Policy and Reply from the features of the token sequence.

- The input shape is `(batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)`.
- The shape of Policy is `(batch_size, MODEL_POLICY_NUM, BOARD_SIZE * BOARD_SIZE)`.
- The shape of Reply is `(batch_size, MODEL_POLICY_NUM, BOARD_SIZE * BOARD_SIZE)`.
- A `Linear` without bias converts the number of channels to `POLICY_CHANNELS`.
- `ChannelBias` and `GELU` are applied.
- A `Linear` without bias converts the number of channels to `2 * MODEL_POLICY_NUM`.
- The output is split into Policy and Reply and rearranged in the order of move direction and token.

Structure:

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

The probabilities of Policy and Reply are output.

- Softmax is applied over all move candidates (move direction x token) of Policy and of Reply.

### `ValueHead` Module

Creates Value from the features of the token sequence.

- The input shape is `(batch_size, BOARD_SIZE * BOARD_SIZE, CHANNELS)`.
- The output shape is `(batch_size, MODEL_VALUE_NUM)`.
  - One value for the win rate is output.
  - One value for the confidence of the game result is output.
  - One value for the number of moves until the end of the game is output.
  - Six values for the termination reason (White checkmated / Black checkmated, Black nyugyoku / White nyugyoku, repetition, maximum number of moves) are output.
- A `Linear` without bias converts the number of channels to `VALUE_CHANNELS`.
- `ChannelBias` and `GELU` are applied to the converted features.
- The mean of the features over all tokens is computed.
- A `Linear` with bias converts the number of channels to `VALUE_CHANNELS`.
- `GELU` is applied to the output of the `Linear`.
- A `Linear` with bias converts the number of channels to `MODEL_VALUE_NUM`.

Structure:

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

The output values are converted as follows.

- Sigmoid is applied to the win rate and the confidence of the game result.
- Softmax is applied to the termination reason.
- The number of moves until the end of the game is output without conversion.
