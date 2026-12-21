# MultiHeadAttention.forward：self.W_query(x) 的计算过程

`self.W_query(x)` 对每个 token 的输入向量做一次线性变换，得到它的 Query（查询向量）。当前配置关闭了偏置，因此这一步等价于：

```python
queries_merged = x @ self.W_query.weight.T
```

本文依据当前 [MultiHeadAttention 与 TransformerBlock 源码](../gpt2toy.py) 和 [教学运行配置](../run_gpt2toy.py)。数值示例来自当前代码的一次实际前向传播：随机种子 `123`，输入文本 `Hello, I am`，对应 token ID `[[2, 3, 4, 5]]`。示例使用随机初始化的模型，尚未进行训练。

## 1. W_query、weight 与调用结果分别是什么

`MultiHeadAttention.__init__` 中定义了：

```python
self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
```

`MultiHeadAttention.forward` 中调用它：

```python
queries_merged = self.W_query(x)
```

| 表达式 | 含义 |
| --- | --- |
| `self.W_query` | 一个 `nn.Linear` 线性层对象 |
| `self.W_query.weight` | 这个层内部的可训练权重矩阵 |
| `self.W_query.bias` | 可选偏置；当前 `qkv_bias=False`，其值为 `None` |
| `self.W_query(x)` | 调用线性层，计算并返回 Query 张量 |
| `queries_merged` | 保存计算结果的局部变量，此时包含所有注意力头的 Query 分量 |

权重在创建模型时初始化，后续前向传播复用这些权重。执行 `self.W_query(x)` 会计算输出；训练时的参数更新由 `optimizer.step()` 执行。

## 2. 输入 x 来自哪里

调用链是：

```python
# TransformerBlock.forward
x_norm1 = self.norm1(x, trace=trace)
att_raw = self.att(x_norm1, trace=trace)

# MultiHeadAttention.forward
queries_merged = self.W_query(x)
```

因此，`MultiHeadAttention.forward` 接收到的 `x`，对应调用方的 `x_norm1`，是经过第一层 LayerNorm 处理的隐藏向量。

本例只有一个 TransformerBlock，它的这部分数据流为：

```text
token ID
  → 词嵌入 + 位置嵌入
  → 嵌入 Dropout（当前 p=0，不改变数值）
  → norm1
  → W_query
  → queries_merged
```

`W_query` 处理的是每个 token 的浮点特征向量，而不是整数 token ID。

## 3. 线性变换的公式与形状

设：

- `B` 为 batch 大小。
- `T` 为每条输入的 token 数量。
- `d_in` 为输入特征维度。
- `d_out` 为 Query 总特征维度，包含所有头。

| 张量 | 一般形状 | 当前示例 |
| --- | --- | --- |
| `x` | `(B, T, d_in)` | `(1, 4, 4)` |
| `self.W_query.weight` | `(d_out, d_in)` | `(4, 4)` |
| `self.W_query.weight.T` | `(d_in, d_out)` | `(4, 4)` |
| `queries_merged` | `(B, T, d_out)` | `(1, 4, 4)` |

PyTorch 把线性层权重保存为 **`(输出维度, 输入维度)`**，所以右乘时需要转置：

$$
Q = X W_Q^{\mathsf{T}}.
$$

本文的 $W_Q$ 特指 PyTorch 保存的 `self.W_query.weight`。按元素展开，使用从 `0` 开始的索引：

$$
Q[b,t,j] = \sum_{i=0}^{d_{\mathrm{in}}-1} X[b,t,i] W_Q[j,i].
$$

也就是说，**输入向量与权重矩阵的第 `j` 行做点积，得到 Query 的第 `j` 个分量。**

如果开启 `qkv_bias=True`，则还需加上对应偏置：

$$
Q[b,t,j] = \sum_{i=0}^{d_{\mathrm{in}}-1} X[b,t,i] W_Q[j,i] + \mathrm{bias}[j].
$$

线性层只作用于最后一个维度。batch 维和 token 维保持不变，所有 batch、所有 token 共用同一套权重和偏置。

本例输入和输出都是 4 维，但数值已经经过线性组合。即使 `d_in == d_out`，这一步通常也不是恒等变换。

## 4. 用实际数值计算第一个 token 的 Query

第一个 token 是 `Hello`，它输入线性层的向量为：

```text
x[0, 0] = [0.84662730, 0.32927191, 0.52637100, -1.70227027]
```

实际权重矩阵为：

```text
W_query.weight =
[
    [ 0.20496547, -0.48857570, -0.02981150,  0.35262185],
    [ 0.23195571,  0.01825869,  0.09830952, -0.04734004],
    [-0.27491677, -0.18894964, -0.30448985,  0.41530460],
    [ 0.27514333,  0.17486131, -0.38342625,  0.38581091]
]
```

先计算 Query 的第一个分量 `Q[0, 0, 0]`。使用权重矩阵的第 `0` 行：

$$
\begin{aligned}
Q[0,0,0]
&\approx 0.84662730 \times 0.20496547 \\
&\quad + 0.32927191 \times (-0.48857570) \\
&\quad + 0.52637100 \times (-0.02981150) \\
&\quad + (-1.70227027) \times 0.35262185 \\
&\approx 0.17352936 - 0.16087425 - 0.01569191 - 0.60025769 \\
&\approx -0.60329449.
\end{aligned}
$$

再将同一个输入向量分别与其余三行做点积：

| 输出分量 | 使用的权重行 | 实际输出 |
| --- | --- | --- |
| `Q[0, 0, 0]` | `W_query.weight[0]` | `-0.60329449` |
| `Q[0, 0, 1]` | `W_query.weight[1]` | `0.33472490` |
| `Q[0, 0, 2]` | `W_query.weight[2]` | `-1.16220319` |
| `Q[0, 0, 3]` | `W_query.weight[3]` | `-0.56805813` |

最终得到：

```text
queries_merged[0, 0] = [-0.60329449, 0.33472490, -1.16220319, -0.56805813]
```

以上数字展示到小数点后 8 位；实际计算使用未按显示位数舍入的 float32 张量，手动用显示值重算可能出现末位差异。

## 5. 为什么变量叫 queries_merged，以及如何分头

当前配置是：

```python
d_out = 4
num_heads = 2
head_dim = d_out // num_heads  # 2
```

`self.W_query(x)` 一次生成所有头需要的 Query 分量，随后执行：

```python
queries = queries_merged.view(
    b, num_tokens, self.num_heads, self.head_dim
).transpose(1, 2)
```

形状变化为：

```text
queries_merged                 (B, T, d_out)       = (1, 4, 4)
view 后                        (B, T, H, head_dim) = (1, 4, 2, 2)
transpose(1, 2) 后的 queries    (B, H, T, head_dim) = (1, 2, 4, 2)
```

第一个 token 的 4 个 Query 分量被分给两个头：

```text
原始 Query：[-0.60329449, 0.33472490, -1.16220319, -0.56805813]

Head 0：[-0.60329449,  0.33472490]
Head 1：[-1.16220319, -0.56805813]
```

在 `W_query.weight` 中，前两行负责产生 Head 0 的输出分量，后两行负责产生 Head 1 的输出分量。**每个头的 Query 都由该 token 的完整 4 维输入计算得到**，因为每一行权重都包含 4 个输入系数。

分头操作重新组织已有的分量，不增加新的投影权重；每个头仍然保留全部 4 个 token。

## 6. Query 在后面起什么作用

源码从同一个输入分别生成三组向量：

```python
queries_merged = self.W_query(x)
keys_merged = self.W_key(x)
values_merged = self.W_value(x)
```

可以把它们的用途理解为：

| 表示 | 用途 |
| --- | --- |
| Query（Q） | 当前 token 用来匹配其他位置的查询表示 |
| Key（K） | 各个位置提供的、用于被匹配的表示 |
| Value（V） | 根据注意力权重进行加权聚合的内容 |

分头后，源码通过下面的运算计算 token 之间的匹配得分：

```python
raw_scores = queries @ keys.transpose(2, 3)
```

对某个头，位置 `t` 与位置 `s` 的得分，是 `Query[t]` 和 `Key[s]` 的点积。随后经过因果掩码、缩放和 softmax，得到对 Value 做加权求和的权重。

因此，在 `self.W_query(x)` 这一步，每个位置分别生成自己的 Query；跨 token 的匹配发生在后面的 `Q @ Kᵀ`，跨 token 的内容聚合发生在后面的 `attn_weights @ values`。

## 7. 最小复现与验证

在项目根目录、具有 PyTorch 的 Python 环境中运行下面代码。配置和输入固定为本文的示例快照，`trace` 直接捕获完整模型实际前向传播中的张量。

```python
import torch
from gpt2toy import GPTModel

cfg = {
    "vocab_size": 6,
    "context_length": 5,
    "emb_dim": 4,
    "n_heads": 2,
    "n_layers": 1,
    "drop_rate": 0.0,
    "qkv_bias": False,
}

torch.manual_seed(123)
model = GPTModel(cfg).eval()
input_ids = torch.tensor([[2, 3, 4, 5]])
captured = {}


def capture(event, **data):
    if event == "attention":
        captured.update(data)


with torch.no_grad():
    model(input_ids, trace=capture)

    x = captured["x"]
    q = captured["queries_merged"]
    att = model.trf_blocks[0].att
    weight = att.W_query.weight

    # 当前关闭偏置：线性层的结果等于输入右乘转置后的权重。
    torch.testing.assert_close(q, x @ weight.T, rtol=0, atol=0)

    # 验证完整模型实际产生的分头结果。
    b, num_tokens, _ = x.shape
    expected_heads = q.view(
        b, num_tokens, att.num_heads, att.head_dim
    ).transpose(1, 2)
    torch.testing.assert_close(
        captured["queries"], expected_heads, rtol=0, atol=0
    )

    torch.set_printoptions(precision=8, sci_mode=False)
    print("输入形状：", tuple(x.shape))
    print("权重形状：", tuple(weight.shape))
    print("Query 形状：", tuple(q.shape))
    print("第一个 token 的输入：", x[0, 0])
    print("完整权重矩阵：", weight)
    print("第一个 token 的 Query：", q[0, 0])
    print("第一个分量的四项乘积：", x[0, 0] * weight[0])
    print("验证通过：线性投影与分头结果均匹配。")
```

这里使用 `torch.no_grad()` 仅用于观察和验证数值；正常训练时需要启用梯度，才能通过损失反向传播计算投影权重的梯度。
