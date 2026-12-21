"""Rebuild the GPT2Toy architecture diagram from the current toy model."""

from html import escape
from pathlib import Path
import json
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT))
from gpt2toy import GPTModel, generate_text_simple
from gpt2toy_data import SimpleTokenizerV2
from run_gpt2toy import REPEATED_CONTEXT, SEED, START_CONTEXT, TOY_CONFIG, TOY_VOCAB


torch.manual_seed(SEED)
model = GPTModel(TOY_CONFIG).eval()
tokenizer = SimpleTokenizerV2(TOY_VOCAB)
vocab_size = model.tok_emb.num_embeddings
context_length = model.pos_emb.num_embeddings
emb_dim = model.pos_emb.embedding_dim
num_layers = len(model.trf_blocks)
attention = model.trf_blocks[0].att
num_heads = attention.num_heads
head_dim = attention.head_dim
ffn_dim = model.trf_blocks[0].ff.layers[0].out_features
start_ids = tokenizer.encode(START_CONTEXT)
input_ids = torch.tensor([start_ids], dtype=torch.long)
with torch.no_grad():
    generated_ids = generate_text_simple(
        model, input_ids, max_new_tokens=2, context_size=context_length
    )[0].tolist()
step_inputs = [generated_ids[:end][-context_length:] for end in range(len(start_ids), len(generated_ids))]
step_outputs = [generated_ids[len(start_ids)], generated_ids[len(start_ids) + 1]]
step_tokens = [[tokenizer.int_to_str[i] for i in row] for row in step_inputs]
step_json = json.dumps({i: {"ids": ids, "text": words} for i, (ids, words)
                        in enumerate(zip(step_inputs, step_tokens), 1)}, ensure_ascii=False).replace("<", "\\u003c")
step_predictions = [tokenizer.int_to_str[i] for i in step_outputs]
repeated_ids = tokenizer.encode(REPEATED_CONTEXT)
repeated_positions = [i for i, token_id in enumerate(repeated_ids) if token_id == repeated_ids[-1]]
with torch.no_grad():
    repeated_logits = model(torch.tensor([repeated_ids], dtype=torch.long))[0]
repeated_logits_equal = torch.equal(repeated_logits[repeated_positions[0]], repeated_logits[repeated_positions[1]])
repeated_predictions = [int(repeated_logits[position].argmax().item()) for position in repeated_positions]
repeated_prediction_labels = [tokenizer.int_to_str[token_id] for token_id in repeated_predictions]
parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
token_position_params = model.tok_emb.weight.numel() + model.pos_emb.weight.numel()
attention_params = sum(p.numel() for block in model.trf_blocks for p in block.att.parameters())
ffn_params = sum(p.numel() for block in model.trf_blocks for p in block.ff.parameters())
norm_params = sum(
    p.numel()
    for block in model.trf_blocks
    for module in (block.norm1, block.norm2)
    for p in module.parameters()
)
norm_params += sum(p.numel() for p in model.final_norm.parameters())
lm_head_params = sum(p.numel() for p in model.out_head.parameters())

W, H = 1600, 800
C = {
    "bg": "#ffffff", "panel": "#ffffff", "section": "#f8fafc",
    "border": "#cbd5e1", "ink": "#0f172a", "muted": "#475569",
    "blue": "#0369a1", "green": "#15803d", "purple": "#6d28d9",
    "amber": "#b45309", "rose": "#be123c", "gray": "#64748b",
}
parts = []


def add(s):
    parts.append(s)


def label(x, y, value, size=17, color="ink", weight=400, anchor="start", extra=""):
    add(
        f'<text x="{x}" y="{y}" font-size="{size}" '
        f'fill="{C.get(color, color)}" font-weight="{weight}" '
        f'text-anchor="{anchor}" {extra}>{escape(str(value))}</text>'
    )


def dimensions(expression):
    """Derive both concrete shapes from the same symbolic dimensions."""
    sizes = {"B": 1, "D": emb_dim, "4D": ffn_dim, "H": num_heads, "dₕ": head_dim,
             "V": vocab_size, "C": context_length}
    result = [expression]
    for ids in step_inputs:
        sizes["T"] = len(ids)
        result.append(re.sub(r"\b(4D|dₕ|B|T|D|H|V|C)\b", lambda m: str(sizes[m[0]]), expression))
    return result


def dim_label(x, y, values, size=16, color="muted", weight=400, anchor="start"):
    general, first, second = values
    label(
        x, y, first, size, color, weight, anchor,
        f'data-dim-general="{escape(general, quote=True)}" '
        f'data-dim-step1="{escape(first, quote=True)}" '
        f'data-dim-step2="{escape(second, quote=True)}"',
    )


def rect(x, y, w, h, stroke="border", fill="panel", radius=10, extra=""):
    add(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" '
        f'fill="{C.get(fill, fill)}" stroke="{C.get(stroke, stroke)}" '
        f'stroke-width="1.5" {extra}/>'
    )


def arrow(path, color="blue", dashed=False, width=2):
    dash = ' stroke-dasharray="6 5"' if dashed else ""
    add(
        f'<path d="{path}" fill="none" stroke="{C[color]}" stroke-width="{width}" '
        f'marker-end="url(#{color})"{dash}/>'
    )


def node(x, y, w, h, title, lines=(), color="blue", stage=None, tip="", size=16, target=None):
    cls = "node" + (" stage-node" if stage else "")
    attrs = f'class="{cls}"'
    if stage:
        attrs += f' id="stage-{stage}" data-stage="{stage}" tabindex="0" role="button"'
        attrs += f' aria-label="{escape(title, quote=True)}"'
        if stage == "block":
            attrs += ' data-expansion-trigger="block"'
        elif stage == "attention":
            attrs += ' data-expansion-trigger="attention"'
    elif target:
        attrs += f' data-stage="{target}" tabindex="0" role="button" aria-label="{escape(title, quote=True)}"'
    add(f'<g {attrs}>')
    if tip:
        add(f'<title>{escape(tip)}</title>')
    rect(x, y, w, h, color, "panel", 10, 'class="node-bg"')
    label(x + 13, y + (17 if h < 46 else 19), title, size, color, 650)
    for i, line in enumerate(lines):
        baseline = y + (34 if h < 46 else 38) + i * 17
        if isinstance(line, list):
            dim_label(x + 13, baseline, line, 14, "muted")
        else:
            label(x + 13, baseline, line, 14, "muted")
    add("</g>")


def stage_group_start(stage, title):
    add(
        f'<g class="stage-group" data-stage-group="{stage}" '
        f'aria-label="{escape(title, quote=True)}">'
    )


def token_button(x, y, text, token_id, step, index, width=66):
    add(
        f'<g class="token-choice" data-step="{step}" data-token="{index}" '
        f'role="button" tabindex="0" aria-label="第 {step} 步位置 {index}，{escape(text, quote=True)}">'
    )
    rect(x, y, width, 36, "border", "panel", 7, 'class="token-bg"')
    label(x + width / 2, y + 16, text, 14, "ink", 600, "middle")
    label(x + width / 2, y + 30, f"t{index} · ID {token_id}", 10, "muted", 400, "middle")
    add("</g>")


add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="diagram-title diagram-desc">')
add('<title id="diagram-title">GPT2Toy 解码器架构与两步自回归数据流</title>')
add('<desc id="diagram-desc">三栏嵌套架构：GPTModel 总览、TransformerBlock 展开、Attention 展开。显示两次 Hello, I am 续写、两条残差连接和因果掩码。</desc>')
add('''<style>
text{font-family:"Segoe UI","Microsoft YaHei",sans-serif}
.node{cursor:pointer}.node-bg{transition:stroke-width .12s,filter .12s}
.stage-node:hover .node-bg,.stage-node:focus .node-bg{stroke-width:3;filter:drop-shadow(0 1px 3px #94a3b8)}
.stage-node:focus,.token-choice:focus{outline:none}
.token-choice{cursor:pointer}.token-bg{transition:fill .12s,stroke-width .12s}
.token-choice:hover .token-bg,.token-choice:focus .token-bg{stroke:#0369a1;stroke-width:2.5;fill:#eff6ff}
.token-choice.is-current .token-bg{stroke:#0369a1;stroke-width:2.5;fill:#e0f2fe}
.panel-frame{transition:stroke-width .15s,filter .15s}
body[data-expansion="block"] #expanded-block .panel-frame,
body[data-expansion="attention"] #expanded-attention .panel-frame{stroke:#f59e0b;stroke-width:3;filter:drop-shadow(0 1px 3px #cbd5e1)}
body[data-expansion="attention"] #expanded-block .panel-frame{stroke:#c4b5fd;stroke-width:2.5}
.stage-node.is-selected .node-bg, .stage-group.is-selected .node-bg, .expansion-source .node-bg,
body[data-stage="block"] #stage-block .node-bg{stroke:#f59e0b;stroke-width:3}
</style>''')
add("<defs>")
for key in ("blue", "green", "purple", "amber", "rose", "gray"):
    add(
        f'<marker id="{key}" markerWidth="9" markerHeight="7" refX="8" refY="3.5" orient="auto">'
        f'<polygon points="0 0,9 3.5,0 7" fill="{C[key]}"/></marker>'
    )
add("</defs>")
add(f'<rect x="0" y="0" width="{W}" height="{H}" fill="{C["bg"]}" stroke="none"/>')

label(17, 39, "GPT2Toy", 34, "ink", 700)
label(185, 38, "解码器式 Transformer · 核心数据流", 25, "ink", 550)
label(18, 64, f"随机初始化 · seed={SEED} · 推理时关闭 Dropout · 输入嵌入与 LM Head 分别学习权重", 15, "muted")
label(1580, 39, f"可学习参数 {parameter_count} = 嵌入 {token_position_params} + 注意力 {attention_params} + FFN {ffn_params} + 归一化 {norm_params} + LM Head {lm_head_params}", 16, "ink", 600, "end")
label(1580, 64, "蓝色为模型主线，灰色虚线表示内部展开，红色为残差旁路。", 15, "muted", 400, "end")
chips = [
    ("词表 V", str(vocab_size)), ("上下文上限 C", str(context_length)),
    ("特征维 D", str(emb_dim)), ("注意力头 H × dₕ", f"{num_heads} × {head_dim}"),
    ("块数 L", str(num_layers)), ("可学习参数", str(parameter_count)),
]
for i, (name, value) in enumerate(chips):
    x = 17 + i * 261
    rect(x, 79, 251, 42, "border", "section", 8)
    label(x + 11, 104, name, 14, "muted")
    label(x + 238, 106, value, 21, "blue", 700, "end")

# The two generation passes are the concrete example used by the diagram.
for step, x, w in ((1, 17, 770), (2, 797, 786)):
    group_id = f"generation-step-{step}"
    add(f'<g id="{group_id}" class="generation-step" data-generation-step="{step}">')
    rect(x, 135, w, 66, "border", "section", 9, 'class="generation-bg"')
    label(x + 13, 157, f"Step {step} · 输入 T={len(step_inputs[step - 1])}", 16, "green", 700)
    label(x + 13, 183, "B=1", 13, "muted")
    ids = step_inputs[step - 1]
    toks = step_tokens[step - 1]
    cursor_x = x + 160
    for index, (token_id, token_text) in enumerate(zip(ids, toks)):
        token_w = max(66, len(token_text) * 8 + 20)
        token_button(cursor_x, 148, token_text, token_id, step, index, token_w)
        cursor_x += token_w + 4
    output_x = cursor_x + 5
    label(output_x, 174, f"→ 预测 ID {step_outputs[step - 1]} · {step_predictions[step - 1]}", 15, "amber", 650)
    add("</g>")

# Section frames and nested expansion connectors, painted before the nodes.
rect(17, 214, 470, 570, "border", "section", 11, 'class="panel-frame"')
rect(500, 214, 520, 570, "border", "section", 11, 'class="panel-frame"')
rect(1033, 214, 550, 570, "border", "section", 11, 'class="panel-frame"')
label(31, 242, "01  GPTModel · 总体流程", 21, "blue", 700)
label(31, 263, "本列中的 TransformerBlock 在中列展开", 13, "muted")
label(515, 242, f"02  TransformerBlock · {num_layers} 层展开", 21, "green", 700)
label(515, 263, "前置归一化 · 注意力 · 前馈网络 · 两条残差", 13, "muted")
label(1048, 242, "03  Attention · 注意力细节展开", 21, "purple", 700)
label(1048, 263, f"{num_heads} 个头 · 每头 dₕ={head_dim} · 因果可见范围", 13, "muted")

# Left column: the full-model pass.
for path in (
    "M250 318 V328", "M250 370 V375 H137 V380", "M250 370 V375 H363 V380",
    "M137 429 V434 H250 V439", "M363 429 V434 H250 V439", "M250 488 V497",
    "M250 546 V555", "M250 600 V609", "M250 655 V664",
):
    arrow(path, "blue", width=1.7)
node(31, 275, 438, 43, "分词 · Tokenizer", [f"{START_CONTEXT} → IDs {start_ids}"], 'blue',
     target='embedding', tip='按规则拆分文本并把每个词元映射到词表 ID。这里逗号也是一个独立词元。', size=16)
node(31, 328, 438, 42, "上下文窗口 · 取末尾最多 C 个 ID", [dimensions("input_ids  [B,T]")], 'blue',
     target='embedding', tip='生成循环每步截取 generated_ids[:, -context_size:]；当前 T 直接由输入张量形状得出。', size=16)
stage_group_start("embedding", "词元与位置嵌入")
node(31, 380, 212, 49, "词元嵌入 · tok_emb", [dimensions("[V,D] → [B,T,D]")], 'blue',
     target='embedding', tip='用词元 ID 查 tok_emb.weight；相同 ID 查到相同向量。', size=16)
node(257, 380, 212, 49, "位置嵌入 · pos_emb", [dimensions("[C,D] → [T,D]")], 'blue',
     target='embedding', tip='用局部位置 0..T-1 查可学习位置表；位置索引不是词元 ID。', size=16)
add("</g>")
node(31, 439, 438, 49, "嵌入相加 · 按批次广播", [dimensions("[B,T,D] + [T,D] → [B,T,D]")], 'blue',
     stage='embedding', tip='把词元向量 [B,T,D] 与位置向量 [T,D] 相加；Dropout 在 eval 推理时关闭。', size=16)
node(31, 497, 438, 49, "解码器块 · TransformerBlock", [f"共 {num_layers} 层，内部计算见中栏"], 'green',
     stage='block', tip='一个解码器块依次运行 norm1、注意力、res1、norm2、FFN、res2；模型按层数重复它。', size=16)
node(31, 555, 438, 45, "最终归一化 · final_norm", [dimensions("[B,T,D] → [B,T,D]")], 'green',
     stage='final', tip='所有 Decoder Block 之后，对各位置隐藏状态沿最后的特征维做 LayerNorm。', size=16)
node(31, 609, 438, 46, "词表投影 · LM Head", [dimensions("[B,T,D] → [B,T,V]")], 'blue',
     stage='logits', tip='把每个位置的 D 维隐藏状态投影为 V 个未归一化词表得分 logits。', size=16)
node(31, 664, 438, 49, "贪婪解码 · 追加预测词元", [dimensions("末尾 logits  [B,V] → argmax → [B,1]")], 'amber',
     stage='decision', tip='生成循环只取 logits[:, -1, :]；argmax 直接选最大得分，无需先计算 Softmax。', size=16)
arrow("M31 688 H23 V349 H31", "amber", width=1.5)
label(31, 738, "将新词元追加到序列，下一步重新截取窗口。", 15, "amber", 600)
label(31, 763, "本例固定生成两步，遇到结束符也继续计算。", 14, "muted")

# Middle column: expanded TransformerBlock with both identity shortcuts.
add('<g id="expanded-block" class="expandable">')
rect(510, 270, 500, 497, "border", "panel", 9, 'class="panel-frame"')
dim_label(525, 291, ("x: [B,T,D]", f"x: [1,{len(step_inputs[0])},{emb_dim}]", f"x: [1,{len(step_inputs[1])},{emb_dim}]"), 15, "green", 650)
arrow("M760 298 V309", "green", width=1.7)
arrow("M760 357 V367", "green", width=1.7)
arrow("M760 415 V424", "green", width=1.7)
arrow("M760 462 V471", "green", width=1.7)
arrow("M760 513 V522", "green", width=1.7)
arrow("M760 566 V575", "green", width=1.7)
arrow("M760 626 V635", "green", width=1.7)
arrow("M760 674 V683", "green", width=1.7)
node(581, 309, 358, 48, "norm1 · 前置归一化", [dimensions("[B,T,D]  沿最后一维计算均值与方差")], 'green',
     stage='norm1', tip='先沿每个 token 的最后一维计算均值与总体方差，再应用可学习 scale 和 shift；形状不变。', size=16)
node(581, 367, 358, 48, "att · 因果多头自注意力", [dimensions("[B,T,D] → [B,T,D]  详见右栏")], 'purple',
     stage='attention', tip='从 norm1 的结果产生 Q/K/V，计算因果注意力并返回 [B,T,D]；其内部细节在右列展开。', size=16)
node(581, 424, 358, 38, "注意力分支 · Dropout", ["推理模式，直接传递注意力输出"], 'gray',
     target='res1', tip='注意力输出在进入残差加法前经过 drop_shortcut；模型 eval 时 Dropout 不丢弃元素。', size=15)
node(581, 471, 358, 42, "残差 ① · res1", [dimensions("x₁ = x + att_out   [B,T,D]")], 'rose',
     stage='res1', tip='把未经 norm1 改写的恒等旁路 x 与注意力分支输出相加，得到 x1 = x + att(norm1(x))。', size=16)
node(581, 522, 358, 44, "norm2 · 前置归一化", [dimensions("输入 x₁  [B,T,D]")], 'green',
     stage='norm2', tip='第二个 Pre-LN 对 x1 的每个 token 沿 D 维做归一化，供前馈网络使用。', size=16)
node(581, 575, 358, 51, "FFN · 升维 → GELU → 降维", [dimensions("[B,T,D] → [B,T,4D] → [B,T,D]")], 'green',
     stage='ffn', tip='逐 token 经 Linear(D,4D)、GELU 与 Linear(4D,D)；FFN 内部不在 token 之间传递信息。', size=16)
node(581, 635, 358, 39, "前馈分支 · Dropout", ["推理模式，直接传递前馈输出"], 'gray',
     target='res2', tip='FFN 输出在第二次残差加法前经过共享的 drop_shortcut；eval 模式下为恒等映射。', size=15)
node(581, 683, 358, 44, "残差 ② · res2", [dimensions("x₂ = x₁ + ff_out   [B,T,D]")], 'rose',
     stage='res2', tip='x2 = x1 + ff(norm2(x1))；得到当前 TransformerBlock 的输出。', size=16)

# Clearly draw the two bypass paths from the pre-normalized residual stream.
arrow("M760 299 H545 V492 H581", "rose", width=2.5)
arrow("M760 517 H545 V705 H581", "rose", width=2.5)
label(532, 389, "旁路 x", 13, "rose", 600, "middle", 'transform="rotate(-90 532 389)"')
label(532, 604, "旁路 x₁", 12, "rose", 600, "middle", 'transform="rotate(-90 532 604)"')
dim_label(525, 750, ("out: [B,T,D]", f"out: [1,{len(step_inputs[0])},{emb_dim}]", f"out: [1,{len(step_inputs[1])},{emb_dim}]"), 15, "green", 650)
add("</g>")

# Right column: expanded attention internals.
add('<g id="expanded-attention" class="expandable">')
rect(1043, 270, 530, 497, "border", "panel", 9, 'class="panel-frame"')
for path in (
    "M1308 321 V329", "M1308 373 V381", "M1308 550 V559",
    "M1308 605 V614", "M1308 660 V669",
):
    arrow(path, "purple", width=1.7)
node(1057, 279, 502, 42, "Q / K / V · 三个独立投影", [dimensions("每组权重 [D,D]，各输出 [B,T,D]")], 'purple',
     stage='qkv', tip='W_query、W_key、W_value 分别学习查询、匹配键和被聚合的值；各自输出 [B,T,D]。', size=16)
node(1057, 329, 502, 44, "拆分注意力头 · Split Heads", [dimensions("[B,T,D] → [B,H,T,dₕ]")], 'purple',
     stage='split', tip='reshape + transpose 把 D 维分成 H 个头；每个头仍看完整 T 个位置。', size=16)

# Score node includes the registered mask buffer and its currently used slice.
stage_group_start("scores", "点积、因果掩码与缩放")
add('<g id="stage-scores" class="stage-node" data-stage="scores" tabindex="0" role="button" aria-label="注意力得分与因果掩码">')
add('<title>先求 QKᵀ，再应用上三角因果掩码把未来位置置为负无穷，最后除以 √dₕ。</title>')
rect(1057, 381, 502, 169, "purple", "panel", 9, 'class="node-bg"')
label(1071, 402, "Attention Scores · 先遮蔽，再缩放", 17, "purple", 650)
label(1071, 423, f"遮罩缓冲区 M [{context_length}×{context_length}] · 1 表示未来位置", 13, "muted")
mask_x, mask_y, cell = 1072, 432, 18
for row in range(context_length):
    for col in range(context_length):
        value = int(attention.mask[row, col].item())
        add(
            f'<rect x="{mask_x + col * cell}" y="{mask_y + row * cell}" width="{cell}" height="{cell}" '
            f'class="mask-cell" data-row="{row}" data-col="{col}" '
            f'fill="{"#ffe4e6" if value else "#ecfdf5"}" stroke="#cbd5e1" stroke-width="0.8"/>'
        )
        label(mask_x + col * cell + cell / 2, mask_y + row * cell + 13, value, 11, "rose" if value else "green", 650, "middle")
add(
    f'<rect id="mask-active-boundary" x="{mask_x}" y="{mask_y}" width="{cell * len(step_inputs[0])}" '
    f'height="{cell * len(step_inputs[0])}" fill="none" stroke="#0369a1" stroke-width="2.5" pointer-events="none"/>'
)
label(1185, 443, "R = QKᵀ", 15, "ink", 600)
dim_label(1185, 463, ("R: [B,H,T,T]", f"R: [1,{num_heads},{len(step_inputs[0])},{len(step_inputs[0])}]", f"R: [1,{num_heads},{len(step_inputs[1])},{len(step_inputs[1])}]"), 13, "muted")
dim_label(1185, 484, ("实际切片 M[:T,:T] · [T,T]", f"实际切片 M[:{len(step_inputs[0])},:{len(step_inputs[0])}] · [{len(step_inputs[0])},{len(step_inputs[0])}]", f"实际切片 M[:{len(step_inputs[1])},:{len(step_inputs[1])}] · [{len(step_inputs[1])},{len(step_inputs[1])}]"), 13, "blue", 650)
label(1185, 507, "1 → −∞；0 保留原分数", 13, "muted")
label(1185, 529, f"Z = mask(R) / √{head_dim}", 14, "purple", 650)
add("</g>")
add("</g>")
node(1057, 559, 502, 46, "Softmax · 沿 Key 轴归一化", [dimensions("A  [B,H,T,T]  每行权重之和为 1")], 'purple',
     stage='softmax', tip='沿最后的 key 维 softmax；未来位置因分数为 -inf 而权重为 0；随后应用注意力 Dropout。', size=16)
node(1057, 614, 502, 46, "按权重汇总各个位置的 Value", [dimensions("[B,H,T,T] @ [B,H,T,dₕ] → [B,H,T,dₕ]")], 'purple',
     stage='context', tip='注意力权重 A 与 V 相乘，得到每个头的上下文向量。', size=16)
node(1057, 669, 502, 56, "拼接各头与输出投影 · out_proj", [dimensions("[B,H,T,dₕ] → [B,T,D] → [B,T,D]")], 'purple',
     stage='projection', tip='将各头上下文拼接回 D 维，再通过可学习 out_proj 线性层映射回残差流维度。', size=16)
add("</g>")

arrow("M469 521 H493 V232 H511", "gray", True, 1.6)
arrow("M939 390 H1026 V232 H1046", "gray", True, 1.6)
add("</svg>")
svg = "\n".join(parts)
ET.fromstring(svg)
svg_path = OUT / "gpt2toy-architecture.svg"
svg_path.write_text(svg, encoding="utf-8")

CDN = """<script defer src="https://cdn.jsdelivr.net/npm/html2canvas@1.4.1/dist/html2canvas.min.js" integrity="sha384-ZZ1pncU3bQe8y31yfZdMFdSpttDoPmOZg2wguVK9almUodir1PghgT0eY7Mrty8H" crossorigin="anonymous"></script>
<script defer src="https://cdn.jsdelivr.net/npm/jspdf@2.5.2/dist/jspdf.umd.min.js" integrity="sha384-en/ztfPSRkGfME4KIm05joYXynqzUgbsG5nMrj/xEFAHXkeZfO3yMK8QQ+mP7p1/" crossorigin="anonymous"></script>"""

EXPORT_SCRIPT = """<script>
async function captureDiagram() {
  const el = document.getElementById('report-container');
  const r = el.getBoundingClientRect();
  const pad = 24;
  return html2canvas(document.body, {
    backgroundColor: '#ffffff', scale: 2, useCORS: true,
    ignoreElements: e => e.classList && e.classList.contains('controls'),
    onclone: doc => { doc.querySelector('.viewport svg').style.width = '100%'; },
    x: r.left + scrollX - pad, y: r.top + scrollY - pad,
    width: r.width + pad * 2, height: r.height + pad * 2
  });
}
async function copyAsImage(btn) {
  const original = btn.textContent;
  try {
    const canvas = await captureDiagram();
    const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/png'));
    await navigator.clipboard.write([new ClipboardItem({'image/png': blob})]);
    btn.textContent = '已复制';
  } catch (e) { btn.textContent = '复制失败'; }
  setTimeout(() => btn.textContent = original, 1800);
}
async function downloadPNG(btn) {
  const original = btn.textContent;
  try {
    const canvas = await captureDiagram();
    const link = document.createElement('a');
    link.download = 'gpt2toy-architecture.png';
    link.href = canvas.toDataURL('image/png'); link.click();
    btn.textContent = '已导出';
  } catch (e) { btn.textContent = '导出失败'; }
  setTimeout(() => btn.textContent = original, 1800);
}
async function downloadPDF(btn) {
  const original = btn.textContent;
  try {
    const canvas = await captureDiagram();
    const { jsPDF } = window.jspdf;
    const pdf = new jsPDF({orientation: 'landscape', unit: 'px', format: [canvas.width, canvas.height], hotfixes: ['px_scaling']});
    pdf.addImage(canvas.toDataURL('image/png'), 'PNG', 0, 0, canvas.width, canvas.height);
    pdf.save('gpt2toy-architecture.pdf'); btn.textContent = '已导出';
  } catch (e) { btn.textContent = '导出失败'; }
  setTimeout(() => btn.textContent = original, 1800);
}
</script>"""

MODULE_NOTES = [
    ("Tokenizer", "按规则拆分文本，并把词元映射为词表整数 ID。"),
    ("Context Window", "每步取序列末尾最多 C 个 ID，决定本次前向的 T。"),
    ("Token Embedding", "用词元 ID 查表，得到可学习的 D 维向量。"),
    ("Position Embedding", "用 0…T−1 的局部位置索引查可学习位置向量。"),
    ("Embedding Sum", "把词元与位置向量相加，组成初始残差流。"),
    ("Embedding Dropout", "训练时随机置零嵌入元素，推理时关闭。"),
    ("TransformerBlock", "按层数重复执行 Pre-LN 注意力、FFN 和两次残差更新。"),
    ("norm1", "每个 token 单独沿特征维 D 做 LayerNorm。"),
    ("MultiHeadAttention", "让当前位置汇总因果掩码允许访问的历史内容。"),
    ("Q / K / V", "三组独立投影分别产生查询、匹配键和被聚合的值。"),
    ("Split Heads", "把 D 维重排为 H 个头；每个头仍保留整段 T。"),
    ("Causal Mask Buffer", "固定上三角 Buffer 标出 j>i 的未来位置，不是训练参数。"),
    ("Attention Scores", "先求 QKᵀ，再把掩码位置设为 −∞，最后除以 √dₕ。"),
    ("Softmax + Dropout", "沿 key 维归一化权重；未来位置权重为 0。"),
    ("Weighted Context", "用注意力权重乘 V，汇总每个头中的可见内容。"),
    ("out_proj", "拼接各头后线性投影回残差流的 D 维。"),
    ("res1", "把注意力分支输出加到未经 norm1 改写的 x 上。"),
    ("norm2 + FFN", "再次逐 token 归一化，再经升维、GELU、降维变换。"),
    ("res2 与输出决策", "第二次残差相加后做 final_norm、词表投影，并对末位置取 argmax。"),
]
module_items = "".join(
    f"<li><strong>{escape(name)}</strong><span>{escape(note)}</span></li>"
    for name, note in MODULE_NOTES
)

html = f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>GPT2Toy · 解码器架构</title>{CDN}
<style>
*{{box-sizing:border-box}}body{{margin:0;padding:14px 18px;background:#f1f5f9;color:#0f172a;font:15px "Segoe UI","Microsoft YaHei",sans-serif}}
.container{{max-width:1600px;margin:auto}}button,a{{font:inherit}}a{{color:#0369a1;text-decoration:none}}a:hover{{text-decoration:underline}}
.controls{{min-height:38px;display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:0 0 8px}}
.mode-switch{{display:flex;gap:4px;padding:3px;border:1px solid #cbd5e1;border-radius:8px;background:#fff}}
.mode-switch button,button{{color:#0f172a;background:#fff;border:1px solid #cbd5e1;border-radius:6px;padding:6px 10px;cursor:pointer}}
.mode-switch button{{border-color:transparent;padding:5px 10px}}button:hover,.mode-switch button:hover{{border-color:#0369a1;color:#0369a1}}
.mode-switch button[aria-pressed="true"]{{background:#e0f2fe;color:#075985;font-weight:650}}
.state-line{{font-size:13px;color:#475569;flex:1;min-width:240px}}.toolbar{{display:flex;gap:6px;align-items:center}}
.toolbar-actions{{display:none;gap:6px}}.toolbar.expanded .toolbar-actions{{display:flex}}.toolbar-toggle{{font-size:18px;line-height:1}}
.viewport{{overflow:auto;background:#fff;border:1px solid #cbd5e1;border-radius:10px}}.viewport svg{{display:block;width:100%;height:auto;min-width:0;max-width:none}}
.experiments{{display:grid;grid-template-columns:1fr 1fr 1.15fr;gap:8px;margin-top:8px}}
.experiment{{min-height:46px;padding:8px 11px;border:1px solid #cbd5e1;border-radius:8px;background:#fff;line-height:1.35;font-size:13px}}
.experiment strong{{display:block;margin-bottom:2px;color:#15803d;font-size:14px}}.experiment a{{font-weight:650}}
.zoom-controls{{display:flex;gap:4px;margin-left:4px}}.zoom-controls button{{padding:5px 8px;font-size:12px}}
.module-guide{{margin-top:10px;border:1px solid #cbd5e1;border-radius:8px;background:#fff;padding:9px 11px}}
.module-guide summary{{cursor:pointer;color:#334155;font-weight:650}}.module-guide ol{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:6px 16px;margin:10px 0 2px;padding-left:24px}}
.module-guide li{{padding-left:2px;font-size:13px;line-height:1.4}}.module-guide li strong{{display:block;color:#0f172a}}.module-guide li span{{display:block;color:#475569}}
@media(max-width:860px){{body{{padding:10px}}.experiments{{grid-template-columns:1fr}}.module-guide ol{{grid-template-columns:1fr 1fr}}.toolbar{{margin-left:auto}}}}
@page{{size:A4 landscape;margin:6mm}}
@media print{{*{{-webkit-print-color-adjust:exact;print-color-adjust:exact}}body{{padding:0;margin:0;background:#fff}}.container{{max-width:none;width:100%;margin:0}}
.controls,.module-guide{{display:none!important}}.viewport{{border:0;border-radius:0;overflow:visible;break-inside:avoid}}
.viewport svg{{width:100%!important;height:auto!important;max-height:none!important}}.experiments{{gap:2mm;margin-top:2mm;break-inside:avoid}}
.experiment{{min-height:0;padding:1.5mm 2mm;font-size:7.5pt;line-height:1.25;border-radius:1mm}}.experiment strong{{font-size:8pt;margin-bottom:.5mm}}
}}
</style></head>
<body><div class="container" id="report-container">
<div class="controls">
  <div class="mode-switch" role="group" aria-label="张量尺寸显示">
    <button type="button" data-mode="general" aria-pressed="false">通用 B,T,D</button>
    <button type="button" data-mode="step1" aria-pressed="true">Step 1</button>
    <button type="button" data-mode="step2" aria-pressed="false">Step 2</button>
  </div>
  <span class="state-line" id="state-line">B=1 · T 从当前 input_ids.shape[1] 读取</span>
  <a id="inspector-link" href="../gpt2toy_inspector.html?step=1&amp;token=0&amp;stage=block">进入推理追踪 ↗</a>
  <div class="zoom-controls" role="group" aria-label="图形缩放"><button type="button" data-zoom="100%">适应宽度</button><button type="button" data-zoom="1600px">原始 1600px</button><button type="button" data-zoom="1900px">放大细节</button></div>
  <button type="button" onclick="window.print()">打印 A4 横向</button>
  <div class="toolbar"><div class="toolbar-actions">
    <button type="button" onclick="copyAsImage(this)">复制图片</button><button type="button" onclick="downloadPNG(this)">PNG</button><button type="button" onclick="downloadPDF(this)">PDF</button>
  </div><button type="button" title="图片与 PDF 导出需要加载 CDN" class="toolbar-toggle" onclick="this.parentElement.classList.toggle('expanded')" aria-label="导出选项">⋯</button></div>
</div>
<div class="viewport">{svg}</div>
<section class="experiments" aria-label="独立实验入口">
  <article class="experiment"><strong>独立探针 · 重复词元</strong>“{escape(REPEATED_CONTEXT)}” · IDs {repeated_ids} · 两处 {escape(tokenizer.int_to_str[repeated_ids[-1]])} 的 logits {"相同" if repeated_logits_equal else "不同"} · 选词 {escape("、".join(repeated_prediction_labels))}</article>
  <article class="experiment"><strong>跨步实验 · 因果注意力</strong>前 {len(step_inputs[0])} 个位置能否复用？<a href="../gpt2toy_inspector.html?view=compare">对照两步的 K/V 和同词预测 ↗</a></article>
  <article class="experiment"><strong>生成结果 · 两次完整前向</strong>{escape(tokenizer.decode(generated_ids))}　每步重算窗口，未启用 KV Cache。<a href="../gpt2toy_inspector.html?view=weights">查看全部权重 ↗</a></article>
</section>
<details class="module-guide"><summary>查看 {len(MODULE_NOTES)} 个模块的作用</summary><ol>{module_items}</ol></details>
</div>
<script>
(() => {{
  const validStages = new Set(Array.from(document.querySelectorAll('svg [data-stage]'), el => el.dataset.stage));
  const stepData = {step_json};
  const params = new URLSearchParams(location.search);
  let currentStep = params.get('step') === '2' ? 2 : 1;
  let currentMode = 'step' + currentStep;
  const tokenValue = params.get('token');
  const tokenParam = tokenValue === null ? NaN : Number(tokenValue);
  let currentToken = Number.isInteger(tokenParam) && tokenParam >= 0 && tokenParam < stepData[currentStep].ids.length
    ? tokenParam : stepData[currentStep].ids.length - 1;
  let currentStage = validStages.has(params.get('stage')) ? params.get('stage') : 'block';
  const inspectorLink = document.getElementById('inspector-link');

  function setUrl() {{
    const next = new URL(location.href);
    next.searchParams.set('step', String(currentStep));
    next.searchParams.set('token', String(currentToken));
    next.searchParams.set('stage', currentStage);
    try {{ history.replaceState(null, '', next); }} catch (_) {{ /* file:// may reject URL mutation; the link below remains current. */ }}
    inspectorLink.href = '../gpt2toy_inspector.html?step=' + currentStep + '&token=' + currentToken + '&stage=' + encodeURIComponent(currentStage);
  }}
  function setStage(stage) {{
    if (!validStages.has(stage)) return;
    currentStage = stage;
    document.body.dataset.stage = stage;
    document.querySelectorAll('.stage-node').forEach(el => el.classList.toggle('is-selected', el.dataset.stage === stage));
    document.querySelectorAll('.stage-group').forEach(el => el.classList.toggle('is-selected', el.dataset.stageGroup === stage));
    setExpansion();
    setUrl();
  }}
  function setExpansion() {{
    const hotBlock = document.querySelector('[data-expansion-trigger="block"]');
    const hotAttention = document.querySelector('[data-expansion-trigger="attention"]');
    const hovered = document.body.dataset.hoverExpansion || document.body.dataset.focusExpansion || '';
    const selected = currentStage === 'block' || currentStage === 'attention' ? currentStage : '';
    document.body.dataset.expansion = hovered || selected;
    if (hotBlock) hotBlock.classList.toggle('expansion-source', document.body.dataset.expansion === 'block');
    if (hotAttention) hotAttention.classList.toggle('expansion-source', document.body.dataset.expansion === 'attention');
  }}
  function setStep(step) {{
    currentStep = Number(step) === 2 ? 2 : 1;
    currentToken = stepData[currentStep].ids.length - 1;
    if (currentMode !== 'general') currentMode = 'step' + currentStep;
    render();
  }}
  function setToken(step, token) {{
    if (step !== currentStep) {{ currentStep = step; currentMode = currentMode === 'general' ? 'general' : 'step' + step; }}
    currentToken = Math.max(0, Math.min(token, stepData[currentStep].ids.length - 1));
    render();
  }}
  function render() {{
    const dims = currentMode;
    document.querySelectorAll('[data-dim-general]').forEach(el => {{
      const key = 'dim' + dims.charAt(0).toUpperCase() + dims.slice(1);
      el.textContent = el.dataset[key];
    }});
    document.querySelectorAll('[data-mode]').forEach(el => el.setAttribute('aria-pressed', String(el.dataset.mode === currentMode)));
    document.querySelectorAll('[data-generation-step]').forEach(el => el.classList.toggle('is-current-step', Number(el.dataset.generationStep) === currentStep));
    document.querySelectorAll('.token-choice').forEach(el => el.classList.toggle('is-current', Number(el.dataset.step) === currentStep && Number(el.dataset.token) === currentToken));
    document.querySelectorAll('.generation-bg').forEach(el => {{
      const parentStep = Number(el.parentElement.dataset.generationStep);
      el.setAttribute('stroke', parentStep === currentStep ? '#0369a1' : '#cbd5e1');
      el.setAttribute('stroke-width', parentStep === currentStep ? '2.5' : '1.5');
    }});
    const selected = stepData[currentStep].text[currentToken];
    const stepLabel = currentStep === 1 ? 'Step 1' : 'Step 2';
    const t = stepData[currentStep].ids.length;
    document.getElementById('state-line').textContent = currentMode === 'general'
      ? '通用尺寸 · B,T,D,H；本例 B=1，当前选中 token=' + currentToken + '（“' + selected + '”）'
      : stepLabel + ' · B=1 · T=' + t + ' · token=' + currentToken + '（“' + selected + '”）';
    const boundary = document.getElementById('mask-active-boundary');
    if (currentMode === 'general') boundary.setAttribute('visibility', 'hidden');
    else {{
      boundary.setAttribute('visibility', 'visible');
      boundary.setAttribute('width', String(18 * t));
      boundary.setAttribute('height', String(18 * t));
    }}
    setUrl();
  }}

  document.querySelectorAll('[data-mode]').forEach(button => button.addEventListener('click', () => {{
    if (button.dataset.mode === 'general') {{ currentMode = 'general'; render(); }}
    else {{ currentMode = button.dataset.mode; setStep(currentMode === 'step2' ? 2 : 1); }}
  }}));
  document.addEventListener('click', event => {{
    const token = event.target.closest('.token-choice');
    if (token) {{ setToken(Number(token.dataset.step), Number(token.dataset.token)); return; }}
    const stageNode = event.target.closest('svg [data-stage]');
    if (stageNode) {{ setStage(stageNode.dataset.stage); location.href = inspectorLink.href; return; }}
    const generationStep = event.target.closest('[data-generation-step]');
    if (generationStep) setStep(Number(generationStep.dataset.generationStep));
  }});
  document.querySelectorAll('[data-zoom]').forEach(button => button.addEventListener('click', () => {{
    document.querySelector('.viewport svg').style.width = button.dataset.zoom;
  }}));
  document.addEventListener('keydown', event => {{
    if (event.key !== 'Enter' && event.key !== ' ') return;
    const token = event.target.closest('.token-choice');
    if (token) {{ event.preventDefault(); setToken(Number(token.dataset.step), Number(token.dataset.token)); return; }}
    const stageNode = event.target.closest('svg [data-stage]');
    if (stageNode) {{ event.preventDefault(); setStage(stageNode.dataset.stage); location.href = inspectorLink.href; }}
  }});
  document.querySelectorAll('[data-expansion-trigger]').forEach(el => {{
    const kind = el.dataset.expansionTrigger;
    el.addEventListener('pointerenter', () => {{ document.body.dataset.hoverExpansion = kind; setExpansion(); }});
    el.addEventListener('pointerleave', () => {{ document.body.dataset.hoverExpansion = ''; setExpansion(); }});
    el.addEventListener('focus', () => {{ document.body.dataset.focusExpansion = kind; setExpansion(); }});
    el.addEventListener('blur', () => {{ document.body.dataset.focusExpansion = ''; setExpansion(); }});
  }});
  render();
  setStage(currentStage);
}})();
</script>{EXPORT_SCRIPT}</body></html>'''

html_path = OUT / "gpt2toy-architecture.html"
html_path.write_text(html, encoding="utf-8")


def render_png():
    """Render with Chrome first so installed CJK fonts are used; fall back to CairoSVG."""
    chrome_candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    ]
    found = next((path for path in chrome_candidates if path.is_file()), None)
    if found is None:
        chrome_on_path = shutil.which("chrome") or shutil.which("chrome.exe")
        found = Path(chrome_on_path) if chrome_on_path else None
    png_path = OUT / "gpt2toy-architecture.png"
    if found:
        with tempfile.TemporaryDirectory(prefix="gpt2toy-architecture-chrome-") as profile:
            screenshot = Path(profile) / "diagram.png"
            command = [
                str(found), "--headless=new", "--disable-gpu", "--hide-scrollbars",
                "--no-first-run", "--no-default-browser-check", "--disable-extensions",
                f"--user-data-dir={profile}", f"--window-size={W},{H}",
                f"--screenshot={screenshot}", svg_path.resolve().as_uri(),
            ]
            try:
                result = subprocess.run(command, capture_output=True, timeout=45)
            except (OSError, subprocess.TimeoutExpired):
                result = None
            if result and result.returncode == 0 and screenshot.is_file():
                png_path.write_bytes(screenshot.read_bytes())
                print(f"Rendered PNG with Chrome ({found}).")
                return
            print("Chrome SVG screenshot failed; falling back to CairoSVG.")
    import cairosvg
    cairosvg.svg2png(bytestring=svg.encode("utf-8"), write_to=str(png_path))
    print("Rendered PNG with CairoSVG fallback.")


render_png()
print("Generated SVG + interactive HTML + PNG; SVG XML valid.")
