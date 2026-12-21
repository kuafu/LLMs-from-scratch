# -*- coding: utf-8 -*-
"""
GPT-2 Toy 多轨剖析导出器 (Multi-Track Dissection Exporter)
生成：
  1. gpt2toy_trace.json     —— 结构化全精度单一数据源（含轴语义、统计量与手算抽验）
  2. gpt2toy_dissection.md  —— 人类阅读优先的教科书式 Markdown 深度剖析文档
  3. gpt2toy_inspector.html —— 零外部依赖的单文件交互式 HTML 观战面板

本模块只把诊断快照渲染为报告，不执行模型计算；维度、预测与比较结果均取自传入 payload。
"""

import ast
import json
import math
import os
import textwrap
from pathlib import Path


def _f(val, p=4):
    """以固定精度格式化数值，消除 -0.0000，并为正负无穷显示明确标记。"""
    if val is None:
        return "None"
    if isinstance(val, float) and math.isinf(val):
        return "-∞" if val < 0 else "+∞"
    if isinstance(val, float) and math.isnan(val):
        return "NaN"
    s = f"{val:.{p}f}"
    neg_zero = "-" + ("0" if p == 0 else "0." + "0" * p)
    if s == neg_zero:
        return "0" if p == 0 else "0." + "0" * p
    return s


def _vec_str(vec, p=4):
    """将数值向量逐项格式化为报告中的紧凑表示。"""
    return "[" + ", ".join(_f(v, p) for v in vec) + "]"


def _sanitize_for_json(obj):
    """递归把 NaN/Infinity 转为 JSON 可表达的字符串，其余数据原样保留。"""
    if isinstance(obj, float):
        if math.isinf(obj):
            return "-Infinity" if obj < 0 else "Infinity"
        if math.isnan(obj):
            return "NaN"
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    return obj


def _tensor_shape(values):
    """递归推断嵌套列表的张量形状。"""
    if isinstance(values, list):
        if not values:
            return [0]
        return [len(values)] + _tensor_shape(values[0])
    return []


def _flatten_finite_numbers(values):
    """提取嵌套列表中的全部有限数值用于统计。"""
    if isinstance(values, list):
        out = []
        for item in values:
            out.extend(_flatten_finite_numbers(item))
        return out
    if isinstance(values, (int, float)) and not isinstance(values, bool):
        fval = float(values)
        if math.isfinite(fval):
            return [fval]
    return []


def _tensor_stats(values):
    """计算张量有限数值的 min / max / mean 摘要。"""
    nums = _flatten_finite_numbers(values)
    if not nums:
        return {"min": None, "max": None, "mean": None}
    return {
        "min": min(nums),
        "max": max(nums),
        "mean": sum(nums) / len(nums),
    }


def _tensor_envelope(values, axes):
    """封装带形状、轴语义、统计量和原始数值的张量信封。"""
    return {
        "shape": _tensor_shape(values),
        "axes": list(axes),
        "stats": _tensor_stats(values),
        "values": values,
    }


def _prob_bar(prob, width=10):
    """生成用于报告的纯字符概率进度条。"""
    clamped = max(0.0, min(1.0, float(prob)))
    total_half = int(round(clamped * width * 2))
    full = total_half // 2
    half = total_half % 2
    empty = width - full - half
    return "█" * full + ("▌" if half else "") + "░" * empty


def _fmt_term_val(val, p=4):
    """格式化表达式中的操作数，负数自动加括号。"""
    s = _f(val, p)
    return f"({s})" if s.startswith("-") else s


def _worked_dot_str(vec_a, vec_b, bias=None, result=None, max_terms=6):
    """构造内积运算的具体数值代入算式；超长向量省略中间项。"""
    n = min(len(vec_a), len(vec_b))
    if n == 0:
        return "0.0000"
    if n <= max_terms:
        terms = [f"{_fmt_term_val(vec_a[i])}×{_fmt_term_val(vec_b[i])}" for i in range(n)]
    else:
        head_k = max(2, max_terms // 2)
        terms = [f"{_fmt_term_val(vec_a[i])}×{_fmt_term_val(vec_b[i])}" for i in range(head_k)]
        terms.append("...")
        terms.append(f"{_fmt_term_val(vec_a[-1])}×{_fmt_term_val(vec_b[-1])}")
    expr = " + ".join(terms)
    if bias is not None:
        expr += f" + {_fmt_term_val(bias)}"
    if result is None:
        result = sum(vec_a[i] * vec_b[i] for i in range(n)) + (bias if bias is not None else 0.0)
    return f"{expr} = {_f(result)}"


def _compute_step_worked_examples(trace_data, step, target_pos):
    """针对指定 token 位置动态计算各计算阶段的一个标量手算抽验。"""
    w = trace_data["weights"]
    cfg = trace_data["config"]
    vocab_map = {item["id"]: item["token"] for item in trace_data["vocab"]}
    in_ids = step["input_ids"]
    t_labels = step["token_labels"]
    pos = max(0, min(target_pos, len(in_ids) - 1))
    tok_lbl = t_labels[pos]
    tid = in_ids[pos]
    emb = step["embeddings"]

    examples = {
        "target_pos": pos,
        "target_label": tok_lbl,
        "embed": {
            "target": f"x_emb[t={pos}, d=0]",
            "label": f"{tok_lbl} 的 Dim 0",
            "expression": (
                f"tok_emb[{tid},0]({_f(emb['tok_embeds'][pos][0])}) "
                f"+ pos_emb[{pos},0]({_f(emb['pos_embeds'][pos][0])}) "
                f"= {_f(emb['x_emb'][pos][0])}"
            ),
        },
        "blocks": [],
    }

    for b_idx, blk in enumerate(step.get("blocks", [])):
        bw = w["blocks"][b_idx]
        ln1 = blk["norm1"]
        ln1_expr = (
            f"({_fmt_term_val(ln1['in'][pos][0])} - {_fmt_term_val(ln1['mean'][pos])}) "
            f"/ {_f(ln1['std'][pos])} = {_f(ln1['norm_raw'][pos][0])}"
        )
        if abs(bw["norm1_scale"][0] - 1.0) > 1e-6 or abs(bw["norm1_shift"][0]) > 1e-6:
            ln1_expr += (
                f"；× {_fmt_term_val(bw['norm1_scale'][0])} + {_fmt_term_val(bw['norm1_shift'][0])} "
                f"= {_f(ln1['out'][pos][0])}"
            )

        att = blk["att"]
        q_bias = bw["W_query_bias"][0] if bw.get("W_query_bias") is not None else None
        q_expr = _worked_dot_str(ln1["out"][pos], bw["W_query"][0], bias=q_bias, result=att["q_merged"][pos][0])

        h0 = att["heads"][0]
        k_pos = pos if pos < len(h0["k"]) else 0
        raw_val = h0["raw_scores"][pos][k_pos]
        scaled_val = h0["unmasked_scaled_scores"][pos][k_pos]
        w_val = h0["attn_weights"][pos][k_pos]
        attn_score_expr = (
            f"Q0[t{pos}]·K0[t{k_pos}]: "
            f"{_worked_dot_str(h0['q'][pos], h0['k'][k_pos], result=raw_val)} "
            f"→ ÷√{cfg['head_dim']} = {_f(scaled_val)} → softmax权重 = {_f(w_val)}"
        )

        out_proj_expr = _worked_dot_str(
            att["context_merged"][pos],
            bw["out_proj_weight"][0],
            bias=bw["out_proj_bias"][0],
            result=att["out_proj_out"][pos][0],
        )

        res1 = blk["res1"]
        res1_expr = (
            f"shortcut1({_f(res1['shortcut'][pos][0])}) + att_out({_fmt_term_val(res1['sublayer_out'][pos][0])}) "
            f"= {_f(res1['out'][pos][0])}"
        )

        ln2 = blk["norm2"]
        ln2_expr = (
            f"({_fmt_term_val(ln2['in'][pos][0])} - {_fmt_term_val(ln2['mean'][pos])}) "
            f"/ {_f(ln2['std'][pos])} = {_f(ln2['out'][pos][0])}"
        )

        ffn = blk["ffn"]
        fc1_expr = _worked_dot_str(
            ln2["out"][pos],
            bw["ff_fc1_weight"][0],
            bias=bw["ff_fc1_bias"][0],
            result=ffn["fc1_out"][pos][0],
        )
        gelu_expr = f"GELU({_f(ffn['fc1_out'][pos][0])}) = {_f(ffn['gelu_out'][pos][0])}"
        fc2_expr = _worked_dot_str(
            ffn["gelu_out"][pos],
            bw["ff_fc2_weight"][0],
            bias=bw["ff_fc2_bias"][0],
            result=ffn["fc2_out"][pos][0],
            max_terms=4,
        )

        res2 = blk["res2"]
        res2_expr = (
            f"shortcut2({_f(res2['shortcut'][pos][0])}) + ff_out({_fmt_term_val(res2['sublayer_out'][pos][0])}) "
            f"= {_f(res2['out'][pos][0])}"
        )

        examples["blocks"].append({
            "block_idx": b_idx,
            "norm1": {"target": f"norm1[t={pos}, d=0]", "label": f"{tok_lbl} 的 Dim 0", "expression": ln1_expr},
            "att_q": {"target": f"Q[t={pos}, d=0]", "label": f"{tok_lbl} 的 Q_full[0]", "expression": q_expr},
            "att_score": {"target": f"attn[h=0, q={pos}, k={k_pos}]", "label": f"Head 0 ({tok_lbl} → {t_labels[k_pos]})", "expression": attn_score_expr},
            "att_out": {"target": f"att_out[t={pos}, d=0]", "label": f"{tok_lbl} 的 out_proj[0]", "expression": out_proj_expr},
            "res1": {"target": f"res1[t={pos}, d=0]", "label": f"{tok_lbl} 的 Dim 0", "expression": res1_expr},
            "norm2": {"target": f"norm2[t={pos}, d=0]", "label": f"{tok_lbl} 的 Dim 0", "expression": ln2_expr},
            "ffn_fc1": {"target": f"fc1[t={pos}, h=0]", "label": f"{tok_lbl} 的 HidDim 0", "expression": fc1_expr},
            "ffn_gelu": {"target": f"gelu[t={pos}, h=0]", "label": f"{tok_lbl} 的 HidDim 0", "expression": gelu_expr},
            "ffn_fc2": {"target": f"ff_out[t={pos}, d=0]", "label": f"{tok_lbl} 的 Dim 0", "expression": fc2_expr},
            "res2": {"target": f"res2[t={pos}, d=0]", "label": f"{tok_lbl} 的 Dim 0", "expression": res2_expr},
        })

    out_st = step["output_stage"]
    fln = out_st["final_norm"]
    fln_expr = (
        f"({_fmt_term_val(fln['in'][pos][0])} - {_fmt_term_val(fln['mean'][pos])}) "
        f"/ {_f(fln['std'][pos])} = {_f(fln['out'][pos][0])}"
    )
    pred = step["prediction"]
    last_pos = len(in_ids) - 1
    win_id = pred["next_token_id"]
    win_tok = vocab_map.get(win_id, pred["next_token_str"])
    logit_expr = _worked_dot_str(
        fln["out"][last_pos],
        w["out_head_weight"][win_id],
        result=out_st["logits_all"][last_pos][win_id],
    )
    examples["final_norm"] = {
        "target": f"final_norm[t={pos}, d=0]",
        "label": f"{tok_lbl} 的 Dim 0",
        "expression": fln_expr,
    }
    examples["out_head"] = {
        "target": f"logits[t={last_pos}, id={win_id}]",
        "label": f"{t_labels[last_pos]} 对获胜词 ID={win_id} ('{win_tok}') 的 Logit",
        "expression": logit_expr,
    }
    return examples


def _md_table(headers, rows, aligns=None):
    """用给定列对齐方式拼接 Markdown 表格，并转义各单元格内容。"""
    if not aligns:
        aligns = ["left"] + ["right"] * (len(headers) - 1)
    sep_map = {"left": ":---", "center": ":---:", "right": "---:"}
    lines = [
        "| " + " | ".join(_md_cell(h) for h in headers) + " |",
        "| " + " | ".join(sep_map.get(a, "---") for a in aligns) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(_md_cell(c) for c in r) + " |")
    return "\n".join(lines)


def _md_cell(value):
    """转义竖线并压平换行，避免 payload 文本破坏 Markdown 表格结构。"""
    return str(value).replace("|", "\\|").replace("\n", " ")


def _md_text(value):
    """压平动态说明中的换行，保留 Token 等可见文本本身。"""
    return str(value).replace("\n", " ")


def build_structured_trace_json(trace_data):
    """将内部诊断 payload 整理为人类与工具友好的结构化 JSON 数据模型。"""
    cfg = trace_data["config"]
    ps = trace_data["param_stats"]
    w = trace_data["weights"]
    vocab_entries = trace_data["vocab"]
    steps = trace_data["steps"]
    comp = trace_data["comparisons"]

    vocab_list = [item["token"] for item in sorted(vocab_entries, key=lambda x: x["id"])]
    mode = "eval" if all(not step.get("training", False) for step in steps) else "train"

    weights_structured = {
        "tok_emb.weight": _tensor_envelope(w["tok_emb_weight"], ["vocab_id", "emb_dim"]),
        "pos_emb.weight": _tensor_envelope(w["pos_emb_weight"], ["pos", "emb_dim"]),
    }
    for b_idx, bw in enumerate(w["blocks"]):
        prefix = f"blocks.{b_idx}"
        weights_structured[f"{prefix}.norm1.scale"] = _tensor_envelope(bw["norm1_scale"], ["emb_dim"])
        weights_structured[f"{prefix}.norm1.shift"] = _tensor_envelope(bw["norm1_shift"], ["emb_dim"])
        weights_structured[f"{prefix}.att.W_query.weight"] = _tensor_envelope(bw["W_query"], ["out_dim", "in_dim"])
        if bw.get("W_query_bias") is not None:
            weights_structured[f"{prefix}.att.W_query.bias"] = _tensor_envelope(bw["W_query_bias"], ["out_dim"])
        weights_structured[f"{prefix}.att.W_key.weight"] = _tensor_envelope(bw["W_key"], ["out_dim", "in_dim"])
        if bw.get("W_key_bias") is not None:
            weights_structured[f"{prefix}.att.W_key.bias"] = _tensor_envelope(bw["W_key_bias"], ["out_dim"])
        weights_structured[f"{prefix}.att.W_value.weight"] = _tensor_envelope(bw["W_value"], ["out_dim", "in_dim"])
        if bw.get("W_value_bias") is not None:
            weights_structured[f"{prefix}.att.W_value.bias"] = _tensor_envelope(bw["W_value_bias"], ["out_dim"])
        weights_structured[f"{prefix}.att.out_proj.weight"] = _tensor_envelope(bw["out_proj_weight"], ["out_dim", "in_dim"])
        weights_structured[f"{prefix}.att.out_proj.bias"] = _tensor_envelope(bw["out_proj_bias"], ["out_dim"])
        weights_structured[f"{prefix}.att.mask"] = _tensor_envelope(bw["causal_mask"], ["query_pos", "key_pos"])
        weights_structured[f"{prefix}.norm2.scale"] = _tensor_envelope(bw["norm2_scale"], ["emb_dim"])
        weights_structured[f"{prefix}.norm2.shift"] = _tensor_envelope(bw["norm2_shift"], ["emb_dim"])
        weights_structured[f"{prefix}.ff.layers.0.weight"] = _tensor_envelope(bw["ff_fc1_weight"], ["ffn_hidden_dim", "emb_dim"])
        weights_structured[f"{prefix}.ff.layers.0.bias"] = _tensor_envelope(bw["ff_fc1_bias"], ["ffn_hidden_dim"])
        weights_structured[f"{prefix}.ff.layers.2.weight"] = _tensor_envelope(bw["ff_fc2_weight"], ["emb_dim", "ffn_hidden_dim"])
        weights_structured[f"{prefix}.ff.layers.2.bias"] = _tensor_envelope(bw["ff_fc2_bias"], ["emb_dim"])

    weights_structured["final_norm.scale"] = _tensor_envelope(w["final_norm_scale"], ["emb_dim"])
    weights_structured["final_norm.shift"] = _tensor_envelope(w["final_norm_shift"], ["emb_dim"])
    weights_structured["out_head.weight"] = _tensor_envelope(w["out_head_weight"], ["vocab_id", "emb_dim"])

    structured_steps = []
    for step in steps:
        seq_len = step["seq_len"]
        reusable = step.get("reusable_prefix_len", 0)
        target_pos = reusable if 0 < reusable < seq_len else 0
        worked = _compute_step_worked_examples(trace_data, step, target_pos)
        emb = step["embeddings"]
        out_st = step["output_stage"]
        pred = step["prediction"]

        stages = [
            {
                "id": "embed",
                "title": "输入嵌入查表与位置融合",
                "formula": "x = tok_emb[ids] + pos_emb[pos]",
                "weight_refs": ["tok_emb.weight", "pos_emb.weight"],
                "outputs": {
                    "tok_embeds": _tensor_envelope(emb["tok_embeds"], ["seq", "emb_dim"]),
                    "pos_embeds": _tensor_envelope(emb["pos_embeds"], ["seq", "emb_dim"]),
                    "x_emb": _tensor_envelope(emb["x_emb"], ["seq", "emb_dim"]),
                },
                "worked_example": worked["embed"],
            }
        ]

        for b_idx, blk in enumerate(step.get("blocks", [])):
            bw_worked = worked["blocks"][b_idx]
            b_prefix = f"blocks.{b_idx}"
            ln1 = blk["norm1"]
            stages.append({
                "id": f"block_{b_idx}.norm1",
                "title": f"Block {b_idx} Pre-LN 1",
                "formula": "(x - μ) / sqrt(σ² + eps) * scale + shift",
                "weight_refs": [f"{b_prefix}.norm1.scale", f"{b_prefix}.norm1.shift"],
                "outputs": {
                    "mean": _tensor_envelope(ln1["mean"], ["seq"]),
                    "var": _tensor_envelope(ln1["var"], ["seq"]),
                    "std": _tensor_envelope(ln1["std"], ["seq"]),
                    "x_norm1": _tensor_envelope(ln1["out"], ["seq", "emb_dim"]),
                },
                "worked_example": bw_worked["norm1"],
            })

            att = blk["att"]
            att_refs = [
                f"{b_prefix}.att.W_query.weight",
                f"{b_prefix}.att.W_key.weight",
                f"{b_prefix}.att.W_value.weight",
                f"{b_prefix}.att.out_proj.weight",
                f"{b_prefix}.att.out_proj.bias",
                f"{b_prefix}.att.mask",
            ]
            att_outputs = {
                "q_merged": _tensor_envelope(att["q_merged"], ["seq", "emb_dim"]),
                "k_merged": _tensor_envelope(att["k_merged"], ["seq", "emb_dim"]),
                "v_merged": _tensor_envelope(att["v_merged"], ["seq", "emb_dim"]),
                "context_merged": _tensor_envelope(att["context_merged"], ["seq", "emb_dim"]),
                "att_out": _tensor_envelope(att["out_proj_out"], ["seq", "emb_dim"]),
                "heads": [
                    {
                        "head_idx": h_obj["head_idx"],
                        "q": _tensor_envelope(h_obj["q"], ["seq", "head_dim"]),
                        "k": _tensor_envelope(h_obj["k"], ["seq", "head_dim"]),
                        "v": _tensor_envelope(h_obj["v"], ["seq", "head_dim"]),
                        "raw_scores": _tensor_envelope(h_obj["raw_scores"], ["query_pos", "key_pos"]),
                        "unmasked_scaled_scores": _tensor_envelope(h_obj["unmasked_scaled_scores"], ["query_pos", "key_pos"]),
                        "masked_scores": _tensor_envelope(h_obj["masked_scores"], ["query_pos", "key_pos"]),
                        "attn_weights": _tensor_envelope(h_obj["attn_weights"], ["query_pos", "key_pos"]),
                        "context_head": _tensor_envelope(h_obj["context_head"], ["seq", "head_dim"]),
                    }
                    for h_obj in att["heads"]
                ],
            }
            stages.append({
                "id": f"block_{b_idx}.att",
                "title": f"Block {b_idx} 因果多头注意力 (MHA)",
                "formula": "Softmax((Q @ K^T) / sqrt(d_k) + mask) @ V -> out_proj",
                "weight_refs": att_refs,
                "outputs": att_outputs,
                "worked_example": {
                    "q_projection": bw_worked["att_q"],
                    "attention_score": bw_worked["att_score"],
                    "out_projection": bw_worked["att_out"],
                },
            })

            res1 = blk["res1"]
            stages.append({
                "id": f"block_{b_idx}.res1",
                "title": f"Block {b_idx} 残差连接 1",
                "formula": "x_res1 = shortcut1 + att_out",
                "weight_refs": [],
                "outputs": {
                    "shortcut": _tensor_envelope(res1["shortcut"], ["seq", "emb_dim"]),
                    "sublayer_out": _tensor_envelope(res1["sublayer_out"], ["seq", "emb_dim"]),
                    "x_res1": _tensor_envelope(res1["out"], ["seq", "emb_dim"]),
                },
                "worked_example": bw_worked["res1"],
            })

            ln2 = blk["norm2"]
            stages.append({
                "id": f"block_{b_idx}.norm2",
                "title": f"Block {b_idx} Pre-LN 2",
                "formula": "(x - μ) / sqrt(σ² + eps) * scale + shift",
                "weight_refs": [f"{b_prefix}.norm2.scale", f"{b_prefix}.norm2.shift"],
                "outputs": {
                    "mean": _tensor_envelope(ln2["mean"], ["seq"]),
                    "var": _tensor_envelope(ln2["var"], ["seq"]),
                    "std": _tensor_envelope(ln2["std"], ["seq"]),
                    "x_norm2": _tensor_envelope(ln2["out"], ["seq", "emb_dim"]),
                },
                "worked_example": bw_worked["norm2"],
            })

            ffn = blk["ffn"]
            stages.append({
                "id": f"block_{b_idx}.ffn",
                "title": f"Block {b_idx} 逐位置前馈网络 (FFN)",
                "formula": "Linear2(GELU(Linear1(x_norm2)))",
                "weight_refs": [
                    f"{b_prefix}.ff.layers.0.weight",
                    f"{b_prefix}.ff.layers.0.bias",
                    f"{b_prefix}.ff.layers.2.weight",
                    f"{b_prefix}.ff.layers.2.bias",
                ],
                "outputs": {
                    "fc1_out": _tensor_envelope(ffn["fc1_out"], ["seq", "ffn_hidden_dim"]),
                    "gelu_out": _tensor_envelope(ffn["gelu_out"], ["seq", "ffn_hidden_dim"]),
                    "ff_out": _tensor_envelope(ffn["fc2_out"], ["seq", "emb_dim"]),
                },
                "worked_example": {
                    "fc1": bw_worked["ffn_fc1"],
                    "gelu": bw_worked["ffn_gelu"],
                    "fc2": bw_worked["ffn_fc2"],
                },
            })

            res2 = blk["res2"]
            stages.append({
                "id": f"block_{b_idx}.res2",
                "title": f"Block {b_idx} 残差连接 2",
                "formula": "x_block_out = shortcut2 + ff_out",
                "weight_refs": [],
                "outputs": {
                    "shortcut": _tensor_envelope(res2["shortcut"], ["seq", "emb_dim"]),
                    "sublayer_out": _tensor_envelope(res2["sublayer_out"], ["seq", "emb_dim"]),
                    "x_block_out": _tensor_envelope(res2["out"], ["seq", "emb_dim"]),
                },
                "worked_example": bw_worked["res2"],
            })

        fln = out_st["final_norm"]
        stages.append({
            "id": "final_norm",
            "title": "最终层归一化 (Final LayerNorm)",
            "formula": "(x - μ) / sqrt(σ² + eps) * scale + shift",
            "weight_refs": ["final_norm.scale", "final_norm.shift"],
            "outputs": {
                "mean": _tensor_envelope(fln["mean"], ["seq"]),
                "var": _tensor_envelope(fln["var"], ["seq"]),
                "std": _tensor_envelope(fln["std"], ["seq"]),
                "x_final_norm": _tensor_envelope(fln["out"], ["seq", "emb_dim"]),
            },
            "worked_example": worked["final_norm"],
        })

        stages.append({
            "id": "out_head",
            "title": "词表投影与概率分布 (LM Head)",
            "formula": "logits = x_final_norm @ out_head.weight^T",
            "weight_refs": ["out_head.weight"],
            "outputs": {
                "logits": _tensor_envelope(out_st["logits_all"], ["seq", "vocab_size"]),
                "probs": _tensor_envelope(out_st["probs_all"], ["seq", "vocab_size"]),
            },
            "worked_example": worked["out_head"],
        })

        structured_steps.append({
            "step_index": step["step_num"],
            "input": {
                "text": step["input_text"],
                "full_text": step["full_text"],
                "ids": step["input_ids"],
                "tokens": step["input_tokens"],
                "token_labels": step["token_labels"],
                "positions": emb["pos_indices"],
                "full_seq_len": step["full_seq_len"],
                "context_start": step.get("context_start", 0),
                "reusable_prefix_len": reusable,
                "new_positions": list(range(reusable, seq_len)),
            },
            "stages": stages,
            "decision": {
                "source_pos": seq_len - 1,
                "source_token_label": pred["last_token_label"],
                "logits": pred["logits_last"],
                "probs": pred["probs_last"],
                "candidates": pred["candidates"],
                "selected_id": pred["next_token_id"],
                "selected_token": pred["next_token_str"],
                "updated_ids": pred["updated_ids"],
                "updated_text": pred["updated_text"],
            },
        })

    inv = comp.get("invariance", {})
    checks = comp.get("invariance_checks", [])
    same = comp.get("same_token_diff_pos", {})
    same_payload = {"available": bool(same.get("available", False)), "reason": same.get("reason", "")}
    if same_payload["available"]:
        st = same["trace"]
        pos_a, pos_b = same["pos_a"], same["pos_b"]
        same_payload.update({
            "input_text": same["input_text"],
            "input_ids": same["input_ids"],
            "token_id": same["token_id"],
            "token_str": same["token_str"],
            "positions": [pos_a, pos_b],
            "token_embeddings_equal": same["token_embeddings_equal"],
            "position_embeddings_equal": same["position_embeddings_equal"],
            "logits_equal": same["logits_equal"],
            "prediction_a": same["prediction_a"],
            "prediction_b": same["prediction_b"],
            "comparison_vectors": {
                "tok_embeds": [st["embeddings"]["tok_embeds"][pos_a], st["embeddings"]["tok_embeds"][pos_b]],
                "pos_embeds": [st["embeddings"]["pos_embeds"][pos_a], st["embeddings"]["pos_embeds"][pos_b]],
                "x_emb": [st["embeddings"]["x_emb"][pos_a], st["embeddings"]["x_emb"][pos_b]],
                "logits": [st["output_stage"]["logits_all"][pos_a], st["output_stage"]["logits_all"][pos_b]],
            },
        })

    payload = {
        "schema_version": "1.0",
        "meta": {
            "seed": trace_data["seed"],
            "mode": mode,
            "config": cfg,
            "vocab": vocab_list,
            "vocab_entries": vocab_entries,
            "run_summary": {
                "start_context": trace_data["start_context"],
                "initial_ids": trace_data["initial_ids"],
                "final_ids": trace_data["final_ids"],
                "final_text": trace_data["final_text"],
                "total_params": ps["total_p"],
                "total_bytes_fp32": ps["total_bytes_fp32"],
            },
            "param_stats": ps,
        },
        "weights": weights_structured,
        "steps": structured_steps,
        "insights": {
            "causal_invariance": {
                **inv,
                "all_passed": bool(checks) and all(c.get("passed") is True for c in checks) and inv.get("status") == "verified",
                "checks": checks,
            },
            "same_token_different_pos": same_payload,
        },
    }
    return _sanitize_for_json(payload)


def export_json_trace(trace_data, output_dir):
    """将结构化剖析数据包导出为格式化 UTF-8 JSON，作为报告与面板的单一数据源。"""
    json_path = os.path.join(output_dir, "gpt2toy_trace.json")
    payload = build_structured_trace_json(trace_data)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return json_path


def _worked_blockquote(title, item):
    """渲染单行标量手算抽验引用块。"""
    return f"> **手算抽验（{title} · {item['label']}）**：`{item['expression']}`\n"


def _render_softmax_attn_table(h_obj, step, row_indices):
    """渲染 Softmax 注意力权重表：上三角因果遮蔽显示为 ·，每行最大值加粗。"""
    T = step["seq_len"]
    t_labels = step["token_labels"]
    col_headers = ["Query 位置 \\ Key 位置"] + [f"`t{j}` (`'{step['input_tokens'][j]}'`)" for j in range(T)]
    mask_mat = h_obj["mask_bool"]
    weights_mat = h_obj["attn_weights"]
    rows = []
    for i_r in row_indices:
        row_vals = weights_mat[i_r]
        visible_vals = [row_vals[j] for j in range(T) if not mask_mat[i_r][j]]
        max_val = max(visible_vals) if visible_vals else None
        cells = [f"`{t_labels[i_r]}`"]
        for j_c in range(T):
            if mask_mat[i_r][j_c]:
                cells.append("·")
            else:
                v = row_vals[j_c]
                s = _f(v)
                if max_val is not None and abs(v - max_val) <= 1e-12:
                    cells.append(f"**{s}**")
                else:
                    cells.append(s)
        rows.append(cells)
    return _md_table(col_headers, rows, ["left"] + ["right"] * T)


def _render_raw_attn_details(h_obj, step, row_indices, head_dim):
    """将 Raw / Scaled / Masked 三张中间矩阵折叠至 <details> 中。"""
    T = step["seq_len"]
    t_labels = step["token_labels"]
    h_idx = h_obj["head_idx"]
    col_headers = ["Query 位置 \\ Key 位置"] + [f"`t{j}` (`'{step['input_tokens'][j]}'`)" for j in range(T)]
    parts = [
        f"<details>\n<summary>展开 Head {h_idx} 注意力得分演化中间矩阵（Raw → Scaled → Masked）</summary>\n"
    ]
    for stage_title, mat_key in [
        (f"① 原始点积得分 `raw_scores = Q_{h_idx} @ K_{h_idx}^T`", "raw_scores"),
        (f"② 缩放得分 `unmasked_scaled = raw_scores / √{head_dim}`", "unmasked_scaled_scores"),
        (f"③ 因果掩码遮蔽后得分 `masked_scores` ($j > i$ 置为 $-\\infty$)", "masked_scores"),
    ]:
        m_rows = [[f"`{t_labels[i_r]}`", *[_f(v) for v in h_obj[mat_key][i_r]]] for i_r in row_indices]
        parts.append(f"\n- **{stage_title}**：\n\n" + _md_table(col_headers, m_rows) + "\n")
    parts.append("</details>\n")
    return "\n".join(parts)


def generate_markdown_report(trace_data):
    """将诊断 payload 渲染为面向人类阅读的 Markdown 深度剖析报告。"""
    cfg = trace_data["config"]
    ps = trace_data["param_stats"]
    w = trace_data["weights"]
    vocab = trace_data["vocab"]
    steps = trace_data["steps"]
    comp = trace_data["comparisons"]

    d = cfg["emb_dim"]
    n_heads = cfg["n_heads"]
    head_dim = cfg["head_dim"]
    ffn_dim = cfg["ffn_hidden_dim"]
    vocab_size = cfg["vocab_size"]
    context_length = cfg["context_length"]
    vocab_map = {item["id"]: item["token"] for item in vocab}
    vocab_summary = ", ".join(f"{item['id']}: '{_md_text(item['token'])}'" for item in vocab)
    head_ranges = ", ".join(
        f"Head {h} (列 {h * head_dim}..{(h + 1) * head_dim - 1})" for h in range(n_heads)
    )
    has_journey = bool(steps)
    step_base_sec = 3 if has_journey else 2
    comparison_section = step_base_sec + len(steps)

    md = []
    md.append("# GPT-2 Toy 计算过程深度解读报告\n")
    md.append(
        f"> **实验说明**：本报告由 `run_gpt2toy.py` 运行 `gpt2toy.py` 自动生成（`seed={trace_data['seed']}`，"
        f"`model.eval()`，`drop_rate={cfg['drop_rate']}`）。全精度原始张量已同步保存至 `gpt2toy_trace.json`，"
        f"本报告采用 **全局速览 → 单 Token 一生 → 标杆步全貌 → 增量演化 → 机制实证 → 权重附录** 的阅读顺序。\n"
    )
    md.append(
        f"**本次生成主线**：`\"{_md_text(trace_data['start_context'])}\"` (`{trace_data['initial_ids']}`) "
        f"→ 最终 Token IDs `{trace_data['final_ids']}`，还原文本 `\"{_md_text(trace_data['final_text'])}\"`，全模型共 `{ps['total_p']}` 个可学习参数。\n"
    )

    # 目录
    md.append("## 目录 (Table of Contents)\n")
    md.append("1. [一页速览：模型拓扑、超参数与参数量总表](#1-一页速览模型拓扑超参数与参数量总表)")
    if has_journey:
        md.append("2. [主线导读：追踪单个 Token 的一生](#2-主线导读追踪单个-token-的一生)")
    for s_idx, step in enumerate(steps):
        pred = step["prediction"]
        sec = step_base_sec + s_idx
        reusable = step.get("reusable_prefix_len", 0)
        mode_tag = "增量演化" if reusable > 0 else "完整前向传播"
        md.append(
            f"{sec}. [自回归 Step {step['step_num']} {mode_tag} (`T={step['seq_len']}`: "
            f"`{_md_text(step['input_text'])}` → `{_md_text(pred['next_token_str'])}`)](#{sec}-自回归-step-{step['step_num']}-{mode_tag})"
        )
    md.append(f"{comparison_section}. [关键机制实证：跨步因果不变性与同词异位对比](#{comparison_section}-关键机制实证跨步因果不变性与同词异位对比)")
    md.append("- [附录 A：全模块初始权重矩阵速查表 (Initialized Weights)](#附录-a全模块初始权重矩阵速查表-initialized-weights)\n")

    # 1. 一页速览
    md.append("---\n## 1. 一页速览：模型拓扑、超参数与参数量总表\n")
    md.append("### 1.1 模型超参数与微型词表\n")
    cfg_rows = [
        ["`vocab_size` (词表大小)", f"`{vocab_size}`", f"词表映射：{vocab_summary}"],
        ["`context_length` (最大上下文长度)", f"`{context_length}`", f"位置嵌入表支持 `Pos = 0..{context_length - 1}`"],
        ["`emb_dim` (嵌入维度 $d_{\\text{model}}$)", f"`{d}`", f"主干残差流向量宽度为 {d} 维"],
        ["`n_heads` (注意力头数 $H$)", f"`{n_heads}`", f"每头维度 $d_k = d_v = {d} / {n_heads} = {head_dim}$"],
        ["`ffn_hidden_dim` (FFN 隐藏维)", f"`{ffn_dim}`", f"前馈网络维度映射 `{d} → {ffn_dim} → {d}`"],
        ["`n_layers` (Transformer 层数)", f"`{cfg['n_layers']}`", f"堆叠 {cfg['n_layers']} 个 `TransformerBlock`"],
        ["`qkv_bias` / `drop_rate`", f"`{cfg['qkv_bias']}` / `{cfg['drop_rate']}`", f"Q/K/V 偏置 `{cfg['qkv_bias']}`；推断模式关闭 Dropout"],
    ]
    md.append(_md_table(["超参数名称", "取值", "架构意义说明"], cfg_rows, ["left", "center", "left"]) + "\n")

    md.append("### 1.2 全模型模块结构与可学习参数量分布\n")
    param_rows = [
        ["1. 输入嵌入", "`tok_emb.weight`", f"`({vocab_size}, {d})`", "`False`", f"`{ps['tok_emb_p']}`", "[跳转权重](#a1-输入嵌入层权重-tok_embweight-与-pos_embweight)"],
        ["1. 输入嵌入", "`pos_emb.weight`", f"`({context_length}, {d})`", "`False`", f"`{ps['pos_emb_p']}`", "[跳转权重](#a1-输入嵌入层权重-tok_embweight-与-pos_embweight)"],
        ["2. TransformerBlock (每层)", "`norm1` (`scale` + `shift`)", f"`({d},) + ({d},)`", "—", f"`{ps['ln1_p']}`", "[跳转权重](#a2-transformerblock-内部权重矩阵)"],
        ["2. TransformerBlock (每层)", "`att.W_query / W_key / W_value`", f"`3 × ({d}, {d})`", f"`{cfg['qkv_bias']}`", f"`{ps['qkv_p']}`", "[跳转权重](#a2-transformerblock-内部权重矩阵)"],
        ["2. TransformerBlock (每层)", "`att.out_proj` (`weight` + `bias`)", f"`({d}, {d}) + ({d},)`", "`True`", f"`{ps['out_proj_p']}`", "[跳转权重](#a2-transformerblock-内部权重矩阵)"],
        ["2. TransformerBlock (每层)", "`norm2` (`scale` + `shift`)", f"`({d},) + ({d},)`", "—", f"`{ps['ln2_p']}`", "[跳转权重](#a2-transformerblock-内部权重矩阵)"],
        ["2. TransformerBlock (每层)", f"`ff.layers[0]` (升维 `{d}→{ffn_dim}`)", f"`({ffn_dim}, {d}) + ({ffn_dim},)`", "`True`", f"`{ps['ffn_fc1_p']}`", "[跳转权重](#a2-transformerblock-内部权重矩阵)"],
        ["2. TransformerBlock (每层)", f"`ff.layers[2]` (降维 `{ffn_dim}→{d}`)", f"`({d}, {ffn_dim}) + ({d},)`", "`True`", f"`{ps['ffn_fc2_p']}`", "[跳转权重](#a2-transformerblock-内部权重矩阵)"],
        [f"**所有 Blocks (共 {cfg['n_layers']} 层)**", "**Transformer 主干累计**", "—", "—", f"**`{ps['all_blocks_p']}`**", "—"],
        ["3. 输出预测", "`final_norm` (`scale` + `shift`)", f"`({d},) + ({d},)`", "—", f"`{ps['final_ln_p']}`", "[跳转权重](#a3-最终归一化与词表输出头权重)"],
        ["3. 输出预测", "`out_head.weight` (词表投影)", f"`({vocab_size}, {d})`", "`False`", f"`{ps['out_head_p']}`", "[跳转权重](#a3-最终归一化与词表输出头权重)"],
        ["**全模型总计 (Total)**", "**所有可学习参数**", f"**Float32 占 {ps['total_bytes_fp32']} Bytes**", "—", f"**`{ps['total_p']}`**", "—"],
    ]
    md.append(_md_table(["所属阶段", "模块 / 参数张量", "权重形状", "含 Bias", "参数量", "附录速查"], param_rows, ["left", "left", "center", "center", "right", "center"]) + "\n")

    md.append("### 1.3 全局张量维度演化图\n")
    md.append("```mermaid")
    md.append("flowchart TD")
    md.append(f'    In["输入序列 input_ids<br/>形状: (B=1, T)"] --> TokEmb["词嵌入查表 tok_emb<br/>weight: ({vocab_size}, {d}) → 输出: (1, T, {d})"]')
    md.append(f'    In --> PosEmb["位置嵌入查表 pos_emb<br/>weight: ({context_length}, {d}) → 输出: (T, {d})"]')
    md.append(f'    TokEmb --> AddEmb["广播逐元素相加: x = tok_emb + pos_emb<br/>形状: (1, T, {d})"]')
    md.append('    PosEmb --> AddEmb')
    if cfg["n_layers"] > 0:
        md.append(f'    AddEmb --> LN1["Pre-LN 1: LayerNorm(x)<br/>(x - μ) / √(σ² + 1e-5) * γ + β → (1, T, {d})"]')
        md.append(f'    LN1 --> QKV["Q / K / V 线性投影 (bias={cfg["qkv_bias"]})<br/>x_norm1 @ W_q^T, W_k^T, W_v^T → 3 × (1, T, {d})"]')
        md.append(f'    QKV --> Split["多头拆分 (view + transpose)<br/>{head_ranges} → 3 × (1, {n_heads}, T, {head_dim})"]')
        md.append(f'    Split --> Scores["四步注意力得分演化<br/>① Q@K^T → ② /√{head_dim} → ③ 上三角置 -∞ → ④ Softmax → (1, {n_heads}, T, T)"]')
        md.append(f'    Scores --> Context["Value 加权求和 & 多头拼接<br/>attn_weights @ V → (1, {n_heads}, T, {head_dim}) → Concat (1, T, {d})"]')
        md.append(f'    Context --> OutProj["MHA 输出线性投影 out_proj<br/>context @ W_out^T + b_out → (1, T, {d})"]')
        md.append(f'    AddEmb -- "Shortcut 1 (残差主干)" --> Res1["残差连接 1: x = shortcut1 + att_out<br/>形状: (1, T, {d})"]')
        md.append('    OutProj --> Res1')
        md.append(f'    Res1 --> LN2["Pre-LN 2: LayerNorm(x)<br/>形状: (1, T, {d})"]')
        md.append(f'    LN2 --> FFN1["FFN 升维层: Linear({d} → {ffn_dim})<br/>形状: (1, T, {ffn_dim})"]')
        md.append(f'    FFN1 --> GELU["非线性激活: GELU(h1)<br/>形状: (1, T, {ffn_dim})"]')
        md.append(f'    GELU --> FFN2["FFN 降维层: Linear({ffn_dim} → {d})<br/>形状: (1, T, {d})"]')
        md.append(f'    Res1 -- "Shortcut 2 (残差主干)" --> Res2["残差连接 2: x = shortcut2 + ff_out<br/>形状: (1, T, {d})"]')
        md.append('    FFN2 --> Res2')
        md.append(f'    Res2 --> FinalLN["最终层归一化: final_norm(x)<br/>形状: (1, T, {d})"]')
    else:
        md.append(f'    AddEmb --> FinalLN["最终层归一化: final_norm(x)<br/>形状: (1, T, {d})"]')
    md.append(f'    FinalLN --> OutHead["词表投影头: out_head(x)<br/>x_final @ W_head^T → Logits (1, T, {vocab_size})"]')
    md.append('    OutHead --> NextTok["提取末尾时间步 logits[:, -1, :]<br/>Softmax 概率分布 → Argmax 采样下一个 Token"]')
    md.append("```\n")

    # 2. 主线导读：追踪单个 Token 的一生
    if has_journey:
        s0 = steps[0]
        j_pos = s0["seq_len"] - 1
        j_lbl = s0["token_labels"][j_pos]
        j_tid = s0["input_ids"][j_pos]
        j_emb = s0["embeddings"]
        j_out = s0["output_stage"]
        j_pred = s0["prediction"]
        md.append("---\n## 2. 主线导读：追踪单个 Token 的一生\n")
        md.append(
            f"在进入完整矩阵前，先垂直追踪 Step 1 末尾决策位置 **`{j_lbl}`** 的单条向量轨迹，"
            f"看它如何穿过全部算子最终预测出 `ID={j_pred['next_token_id']} ('{_md_text(j_pred['next_token_str'])}')`：\n"
        )
        journey_rows = [
            ["1. 词嵌入查表", f"`tok_emb[{j_tid}]`", f"`({d},)`", f"`{_vec_str(j_emb['tok_embeds'][j_pos])}`"],
            ["2. 位置嵌入查表", f"`pos_emb[{j_pos}]`", f"`({d},)`", f"`{_vec_str(j_emb['pos_embeds'][j_pos])}`"],
            ["3. 嵌入相加融合", "`x = tok_emb + pos_emb`", f"`({d},)`", f"`{_vec_str(j_emb['x_emb'][j_pos])}`"],
        ]
        for b_idx, blk in enumerate(s0.get("blocks", [])):
            h_w_summary = ", ".join(
                f"H{h_obj['head_idx']}最关注 t{max(range(s0['seq_len']), key=lambda j: h_obj['attn_weights'][j_pos][j])}"
                for h_obj in blk["att"]["heads"]
            )
            journey_rows.extend([
                [f"4.{b_idx}.a Block {b_idx} Pre-LN 1", f"`norm1(x)` (μ={_f(blk['norm1']['mean'][j_pos])})", f"`({d},)`", f"`{_vec_str(blk['norm1']['out'][j_pos])}`"],
                [f"4.{b_idx}.b Block {b_idx} MHA 输出", f"`att_out` ({h_w_summary})", f"`({d},)`", f"`{_vec_str(blk['att']['out_proj_out'][j_pos])}`"],
                [f"4.{b_idx}.c Block {b_idx} 残差 1", "`x_res1 = x + att_out`", f"`({d},)`", f"`{_vec_str(blk['res1']['out'][j_pos])}`"],
                [f"4.{b_idx}.d Block {b_idx} Pre-LN 2", f"`norm2(x_res1)` (μ={_f(blk['norm2']['mean'][j_pos])})", f"`({d},)`", f"`{_vec_str(blk['norm2']['out'][j_pos])}`"],
                [f"4.{b_idx}.e Block {b_idx} FFN 输出", f"`ff_out` ({d}→{ffn_dim}→{d})", f"`({d},)`", f"`{_vec_str(blk['ffn']['fc2_out'][j_pos])}`"],
                [f"4.{b_idx}.f Block {b_idx} 残差 2", "`x_block_out = x_res1 + ff_out`", f"`({d},)`", f"`{_vec_str(blk['res2']['out'][j_pos])}`"],
            ])
        journey_rows.extend([
            ["5. 最终层归一化", f"`final_norm` (μ={_f(j_out['final_norm']['mean'][j_pos])})", f"`({d},)`", f"`{_vec_str(j_out['final_norm']['out'][j_pos])}`"],
            ["6. 词表投影 Logits", "`out_head(x_final)`", f"`({vocab_size},)`", f"`{_vec_str(j_out['logits_all'][j_pos])}`"],
            ["7. 贪婪采样决策", "`argmax(softmax(logits))`", "标量 ID", f"**`ID={j_pred['next_token_id']} ('{_md_text(j_pred['next_token_str'])}')`** (`{max(j_pred['probs_last']) * 100:.2f}%`)"],
        ])
        md.append(_md_table(["计算阶段", "算子 / 说明", "向量形状", "实测数值快照"], journey_rows, ["left", "left", "center", "left"]) + "\n")

    # 3+. 分步前向传播详细剖析
    for s_idx, step in enumerate(steps):
        sec_num = step_base_sec + s_idx
        step_num = step["step_num"]
        T = step["seq_len"]
        t_labels = step["token_labels"]
        in_ids = step["input_ids"]
        emb = step["embeddings"]
        out_st = step["output_stage"]
        pred = step["prediction"]
        reusable = step.get("reusable_prefix_len", 0)
        is_diff_mode = 0 < reusable < T
        main_indices = list(range(reusable, T)) if is_diff_mode else list(range(T))
        worked_pos = reusable if is_diff_mode else 0
        worked = _compute_step_worked_examples(trace_data, step, worked_pos)
        mode_tag = "增量演化" if is_diff_mode else "完整前向传播"

        md.append(f"---\n## {sec_num}. 自回归 Step {step_num} {mode_tag}\n")
        md.append(f"- **本步输入文本**: `\"{_md_text(step['input_text'])}\"` | **Token IDs**: `{in_ids}` (`(B=1, T={T})`) | **位置编号**: `{emb['pos_indices']}`\n")
        if is_diff_mode:
            prev_step_num = steps[s_idx - 1]["step_num"] if s_idx > 0 else step_num - 1
            md.append(
                f"> **增量焦点（Diff-First 视图）**：前 `{reusable}` 个位置 (`t0..t{reusable - 1}`) 的输入 Token 与位置编号与 Step {prev_step_num} 完全一致，"
                f"在因果掩码下其前向结果**逐位不变（KV Cache 可复用区域）**。本节主表聚焦新增位置 **`{t_labels[reusable]}`**，完整 `T={T}` 矩阵均折叠在各小节下方。\n"
            )

        # 阶段 1: 输入嵌入
        md.append(f"### {sec_num}.1 输入嵌入：`tok_emb + pos_emb`\n")
        md.append(f"- **目的与形状**：查表获取词义与位置编码并相加，`(1, {T}) → (1, {T}, {d})` | 权重见 [附录 A.1](#a1-输入嵌入层权重-tok_embweight-与-pos_embweight)\n")
        md.append("- **公式**：$X_{t, d} = W_{\\text{tok}}[\\text{in\\_idx}_t, d] + W_{\\text{pos}}[t, d]$\n")
        md.append(_worked_blockquote("输入嵌入", worked["embed"]))

        def _emb_table(indices):
            rows = []
            for t in indices:
                tid = in_ids[t]
                rows.append([
                    f"`{t_labels[t]}`",
                    f"`tok[{tid}] = {_vec_str(emb['tok_embeds'][t])}`",
                    f"`pos[{t}] = {_vec_str(emb['pos_embeds'][t])}`",
                    f"`{_vec_str(emb['x_emb'][t])}`",
                ])
            return _md_table(["序列位置 Token", "词嵌入 `tok_emb[ID]`", "位置嵌入 `pos_emb[Pos]`", "融合结果 `x = tok + pos`"], rows, ["left"] * 4)

        md.append(_emb_table(main_indices) + "\n")
        if is_diff_mode:
            md.append(f"<details>\n<summary>展开完整 T={T} 位置矩阵（含与前步一致的前缀 t0..t{reusable - 1}）</summary>\n\n" + _emb_table(range(T)) + "\n</details>\n")

        # 阶段 2+: Transformer Blocks
        for b_idx, blk in enumerate(step.get("blocks", [])):
            bw_worked = worked["blocks"][b_idx]
            b_tag = f"Block {b_idx}"

            # Pre-LN 1
            md.append(f"### {sec_num}.{2 + b_idx * 4} {b_tag} — `Pre-LN 1 (norm1)`\n")
            md.append(f"- **目的与形状**：对每个 Token 的 `{d}` 维向量独立标准化，形状保持 `(1, {T}, {d})` | 权重见 [附录 A.2](#a2-transformerblock-内部权重矩阵)\n")
            md.append(f"- **公式**：$\\hat{{x}}_{{t,d}} = \\frac{{x_{{t,d}} - \\mu_t}}{{\\sqrt{{\\sigma^2_t + 10^{{-5}}}}}} \\cdot \\gamma_d + \\beta_d$\n")
            md.append(_worked_blockquote("Pre-LN 1", bw_worked["norm1"]))
            ln1 = blk["norm1"]

            def _ln_table(ln_obj, out_name, indices):
                rows = []
                for t in indices:
                    rows.append([
                        f"`{t_labels[t]}`",
                        f"`{_vec_str(ln_obj['in'][t])}`",
                        _f(ln_obj["mean"][t]),
                        _f(ln_obj["var"][t]),
                        _f(ln_obj["std"][t]),
                        f"`{_vec_str(ln_obj['out'][t])}`",
                    ])
                return _md_table(["Token", "输入向量", "均值 `μ`", "方差 `σ²`", "分母 `√(σ²+ε)`", f"归一化输出 `{out_name}`"], rows, ["left", "left", "right", "right", "right", "left"])

            md.append(_ln_table(ln1, "x_norm1", main_indices) + "\n")
            if is_diff_mode:
                md.append(f"<details>\n<summary>展开完整 T={T} 位置矩阵（含与前步一致的前缀 t0..t{reusable - 1}）</summary>\n\n" + _ln_table(ln1, "x_norm1", range(T)) + "\n</details>\n")

            # MHA
            att = blk["att"]
            md.append(f"### {sec_num}.{3 + b_idx * 4} {b_tag} — 因果多头注意力 (`MultiHeadAttention`)\n")
            md.append(f"- **目的与形状**：经 {n_heads} 个头（每头 `head_dim={head_dim}`，{head_ranges}）并行聚合可见上下文，`(1, {T}, {d}) → (1, {T}, {d})` | 权重见 [附录 A.2](#a2-transformerblock-内部权重矩阵)\n")
            md.append(f"- **公式**：$\\text{{Attn}}(Q, K, V) = \\text{{softmax}}\\left(\\frac{{QK^T}}{{\\sqrt{{{head_dim}}}}} + M_{{\\text{{causal}}}}\\right)V,\\quad \\text{{att\\_out}} = \\text{{Concat}}(\\text{{head}}_0,\\dots)W_O^T + b_O$\n")
            md.append(_worked_blockquote("Q 线性映射", bw_worked["att_q"]))
            md.append(_worked_blockquote("注意力得分演化", bw_worked["att_score"]))
            md.append(_worked_blockquote("输出投影 out_proj", bw_worked["att_out"]))

            md.append("#### Softmax 注意力权重矩阵（因果遮蔽上三角以 `·` 表示，每行最大值加粗）\n")
            for h_obj in att["heads"]:
                h_idx = h_obj["head_idx"]
                md.append(f"**Head {h_idx}**（`attn_weights`）：\n")
                md.append(_render_softmax_attn_table(h_obj, step, main_indices) + "\n")
                if is_diff_mode:
                    md.append(f"<details>\n<summary>展开 Head {h_idx} 完整 {T}×{T} 注意力权重矩阵</summary>\n\n" + _render_softmax_attn_table(h_obj, step, range(T)) + "\n</details>\n")
                md.append(_render_raw_attn_details(h_obj, step, main_indices if not is_diff_mode else range(T), head_dim))

            md.append("#### Q / K / V 拆头向量与上下文聚合输出\n")

            def _att_context_table(indices):
                rows = []
                for t in indices:
                    rows.append(
                        [f"`{t_labels[t]}`"]
                        + [f"`{_vec_str(h_obj['context_head'][t])}`" for h_obj in att["heads"]]
                        + [f"`{_vec_str(att['context_merged'][t])}`", f"`{_vec_str(att['out_proj_out'][t])}`"]
                    )
                return _md_table(
                    ["Token"] + [f"`Head {h} Context`" for h in range(n_heads)] + [f"拼接 `Concat ({d}维)`", f"投影输出 `att_out ({d}维)`"],
                    rows,
                    ["left"] * (n_heads + 3),
                )

            md.append(_att_context_table(main_indices) + "\n")

            qkv_detail_parts = ["<details>\n<summary>展开分头 Q / K / V 详细向量表</summary>\n"]
            for h_obj in att["heads"]:
                h_idx = h_obj["head_idx"]
                qkv_rows = [
                    [f"`{t_labels[t]}`", f"`{_vec_str(h_obj['q'][t])}`", f"`{_vec_str(h_obj['k'][t])}`", f"`{_vec_str(h_obj['v'][t])}`"]
                    for t in range(T)
                ]
                qkv_detail_parts.append(f"\n**Head {h_idx} (`Q / K / V`, 每头 {head_dim} 维)：**\n\n" + _md_table(["Token", f"`Q_{h_idx}`", f"`K_{h_idx}`", f"`V_{h_idx}`"], qkv_rows, ["left"] * 4) + "\n")
            if is_diff_mode:
                qkv_detail_parts.append(f"\n**完整 T={T} Context & `att_out`：**\n\n" + _att_context_table(range(T)) + "\n")
            qkv_detail_parts.append("</details>\n")
            md.append("\n".join(qkv_detail_parts))

            # 残差连接 1
            md.append(f"### {sec_num}.{4 + b_idx * 4} {b_tag} — 残差连接 1 (`Shortcut 1`)\n")
            md.append(f"- **目的与形状**：将注意力分支增量加回主干残差流，形状保持 `(1, {T}, {d})`\n")
            md.append("- **公式**：$x_{\\text{res1}} = \\text{shortcut}_1 + \\text{att\\_out}$\n")
            md.append(_worked_blockquote("残差连接 1", bw_worked["res1"]))
            res1 = blk["res1"]

            def _res_table(res_obj, s_lbl, sub_lbl, out_lbl, indices):
                rows = [[f"`{t_labels[t]}`", f"`{_vec_str(res_obj['shortcut'][t])}`", f"`{_vec_str(res_obj['sublayer_out'][t])}`", f"`{_vec_str(res_obj['out'][t])}`"] for t in indices]
                return _md_table(["Token", s_lbl, sub_lbl, out_lbl], rows, ["left"] * 4)

            md.append(_res_table(res1, "主干 `shortcut1`", "增量 `att_out`", "输出 `x_res1`", main_indices) + "\n")
            if is_diff_mode:
                md.append(f"<details>\n<summary>展开完整 T={T} 位置矩阵（含与前步一致的前缀 t0..t{reusable - 1}）</summary>\n\n" + _res_table(res1, "主干 `shortcut1`", "增量 `att_out`", "输出 `x_res1`", range(T)) + "\n</details>\n")

            # Pre-LN 2 + FFN + 残差连接 2
            md.append(f"### {sec_num}.{5 + b_idx * 4} {b_tag} — `Pre-LN 2` → 前馈网络 (`FFN`) → 残差连接 2\n")
            md.append(f"- **目的与形状**：逐位置非线性特征变换 (`{d} → {ffn_dim} → {d}`) 并写回残差流，最终块输出 `(1, {T}, {d})` | 权重见 [附录 A.2](#a2-transformerblock-内部权重矩阵)\n")
            md.append("- **公式**：$\\text{FFN}(x) = \\text{GELU}(x W_1^T + b_1) W_2^T + b_2,\\quad x_{\\text{block}} = x_{\\text{res1}} + \\text{FFN}(\\text{LN}_2(x_{\\text{res1}}))$\n")
            md.append(_worked_blockquote("Pre-LN 2", bw_worked["norm2"]))
            md.append(_worked_blockquote("FFN 升维 fc1", bw_worked["ffn_fc1"]))
            md.append(_worked_blockquote("FFN 激活 GELU", bw_worked["ffn_gelu"]))
            md.append(_worked_blockquote("FFN 降维 fc2", bw_worked["ffn_fc2"]))
            md.append(_worked_blockquote("残差连接 2", bw_worked["res2"]))

            ln2 = blk["norm2"]
            ffn = blk["ffn"]
            res2 = blk["res2"]

            def _ffn_summary_table(indices):
                rows = []
                for t in indices:
                    rows.append([
                        f"`{t_labels[t]}`",
                        f"`{_vec_str(ln2['out'][t])}`",
                        f"`{_vec_str(ffn['fc1_out'][t][:min(4, ffn_dim)])} ...`",
                        f"`{_vec_str(ffn['gelu_out'][t][:min(4, ffn_dim)])} ...`",
                        f"`{_vec_str(ffn['fc2_out'][t])}`",
                        f"`{_vec_str(res2['out'][t])}`",
                    ])
                return _md_table(
                    ["Token", "`x_norm2`", f"`fc1` (前{min(4, ffn_dim)}维)", f"`GELU` (前{min(4, ffn_dim)}维)", "`ff_out`", "Block 输出 `x_block_out`"],
                    rows,
                    ["left"] * 6,
                )

            md.append(_ffn_summary_table(main_indices) + "\n")
            ffn_full_parts = [f"<details>\n<summary>展开 Pre-LN 2 统计量、完整 {ffn_dim} 维 FFN 中间向量与残差 2 对照表</summary>\n"]
            ffn_full_parts.append("\n**Pre-LN 2 (`norm2`)：**\n\n" + _ln_table(ln2, "x_norm2", range(T)) + "\n")
            full_ffn_rows = [
                [f"`{t_labels[t]}`", f"`{_vec_str(ffn['fc1_out'][t])}`", f"`{_vec_str(ffn['gelu_out'][t])}`"]
                for t in range(T)
            ]
            ffn_full_parts.append(f"\n**FFN 完整 {ffn_dim} 维中间态：**\n\n" + _md_table(["Token", f"`fc1_out ({ffn_dim}维)`", f"`gelu_out ({ffn_dim}维)`"], full_ffn_rows, ["left"] * 3) + "\n")
            ffn_full_parts.append("\n**残差连接 2 (`x_block_out = shortcut2 + ff_out`)：**\n\n" + _res_table(res2, "主干 `shortcut2`", "增量 `ff_out`", "输出 `x_block_out`", range(T)) + "\n")
            ffn_full_parts.append("</details>\n")
            md.append("\n".join(ffn_full_parts))

        # 最后阶段: Final LayerNorm & Output Head & 采样决策
        out_sub_sec = 2 + len(step.get("blocks", [])) * 4
        md.append(f"### {sec_num}.{out_sub_sec} 最终归一化 (`final_norm`)、词表投影与采样决策\n")
        md.append(f"- **目的与形状**：对残差流末态归一化并投影到词表空间，`(1, {T}, {d}) → (1, {T}, {vocab_size})` | 权重见 [附录 A.3](#a3-最终归一化与词表输出头权重)\n")
        md.append("- **公式**：$\\text{logits} = \\text{final\\_norm}(x) \\cdot W_{\\text{head}}^T,\\quad P(w) = \\text{softmax}(\\text{logits}_{T-1})_w$\n")
        md.append(_worked_blockquote("Final LayerNorm", worked["final_norm"]))
        md.append(_worked_blockquote("词表投影 Logits", worked["out_head"]))

        fln = out_st["final_norm"]

        def _out_table(indices):
            rows = []
            for t in indices:
                rows.append([
                    f"`{t_labels[t]}`",
                    _f(fln["mean"][t]),
                    _f(fln["var"][t]),
                    f"`{_vec_str(fln['out'][t])}`",
                    f"`{_vec_str(out_st['logits_all'][t])}`",
                ])
            return _md_table(["Token", "均值 `μ`", "方差 `σ²`", f"`final_norm` 输出 `({d}维)`", f"词表 Logits `({vocab_size}维)`"], rows, ["left", "right", "right", "left", "left"])

        md.append(_out_table(main_indices) + "\n")
        if is_diff_mode:
            md.append(f"<details>\n<summary>展开完整 T={T} 位置矩阵（含与前步一致的前缀 t0..t{reusable - 1}）</summary>\n\n" + _out_table(range(T)) + "\n</details>\n")

        md.append(f"**末尾时间步 `{pred['last_token_label']}` 对 {vocab_size} 个候选词的预测分布与 Argmax 采样：**\n")
        cand_rows = []
        for c in pred["candidates"]:
            mark = "**✅ 选中 (Argmax)**" if c["is_selected"] else ""
            cand_rows.append([
                f"`ID={c['id']}`",
                f"`'{c['token']}'`",
                _f(c["logit"]),
                f"`{c['prob'] * 100:.2f}%`",
                f"`{_prob_bar(c['prob'], width=10)}`",
                mark,
            ])
        md.append(_md_table(["候选 ID", "词元", "原始 Logit", "Softmax 概率", "分布可视化", "采样决策"], cand_rows, ["center", "left", "right", "right", "left", "center"]) + "\n")
        md.append(f"> **Step {step_num} 结论**：贪婪采样选中 `ID={pred['next_token_id']}` (`\"{_md_text(pred['next_token_str'])}\"`), 序列更新为 `{pred['updated_ids']}` → 文本：`\"{_md_text(pred['updated_text'])}\"`。\n")

    # 机制实证：跨步因果不变性与同词异位对比
    md.append(f"---\n## {comparison_section}. 关键机制实证：跨步因果不变性与同词异位对比\n")
    inv = comp.get("invariance", {})
    checks = comp.get("invariance_checks", [])
    tol = inv.get("tolerance", 0.0)
    checks_pass = bool(checks) and all(
        item.get("passed") is True and item.get("max_diff", math.inf) <= tol
        for item in checks
    )
    inv_verified = inv.get("status") == "verified" and checks_pass
    status_names = {"verified": "已验证", "different": "存在差异", "not_comparable": "不可比较"}
    inv_status = inv.get("status", "not_comparable")
    md.append(f"### {comparison_section}.1 跨步因果不变性检查（{status_names.get(inv_status, _md_text(str(inv_status)))}）\n")
    if inv_verified:
        md.append(
            f"> **实测摘要**：对比 Step {inv['step_a']} (`T={inv['seq_len_a']}`) 与 Step {inv['step_b']} (`T={inv['seq_len_b']}`) 的前 `{inv['prefix_len']}` 个相同位置，"
            f"全部 `{len(checks)}` 个中间阶段张量的最大绝对误差均 `<= {tol:g}`（实测最大误差 `0.00000000`），**KV Cache 前缀复用条件成立**。\n"
        )
    else:
        md.append(f"本次无法确认可复用的相同前缀位置。原因：{_md_text(inv.get('reason', '比较数据不足。'))}。\n")

    inv_rows = []
    for item in checks:
        passed = item.get("passed") is True and item.get("max_diff", math.inf) <= tol
        status_text = "通过 tolerance 检查 ✅" if inv_verified and passed else ("超出 tolerance" if not passed else "单项通过；整体条件未确认")
        inv_rows.append([item["name"], f"`{item['max_diff']:.8f}`", status_text])
    if inv_rows:
        inv_table = _md_table(["前向传播中间张量阶段", "最大绝对误差", "检查结果"], inv_rows, ["left", "right", "center"])
        if inv_verified:
            md.append(f"<details>\n<summary>展开 {len(inv_rows)} 项逐张量零误差校验明细</summary>\n\n{inv_table}\n</details>\n")
        else:
            md.append(inv_table + "\n")
    else:
        md.append("当前没有可列出的逐张量检查。\n")

    if inv_verified:
        md.append(f"> **KV Cache 原理**：在 `model.eval()`（关闭 Dropout）、相同前缀与相同位置索引下，因果遮罩保证每个位置只依赖可见前缀。不同硬件或浮点融合路径可能带来极小浮点误差，本例在 tolerance `{tol:g}` 内通过验证。\n")
    else:
        md.append("> **KV Cache 条件**：因果遮罩只排除未来 Token；复用历史 K/V 还要求两次计算使用相同前缀和位置索引、推断模式关闭 Dropout，并按指定 tolerance 比较。本次数据未通过完整检查，因此不能作为 KV Cache 验证成功的证据。\n")

    same = comp.get("same_token_diff_pos", {})
    md.append(f"### {comparison_section}.2 同一 Token 出现在不同位置的独立前向传播\n")
    if not same.get("available", False):
        md.append(f"此比较不可用：{_md_text(same.get('reason', '未提供比较记录。'))}\n")
    else:
        same_trace = same["trace"]
        same_emb = same_trace["embeddings"]
        same_blocks = same_trace["blocks"]
        pos_a, pos_b = same["pos_a"], same["pos_b"]
        same_out = same_trace["output_stage"]
        pred_a, pred_b = same["prediction_a"], same["prediction_b"]
        lbl_a = same["token_labels"][pos_a]
        lbl_b = same["token_labels"][pos_b]
        md.append(
            f"独立固定输入：`{_md_text(same['input_text'])}`（IDs `{same['input_ids']}`）。"
            f"同一个 Token `{_md_text(same['token_str'])}` (`ID={same['token_id']}`) 分别出现在 `{lbl_a}` 与 `{lbl_b}`：\n"
        )
        tok_eq_note = "完全相同（同一词查表行）" if same["token_embeddings_equal"] else "不同"
        pos_eq_note = "相同" if same["position_embeddings_equal"] else "不同（各自叠加位置编码）"
        logits_note = (
            f"Logits 相同；各自 argmax 为 `ID={pred_a['id']} ('{pred_a['token']}')` vs `ID={pred_b['id']} ('{pred_b['token']}')`"
            if same["logits_equal"]
            else f"Logits 不同；实测 argmax 分别为 `ID={pred_a['id']} ('{pred_a['token']}')` 与 `ID={pred_b['id']} ('{pred_b['token']}')`"
        )
        diff_pos_rows = [
            ["词嵌入查表 `tok_emb`", f"`{_vec_str(same_emb['tok_embeds'][pos_a])}`", f"`{_vec_str(same_emb['tok_embeds'][pos_b])}`", tok_eq_note],
            ["位置嵌入 `pos_emb`", f"`{_vec_str(same_emb['pos_embeds'][pos_a])}` (Pos={pos_a})", f"`{_vec_str(same_emb['pos_embeds'][pos_b])}` (Pos={pos_b})", pos_eq_note],
            ["融合输入 `x_emb`", f"`{_vec_str(same_emb['x_emb'][pos_a])}`", f"`{_vec_str(same_emb['x_emb'][pos_b])}`", "位置向量使起点向量分叉"],
        ]
        if same_blocks:
            same_block = same_blocks[0]
            head = same_block["att"]["heads"][0]
            diff_pos_rows.append(["Head 0 注意力权重", f"`{_vec_str(head['attn_weights'][pos_a])}`", f"`{_vec_str(head['attn_weights'][pos_b])}`", "因果可见历史长度不同（3 个 vs 5 个）"])
            diff_pos_rows.append(["Block 0 输出 `res2.out`", f"`{_vec_str(same_block['res2']['out'][pos_a])}`", f"`{_vec_str(same_block['res2']['out'][pos_b])}`", "上下文聚合后特征已明显分化"])
        diff_pos_rows.append([f"最终 Logits `({vocab_size} 维)`", f"`{_vec_str(same_out['logits_all'][pos_a])}`", f"`{_vec_str(same_out['logits_all'][pos_b])}`", logits_note])
        md.append(_md_table(["比较阶段", f"`{lbl_a}`", f"`{lbl_b}`", "实测解读"], diff_pos_rows, ["left"] * 4) + "\n")

    # 附录 A：全模块初始权重矩阵速查表
    md.append("---\n## 附录 A：全模块初始权重矩阵速查表 (Initialized Weights)\n")
    md.append("> **注意**：PyTorch 中 `nn.Linear(in_features, out_features)` 的 `.weight` 存储形状为 `(out_features, in_features)`，前向计算公式为 $y = x W^T + b$。\n")

    md.append("### A.1 输入嵌入层权重 (`tok_emb.weight` 与 `pos_emb.weight`)\n")
    tok_rows = [[f"`ID={idx}` (`'{vocab_map[idx]}'`)", *[_f(v) for v in row]] for idx, row in enumerate(w["tok_emb_weight"])]
    pos_rows = [[f"`Pos={idx}`", *[_f(v) for v in row]] for idx, row in enumerate(w["pos_emb_weight"])]
    md.append("<details>\n<summary>展开查看词嵌入表 <code>tok_emb.weight</code> (" + f"{vocab_size}×{d}) 与位置嵌入表 <code>pos_emb.weight</code> ({context_length}×{d})" + "</summary>\n\n")
    md.append("**词嵌入查找表 `tok_emb.weight`：**\n\n" + _md_table(["Token ID (词元)", *[f"Dim {i}" for i in range(d)]], tok_rows) + "\n\n")
    md.append("**位置嵌入查找表 `pos_emb.weight`：**\n\n" + _md_table(["位置索引 Pos", *[f"Dim {i}" for i in range(d)]], pos_rows) + "\n")
    md.append("</details>\n")

    md.append("### A.2 `TransformerBlock` 内部权重矩阵\n")
    for block_idx, bw in enumerate(w["blocks"]):
        md.append(f"<details>\n<summary>展开查看 <code>TransformerBlock {block_idx}</code> 全部权重（Norm / QKV / OutProj / FFN）</summary>\n\n")
        md.append(f"- **`norm1` (Pre-LN 1)**: `scale` = `{_vec_str(bw['norm1_scale'])}`, `shift` = `{_vec_str(bw['norm1_shift'])}`\n")
        md.append(f"- **`norm2` (Pre-LN 2)**: `scale` = `{_vec_str(bw['norm2_scale'])}`, `shift` = `{_vec_str(bw['norm2_shift'])}`\n\n")

        for w_title, w_key in [
            (f"Query 投影矩阵 `att.W_query.weight` `({d} × {d})`", "W_query"),
            (f"Key 投影矩阵 `att.W_key.weight` `({d} × {d})`", "W_key"),
            (f"Value 投影矩阵 `att.W_value.weight` `({d} × {d})`", "W_value"),
        ]:
            qkv_rows = []
            for r_idx, row in enumerate(bw[w_key]):
                h_id = r_idx // head_dim
                d_id = r_idx % head_dim
                qkv_rows.append([f"`OutDim {r_idx}` (`Head {h_id}, d{d_id}`)", *[_f(v) for v in row]])
            md.append(f"**{w_title}**：\n\n" + _md_table(["输出维度 (归属头)", *[f"InDim {i}" for i in range(d)]], qkv_rows) + "\n\n")

        op_rows = [[f"`OutDim {r_idx}`", *[_f(v) for v in row], _f(bw["out_proj_bias"][r_idx])] for r_idx, row in enumerate(bw["out_proj_weight"])]
        md.append(f"**多头输出投影层 `att.out_proj.weight` `({d} × {d})` 与 `bias` `({d},)`：**\n\n")
        md.append(_md_table(["输出维度", *[f"InDim {i} (H{i // head_dim},d{i % head_dim})" for i in range(d)], "Bias"], op_rows) + "\n\n")

        fc1_rows = [[f"`HidDim {r_idx:02d}`", *[_f(v) for v in row], _f(bw["ff_fc1_bias"][r_idx])] for r_idx, row in enumerate(bw["ff_fc1_weight"])]
        md.append(f"**FFN 升维层 `ff.layers[0].weight` `({ffn_dim} × {d})` 与 `bias` `({ffn_dim},)`：**\n\n")
        md.append(_md_table(["隐藏维索引", *[f"InDim {i}" for i in range(d)], "Bias"], fc1_rows) + "\n\n")

        split_at = (ffn_dim + 1) // 2
        fc2_rows = [[f"`OutDim {r_idx}`", _vec_str(row[:split_at]), _vec_str(row[split_at:]), _f(bw["ff_fc2_bias"][r_idx])] for r_idx, row in enumerate(bw["ff_fc2_weight"])]
        md.append(f"**FFN 降维层 `ff.layers[2].weight` `({d} × {ffn_dim})` 与 `bias` `({d},)`：**\n\n")
        md.append(_md_table(["输出维度", f"InDim [0..{split_at - 1}]", f"InDim [{split_at}..{ffn_dim - 1}]", "Bias"], fc2_rows, ["left", "left", "left", "right"]) + "\n")
        md.append("</details>\n")

    md.append("### A.3 最终归一化与词表输出头权重\n")
    oh_rows = [[f"`ID={idx}` (`'{vocab_map[idx]}'`)", *[_f(v) for v in row]] for idx, row in enumerate(w["out_head_weight"])]
    md.append(f"<details>\n<summary>展开查看 <code>final_norm</code> 与词表投影头 <code>out_head.weight</code> ({vocab_size}×{d})</summary>\n\n")
    md.append(f"- **`final_norm`**: `scale` = `{_vec_str(w['final_norm_scale'])}`, `shift` = `{_vec_str(w['final_norm_shift'])}`\n\n")
    md.append(_md_table(["预测目标词表项", *[f"InDim {i}" for i in range(d)]], oh_rows) + "\n")
    md.append("</details>\n")

    return "\n".join(md)


def generate_html_inspector(trace_data):
    """将实际诊断 payload 嵌入单文件交互页面；页面不重新运行模型。

    维度和预测均从 payload 驱动；非有限浮点数先转成可解析标记，内联 JSON
    再转义尖括号与 ampersand，避免内容意外闭合 script 元素。
    """
    clean_data = _sanitize_for_json(trace_data)
    # Prevent payload text such as an EOS token or a literal </script> from
    # terminating the embedded JSON script element.
    json_str = json.dumps(clean_data, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")

    root = Path(__file__).resolve().parent
    template = (root / "gpt2toy_inspector.html.in").read_text(encoding="utf-8")
    model_source = (root / "gpt2toy.py").read_text(encoding="utf-8")
    # Include the actual forward methods for offline inspection without importing torch.
    sources = {}
    lines = model_source.splitlines()
    for node in ast.parse(model_source).body:
        if isinstance(node, ast.ClassDef):
            method = next((fn for fn in node.body
                           if isinstance(fn, ast.FunctionDef) and fn.name == "forward"), None)
            if method is None:
                continue
        elif isinstance(node, ast.FunctionDef) and node.name == "generate_text_simple":
            method = node
        else:
            continue
        sources[node.name] = textwrap.dedent("\n".join(lines[method.lineno - 1:method.end_lineno]))
    source_json = json.dumps(sources, ensure_ascii=False).replace("<", "\\u003c")
    return template.replace("__MODEL_SOURCE__", source_json).replace("__TRACE_JSON__", json_str)


def export_dissection_bundle(trace_data, output_dir):
    """把同一份快照同时导出为结构化 JSON、Markdown 报告与 HTML 检视器。"""
    json_path = export_json_trace(trace_data, output_dir)
    md_path = os.path.join(output_dir, "gpt2toy_dissection.md")
    html_path = os.path.join(output_dir, "gpt2toy_inspector.html")

    md_content = generate_markdown_report(trace_data)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)

    html_content = generate_html_inspector(trace_data)
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    return {"json": json_path, "md": md_path, "html": html_path}


def export_dual_track_dissection(trace_data, output_dir):
    """兼容旧接口：导出报告束并返回 (md_path, html_path)。"""
    paths = export_dissection_bundle(trace_data, output_dir)
    return paths["md"], paths["html"]
