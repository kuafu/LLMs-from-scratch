"""GPT 教学诊断：终端打印、张量快照、参数统计和跨步剖析。

仅在显式传入 TeachingTrace 时同步读取前向传播事件；不参与 GPT 核心计算。
记录数据是首个 batch 样本的脱图 Python 快照，供报告渲染与跨步比较使用。
"""

import math

import torch


class _TeeWriter:
    """将同一份输出同步转发到多个文本流，例如终端与报告文件。"""

    def __init__(self, *streams):
        """保存待转发的流；不接管或关闭流的生命周期。"""
        self._streams = streams

    def write(self, text):
        """把原文写入每个流，并返回输入文本长度以符合文件对象约定。"""
        for stream in self._streams:
            stream.write(text)
        return len(text)

    def flush(self):
        """依次刷新所有底层流。"""
        for stream in self._streams:
            stream.flush()


def _fmt_num(val, precision=3):
    """按统一列宽格式化数值，消除 -0.000 负零，并为正负无穷保留可读标记。"""
    if math.isinf(val):
        return f"{'-inf' if val < 0 else 'inf':>{precision + 3}}"
    s = f"{val:.{precision}f}"
    neg_zero = "-" + ("0" if precision == 0 else "0." + "0" * precision)
    if s == neg_zero:
        s = "0" if precision == 0 else "0." + "0" * precision
    return f"{s:>{precision + 3}}"


def _fmt_diagnostic(value):
    """小量保留数量级，尾数仍保留三位小数。"""
    return f"{value:.3e}" if 0 < abs(value) < 0.001 else _fmt_num(value).strip()


VALID_VERBOSITIES = ("summary", "standard", "debug")


def _validate_verbosity(verbosity):
    """校验终端输出详略级别。"""
    if verbosity not in VALID_VERBOSITIES:
        raise ValueError(f"verbosity 必须是 {VALID_VERBOSITIES} 之一，收到: {verbosity!r}")
    return verbosity


def _prob_bar(prob, width=10):
    """生成用于终端与报告的概率条形图。"""
    clamped = max(0.0, min(1.0, float(prob)))
    total_half = int(round(clamped * width * 2))
    full = total_half // 2
    half = total_half % 2
    empty = width - full - half
    return "█" * full + ("▌" if half else "") + "░" * empty


def format_1d(vec, precision=3):
    """将一维张量或数值序列转成对齐字符串；张量只 detach 后搬到 CPU 展示。"""
    vals = vec.detach().cpu().tolist() if isinstance(vec, torch.Tensor) else list(vec)
    return "[" + ", ".join(_fmt_num(v, precision) for v in vals) + "]"


def print_1d_tensor(vec, indent="", label="", chunk_size=8, precision=3):
    """打印一维向量；长向量按 chunk_size 分段，张量值仅用于展示。"""
    vals = vec.detach().cpu().tolist() if isinstance(vec, torch.Tensor) else list(vec)
    n = len(vals)
    prefix = f"{label}: " if label else ""
    if n <= chunk_size:
        print(f"{indent}{prefix}[{', '.join(_fmt_num(v, precision) for v in vals)}]")
    else:
        if label:
            print(f"{indent}{label} (共 {n} 维):")
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            chunk_str = ", ".join(_fmt_num(v, precision) for v in vals[start:end])
            print(f"{indent}  [{start:02d}..{end - 1:02d}]: [{chunk_str}]")


def print_2d_tensor(mat, indent="", row_labels=None, chunk_cols=8, precision=3, row_indices=None):
    """打印二维矩阵，可标注行名、限定行索引并将宽行按列分块；不改动输入张量。"""
    rows = mat.detach().cpu().tolist() if isinstance(mat, torch.Tensor) else mat
    num_rows = len(rows)
    num_cols = len(rows[0]) if num_rows > 0 else 0
    indices = list(range(num_rows)) if row_indices is None else list(row_indices)

    if row_labels is None:
        row_labels = [f"Row {r:02d}" for r in range(num_rows)]
    max_label_len = max((len(row_labels[r]) for r in indices), default=0)

    for r_idx in indices:
        row = rows[r_idx]
        lbl = row_labels[r_idx].ljust(max_label_len)
        if num_cols <= chunk_cols:
            row_str = ", ".join(_fmt_num(v, precision) for v in row)
            print(f"{indent}{lbl}: [{row_str}]")
        else:
            for c_start in range(0, num_cols, chunk_cols):
                c_end = min(c_start + chunk_cols, num_cols)
                chunk_str = ", ".join(_fmt_num(v, precision) for v in row[c_start:c_end])
                head_lbl = lbl if c_start == 0 else (" " * max_label_len)
                print(f"{indent}{head_lbl} [{c_start:02d}..{c_end - 1:02d}]: [{chunk_str}]")


def print_residual_comparison(shortcut, sub_out, merged, indent="", row_labels=None, sub_name="sub_out", row_indices=None):
    """并列展示残差连接的 Shortcut（捷径支路）、子层输出与逐元素相加结果。"""
    s_rows = shortcut.detach().cpu().tolist()
    u_rows = sub_out.detach().cpu().tolist()
    m_rows = merged.detach().cpu().tolist()
    num_rows = len(s_rows)
    indices = list(range(num_rows)) if row_indices is None else list(row_indices)
    if row_labels is None:
        row_labels = [f"Row {r:02d}" for r in range(num_rows)]
    max_lbl = max((len(row_labels[r]) for r in indices), default=0)

    for r_idx in indices:
        lbl = row_labels[r_idx].ljust(max_lbl)
        s_str = format_1d(s_rows[r_idx])
        u_str = format_1d(u_rows[r_idx])
        m_str = format_1d(m_rows[r_idx])
        print(f"{indent}{lbl}:")
        print(f"{indent}  shortcut={s_str} + {sub_name}={u_str}")
        print(f"{indent}  => out  ={m_str}")


def _inspect_attention(
    *, module, x, queries_merged, keys_merged, values_merged, queries, keys, values,
    raw_scores, mask_bool, scaled_scores, attn_weights, context_per_head, context_vec,
    out, verbose, show_data, token_labels, record_dict,
    verbosity="standard", prefix_skip=0,
):
    """读取 MHA（Multi-Head Attention）各阶段：Q/K/V（Query/Key/Value）、得分、权重、聚合值和输出投影。

    verbose/show_data/verbosity 控制讲解展示；record_dict 始终存 batch[0] 全序列的脱图 Python 快照。
    """
    b, num_tokens, d_in = x.shape
    t_labels = token_labels or [f"t{i}" for i in range(num_tokens)]
    active_skip = prefix_skip if 0 < prefix_skip < num_tokens else 0
    row_indices = list(range(active_skip, num_tokens))
    max_t_len = max((len(t_labels[i]) for i in row_indices), default=0)
    scale_factor = keys.shape[-1] ** 0.5
    unmasked_scaled_scores = raw_scores / scale_factor

    if verbose:
        print(f"  │   │   ├── [MHA 子层: 因果多头注意力机制 (Multi-Head Attention)]")
        print(f"  │   │   │   ├── 1. Q/K/V 线性映射 (切头前完整 {module.d_out} 维): (B={b}, T={num_tokens}, d_in={d_in}) -> 3 × (B={b}, T={num_tokens}, d_out={module.d_out})")
        head_columns = ", ".join(
            f"列 [{h * module.head_dim}..{(h + 1) * module.head_dim - 1}] 对应 Head {h}"
            for h in range(module.num_heads)
        )
        print(f"  │   │   │   │      [注: {head_columns}]")
        if show_data:
            for t_idx in row_indices:
                lbl = t_labels[t_idx].ljust(max_t_len)
                q_m = format_1d(queries_merged[0, t_idx])
                k_m = format_1d(keys_merged[0, t_idx])
                v_m = format_1d(values_merged[0, t_idx])
                if verbosity == "debug":
                    print(f"  │   │   │   │        {lbl} | Q_full={q_m}  K_full={k_m}  V_full={v_m}")
                else:
                    print(f"  │   │   │   │        {lbl}:")
                    print(f"  │   │   │   │          Q_full={q_m}")
                    print(f"  │   │   │   │          K_full={k_m}")
                    print(f"  │   │   │   │          V_full={v_m}")

    if verbose:
        print(f"  │   │   │   ├── 2. 多头空间拆分 (view + transpose): 划分为 {module.num_heads} 个独立注意力头, 每头维度 head_dim={module.head_dim}")
        print(f"  │   │   │   │      Q, K, V 形状变为: (B={b}, Heads={module.num_heads}, T={num_tokens}, HeadDim={module.head_dim})")
        if show_data:
            for h in range(module.num_heads):
                col_range = f"[{h * module.head_dim}..{(h + 1) * module.head_dim - 1}]"
                print(f"  │   │   │   │      [Head {h} (源自列 {col_range})] Queries / Keys / Values (形状 {num_tokens}×{module.head_dim}):")
                for t_idx in row_indices:
                    q_str = format_1d(queries[0, h, t_idx])
                    k_str = format_1d(keys[0, h, t_idx])
                    v_str = format_1d(values[0, h, t_idx])
                    lbl = t_labels[t_idx].ljust(max_t_len)
                    print(f"  │   │   │   │        {lbl} | Q_{h}={q_str}  K_{h}={k_str}  V_{h}={v_str}")

    if verbose:
        print(f"  │   │   │   ├── 3. 注意力得分矩阵四步演化 (QKᵀ → 因果遮罩 → 缩放 → Softmax):")
        print(f"  │   │   │   │      矩阵形状: (B={b}, Heads={module.num_heads}, T={num_tokens}, T={num_tokens}), 缩放因子 sqrt(d_k) = sqrt({module.head_dim}) ≈ {scale_factor:.3f}")
        if show_data:
            if verbosity != "debug":
                print("  │   │   │   │      [注: 这里展示最终注意力权重；逐项得分可用 --verbosity debug 查看]")
            for h in range(module.num_heads):
                if verbosity == "debug":
                    print(f"  │   │   │   │      [Head {h}] (3a) 原始点积得分 raw_scores = Q_{h} @ K_{h}^T:")
                    print_2d_tensor(raw_scores[0, h], indent="  │   │   │   │        ", row_labels=t_labels, row_indices=row_indices)
                    print(f"  │   │   │   │      [Head {h}] (3b) 因果遮罩 attn_scores：未来位置 j>i 置为 -inf")
                    masked_raw = raw_scores[0, h].masked_fill(mask_bool, -torch.inf)
                    print_2d_tensor(masked_raw, indent="  │   │   │   │        ", row_labels=t_labels, row_indices=row_indices)
                    print(f"  │   │   │   │      [Head {h}] (3c) 缩放得分 scaled_scores = attn_scores / {scale_factor:.3f}:")
                    print_2d_tensor(scaled_scores[0, h], indent="  │   │   │   │        ", row_labels=t_labels, row_indices=row_indices)
                print(f"  │   │   │   │      [Head {h}] (3d) Softmax / Dropout 后的实际注意力权重矩阵 attn_weights:")
                print_2d_tensor(attn_weights[0, h], indent="  │   │   │   │        ", row_labels=t_labels, row_indices=row_indices)
                row_sums = attn_weights[0, h].sum(dim=-1)[active_skip:]
                print(f"  │   │   │   │        实际行和: {format_1d(row_sums)}")
                if verbosity == "debug":
                    print(f"  │   │   │   │      [Head {h}] 辅助对照：无遮罩缩放 unmasked_scaled = raw_scores / {scale_factor:.3f}")
                    print_2d_tensor(unmasked_scaled_scores[0, h], indent="  │   │   │   │        ", row_labels=t_labels, row_indices=row_indices)

    if verbose:
        print(f"  │   │   │   ├── 4. Value 加权聚合与多头拼接: context_h = attn_weights_h @ V_h -> 左右拼接恢复 (B={b}, T={num_tokens}, d_out={module.d_out})")
        if show_data:
            for t_idx in row_indices:
                lbl = t_labels[t_idx].ljust(max_t_len)
                head_str = " || ".join(
                    f"Head{h}={format_1d(context_per_head[0, h, t_idx])}"
                    for h in range(module.num_heads)
                )
                cat_str = format_1d(context_vec[0, t_idx])
                print(f"  │   │   │   │        {lbl} | {head_str} => Concat={cat_str}")

    if verbose:
        print(f"  │   │   │   └── 5. 输出线性投影 (out_proj: context @ W_out^T + b_out): 最终输出形状 (B={b}, T={num_tokens}, d_out={module.d_out})")
        if show_data:
            print_2d_tensor(out[0], indent="  │   │   │            ", row_labels=t_labels, row_indices=row_indices)

    if record_dict is not None:
        heads_data = []
        for h in range(module.num_heads):
            heads_data.append({
                "head_idx": h,
                "q": queries[0, h].detach().cpu().tolist(),
                "k": keys[0, h].detach().cpu().tolist(),
                "v": values[0, h].detach().cpu().tolist(),
                "raw_scores": raw_scores[0, h].detach().cpu().tolist(),
                "unmasked_scaled_scores": unmasked_scaled_scores[0, h].detach().cpu().tolist(),
                "mask_bool": mask_bool.detach().cpu().tolist(),
                "masked_scores": scaled_scores[0, h].detach().cpu().tolist(),
                "attn_weights": attn_weights[0, h].detach().cpu().tolist(),
                "context_head": context_per_head[0, h].detach().cpu().tolist(),
            })
        record_dict.update({
            "scale_factor": float(scale_factor),
            "q_merged": queries_merged[0].detach().cpu().tolist(),
            "k_merged": keys_merged[0].detach().cpu().tolist(),
            "v_merged": values_merged[0].detach().cpu().tolist(),
            "heads": heads_data,
            "context_merged": context_vec[0].detach().cpu().tolist(),
            "out_proj_out": out[0].detach().cpu().tolist(),
        })


def _inspect_layer_norm(*, x, mean, var, std, norm_x, out, eps, verbose, show_data, token_labels, ln_name, indent, record_dict, prefix_skip=0):
    """讲解逐 Token 的 LN（Layer Normalization）输入统计、归一化结果及输出统计。"""
    post_mean = out.mean(dim=-1)
    post_var = out.var(dim=-1, unbiased=False)
    num_tokens = x.shape[1]
    active_skip = prefix_skip if 0 < prefix_skip < num_tokens else 0
    row_indices = list(range(active_skip, num_tokens))

    if verbose:
        t_labels = token_labels or [f"t{i}" for i in range(num_tokens)]
        max_lbl = max((len(t_labels[i]) for i in row_indices), default=0)
        print(f"{indent}├── [{ln_name}] 逐位置归一化: (x - μ) / sqrt(σ² + {_fmt_diagnostic(eps)}) * scale + shift | 形状保持 {tuple(out.shape)}")
        if show_data:
            for t_idx in row_indices:
                lbl = t_labels[t_idx].ljust(max_lbl)
                m_val = mean[0, t_idx, 0].item()
                v_val = var[0, t_idx, 0].item()
                s_val = std[0, t_idx, 0].item()
                out_str = format_1d(out[0, t_idx])
                pm_val = post_mean[0, t_idx].item()
                pv_val = post_var[0, t_idx].item()
                print(f"{indent}│     {lbl} | μ={_fmt_num(m_val)}, σ²={_fmt_num(v_val)}, std={_fmt_num(s_val)} -> norm_out={out_str} (验证: μ'={_fmt_num(pm_val)}, σ'²={_fmt_num(pv_val)})")

    if record_dict is not None:
        record_dict.update({
            "eps": eps,
            "in": x[0].detach().cpu().tolist(),
            "mean": mean[0, :, 0].detach().cpu().tolist(),
            "var": var[0, :, 0].detach().cpu().tolist(),
            "std": std[0, :, 0].detach().cpu().tolist(),
            "norm_raw": norm_x[0].detach().cpu().tolist(),
            "out": out[0].detach().cpu().tolist(),
            "post_mean": post_mean[0].detach().cpu().tolist(),
            "post_var": post_var[0].detach().cpu().tolist(),
        })


def _inspect_feed_forward(*, x, h1, h2, out, verbose, show_data, token_labels, record_dict, prefix_skip=0):
    """记录 FFN（Feed-Forward Network）的升维投影、GELU 激活和降维输出。"""
    num_tokens = x.shape[1]
    t_labels = token_labels or [f"t{i}" for i in range(num_tokens)]
    active_skip = prefix_skip if 0 < prefix_skip < num_tokens else 0
    row_indices = list(range(active_skip, num_tokens))

    if verbose:
        print(f"  │   │   ├── [FFN 子层: 逐位置前馈网络 (Feed-Forward Network)]")

    if verbose:
        print(f"  │   │   │   ├── 1. 升维投影 Linear({x.shape[-1]} -> {h1.shape[-1]}): {tuple(x.shape)} -> {tuple(h1.shape)}")
        if show_data:
            print_2d_tensor(h1[0], indent="  │   │   │   │        ", row_labels=t_labels, row_indices=row_indices)
        print(f"  │   │   │   ├── 2. 非线性激活 GELU(h1): 形状保持 {tuple(h2.shape)}")
        if show_data:
            print_2d_tensor(h2[0], indent="  │   │   │   │        ", row_labels=t_labels, row_indices=row_indices)
        print(f"  │   │   │   └── 3. 降维投影 Linear({h2.shape[-1]} -> {out.shape[-1]}): {tuple(h2.shape)} -> {tuple(out.shape)}")
        if show_data:
            print_2d_tensor(out[0], indent="  │   │   │            ", row_labels=t_labels, row_indices=row_indices)

    if record_dict is not None:
        record_dict.update({
            "fc1_out": h1[0].detach().cpu().tolist(),
            "gelu_out": h2[0].detach().cpu().tolist(),
            "fc2_out": out[0].detach().cpu().tolist(),
        })


def _inspect_embeddings(*, module, input_ids, pos_indices, tok_embeds, pos_embeds, x_emb, x, verbose, show_data, token_labels, record_dict, verbosity="standard", prefix_skip=0):
    """检查 Token/位置嵌入及相加后的输入；快照只包含 batch[0]。"""
    batch_size, seq_len = input_ids.shape
    t_labels = token_labels
    active_skip = prefix_skip if 0 < prefix_skip < seq_len else 0
    row_indices = list(range(active_skip, seq_len))
    max_lbl = max((len(t_labels[i]) for i in row_indices), default=0)

    if verbose:
        print(f"  ┌── [1. 输入嵌入阶段 (Input Embeddings)]")
        print(f"  │   ├── 输入 Token IDs input_ids: {input_ids.tolist()} | 形状 (B={batch_size}, T={seq_len})")

    if verbose:
        print(f"  │   ├── 词嵌入查表 tok_emb(input_ids): 从 tok_emb.weight ({module.tok_emb.num_embeddings}×{module.tok_emb.embedding_dim}) 按行抽取 -> 形状 (B={batch_size}, T={seq_len}, emb_dim={module.tok_emb.embedding_dim})")
        if show_data:
            print_2d_tensor(tok_embeds[0], indent="  │   │     ", row_labels=t_labels, row_indices=row_indices)

        print(f"  │   ├── 位置嵌入查表 pos_emb(0..{seq_len - 1}): 从 pos_emb.weight ({module.pos_emb.num_embeddings}×{module.pos_emb.embedding_dim}) 取前 {seq_len} 行 -> 形状 (T={seq_len}, emb_dim={module.pos_emb.embedding_dim})")
        if show_data:
            pos_labels = [f"Pos={i} ({t_labels[i]})" for i in range(seq_len)]
            print_2d_tensor(pos_embeds, indent="  │   │     ", row_labels=pos_labels, row_indices=row_indices)

    if verbose:
        print(f"  │   └── 嵌入广播相加融合 x = tok_emb + pos_emb: 形状 {tuple(x.shape)}")
        if show_data:
            for t_idx in row_indices:
                lbl = t_labels[t_idx].ljust(max_lbl)
                tid = input_ids[0, t_idx].item()
                t_str = format_1d(tok_embeds[0, t_idx])
                p_str = format_1d(pos_embeds[t_idx])
                x_str = format_1d(x[0, t_idx])
                if verbosity == "debug":
                    print(f"  │         {lbl}: tok[ID={tid}] {t_str} + pos[Pos={t_idx}] {p_str} = {x_str}")
                else:
                    print(f"  │         {lbl}:")
                    print(f"  │           tok[ID={tid}] {t_str} + pos[Pos={t_idx}] {p_str}")
                    print(f"  │           => x_emb = {x_str}")
        print(f"  └── [输入嵌入阶段完毕]\n  │")

    record_dict.update({
        "input_ids": input_ids[0].detach().cpu().tolist(),
        "pos_indices": pos_indices.detach().cpu().tolist(),
        "tok_embeds": tok_embeds[0].detach().cpu().tolist(),
        "pos_embeds": pos_embeds.detach().cpu().tolist(),
        "x_emb": x_emb[0].detach().cpu().tolist(),
        "x_after_drop": x[0].detach().cpu().tolist(),
    })


def _inspect_output(*, module, input_ids, logits, verbose, show_data, token_labels, record_dict, prefix_skip=0):
    """展示全序列各位置的词表 Logits 与 Softmax 概率，并保存首个样本。"""
    batch_size, seq_len = input_ids.shape
    t_labels = token_labels
    probs_all = torch.softmax(logits, dim=-1)
    active_skip = prefix_skip if 0 < prefix_skip < seq_len else 0
    row_indices = list(range(active_skip, seq_len))

    if verbose:
        print(f"  │   └── 词表空间投影 out_head(x): x_final_norm @ out_head.weight^T | (B={batch_size}, T={seq_len}, emb_dim={module.cfg['emb_dim']}) -> (B={batch_size}, T={seq_len}, vocab_size={module.cfg['vocab_size']})")
        if show_data:
            shown_rows = "新增位置" if active_skip else "全序列各位置"
            print(f"  │         [{shown_rows}的词表 Logits（{module.cfg['vocab_size']} 个候选）]:")
            print_2d_tensor(logits[0], indent="  │         ", row_labels=t_labels, row_indices=row_indices)
            print(f"  │         [{shown_rows}的词表 Softmax 概率分布]:")
            print_2d_tensor(probs_all[0], indent="  │         ", row_labels=t_labels, row_indices=row_indices)
            print(f"  │         实际行和: {format_1d(probs_all[0].sum(dim=-1)[active_skip:])}")
        print(f"  └── [输出预测阶段完毕 -> 生成全序列 Logits 张量]\n")

    record_dict.update({
        "logits_all": logits[0].detach().cpu().tolist(),
        "probs_all": probs_all[0].detach().cpu().tolist(),
    })


def _start_generation(tokenizer, step, max_new_tokens, generated_ids, context_ids, verbose, *, prev_step_rec=None):
    """建立当前自回归步的实际条件输入快照，并记录完整前缀与可复用前缀长度。"""
    current_seq_len = generated_ids.shape[1]
    current_ids = generated_ids[0].tolist()
    current_text = tokenizer.decode(current_ids)
    cond_ids = context_ids[0].tolist()
    context_start = current_seq_len - len(cond_ids)

    reusable_prefix_len = 0
    if prev_step_rec is not None:
        prev_len = prev_step_rec.get("seq_len", 0)
        if (
            not prev_step_rec.get("training", False)
            and prev_step_rec.get("context_start") == context_start
            and 0 < prev_len < len(cond_ids)
            and prev_step_rec.get("input_ids") == cond_ids[:prev_len]
        ):
            reusable_prefix_len = prev_len

    if verbose:
        print("\n" + "=" * 78)
        print(f"  [自回归生成步骤 (Step {step + 1}/{max_new_tokens})]  累计序列长度 = {current_seq_len}, 本步上下文 T = {context_ids.shape[1]}")
        print(f"  累计文本: \"{current_text}\" (Token IDs: {current_ids})")
        print(f"  本步实际输入: {tokenizer.decode(cond_ids)!r} (Token IDs: {cond_ids})")
        if context_start:
            print(f"  滑动窗口取累计序列的最后 {len(cond_ids)} 个 Token，窗口内位置从 t0 重新编号。")
        print(f"  下一词元取自末尾位置 t{len(cond_ids) - 1} {tokenizer.decode(cond_ids[-1:])!r} 的 Logits。")
        print("=" * 78)

    token_labels = [
        f"t{pos}[ID={tid}:'{tokenizer.int_to_str.get(tid, '<|unk|>')}']"
        for pos, tid in enumerate(cond_ids)
    ]

    step_rec = {
        "step_num": step + 1,
        "seq_len": len(cond_ids),
        "full_seq_len": current_seq_len,
        "context_start": context_start,
        "reusable_prefix_len": reusable_prefix_len,
        "input_ids": cond_ids,
        "input_tokens": [tokenizer.int_to_str.get(tid, "<|unk|>") for tid in cond_ids],
        "token_labels": token_labels,
        "input_text": tokenizer.decode(cond_ids),
        "full_text": current_text,
    }
    return step_rec


def _finish_generation(tokenizer, step, logits_last, next_token_ids, generated_ids, step_rec, verbose):
    """由末位置 Logits 记录候选概率、Argmax Token 与追加 Token 后的序列。"""
    token_labels = step_rec["token_labels"]
    current_seq_len = generated_ids.shape[1] - 1

    probs = torch.softmax(logits_last, dim=-1)[0]  # (vocab_size,)
    next_token_id = next_token_ids[0, 0].item()
    next_word = tokenizer.decode([next_token_id])

    # 打印决策分析
    if verbose:
        print(f"  ┌── [4. 自回归生成决策分析 (Next Token Prediction)]")
    if verbose:
        print(f"  │   ├── 提取末尾时间步 Logits (logits[:, -1, :], 对应 {token_labels[-1]}): 形状 {tuple(logits_last.shape)}")
    if verbose:
        print(f"  │   ├── 词表候选项（Softmax 概率用于展示，选词直接取末尾 Logits 的 argmax）:")
    candidates = []
    for token_word, tid in sorted(tokenizer.str_to_int.items(), key=lambda x: x[1]):
        prob_val = probs[tid].item()
        prob_percent = prob_val * 100
        logit_val = logits_last[0, tid].item()
        bar = _prob_bar(prob_val, width=10)
        is_best = "  <-- [最高概率 / Argmax 选中]" if tid == next_token_id else ""
        word_disp = f"'{token_word}'".ljust(15)
        if verbose:
            print(f"  │   │   * ID={tid} {word_disp}: {prob_percent:7.3f}% [{bar}] [Logit: {_fmt_num(logit_val)}]{is_best}")
        candidates.append({
            "id": tid,
            "token": token_word,
            "logit": logit_val,
            "prob": prob_val,
            "is_selected": tid == next_token_id,
        })
    if verbose:
        print(f"  │   ├── 贪婪解码结果: next_token_ids = {next_token_ids.tolist()} -> Token ID = {next_token_id} (\"{next_word}\")")
    new_ids = generated_ids[0].tolist()
    new_text = tokenizer.decode(new_ids)
    if verbose:
        print(f"  │   └── 序列拼接更新: 长度 T 由 {current_seq_len} -> {generated_ids.shape[1]} | 新序列 IDs: {new_ids}")
    if verbose:
        print(f"  └── [步骤 {step + 1} 完成] -> 当前累计生成文本: \"{new_text}\"")

    step_rec["prediction"] = {
        "last_token_label": token_labels[-1],
        "logits_last": logits_last[0].detach().cpu().tolist(),
        "probs_last": probs.detach().cpu().tolist(),
        "candidates": candidates,
        "next_token_id": next_token_id,
        "next_token_str": next_word,
        "updated_ids": new_ids,
        "updated_text": new_text,
    }
    return step_rec


class TeachingTrace:
    """只读地同步讲解并保存首个 batch 样本的前向传播快照。

    回调只观察已计算张量，不改写模型、输入或随机状态；快照脱离计算图。
    ``record`` 保存最近一次 forward，生成时可把每步快照追加到 ``steps_records``。
    begin/end 标记按实际 forward 调用深度缩进；只有 verbose=True 时打印。
    同一个实例供一次顺序执行使用，不用于并发调用。
    """

    def __init__(self, tokenizer=None, *, verbose=True, show_data=True, steps_records=None, verbosity="standard"):
        """配置可选展示与逐步归档；初始化记录状态，不持有模型引用。"""
        self.tokenizer = tokenizer
        self.verbose = verbose
        self.show_data = show_data
        self.verbosity = _validate_verbosity(verbosity)
        self.steps_records = steps_records
        self.record = {}
        self._labels = None
        self._block = None
        self._block_idx = -1
        self._norm_idx = 0
        self._generating = False
        self._reusable_prefix_len = 0
        self._forward_stack = []

    @property
    def _print_tensors(self):
        """仅在开启 show_data 且非 summary 模式时打印张量细节。"""
        return self.show_data and (self.verbosity != "summary")

    def _prefix_skip(self):
        """在 standard 模式下返回可折叠展示的相同前缀长度。"""
        return self._reusable_prefix_len if self.verbosity == "standard" else 0

    @torch.no_grad()
    def __call__(self, event, **values):
        """同步分派只读事件处理器；回调内的辅助计算不构建 autograd 图。"""
        getattr(self, "_on_" + event)(**values)

    def _begin_forward(self, name, tensor, *, input_name="x"):
        """记录活动方法名并按调用深度打印入口；栈中不保存张量或计算图。"""
        if not self._forward_stack and name != "GPTModel":
            # 子模块也可独立观测；新的根调用不继承上次样本的标签和 Block 游标。
            self.record = {}
            self._labels = None
            self._block = None
            self._block_idx = -1
            self._norm_idx = 0
        if self.verbose:
            indent = "  " + "    " * len(self._forward_stack)
            print(f"{indent}>>> {name}.forward begin | {input_name}.shape={tuple(tensor.shape)}")
        self._forward_stack.append(name)

    def _end_forward(self, name, tensor, *, output_name="out"):
        """在正常返回时关闭当前方法层级，并以同样的缩进打印实际输出形状。"""
        self._forward_stack.pop()
        if self.verbose:
            indent = "  " + "    " * len(self._forward_stack)
            print(f"{indent}<<< {name}.forward end   | {output_name}.shape={tuple(tensor.shape)}")

    def _on_model_start(self, input_ids, training=False):
        """开始一次模型前向记录，按 batch[0] 输入建立 Token 标签与阶段容器。"""
        self._forward_stack = []
        if not self._generating:
            self.record = {}
            self._reusable_prefix_len = 0
        elif training:
            self._reusable_prefix_len = 0
            self.record["reusable_prefix_len"] = 0
        prefix_skip = self._prefix_skip()
        if self.verbose and self._print_tensors and prefix_skip:
            print(f"  本步重算全部 {input_ids.shape[1]} 个位置。前 {prefix_skip} 个输入 ID 及位置与上步相同，"
                  f"张量表从新增位置 t{prefix_skip} 开始。")
        self._begin_forward("GPTModel", input_ids, input_name="input_ids")
        self.record["training"] = training
        self.record["embeddings"] = {}
        self.record["blocks"] = []
        self.record["output_stage"] = {}
        self._block = None
        self._block_idx = -1
        if self.tokenizer is None:
            self._labels = [f"t{i}" for i in range(input_ids.shape[1])]
        else:
            self._labels = [
                f"t{pos}[ID={tid}:'{self.tokenizer.int_to_str.get(tid, '<|unk|>')}']"
                for pos, tid in enumerate(input_ids[0].tolist())
            ]

    def _on_embeddings(self, **values):
        """记录词嵌入、位置嵌入和两者相加后的输入阶段。"""
        record = self.record["embeddings"] = {}
        _inspect_embeddings(
            **values, verbose=self.verbose, show_data=self._print_tensors,
            token_labels=self._labels, record_dict=record,
            verbosity=self.verbosity, prefix_skip=self._prefix_skip(),
        )

    def _on_blocks_start(self, num_blocks):
        """标记 Transformer Block 主干的开始并报告层数。"""
        if self.verbose:
            print(f"  ┌── [2. Transformer 核心主干网络 (共 {num_blocks} 个 Block 堆叠)]")

    def _on_block_start(self, x):
        """为当前 Block 建立快照，并重置该层的 LN 序号。"""
        self._begin_forward("TransformerBlock", x)
        self._block_idx += 1
        self._norm_idx = 0
        self._block = {"block_idx": self._block_idx, "block_in": x[0].detach().cpu().tolist()}
        if self._labels is None:
            self._labels = [f"t{i}" for i in range(x.shape[1])]
        if self.verbose:
            print(f"  │   ┌── [TransformerBlock {self._block_idx}] 输入张量: (B={x.shape[0]}, T={x.shape[1]}, emb_dim={x.shape[2]})")

    def _on_block_line(self, step, code, inputs, output_name, out, note=""):
        """仅在 debug 模式下逐行展示 Block 的真实操作数和 3 位小数结果。"""
        if not (self.verbose and self.verbosity == "debug"):
            return
        indent = "  " + "    " * len(self._forward_stack)
        print(f"{indent}[Block {self._block_idx} 逐行 {step:02d}] {code}")
        if note.startswith("Dropout: training="):
            label, _, rate = note.rpartition("p=")
            note = f"{label}p={_fmt_diagnostic(float(rate))}"
        if note:
            print(f"{indent}  {note}")
        if not self._print_tensors:
            return
        for phase, tensors in (("执行前", inputs), ("执行后", {output_name: out})):
            for name, tensor in tensors.items():
                print(f"{indent}  {phase} {name}.shape={tuple(tensor.shape)} (小数点后 3 位):")
                for batch_idx in range(tensor.shape[0]):
                    labels = [
                        f"b{batch_idx}/" + (self._labels[t] if batch_idx == 0 else f"t{t}")
                        for t in range(tensor.shape[1])
                    ]
                    print_2d_tensor(tensor[batch_idx], indent=indent + "    ",
                                    row_labels=labels)

    def _on_layer_norm_start(self, x):
        """进入 LayerNorm.forward，按其实际父调用确定缩进。"""
        self._begin_forward("LayerNorm", x)

    def _on_layer_norm(self, **values):
        """区分 Block 内 Pre-LN 与模型末端 LayerNorm，记录各自输出。"""
        if self._block is not None:
            self._norm_idx += 1
            key = f"norm{self._norm_idx}"
            name = f"Pre-LN {self._norm_idx} ({key})"
            indent = "  │   │   "
            record = self._block[key] = {}
        else:
            name, indent = "Final LayerNorm (final_norm)", "  │   "
            record = self.record.setdefault("output_stage", {})["final_norm"] = {}
        _inspect_layer_norm(
            **values, verbose=self.verbose, show_data=self._print_tensors,
            token_labels=self._labels, ln_name=name, indent=indent, record_dict=record,
            prefix_skip=self._prefix_skip(),
        )
        self._end_forward("LayerNorm", values["out"])

    def _on_attention_start(self, x):
        """进入 MultiHeadAttention.forward，保持其与 LayerNorm/FFN 的同级关系。"""
        self._begin_forward("MultiHeadAttention", x)

    def _on_attention(self, **values):
        """保存当前 Block 的 MHA 中间张量；模型级调用则记录到根快照。"""
        target = self._block if self._block is not None else self.record
        record = target["att"] = {}
        _inspect_attention(
            **values, verbose=self.verbose, show_data=self._print_tensors,
            token_labels=self._labels, record_dict=record,
            verbosity=self.verbosity, prefix_skip=self._prefix_skip(),
        )
        self._end_forward("MultiHeadAttention", values["out"])

    def _on_feed_forward_start(self, x):
        """进入逐位置 FFN 的 forward，开始该子层的打印范围。"""
        self._begin_forward("FeedForward", x)

    def _on_feed_forward_linear_start(self, layer_idx, x):
        """标记 FFN 原生 Linear 的入口，按层索引区分升维与降维两个子调用。"""
        role = {0: "升维", 2: "降维"}[layer_idx]
        self._begin_forward(f"nn.Linear[{role}]", x)

    def _on_feed_forward_linear_end(self, layer_idx, out):
        """按同一层索引关闭 Linear 子调用，并显示该层真实输出形状。"""
        role = {0: "升维", 2: "降维"}[layer_idx]
        self._end_forward(f"nn.Linear[{role}]", out)

    def _on_gelu_start(self, x):
        """进入 GELU 激活；在 FFN 内调用时，其输入是升维后的隐藏特征。"""
        self._begin_forward("GELU", x)

    def _on_gelu(self, out):
        """关闭 GELU 的打印层级；激活结果仍由所属 FFN 的快照统一记录。"""
        self._end_forward("GELU", out)

    def _on_feed_forward(self, **values):
        """保存当前 Block 的 FFN 中间张量；模型级调用则记录到根快照。"""
        target = self._block if self._block is not None else self.record
        record = target["ffn"] = {}
        _inspect_feed_forward(
            **values, verbose=self.verbose, show_data=self._print_tensors,
            token_labels=self._labels, record_dict=record,
            prefix_skip=self._prefix_skip(),
        )
        self._end_forward("FeedForward", values["out"])

    def _on_residual(self, name, shortcut, sublayer_out, out):
        """并列展示并保存 Shortcut 与子层输出相加前后的首样本张量。"""
        if self.verbose:
            if name == "res1":
                print(f"  │   │   ├── [残差连接 1 (Shortcut 1)] x = shortcut + att_out: 形状保持 {tuple(out.shape)}")
                indent, sub_name = "  │   │   │     ", "att_out"
            else:
                print(f"  │   │   └── [残差连接 2 (Shortcut 2)] x = shortcut + ff_out: 最终块输出 {tuple(out.shape)}")
                indent, sub_name = "  │   │         ", "ff_out"
            if self._print_tensors:
                num_tokens = out.shape[1]
                active_skip = self._prefix_skip() if 0 < self._prefix_skip() < num_tokens else 0
                row_indices = list(range(active_skip, num_tokens))
                print_residual_comparison(
                    shortcut[0], sublayer_out[0], out[0],
                    indent=indent, row_labels=self._labels, sub_name=sub_name, row_indices=row_indices,
                )
        self._block[name] = {
            "shortcut": shortcut[0].detach().cpu().tolist(),
            "sublayer_out": sublayer_out[0].detach().cpu().tolist(),
            "out": out[0].detach().cpu().tolist(),
        }

    def _on_block_end(self, out):
        """封存当前 Block 快照并清空活动 Block 游标。"""
        if self.verbose:
            print(f"  │   └── [TransformerBlock {self._block_idx} 计算完成]\n  │")
        self.record.setdefault("blocks", []).append(self._block)
        self._block = None
        self._end_forward("TransformerBlock", out)

    def _on_blocks_end(self, num_blocks):
        """标记主干完成，并开始输出预测阶段的讲解。"""
        if self.verbose:
            print(f"  └── [Transformer 主干网络全部 {num_blocks} 个 Blocks 执行完毕]\n  │")
            print(f"  ┌── [3. 输出预测阶段 (Final LayerNorm & Output Head)]")

    def _on_model_end(self, **values):
        """记录最终归一化后的全序列 Logits 与词表概率。"""
        _inspect_output(
            **values, verbose=self.verbose, show_data=self._print_tensors,
            token_labels=self._labels, record_dict=self.record["output_stage"],
            prefix_skip=self._prefix_skip(),
        )
        self._end_forward("GPTModel", values["logits"], output_name="logits")

    def _on_generation_start(self, step, max_new_tokens, generated_ids, context_ids):
        """开启自回归步记录；快照区分累计序列与本步实际上下文。"""
        if self.tokenizer is None:
            raise ValueError("TeachingTrace 的生成教学输出需要 tokenizer")
        prev_step_rec = self.steps_records[-1] if self.steps_records else None
        self.record = _start_generation(
            self.tokenizer, step, max_new_tokens, generated_ids, context_ids,
            self.verbose, prev_step_rec=prev_step_rec,
        )
        self._reusable_prefix_len = self.record["reusable_prefix_len"]
        self._generating = True

    def _on_generation_end(self, step, logits_last, next_token_ids, generated_ids):
        """完成当前步的预测快照，按需归档后清除生成态标记。"""
        _finish_generation(self.tokenizer, step, logits_last, next_token_ids, generated_ids, self.record, self.verbose)
        if self.steps_records is not None:
            self.steps_records.append(self.record)
        self._reusable_prefix_len = 0
        self._generating = False


def print_generation_summary(steps, *, start_context, max_new_tokens):
    """从实际预测记录打印两次前向之间的衔接。"""
    print("=" * 78)
    print("                         [生成概览]")
    print("=" * 78)
    print(f"  输入 {start_context!r}，固定生成 {max_new_tokens} 步。遇到 <|endoftext|> 仍继续。")
    for step in steps:
        prediction = step["prediction"]
        token_id = prediction["next_token_id"]
        t = step["seq_len"] - 1
        print(f"  Step {step['step_num']} · T={step['seq_len']} · "
              f"t{t} {step['input_tokens'][t]!r} → ID={token_id} {prediction['next_token_str']!r}"
              f"（{prediction['probs_last'][token_id] * 100:.3f}%）")
    print("  每步重算整个窗口，未启用 KV Cache。数值显示三位小数，逐项手算可能有舍入差异。")
    print("=" * 78)


def collect_and_print_model_info(model, cfg, tokenizer, print_weights=True, *, seed=None, verbosity="standard", verbose=True):
    """从 PyTorch 模型统计参数量并打印配置；返回权重的脱图 CPU/Python 快照。"""
    _validate_verbosity(verbosity)
    vocab_sorted = sorted(tokenizer.str_to_int.items(), key=lambda x: x[1])
    vocab_labels = [f"ID={idx} ('{word}')" for word, idx in vocab_sorted]
    pos_labels = [f"Pos={i}" for i in range(cfg["context_length"])]
    d = cfg["emb_dim"]
    n_heads = cfg["n_heads"]
    head_dim = d // n_heads

    # 从真实 PyTorch 模型提取精确参数计数
    tok_emb_p = sum(p.numel() for p in model.tok_emb.parameters())
    pos_emb_p = sum(p.numel() for p in model.pos_emb.parameters())
    b0 = model.trf_blocks[0] if model.trf_blocks else None
    ln1_p = sum(p.numel() for p in b0.norm1.parameters()) if b0 else 0
    qkv_p = sum(p.numel() for m in (b0.att.W_query, b0.att.W_key, b0.att.W_value) for p in m.parameters()) if b0 else 0
    out_proj_p = sum(p.numel() for p in b0.att.out_proj.parameters()) if b0 else 0
    mha_p = sum(p.numel() for p in b0.att.parameters()) if b0 else 0
    ln2_p = sum(p.numel() for p in b0.norm2.parameters()) if b0 else 0
    ffn_fc1_p = sum(p.numel() for p in b0.ff.layers[0].parameters()) if b0 else 0
    ffn_fc2_p = sum(p.numel() for p in b0.ff.layers[2].parameters()) if b0 else 0
    ffn_p = sum(p.numel() for p in b0.ff.parameters()) if b0 else 0
    block_p = sum(p.numel() for p in b0.parameters()) if b0 else 0
    all_blocks_p = sum(p.numel() for p in model.trf_blocks.parameters())
    final_ln_p = sum(p.numel() for p in model.final_norm.parameters())
    out_head_p = sum(p.numel() for p in model.out_head.parameters())
    total_p = sum(p.numel() for p in model.parameters())

    param_stats = {
        "tok_emb_p": tok_emb_p,
        "pos_emb_p": pos_emb_p,
        "ln1_p": ln1_p,
        "qkv_p": qkv_p,
        "out_proj_p": out_proj_p,
        "mha_p": mha_p,
        "ln2_p": ln2_p,
        "ffn_fc1_p": ffn_fc1_p,
        "ffn_fc2_p": ffn_fc2_p,
        "ffn_p": ffn_p,
        "block_p": block_p,
        "all_blocks_p": all_blocks_p,
        "final_ln_p": final_ln_p,
        "out_head_p": out_head_p,
        "total_p": total_p,
        "total_bytes_fp32": total_p * 4,
        "total_parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
    }

    if verbose:
        print("\n" + "=" * 78)
        print("             GPT-2 Toy 模型配置与各模块参数量构成分析")
        print("=" * 78)
        print(f"  [超参数配置规格 (Hyperparameters)]:")
        print(f"   * 词表大小 (vocab_size)      : {cfg['vocab_size']} (微型演示词表)")
        print(f"   * 上下文长度 (context_length) : {cfg['context_length']} Tokens")
        print(f"   * 嵌入维度 (emb_dim)         : {d}")
        print(f"   * 注意力头数 (n_heads)        : {n_heads} (单头维度 head_dim = {d} // {n_heads} = {head_dim})")
        print(f"   * 前馈隐藏维 (4 * emb_dim)    : {4 * d}")
        print(f"   * Transformer 层数 (n_layers): {cfg['n_layers']}")
        print(f"   * QKV 偏置 (qkv_bias)        : {cfg['qkv_bias']}")
        print(f"   * Dropout 率 (drop_rate)     : {_fmt_diagnostic(cfg['drop_rate'])}")
        print("-" * 78)

        vocab_items = [f"'{w}': {idx}" for w, idx in vocab_sorted]
        print(f"  [微型词表映射 (Vocab Mapping)]:")
        print("   " + ", ".join(vocab_items))
        print("-" * 78)

        print(f"  [各模块参数量组织分布 (Parameter Breakdown - 实测统计)]:")
        print(f"   1. 输入嵌入阶段 (Input Embeddings):")
        print(f"      - 词嵌入查找表 (tok_emb.weight)         : {tok_emb_p:>4}  ({cfg['vocab_size']} × {d})")
        print(f"      - 位置嵌入查找表 (pos_emb.weight)       : {pos_emb_p:>4}  ({cfg['context_length']} × {d})")
        print(f"   2. Transformer 核心主干 ({cfg['n_layers']} 层堆叠):")
        print(f"      - 单个 TransformerBlock 内部构成:")
        print(f"        * Pre-LN 1 (norm1: scale + shift)    : {ln1_p:>4}  ({d} + {d})")
        qkv_formula = f"3 × ({d}×{d} + {d})" if cfg["qkv_bias"] else f"3 × {d}×{d}"
        print(f"        * 多头注意力 Q/K/V 权重 (qkv_bias={cfg['qkv_bias']}): {qkv_p:>4}  ({qkv_formula})")
        print(f"        * 多头注意力输出投影 (out_proj: W + b) : {out_proj_p:>4}  ({d}×{d} + {d})")
        print(f"        * 多头注意力小计 (MHA Total)          : {mha_p:>4}")
        print(f"        * Pre-LN 2 (norm2: scale + shift)    : {ln2_p:>4}  ({d} + {d})")
        print(f"        * 前馈第 1 层升维 (Linear {d}->{4*d} + b)  : {ffn_fc1_p:>4}  ({d}×{4*d} + {4*d})")
        print(f"        * 前馈第 2 层降维 (Linear {4*d}->{d} + b)  : {ffn_fc2_p:>4}  ({4*d}×{d} + {d})")
        print(f"        * 前馈网络小计 (FFN Total)            : {ffn_p:>4}")
        print(f"      - 单个 Block 参数小计                   : {block_p:>4}")
        print(f"      - 全部 {cfg['n_layers']} 个 Blocks 累计参数量           : {all_blocks_p:>4}")
        print(f"   3. 输出预测阶段 (Output Head):")
        print(f"      - 最终层归一化 (final_norm: scale+shift): {final_ln_p:>4}  ({d} + {d})")
        print(f"      - 词表线性输出头 (out_head.weight, 无偏置): {out_head_p:>4}  ({cfg['vocab_size']} × {d})")
        print("   " + "-" * 66)
        print(f"   [Summary] 模型全模块可学习总参数量         : {total_p:>4}  (float32 约 {total_p * 4} Bytes)")
        print("=" * 78)

    # 收集全量权重矩阵字典
    blocks_weights = []
    for i, block in enumerate(model.trf_blocks):
        fc1 = block.ff.layers[0]
        fc2 = block.ff.layers[2]
        blocks_weights.append({
            "block_idx": i,
            "norm1_scale": block.norm1.scale.detach().cpu().tolist(),
            "norm1_shift": block.norm1.shift.detach().cpu().tolist(),
            "W_query": block.att.W_query.weight.detach().cpu().tolist(),
            "W_query_bias": block.att.W_query.bias.detach().cpu().tolist() if block.att.W_query.bias is not None else None,
            "W_key": block.att.W_key.weight.detach().cpu().tolist(),
            "W_key_bias": block.att.W_key.bias.detach().cpu().tolist() if block.att.W_key.bias is not None else None,
            "W_value": block.att.W_value.weight.detach().cpu().tolist(),
            "W_value_bias": block.att.W_value.bias.detach().cpu().tolist() if block.att.W_value.bias is not None else None,
            "out_proj_weight": block.att.out_proj.weight.detach().cpu().tolist(),
            "out_proj_bias": block.att.out_proj.bias.detach().cpu().tolist(),
            "causal_mask": [[int(v) for v in row] for row in block.att.mask.detach().cpu().tolist()],
            "norm2_scale": block.norm2.scale.detach().cpu().tolist(),
            "norm2_shift": block.norm2.shift.detach().cpu().tolist(),
            "ff_fc1_weight": fc1.weight.detach().cpu().tolist(),
            "ff_fc1_bias": fc1.bias.detach().cpu().tolist(),
            "ff_fc2_weight": fc2.weight.detach().cpu().tolist(),
            "ff_fc2_bias": fc2.bias.detach().cpu().tolist(),
        })

    weights_dict = {
        "tok_emb_weight": model.tok_emb.weight.detach().cpu().tolist(),
        "pos_emb_weight": model.pos_emb.weight.detach().cpu().tolist(),
        "blocks": blocks_weights,
        "final_norm_scale": model.final_norm.scale.detach().cpu().tolist(),
        "final_norm_shift": model.final_norm.shift.detach().cpu().tolist(),
        "out_head_weight": model.out_head.weight.detach().cpu().tolist(),
    }

    if not verbose:
        return param_stats, weights_dict

    if print_weights:
        print("\n" + "=" * 78)
        print("        GPT-2 Toy 全模块关键权重数据清单 (Initialized Weights)")
        seed_note = f"随机种子 torch.manual_seed({seed})" if seed is not None else "从当前模型读取权重"
        print(f"        ({seed_note}, PyTorch Linear 权重形状为 [out, in])")
        print("=" * 78)

        # 1. Embedding 权重
        print("\n  ┌── [权重组 1: 输入嵌入层权重 (tok_emb & pos_emb)]")
        print(f"  │   ├── tok_emb.weight | 形状: {tuple(model.tok_emb.weight.shape)} (vocab_size={cfg['vocab_size']}, emb_dim={d}):")
        print_2d_tensor(model.tok_emb.weight, indent="  │   │     ", row_labels=vocab_labels)

        print(f"  │   └── pos_emb.weight | 形状: {tuple(model.pos_emb.weight.shape)} (context_length={cfg['context_length']}, emb_dim={d}):")
        print_2d_tensor(model.pos_emb.weight, indent="  │         ", row_labels=pos_labels)
        print("  └── [输入嵌入层权重打印完毕]")

        # 2. Transformer Blocks 权重
        head_row_labels = [
            f"OutDim {r} (Head {r // head_dim}, d{r % head_dim})"
            for r in range(d)
        ]
        emb_row_labels = [f"OutDim {r}" for r in range(d)]

        for i, block in enumerate(model.trf_blocks):
            print(f"\n  ┌── [权重组 2.{i}: TransformerBlock {i} 内部权重]")

            print(f"  │   ├── [norm1 (Pre-LayerNorm 1)]")
            print_1d_tensor(block.norm1.scale, indent="  │   │     ", label=f"norm1.scale {tuple(block.norm1.scale.shape)}")
            print_1d_tensor(block.norm1.shift, indent="  │   │     ", label=f"norm1.shift {tuple(block.norm1.shift.shape)}")

            print(f"  │   ├── [att (MultiHeadAttention) | 计算公式: x @ W^T (+ b)]")
            print(f"  │   │   ├── att.W_query.weight | 形状: {tuple(block.att.W_query.weight.shape)} (bias={block.att.W_query.bias is not None}):")
            print_2d_tensor(block.att.W_query.weight, indent="  │   │   │     ", row_labels=head_row_labels)

            print(f"  │   │   ├── att.W_key.weight   | 形状: {tuple(block.att.W_key.weight.shape)} (bias={block.att.W_key.bias is not None}):")
            print_2d_tensor(block.att.W_key.weight, indent="  │   │   │     ", row_labels=head_row_labels)

            print(f"  │   │   ├── att.W_value.weight | 形状: {tuple(block.att.W_value.weight.shape)} (bias={block.att.W_value.bias is not None}):")
            print_2d_tensor(block.att.W_value.weight, indent="  │   │   │     ", row_labels=head_row_labels)

            print(f"  │   │   ├── att.out_proj.weight | 形状: {tuple(block.att.out_proj.weight.shape)}:")
            print_2d_tensor(block.att.out_proj.weight, indent="  │   │   │     ", row_labels=emb_row_labels)
            print_1d_tensor(block.att.out_proj.bias, indent="  │   │   │     ", label=f"att.out_proj.bias {tuple(block.att.out_proj.bias.shape)}")

            print(f"  │   │   └── att.mask (因果掩码 Buffer, 非训练参数) | 形状: {tuple(block.att.mask.shape)} (1 表示遮蔽为 -inf):")
            mask_int_rows = [[int(v) for v in row] for row in block.att.mask.tolist()]
            for r_idx, m_row in enumerate(mask_int_rows):
                print(f"  │   │         Query Pos={r_idx}: {m_row}")

            print(f"  │   ├── [norm2 (Pre-LayerNorm 2)]")
            print_1d_tensor(block.norm2.scale, indent="  │   │     ", label=f"norm2.scale {tuple(block.norm2.scale.shape)}")
            print_1d_tensor(block.norm2.shift, indent="  │   │     ", label=f"norm2.shift {tuple(block.norm2.shift.shape)}")

            fc1 = block.ff.layers[0]
            fc2 = block.ff.layers[2]
            print(f"  │   └── [ff (FeedForward: Linear({d}->{4*d}) -> GELU -> Linear({4*d}->{d}))]")
            print(f"  │       ├── ff.layers[0].weight (升维层) | 形状: {tuple(fc1.weight.shape)}:")
            fc1_labels = [f"HidDim {r:02d}" for r in range(fc1.weight.shape[0])]
            print_2d_tensor(fc1.weight, indent="  │       │     ", row_labels=fc1_labels)
            print_1d_tensor(fc1.bias, indent="  │       │     ", label=f"ff.layers[0].bias {tuple(fc1.bias.shape)}")

            print(f"  │       └── ff.layers[2].weight (降维层) | 形状: {tuple(fc2.weight.shape)}:")
            print_2d_tensor(fc2.weight, indent="  │             ", row_labels=emb_row_labels)
            print_1d_tensor(fc2.bias, indent="  │             ", label=f"ff.layers[2].bias {tuple(fc2.bias.shape)}")
            print(f"  └── [TransformerBlock {i} 权重打印完毕]")

        # 3. Final Norm & Output Head 权重
        print("\n  ┌── [权重组 3: 输出预测层权重 (final_norm & out_head)]")
        print(f"  │   ├── [final_norm (最终层归一化)]")
        print_1d_tensor(model.final_norm.scale, indent="  │   │     ", label=f"final_norm.scale {tuple(model.final_norm.scale.shape)}")
        print_1d_tensor(model.final_norm.shift, indent="  │   │     ", label=f"final_norm.shift {tuple(model.final_norm.shift.shape)}")

        print(f"  │   └── out_head.weight (词表投影矩阵, 无偏置) | 形状: {tuple(model.out_head.weight.shape)}:")
        print_2d_tensor(model.out_head.weight, indent="  │         ", row_labels=vocab_labels)
        print("  └── [输出预测层权重打印完毕]")
        print("=" * 78 + "\n")
    else:
        print(f"  [初始权重清单]: 共 {total_p} 个可学习参数已完整录制，详见 gpt2toy_dissection.md 附录 A 或 gpt2toy_trace.json")
        print("                  (如需在终端展开全部初始化权重，请使用 --verbosity debug)")
        print("=" * 78 + "\n")

    return param_stats, weights_dict


def _max_abs_diff(left, right):
    """比较嵌套数值快照的最大绝对误差；结构或非有限值不匹配时返回 inf。"""
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if len(left) != len(right):
            return math.inf
        return max((_max_abs_diff(a, b) for a, b in zip(left, right)), default=0.0)
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        return math.inf
    if left == right:
        return 0.0
    if not math.isfinite(left) or not math.isfinite(right):
        return math.inf
    return abs(left - right)


@torch.no_grad()
def collect_same_token_example(model, tokenizer, text, positions=(2, 4)):
    """对固定输入单独前向，比较两个相同 Token 位置；此例独立于自回归生成。

    建议使用 model.eval() 以关闭 Dropout 随机性；返回快照不保留计算图。
    """
    token_ids = tokenizer.encode(text)
    if not token_ids or len(token_ids) > model.pos_emb.num_embeddings:
        raise ValueError("固定重复词输入必须非空，且长度不能超过模型上下文容量")
    if len(positions) != 2:
        raise ValueError("同词异位需要两个不同的位置")
    pos_a, pos_b = positions
    if pos_a == pos_b or min(pos_a, pos_b) < 0 or max(pos_a, pos_b) >= len(token_ids):
        raise ValueError("同词异位的位置必须不同且位于固定输入范围内")
    if token_ids[pos_a] != token_ids[pos_b]:
        raise ValueError("同词异位的两个位置必须具有相同的 Token ID")

    trace = TeachingTrace(tokenizer, verbose=False, show_data=False)
    ids = torch.tensor([token_ids], dtype=torch.long, device=model.tok_emb.weight.device)
    model(ids, trace=trace)
    record = trace.record
    embeddings = record["embeddings"]
    logits = record["output_stage"]["logits_all"]

    def prediction(position):
        """取指定位置 Logits 的 Argmax，并转换为 Token ID 与可读文本。"""
        token_id = max(range(len(logits[position])), key=logits[position].__getitem__)
        return {"id": token_id, "token": tokenizer.int_to_str.get(token_id, "<|unk|>")}

    return {
        "available": True,
        "reason": "",
        "source": "fixed_input",
        "input_text": text,
        "input_ids": token_ids,
        "input_tokens": [tokenizer.int_to_str.get(tid, "<|unk|>") for tid in token_ids],
        "token_labels": list(trace._labels),
        "pos_a": pos_a,
        "pos_b": pos_b,
        "token_id": token_ids[pos_a],
        "token_str": tokenizer.int_to_str.get(token_ids[pos_a], "<|unk|>"),
        "prediction_a": prediction(pos_a),
        "prediction_b": prediction(pos_b),
        "token_embeddings_equal": embeddings["tok_embeds"][pos_a] == embeddings["tok_embeds"][pos_b],
        "position_embeddings_equal": embeddings["pos_embeds"][pos_a] == embeddings["pos_embeds"][pos_b],
        "logits_equal": logits[pos_a] == logits[pos_b],
        "trace": record,
    }


def analyze_and_print_cross_step_insights(steps_records, same_token_example=None, *, tolerance=1e-6, show_details=True):
    """比较前两步相同位置前缀的各阶段张量，并另行讲解固定输入中的同词异位。

    KV Cache（Key-Value Cache）复用要求相同且位置对齐的前缀、eval 模式关闭
    Dropout，并且所有已比张量的最大绝对误差不超过 tolerance。
    """
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("比较容差必须是非负有限数")
    checks = []
    invariance = {
        "status": "not_comparable", "reason": "至少需要两个生成步骤",
        "prefix_len": 0, "step_a": 1, "step_b": 2,
        "seq_len_a": 0, "seq_len_b": 0, "tolerance": tolerance,
    }
    if len(steps_records) >= 2:
        first, second = steps_records[:2]
        count = first["seq_len"]
        invariance.update({
            "prefix_len": count,
            "step_a": first["step_num"], "step_b": second["step_num"],
            "seq_len_a": count, "seq_len_b": second["seq_len"],
        })
        if first.get("training") or second.get("training"):
            invariance["reason"] = "训练模式不用于此项 KV Cache 教学验证；请使用 model.eval()"
        elif first.get("context_start", 0) != second.get("context_start", 0):
            invariance["reason"] = "上下文窗口已移动，历史 Token 的局部位置发生变化，不能直接对齐比较"
        elif not count or first["input_ids"] != second["input_ids"][:count]:
            invariance["reason"] = "两个步骤没有相同且完整保留的输入前缀"
        elif first["embeddings"]["pos_indices"] != second["embeddings"]["pos_indices"][:count]:
            invariance["reason"] = "两个步骤的前缀位置编号不同"
        elif len(first["blocks"]) != len(second["blocks"]):
            invariance["reason"] = "两个步骤的模型块数量不同"
        elif any(len(a["att"]["heads"]) != len(b["att"]["heads"])
                 for a, b in zip(first["blocks"], second["blocks"])):
            invariance["reason"] = "两个步骤的注意力头数量不同"
        else:
            def add(name, before, after):
                error = _max_abs_diff(before, after)
                checks.append({"name": name, "max_diff": error, "passed": error <= tolerance})

            add("输入嵌入 x = tok_emb + pos_emb",
                first["embeddings"]["x_emb"], second["embeddings"]["x_emb"][:count])
            for index, (before, after) in enumerate(zip(first["blocks"], second["blocks"])):
                prefix = f"Block {index} "
                add(prefix + "Pre-LN 1 输出", before["norm1"]["out"], after["norm1"]["out"][:count])
                for key, label in (("q_merged", "Queries"), ("k_merged", "Keys"), ("v_merged", "Values")):
                    add(prefix + f"MHA {label}", before["att"][key], after["att"][key][:count])
                for head, (left, right) in enumerate(zip(before["att"]["heads"], after["att"]["heads"])):
                    add(prefix + f"Head {head} 注意力权重前 {count}×{count} 子矩阵",
                        left["attn_weights"], [row[:count] for row in right["attn_weights"][:count]])
                for key, label in (("context_merged", "MHA 多头拼接"), ("out_proj_out", "MHA 输出投影")):
                    add(prefix + label, before["att"][key], after["att"][key][:count])
                for key, label in (("res1", "残差连接 1"), ("norm2", "Pre-LN 2"), ("res2", "残差连接 2")):
                    add(prefix + label, before[key]["out"], after[key]["out"][:count])
                add(prefix + "FFN 降维输出", before["ffn"]["fc2_out"], after["ffn"]["fc2_out"][:count])
            add("Final LayerNorm 输出", first["output_stage"]["final_norm"]["out"],
                second["output_stage"]["final_norm"]["out"][:count])
            add(f"词表预测 Logits 前 {count} 个位置", first["output_stage"]["logits_all"],
                second["output_stage"]["logits_all"][:count])
            passed = all(check["passed"] for check in checks)
            invariance["status"] = "verified" if passed else "different"
            invariance["reason"] = "所有已记录阶段均在容差内一致" if passed else "存在超过容差的实测差异"

    print("\n" + "=" * 78)
    print("       [深度洞察 1: 同位置前缀的跨步因果不变性验证]")
    print("=" * 78)
    if invariance["status"] == "not_comparable":
        print(f"  [跳过]: {invariance['reason']}")
    else:
        print(f"  对比 Step {invariance['step_a']} (T={invariance['seq_len_a']}) 与 "
              f"Step {invariance['step_b']} (T={invariance['seq_len_b']}) 的前 "
              f"{invariance['prefix_len']} 个位置，容差 = {_fmt_diagnostic(tolerance)}:")
        passed_count = sum(check["passed"] for check in checks)
        max_diff = max(check["max_diff"] for check in checks)
        print(f"  实测检查通过 {passed_count}/{len(checks)} 项，最大绝对差值 {_fmt_diagnostic(max_diff)}。")
        if show_details or passed_count < len(checks):
            for check in checks:
                if show_details or not check["passed"]:
                    verdict = "通过 ✓" if check["passed"] else "未通过"
                    print(f"   * {check['name']} : max|差值| = {_fmt_diagnostic(check['max_diff'])} ({verdict})")
        print(f"  [实测结论]: {invariance['reason']}。")
        if invariance["status"] == "verified":
            print("  在 eval、相同输入前缀与相同位置编号下，KV Cache 可复用历史 K/V。")
            if show_details:
                print("  本例仍逐步重新计算整个窗口；窗口移动并重编号时需要重新检查缓存适用条件。")

    same = same_token_example if same_token_example is not None else {
        "available": False, "reason": "未提供独立的固定重复词输入",
    }
    print("\n" + "=" * 78)
    print("       [深度洞察 2: 固定重复词输入的同词异位对比]")
    print("=" * 78)
    if not same["available"]:
        print(f"  [跳过]: {same.get('reason', '重复词样本不可用')}")
    else:
        a, b = same["pos_a"], same["pos_b"]
        record = same["trace"]
        embeddings = record["embeddings"]
        print(f"  独立固定输入: {same['input_text']!r}，IDs = {same['input_ids']}")
        print(f"  对比 t{a} 与 t{b}，相同 Token ID={same['token_id']} ({same['token_str']!r})。")
        if show_details:
            print(f"   * 词嵌入是否相同: {same['token_embeddings_equal']}")
            for position in (a, b):
                print(f"   * tok_emb[t{position}]: {format_1d(embeddings['tok_embeds'][position])}")
                print(f"   * pos_emb[Pos={position}]: {format_1d(embeddings['pos_embeds'][position])}")
                print(f"   * x_emb[t{position}]: {format_1d(embeddings['x_emb'][position])}")
            if record["blocks"]:
                for head in record["blocks"][0]["att"]["heads"]:
                    for position in (a, b):
                        print(f"   * Head {head['head_idx']} t{position} 注意力权重: "
                              f"{format_1d(head['attn_weights'][position])}")
        for position, prediction in ((a, same["prediction_a"]), (b, same["prediction_b"])):
            if show_details:
                print(f"   * t{position} 最终 Logits: "
                      f"{format_1d(record['output_stage']['logits_all'][position])}")
            print(f"   * t{position} 实测 Argmax → ID={prediction['id']} ({prediction['token']!r})")
        position_result = "相同" if same["position_embeddings_equal"] else "不同"
        output_result = "相同" if same["logits_equal"] else "不同"
        print(f"  [实测结论]: 位置嵌入{position_result}，最终 Logits {output_result}。")
        if show_details:
            print("  相同词嵌入会结合各自的位置向量和因果可见前缀；具体预测以上述实测值为准。")
    print("=" * 78)
    return {"invariance_checks": checks, "invariance": invariance, "same_token_diff_pos": same}
