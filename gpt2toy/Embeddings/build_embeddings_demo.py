"""提取 gpt2toy.py 真实嵌入权重与前向张量，校验一致性并构建离线 HTML 演示。"""

import json
import math
import sys
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
GPT2TOY_DIR = SCRIPT_DIR.parent
if str(GPT2TOY_DIR) not in sys.path:
    sys.path.insert(0, str(GPT2TOY_DIR))

from gpt2toy import GPTModel  # noqa: E402
from gpt2toy_data import SimpleTokenizerV2  # noqa: E402
from run_gpt2toy import (  # noqa: E402
    REPEATED_CONTEXT,
    SEED,
    START_CONTEXT,
    TOY_CONFIG,
    TOY_VOCAB,
)


def _tensor_stats(tensor):
    t = tensor.detach().float()
    return {
        "min": float(t.min().item()),
        "max": float(t.max().item()),
        "mean": float(t.mean().item()),
    }


def _cosine_similarity(vec_a, vec_b):
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _l2_distance(vec_a, vec_b):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(vec_a, vec_b)))


def capture_embedding_scenario(
    model,
    tokenizer,
    cfg,
    *,
    key,
    title,
    short_label,
    badge,
    description,
    input_text,
):
    """使用真实 GPTModel 前向传播采集单场景的嵌入与最终 logits 数据。"""
    full_ids = tokenizer.encode(input_text)
    full_tokens = [tokenizer.int_to_str[i] for i in full_ids]
    context_length = cfg["context_length"]

    window_start = max(0, len(full_ids) - context_length)
    window_ids = full_ids[window_start:]
    window_tokens = full_tokens[window_start:]

    input_tensor = torch.tensor([window_ids], dtype=torch.long)
    captured = {}

    def trace_hook(event, **kwargs):
        if event == "embeddings":
            captured["pos_indices"] = kwargs["pos_indices"].detach().cpu().tolist()
            captured["tok_embeds"] = kwargs["tok_embeds"].detach().cpu()
            captured["pos_embeds"] = kwargs["pos_embeds"].detach().cpu()
            captured["x_emb"] = kwargs["x_emb"].detach().cpu()
            captured["x"] = kwargs["x"].detach().cpu()
        elif event == "model_end":
            captured["logits"] = kwargs["logits"].detach().cpu()

    with torch.no_grad():
        logits = model(input_tensor, trace=trace_hook)

    assert "tok_embeds" in captured and "logits" in captured
    torch.testing.assert_close(logits.detach().cpu(), captured["logits"])

    tok_embeds_seq = captured["tok_embeds"][0].tolist()
    pos_embeds_seq = captured["pos_embeds"].tolist()
    x_emb_seq = captured["x_emb"][0].tolist()
    x_seq = captured["x"][0].tolist()
    logits_seq = captured["logits"][0].tolist()

    predictions = []
    for pos_idx, row in enumerate(logits_seq):
        best_id = max(range(len(row)), key=lambda idx: row[idx])
        predictions.append({
            "pos": pos_idx,
            "pred_id": best_id,
            "pred_token": tokenizer.int_to_str[best_id],
            "pred_logit": row[best_id],
        })

    return {
        "key": key,
        "title": title,
        "short_label": short_label,
        "badge": badge,
        "description": description,
        "full_text": input_text,
        "full_ids": full_ids,
        "full_tokens": full_tokens,
        "window_start": window_start,
        "dropped_ids": full_ids[:window_start],
        "dropped_tokens": full_tokens[:window_start],
        "ids": window_ids,
        "tokens": window_tokens,
        "pos_indices": captured["pos_indices"],
        "seq_len": len(window_ids),
        "tok_embeds": tok_embeds_seq,
        "pos_embeds": pos_embeds_seq,
        "x_emb": x_emb_seq,
        "x": x_seq,
        "logits": logits_seq,
        "predictions": predictions,
        "is_real_trace": True,
    }


def validate_against_trace_json(trace_path, model, scenarios_by_key):
    """若存在 gpt2toy_trace.json，则逐项校验权重与各场景张量完全一致。"""
    if not trace_path.exists():
        print(f"[INFO] 未找到 {trace_path}，跳过对比校验。")
        return

    with trace_path.open("r", encoding="utf-8") as f:
        trace_data = json.load(f)

    torch.testing.assert_close(
        model.tok_emb.weight.detach().cpu(),
        torch.tensor(trace_data["weights"]["tok_emb.weight"]["values"]),
    )
    torch.testing.assert_close(
        model.pos_emb.weight.detach().cpu(),
        torch.tensor(trace_data["weights"]["pos_emb.weight"]["values"]),
    )

    for idx, key in enumerate(["step0", "step1"]):
        step_trace = trace_data["steps"][idx]
        embed_stage = next(s for s in step_trace["stages"] if s["id"] == "embed")
        sc = scenarios_by_key[key]
        assert sc["ids"] == step_trace["input"]["ids"], f"{key} ids 不匹配"
        for field in ("tok_embeds", "pos_embeds", "x_emb"):
            torch.testing.assert_close(
                torch.tensor(sc[field]),
                torch.tensor(embed_stage["outputs"][field]["values"]),
            )
        torch.testing.assert_close(torch.tensor(sc["x"]), torch.tensor(sc["x_emb"]))

    probe_trace = trace_data["insights"]["same_token_different_pos"]
    probe_sc = scenarios_by_key["probe"]
    assert probe_sc["ids"] == probe_trace["input_ids"]
    pos_a, pos_b = probe_trace["positions"]
    cmp_vecs = probe_trace["comparison_vectors"]
    for field in ("tok_embeds", "pos_embeds", "x_emb", "logits"):
        torch.testing.assert_close(
            torch.tensor([probe_sc[field][pos_a], probe_sc[field][pos_b]]),
            torch.tensor(cmp_vecs[field]),
        )

    print(f"[OK] 所有权重、Step 0/1 与同词异位探针张量均与 {trace_path.name} 完全一致。")


def collect_demo_payload():
    """初始化与 run_gpt2toy.py 相同的模型并采集演示所需全部数据。"""
    cfg = dict(TOY_CONFIG)
    vocab = dict(TOY_VOCAB)
    tokenizer = SimpleTokenizerV2(vocab)

    torch.manual_seed(SEED)
    model = GPTModel(cfg)
    model.eval()

    scenarios_list = [
        capture_embedding_scenario(
            model,
            tokenizer,
            cfg,
            key="step0",
            title="Step 0：主输入序列（T=4）",
            short_label="Step 0 · Hello, I am",
            badge="真实生成第 1 步",
            description=(
                "与 run_gpt2toy.py Step 0 完全一致：输入 \"Hello, I am\" 编码为 [2, 3, 4, 5]，"
                "生成位置索引 [0, 1, 2, 3]，分别查表得到 [1,4,4] 与 [4,4]，经广播相加输出 [1,4,4]。"
            ),
            input_text=START_CONTEXT,
        ),
        capture_embedding_scenario(
            model,
            tokenizer,
            cfg,
            key="step1",
            title="Step 1：自回归追加 1 词（T=5，满窗口）",
            short_label="Step 1 · 追加 <|endoftext|>",
            badge="真实生成第 2 步",
            description=(
                "Step 0 贪婪解码输出 '<|endoftext|>' (ID=1) 后，序列变为 [2, 3, 4, 5, 1]，"
                "恰好填满 context_length=5；位置索引扩展到 [0, 1, 2, 3, 4]。"
            ),
            input_text="Hello, I am <|endoftext|>",
        ),
        capture_embedding_scenario(
            model,
            tokenizer,
            cfg,
            key="probe",
            title="同词异位探针：\"Hello, I am I\"（T=5）",
            short_label="同词异位 · Hello, I am I",
            badge="核心原理探针",
            description=(
                "两个 'I' (ID=4) 分别出现在 pos=2 与 pos=4：两者查得的 tok_embeds 完全相同，"
                "但 pos_embeds 不同，相加后的 x_emb（L2 距离 "
                f"{_l2_distance(model.pos_emb.weight[2].tolist(), model.pos_emb.weight[4].tolist()):.4f}"
                "）与最终 logits 随之分化。"
            ),
            input_text=REPEATED_CONTEXT,
        ),
        capture_embedding_scenario(
            model,
            tokenizer,
            cfg,
            key="sliding",
            title="滑动窗口裁剪：6 词截断为尾部 5 词",
            short_label="滑动窗口 · [:, -5:]",
            badge="位置重编号演示",
            description=(
                "完整输出 \"Hello, I am <|endoftext|> am\" 长度为 6（超过 context_length=5），"
                "generate_text_simple 执行 [:, -5:] 丢弃首词 'Hello'，剩余窗口从局部 pos=0 重新编号；"
                "两个 'am' (ID=5) 分别处于 pos=2 与 pos=4。"
            ),
            input_text="Hello, I am <|endoftext|> am",
        ),
    ]

    scenarios_by_key = {s["key"]: s for s in scenarios_list}
    validate_against_trace_json(GPT2TOY_DIR / "gpt2toy_trace.json", model, scenarios_by_key)

    vocab_entries = [
        {"id": idx, "token": word}
        for word, idx in sorted(vocab.items(), key=lambda item: item[1])
    ]

    tok_weight = model.tok_emb.weight.detach().cpu()
    pos_weight = model.pos_emb.weight.detach().cpu()

    payload = {
        "meta": {
            "seed": SEED,
            "mode": "eval",
            "config": cfg,
            "tok_emb_params": int(tok_weight.numel()),
            "pos_emb_params": int(pos_weight.numel()),
            "total_emb_params": int(tok_weight.numel() + pos_weight.numel()),
            "source_lines": {
                "init_tok": 264,
                "init_pos": 265,
                "init_drop": 266,
                "forward_start": 273,
                "tok_lookup": 284,
                "pos_arange": 286,
                "pos_lookup": 287,
                "broadcast_add": 289,
                "dropout": 290,
                "sliding_window": 323,
            },
        },
        "vocab": vocab_entries,
        "weights": {
            "tok_emb": {
                "shape": list(tok_weight.shape),
                "stats": _tensor_stats(tok_weight),
                "values": tok_weight.tolist(),
            },
            "pos_emb": {
                "shape": list(pos_weight.shape),
                "stats": _tensor_stats(pos_weight),
                "values": pos_weight.tolist(),
            },
        },
        "scenarios": scenarios_list,
    }
    return payload


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>GPT2Toy · 词元嵌入与位置嵌入交互式演示</title>
<style>
  :root {
    --bg: #ffffff;
    --panel: #ffffff;
    --panel-alt: #f8fafc;
    --border: #cbd5e1;
    --border-soft: #e2e8f0;
    --text: #0f172a;
    --muted: #475569;
    --tok: #0369a1;
    --tok-soft: #e0f2fe;
    --tok-border: #7dd3fc;
    --pos: #7e22ce;
    --pos-soft: #f3e8ff;
    --pos-border: #d8b4fe;
    --sum: #15803d;
    --sum-soft: #dcfce7;
    --sum-border: #86efac;
    --amber: #b45309;
    --amber-soft: #fef3c7;
    --amber-border: #fcd34d;
    --rose: #be123c;
    --rose-soft: #ffe4e6;
    --mono: 'JetBrains Mono', 'Cascadia Code', 'Consolas', monospace;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Microsoft YaHei", sans-serif;
    line-height: 1.55;
    max-width: 1380px;
    margin: 0 auto;
    padding: 20px 20px 44px;
  }
  code, .mono { font-family: var(--mono); }

  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 16px;
  }
  .header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    flex-wrap: wrap;
    gap: 14px;
    background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
  }
  .header h1 { font-size: 22px; font-weight: 700; color: var(--text); }
  .header .sub { font-size: 13.5px; color: var(--muted); margin-top: 4px; }
  .badges { display: flex; flex-wrap: wrap; gap: 7px; align-items: center; }
  .badge {
    font-family: var(--mono);
    font-size: 12px;
    padding: 4px 10px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--panel-alt);
    color: var(--text);
  }
  .badge.tok { color: var(--tok); background: var(--tok-soft); border-color: var(--tok-border); }
  .badge.pos { color: var(--pos); background: var(--pos-soft); border-color: var(--pos-border); }
  .badge.sum { color: var(--sum); background: var(--sum-soft); border-color: var(--sum-border); }
  .badge.amber { color: var(--amber); background: var(--amber-soft); border-color: var(--amber-border); }

  .section-title {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 12px;
  }
  .section-title h2 { font-size: 16px; font-weight: 700; color: var(--text); }
  .section-title .hint { font-size: 12.5px; color: var(--muted); }

  button {
    font-family: inherit;
    font-size: 13px;
    background: #ffffff;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px 12px;
    cursor: pointer;
    transition: all 0.14s ease;
  }
  button:hover { border-color: var(--tok); color: var(--tok); }
  button.active {
    background: var(--tok);
    color: #ffffff;
    border-color: var(--tok);
    font-weight: 600;
  }
  button.pos-active {
    background: var(--pos);
    color: #ffffff;
    border-color: var(--pos);
    font-weight: 600;
  }
  button.sum-active {
    background: var(--sum);
    color: #ffffff;
    border-color: var(--sum);
    font-weight: 600;
  }
  button:disabled { opacity: 0.45; cursor: not-allowed; }

  .scenario-tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }
  .scenario-desc {
    background: var(--panel-alt);
    border: 1px solid var(--border-soft);
    border-radius: 8px;
    padding: 10px 14px;
    font-size: 13.5px;
    color: var(--text);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
  }

  .sandbox-box {
    margin-top: 12px;
    padding-top: 12px;
    border-top: 1px dashed var(--border);
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .sandbox-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
  }
  .sandbox-label { font-size: 13px; font-weight: 600; color: var(--muted); margin-right: 4px; }
  .vocab-btn { font-family: var(--mono); font-size: 12.5px; padding: 4px 10px; background: var(--panel-alt); }
  .sandbox-seq-preview {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
    font-family: var(--mono);
    font-size: 12.5px;
  }
  .mini-chip {
    padding: 3px 8px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: #ffffff;
  }
  .mini-chip.dropped {
    color: #94a3b8;
    background: #f1f5f9;
    text-decoration: line-through;
    border-style: dashed;
  }
  .mini-chip.kept { border-color: var(--sum-border); background: var(--sum-soft); color: #14532d; }

  .controls-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
  }
  .step-buttons { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .utility-buttons { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .step-banner {
    margin-top: 10px;
    padding: 10px 14px;
    border-radius: 8px;
    border-left: 4px solid var(--tok);
    background: var(--tok-soft);
    font-size: 13.5px;
  }
  .step-banner.step-pos { border-left-color: var(--pos); background: var(--pos-soft); }
  .step-banner.step-sum { border-left-color: var(--sum); background: var(--sum-soft); }

  .token-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: stretch;
  }
  .token-card {
    min-width: 135px;
    flex: 1 1 140px;
    max-width: 230px;
    border: 1.5px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px;
    background: var(--panel-alt);
    cursor: pointer;
    transition: all 0.14s ease;
    position: relative;
  }
  .token-card:hover { border-color: var(--tok); transform: translateY(-1px); }
  .token-card.focused {
    border-color: var(--amber);
    background: #fffbeb;
    box-shadow: 0 0 0 3px rgba(245, 158, 11, 0.18);
  }
  .token-card.dropped-card {
    opacity: 0.55;
    border-style: dashed;
    background: #f1f5f9;
    cursor: default;
    max-width: 165px;
  }
  .token-card.dropped-card:hover { transform: none; border-color: var(--border); }
  .token-card .pos-tag {
    font-family: var(--mono);
    font-size: 11.5px;
    font-weight: 700;
    color: var(--pos);
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .token-card .tok-word {
    font-family: var(--mono);
    font-size: 18px;
    font-weight: 700;
    color: var(--text);
    margin: 4px 0;
  }
  .token-card .id-tag {
    font-family: var(--mono);
    font-size: 12px;
    color: var(--tok);
    font-weight: 600;
  }
  .token-card .dup-pill {
    font-size: 10.5px;
    background: var(--amber-soft);
    color: var(--amber);
    border: 1px solid var(--amber-border);
    padding: 1px 6px;
    border-radius: 999px;
  }

  .grid-2 {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
  }
  @media (max-width: 980px) {
    .grid-2 { grid-template-columns: 1fr; }
  }

  .table-wrap { overflow-x: auto; }
  table.matrix {
    width: 100%;
    border-collapse: collapse;
    font-family: var(--mono);
    font-size: 12.5px;
  }
  table.matrix th, table.matrix td {
    border: 1px solid var(--border-soft);
    padding: 6px 8px;
    text-align: right;
    white-space: nowrap;
  }
  table.matrix th {
    background: var(--panel-alt);
    color: var(--muted);
    font-weight: 600;
    text-align: center;
  }
  table.matrix td.row-label {
    text-align: left;
    font-weight: 600;
    color: var(--text);
    background: #ffffff;
  }
  table.matrix tr.used-tok td { background: #f0f9ff; }
  table.matrix tr.used-pos td { background: #faf5ff; }
  table.matrix tr.focus-tok td {
    background: var(--tok-soft) !important;
    border-top: 2px solid var(--tok);
    border-bottom: 2px solid var(--tok);
    font-weight: 700;
  }
  table.matrix tr.focus-pos td {
    background: var(--pos-soft) !important;
    border-top: 2px solid var(--pos);
    border-bottom: 2px solid var(--pos);
    font-weight: 700;
  }
  table.matrix tr.clickable-row { cursor: pointer; }
  table.matrix tr.clickable-row:hover td { filter: brightness(0.97); }
  .hit-tag {
    display: inline-block;
    font-size: 11px;
    padding: 1px 6px;
    border-radius: 999px;
    margin-left: 4px;
    font-weight: 600;
  }
  .hit-tok { background: var(--tok); color: #fff; }
  .hit-pos { background: var(--pos); color: #fff; }
  .used-tag { background: #e2e8f0; color: #334155; }

  .tensor-flow {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 26px minmax(0, 1fr) 26px minmax(0, 1fr);
    gap: 10px;
    align-items: center;
  }
  @media (max-width: 1120px) {
    .tensor-flow { grid-template-columns: 1fr; }
    .flow-op { transform: rotate(90deg); }
  }
  .tensor-box {
    border: 1.5px solid var(--border);
    border-radius: 10px;
    padding: 12px;
    background: #ffffff;
    transition: opacity 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
  }
  .tensor-box.dimmed { opacity: 0.35; }
  .tensor-box.highlighted-tok { border-color: var(--tok); box-shadow: 0 0 0 3px rgba(3, 105, 161, 0.12); }
  .tensor-box.highlighted-pos { border-color: var(--pos); box-shadow: 0 0 0 3px rgba(126, 34, 206, 0.12); }
  .tensor-box.highlighted-sum { border-color: var(--sum); box-shadow: 0 0 0 3px rgba(21, 128, 61, 0.14); }
  .tensor-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
    gap: 6px;
    flex-wrap: wrap;
  }
  .tensor-head .name { font-family: var(--mono); font-size: 13.5px; font-weight: 700; }
  .tensor-head .shape {
    font-family: var(--mono);
    font-size: 11.5px;
    padding: 2px 7px;
    border-radius: 6px;
    background: var(--panel-alt);
    border: 1px solid var(--border-soft);
    color: var(--muted);
  }
  .flow-op {
    text-align: center;
    font-family: var(--mono);
    font-size: 22px;
    font-weight: 700;
    color: var(--muted);
  }
  table.matrix tr.focus-sum td {
    outline: 2px solid var(--amber);
    outline-offset: -1px;
    font-weight: 700;
  }
  .dropout-bar {
    margin-top: 12px;
    padding: 10px 14px;
    border-radius: 8px;
    border: 1px solid var(--sum-border);
    background: var(--sum-soft);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    font-size: 13px;
  }

  .dim-row {
    display: grid;
    grid-template-columns: 46px 1fr 270px;
    gap: 12px;
    align-items: center;
    padding: 10px 12px;
    border: 1px solid var(--border-soft);
    border-radius: 8px;
    background: var(--panel-alt);
    margin-bottom: 8px;
  }
  @media (max-width: 820px) {
    .dim-row { grid-template-columns: 1fr; }
  }
  .dim-name { font-family: var(--mono); font-weight: 700; font-size: 13.5px; color: var(--text); }
  .dim-eq { font-family: var(--mono); font-size: 13px; }
  .val-tok { color: var(--tok); font-weight: 700; }
  .val-pos { color: var(--pos); font-weight: 700; }
  .val-sum { color: var(--sum); font-weight: 700; }

  .bars-stack { display: flex; flex-direction: column; gap: 4px; }
  .bar-line { display: flex; align-items: center; gap: 6px; font-family: var(--mono); font-size: 11px; }
  .bar-lbl { width: 28px; color: var(--muted); }
  .bar-track {
    position: relative;
    flex: 1;
    height: 10px;
    background: #e2e8f0;
    border-radius: 999px;
    overflow: hidden;
  }
  .bar-zero {
    position: absolute;
    left: 50%;
    top: 0;
    bottom: 0;
    width: 1.5px;
    background: #64748b;
    z-index: 2;
  }
  .bar-fill {
    position: absolute;
    top: 0;
    bottom: 0;
    border-radius: 999px;
  }

  .probe-card {
    border: 1.5px solid var(--amber-border);
    background: #fffdf7;
  }
  .probe-metrics {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 12px;
  }
  .metric-box {
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 13px;
  }
  .metric-box .k { color: var(--muted); font-size: 11.5px; }
  .metric-box .v { font-family: var(--mono); font-weight: 700; font-size: 14px; }

  pre.code-block {
    background: #0f172a;
    color: #e2e8f0;
    border-radius: 10px;
    padding: 12px 14px;
    overflow-x: auto;
    font-family: var(--mono);
    font-size: 12.5px;
    line-height: 1.65;
  }
  .code-line { display: block; padding: 1px 6px; border-radius: 4px; }
  .code-line.active-line {
    background: rgba(56, 189, 248, 0.22);
    border-left: 3px solid #38bdf8;
    color: #ffffff;
  }
  .code-ln { color: #64748b; margin-right: 12px; user-select: none; }
  .footnote {
    font-size: 12.5px;
    color: var(--muted);
    text-align: center;
    margin-top: 8px;
  }
</style>
</head>
<body>
  <div class="card header">
    <div>
      <h1>GPT2Toy · 输入嵌入（<code>tok_embeds</code>）与位置嵌入（<code>pos_embeds</code>）交互演示</h1>
      <div class="sub">
        严格基于 <code>gpt2toy/gpt2toy.py</code> 源码与 <code>SEED=123</code> 实际权重构建 · 离线自包含运行
      </div>
    </div>
    <div class="badges" id="header-badges"></div>
  </div>

  <div class="card">
    <div class="section-title">
      <h2>1. 场景选择与自定义序列沙盒</h2>
      <span class="hint">前 4 项来自 Python 真实前向传播（含真实 logits）；沙盒使用同一组权重实时查表融合</span>
    </div>
    <div class="scenario-tabs" id="scenario-tabs"></div>
    <div class="scenario-desc" id="scenario-desc"></div>

    <div class="sandbox-box">
      <div class="sandbox-row">
        <span class="sandbox-label">点击词表词元拼接序列：</span>
        <div id="vocab-buttons" class="sandbox-row"></div>
      </div>
      <div class="sandbox-row">
        <span class="sandbox-label">当前沙盒序列：</span>
        <div id="sandbox-preview" class="sandbox-seq-preview"></div>
        <button id="btn-sandbox-pop">退格删尾</button>
        <button id="btn-sandbox-clear">清空</button>
        <button id="btn-sandbox-load">载入当前预设</button>
        <button id="btn-sandbox-apply" class="sum-active">应用自定义序列</button>
      </div>
    </div>
  </div>

  <div class="card">
    <div class="controls-bar">
      <div class="step-buttons" id="step-buttons"></div>
      <div class="utility-buttons">
        <button id="btn-prev">上一步</button>
        <button id="btn-next">下一步</button>
        <button id="btn-auto">自动播放</button>
        <button id="btn-overview">全景总览</button>
        <button id="btn-precision">精度: 4 位</button>
        <button id="btn-heatmap" class="active">热力图: 开</button>
      </div>
    </div>
    <div class="step-banner" id="step-banner"></div>
  </div>

  <div class="card">
    <div class="section-title">
      <h2>2. 输入序列与活动窗口（点击任意位置卡片聚焦分析）</h2>
      <span class="hint" id="window-hint"></span>
    </div>
    <div class="token-strip" id="token-strip"></div>
  </div>

  <div class="card">
    <div class="section-title">
      <h2>3. 双查找表权重联动（<code>self.tok_emb.weight</code> 与 <code>self.pos_emb.weight</code>）</h2>
      <span class="hint">浅色高亮 = 本序列命中的行；深色边框 = 当前聚焦位置命中的唯一行</span>
    </div>
    <div class="grid-2">
      <div>
        <div class="tensor-head">
          <span class="name" style="color:var(--tok)">self.tok_emb.weight</span>
          <span class="shape">[vocab_size=6, emb_dim=4] · 24 参数</span>
        </div>
        <div class="table-wrap" id="tok-weight-table"></div>
      </div>
      <div>
        <div class="tensor-head">
          <span class="name" style="color:var(--pos)">self.pos_emb.weight</span>
          <span class="shape">[context_length=5, emb_dim=4] · 20 参数</span>
        </div>
        <div class="table-wrap" id="pos-weight-table"></div>
      </div>
    </div>
  </div>

  <div class="card">
    <div class="section-title">
      <h2>4. 张量形状流与广播相加（<code>x_emb = tok_embeds + pos_embeds</code>）</h2>
      <span class="hint">点击张量中任意行可切换聚焦位置；<code>pos_embeds</code> 沿 Batch 维广播对齐 <code>[1, T, 4]</code></span>
    </div>
    <div class="tensor-flow">
      <div class="tensor-box" id="box-tok">
        <div class="tensor-head">
          <span class="name" style="color:var(--tok)">tok_embeds</span>
          <span class="shape" id="shape-tok"></span>
        </div>
        <div class="table-wrap" id="tensor-tok"></div>
      </div>
      <div class="flow-op">+</div>
      <div class="tensor-box" id="box-pos">
        <div class="tensor-head">
          <span class="name" style="color:var(--pos)">pos_embeds</span>
          <span class="shape" id="shape-pos"></span>
        </div>
        <div class="table-wrap" id="tensor-pos"></div>
      </div>
      <div class="flow-op">=</div>
      <div class="tensor-box" id="box-sum">
        <div class="tensor-head">
          <span class="name" style="color:var(--sum)">x_emb</span>
          <span class="shape" id="shape-sum"></span>
        </div>
        <div class="table-wrap" id="tensor-sum"></div>
      </div>
    </div>
    <div class="dropout-bar" id="dropout-bar"></div>
  </div>

  <div class="grid-2">
    <div class="card">
      <div class="section-title">
        <h2>5. 聚焦位置逐维算式剖析</h2>
        <span class="hint" id="focus-subtitle"></span>
      </div>
      <div id="focus-breakdown"></div>
    </div>

    <div class="card">
      <div class="section-title">
        <h2>6. 源码对照（<code>gpt2toy/gpt2toy.py</code>）</h2>
        <span class="hint">随步骤高亮对应代码行</span>
      </div>
      <pre class="code-block" id="source-code"></pre>
    </div>
  </div>

  <div class="card probe-card" id="probe-card" style="display:none;">
    <div class="section-title">
      <h2>7. 同词异位深度对比（为什么 <code>pos_embeds</code> 不可或缺？）</h2>
      <span class="hint" id="probe-hint"></span>
    </div>
    <div id="probe-content"></div>
  </div>

  <div class="footnote">
    注：模型内部以 <code>float32</code> 完整精度计算；4 位小数展示下，两数相加末位可能与舍入结果差 <code>0.0001</code>，可点击上方“精度: 4 位”切换至 8 位小数复核。
  </div>

<script id="demo-data" type="application/json">__EMBEDDED_DATA__</script>
<script>
(function () {
  const DATA = JSON.parse(document.getElementById("demo-data").textContent);

  const STEPS = [
    {
      id: 1,
      label: "1. 输入与位置索引",
      theme: "tok",
      lines: [279, 286],
      banner: "Tokenizer 先把文本映射为整数序列 input_ids [1, T]，同时 torch.arange(T) 生成位置编号 0 .. T-1。注意位置编号只依赖序列长度，不看词元内容。"
    },
    {
      id: 2,
      label: "2. 词元查表 tok_embeds",
      theme: "tok",
      lines: [264, 284],
      banner: "self.tok_emb(input_ids) 以每个 Token ID 为行号，从 [6, 4] 词元权重表中取出对应向量，得到 [1, T, 4]。相同词元查出完全相同的行。"
    },
    {
      id: 3,
      label: "3. 位置查表 pos_embeds",
      theme: "pos",
      lines: [265, 287],
      banner: "self.pos_emb(pos_indices) 用位置索引 0 .. T-1 从 [5, 4] 位置权重表中取出对应行，得到 [T, 4]。该权重为可学习参数，随训练更新。"
    },
    {
      id: 4,
      label: "4. 广播相加 x_emb",
      theme: "sum",
      lines: [289],
      banner: "x_emb = tok_embeds + pos_embeds：PyTorch 将 [T, 4] 沿 Batch 维广播为 [1, T, 4] 后逐元素相加，在不翻倍隐藏维度的前提下同时编码“是什么词”和“在哪里”。"
    },
    {
      id: 5,
      label: "5. Dropout 输出 x",
      theme: "sum",
      lines: [266, 290],
      banner: "x = self.drop_emb(x_emb)：当前模型处于 eval() 模式且 drop_rate=0.0，因此 x 与 x_emb 数值完全相等，随后送入首个 TransformerBlock。"
    }
  ];

  const SOURCE_LINES = [
    { ln: 264, text: 'self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])' },
    { ln: 265, text: 'self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])' },
    { ln: 266, text: 'self.drop_emb = nn.Dropout(cfg["drop_rate"])' },
    { ln: 273, text: 'def forward(self, input_ids, trace=None):' },
    { ln: 279, text: '    _, seq_len = input_ids.shape' },
    { ln: 284, text: '    tok_embeds = self.tok_emb(input_ids)                       # [B, T, D]' },
    { ln: 286, text: '    pos_indices = torch.arange(seq_len, device=input_ids.device)' },
    { ln: 287, text: '    pos_embeds = self.pos_emb(pos_indices)                     # [T, D]' },
    { ln: 289, text: '    x_emb = tok_embeds + pos_embeds                            # [B, T, D]' },
    { ln: 290, text: '    x = self.drop_emb(x_emb)' },
    { ln: 323, text: '    # 滑动窗口截断: context_ids = generated_ids[:, -context_size:]' }
  ];

  const state = {
    scenarioKey: "probe",
    customMode: false,
    sandboxIds: [2, 3, 4, 5],
    customScenario: null,
    step: 4,
    overview: false,
    focusPos: 2,
    precision: 4,
    heatmap: true,
    autoTimer: null,
    probePairIdx: 0
  };

  const vocabMap = {};
  DATA.vocab.forEach((v) => { vocabMap[v.id] = v.token; });

  function fmt(num) {
    const fixed = Number(num).toFixed(state.precision);
    return fixed === "-0." + "0".repeat(state.precision) ? "0." + "0".repeat(state.precision) : fixed;
  }

  function heatStyle(val) {
    if (!state.heatmap) return "";
    const mag = Math.min(Math.abs(val) / 2.6, 1);
    const alpha = (0.06 + mag * 0.24).toFixed(3);
    if (val >= 0) {
      return `background-color: rgba(14, 165, 233, ${alpha});`;
    }
    return `background-color: rgba(244, 63, 94, ${alpha});`;
  }

  function activeScenario() {
    if (state.customMode && state.customScenario) {
      return state.customScenario;
    }
    return DATA.scenarios.find((s) => s.key === state.scenarioKey) || DATA.scenarios[0];
  }

  function buildCustomScenario(fullIds) {
    const ctxLen = DATA.meta.config.context_length;
    const windowStart = Math.max(0, fullIds.length - ctxLen);
    const windowIds = fullIds.slice(windowStart);
    const tokW = DATA.weights.tok_emb.values;
    const posW = DATA.weights.pos_emb.values;

    const tokEmbeds = windowIds.map((id) => tokW[id].slice());
    const posIndices = windowIds.map((_, idx) => idx);
    const posEmbeds = posIndices.map((p) => posW[p].slice());
    const xEmb = tokEmbeds.map((tVec, p) => tVec.map((v, d) => v + posEmbeds[p][d]));

    return {
      key: "custom",
      title: "自定义沙盒序列",
      short_label: "自定义",
      badge: fullIds.length > ctxLen ? "已触发 [:, -5:] 窗口截断" : "沙盒实时计算",
      description: fullIds.length > ctxLen
        ? `自定义序列长度 ${fullIds.length} > context_length=5，已模拟 generate_text_simple 的 [:, -5:] 截断并从 pos=0 重新编号。`
        : "当前使用 gpt2toy.py 同一组 SEED=123 权重在浏览器中实时查表并广播相加（仅演示嵌入层；如需完整 Transformer logits 请运行 Python 脚本）。",
      full_ids: fullIds.slice(),
      full_tokens: fullIds.map((id) => vocabMap[id]),
      window_start: windowStart,
      dropped_ids: fullIds.slice(0, windowStart),
      dropped_tokens: fullIds.slice(0, windowStart).map((id) => vocabMap[id]),
      ids: windowIds,
      tokens: windowIds.map((id) => vocabMap[id]),
      pos_indices: posIndices,
      seq_len: windowIds.length,
      tok_embeds: tokEmbeds,
      pos_embeds: posEmbeds,
      x_emb: xEmb,
      x: xEmb.map((row) => row.slice()),
      logits: null,
      predictions: null,
      is_real_trace: false
    };
  }

  function l2Distance(a, b) {
    return Math.sqrt(a.reduce((acc, v, i) => acc + (v - b[i]) ** 2, 0));
  }

  function cosineSim(a, b) {
    const dot = a.reduce((acc, v, i) => acc + v * b[i], 0);
    const na = Math.sqrt(a.reduce((acc, v) => acc + v * v, 0));
    const nb = Math.sqrt(b.reduce((acc, v) => acc + v * v, 0));
    return na && nb ? dot / (na * nb) : 0;
  }

  function findRepeatedPairs(sc) {
    const byId = {};
    sc.ids.forEach((id, pos) => {
      if (!byId[id]) byId[id] = [];
      byId[id].push(pos);
    });
    const pairs = [];
    Object.keys(byId).forEach((idStr) => {
      const positions = byId[idStr];
      if (positions.length >= 2) {
        for (let i = 0; i < positions.length - 1; i++) {
          pairs.push({
            id: Number(idStr),
            token: vocabMap[Number(idStr)],
            posA: positions[i],
            posB: positions[positions.length - 1]
          });
        }
      }
    });
    return pairs;
  }

  function renderHeaderBadges() {
    const cfg = DATA.meta.config;
    const container = document.getElementById("header-badges");
    container.innerHTML = [
      `<span class="badge">SEED=${DATA.meta.seed} · ${DATA.meta.mode}</span>`,
      `<span class="badge tok">tok_emb: [${cfg.vocab_size}, ${cfg.emb_dim}] (${DATA.meta.tok_emb_params}p)</span>`,
      `<span class="badge pos">pos_emb: [${cfg.context_length}, ${cfg.emb_dim}] (${DATA.meta.pos_emb_params}p)</span>`,
      `<span class="badge sum">drop_rate=${cfg.drop_rate}</span>`
    ].join("");
  }

  function renderScenarioControls() {
    const tabs = document.getElementById("scenario-tabs");
    tabs.innerHTML = DATA.scenarios.map((s) => {
      const active = !state.customMode && state.scenarioKey === s.key ? "active" : "";
      return `<button class="${active}" data-scenario="${s.key}">${s.short_label}</button>`;
    }).join("");

    tabs.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.customMode = false;
        state.scenarioKey = btn.dataset.scenario;
        const sc = activeScenario();
        state.focusPos = Math.min(sc.key === "probe" ? 2 : 0, sc.seq_len - 1);
        state.probePairIdx = 0;
        renderAll();
      });
    });

    const sc = activeScenario();
    document.getElementById("scenario-desc").innerHTML = `
      <div><strong>${sc.title}</strong>：${sc.description}</div>
      <span class="badge ${sc.is_real_trace ? "sum" : "amber"}">${sc.badge}</span>
    `;

    const vocabBtns = document.getElementById("vocab-buttons");
    vocabBtns.innerHTML = DATA.vocab.map((v) =>
      `<button class="vocab-btn" data-add-id="${v.id}">${escapeHtml(v.token)} <span style="color:var(--muted)">(${v.id})</span></button>`
    ).join("");
    vocabBtns.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.sandboxIds.push(Number(btn.dataset.addId));
        renderSandboxPreview();
      });
    });
    renderSandboxPreview();
  }

  function renderSandboxPreview() {
    const preview = document.getElementById("sandbox-preview");
    const ctxLen = DATA.meta.config.context_length;
    if (state.sandboxIds.length === 0) {
      preview.innerHTML = `<span style="color:var(--muted)">（空序列，请点击词元添加）</span>`;
      document.getElementById("btn-sandbox-apply").disabled = true;
      return;
    }
    document.getElementById("btn-sandbox-apply").disabled = false;
    const cut = Math.max(0, state.sandboxIds.length - ctxLen);
    preview.innerHTML = state.sandboxIds.map((id, idx) => {
      const cls = idx < cut ? "dropped" : "kept";
      const posTxt = idx < cut ? "舍弃" : `pos=${idx - cut}`;
      return `<span class="mini-chip ${cls}">${escapeHtml(vocabMap[id])} (${id}) · ${posTxt}</span>`;
    }).join("");
  }

  function renderStepControls() {
    const stepBtns = document.getElementById("step-buttons");
    stepBtns.innerHTML = STEPS.map((st) => {
      let cls = "";
      if (!state.overview && state.step === st.id) {
        cls = st.theme === "pos" ? "pos-active" : (st.theme === "sum" ? "sum-active" : "active");
      }
      return `<button class="${cls}" data-step="${st.id}">${st.label}</button>`;
    }).join("");

    stepBtns.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        stopAuto();
        state.overview = false;
        state.step = Number(btn.dataset.step);
        renderAll();
      });
    });

    document.getElementById("btn-prev").disabled = state.overview || state.step <= 1;
    document.getElementById("btn-next").disabled = state.overview || state.step >= STEPS.length;
    document.getElementById("btn-overview").className = state.overview ? "sum-active" : "";
    document.getElementById("btn-precision").textContent = `精度: ${state.precision} 位`;
    document.getElementById("btn-heatmap").textContent = `热力图: ${state.heatmap ? "开" : "关"}`;
    document.getElementById("btn-heatmap").className = state.heatmap ? "active" : "";
    document.getElementById("btn-auto").textContent = state.autoTimer ? "暂停播放" : "自动播放";

    const banner = document.getElementById("step-banner");
    if (state.overview) {
      banner.className = "step-banner step-sum";
      banner.innerHTML = "<strong>全景总览模式：</strong>同时展示词元查表、位置查表、广播相加与 Dropout 全链路张量；点击任意位置卡片或表格行可局部聚焦。";
    } else {
      const cur = STEPS[state.step - 1];
      banner.className = `step-banner step-${cur.theme}`;
      banner.innerHTML = `<strong>${cur.label}：</strong>${cur.banner}`;
    }
  }

  function renderTokenStrip(sc) {
    const strip = document.getElementById("token-strip");
    const counts = {};
    sc.ids.forEach((id) => { counts[id] = (counts[id] || 0) + 1; });

    let html = "";
    if (sc.dropped_ids.length > 0) {
      sc.dropped_ids.forEach((id, idx) => {
        html += `
          <div class="token-card dropped-card" title="已被滑动窗口 [:, -5:] 裁剪移出">
            <div class="pos-tag"><span>全局 #${idx}</span><span>已移出窗口</span></div>
            <div class="tok-word">${escapeHtml(sc.dropped_tokens[idx])}</div>
            <div class="id-tag">ID = ${id}</div>
          </div>
        `;
      });
    }

    sc.ids.forEach((id, pos) => {
      const focused = pos === state.focusPos ? "focused" : "";
      const dupBadge = counts[id] > 1 ? `<span class="dup-pill">重复词</span>` : "";
      const origInfo = sc.window_start > 0 ? ` · 原#${sc.window_start + pos}` : "";
      html += `
        <div class="token-card ${focused}" data-pos="${pos}">
          <div class="pos-tag"><span>pos = ${pos}${origInfo}</span>${dupBadge}</div>
          <div class="tok-word">${escapeHtml(sc.tokens[pos])}</div>
          <div class="id-tag">ID = ${id} → tok_emb[${id}]</div>
        </div>
      `;
    });

    strip.innerHTML = html;
    strip.querySelectorAll(".token-card[data-pos]").forEach((el) => {
      el.addEventListener("click", () => {
        state.focusPos = Number(el.dataset.pos);
        renderAll();
      });
    });

    const hintEl = document.getElementById("window-hint");
    hintEl.textContent = sc.window_start > 0
      ? `原序列长度 ${sc.full_ids.length} → 窗口裁剪保留 ${sc.seq_len} 个词元（位置重新编号 0..${sc.seq_len - 1}）`
      : `当前上下文序列长度 T = ${sc.seq_len}（上限 context_length = ${DATA.meta.config.context_length}）`;
  }

  function renderWeightTables(sc) {
    const focusId = sc.ids[state.focusPos];
    const usedIds = new Set(sc.ids);
    const tokRows = DATA.weights.tok_emb.values;

    let tokHtml = `<table class="matrix"><thead><tr><th style="text-align:left">行 / 词元</th><th>d0</th><th>d1</th><th>d2</th><th>d3</th></tr></thead><tbody>`;
    tokRows.forEach((row, id) => {
      const isFocus = id === focusId && (state.overview || state.step >= 2);
      const isUsed = usedIds.has(id) && (state.overview || state.step >= 2);
      const cls = isFocus ? "focus-tok clickable-row" : (isUsed ? "used-tok clickable-row" : "");
      let tag = "";
      if (isFocus) {
        tag = `<span class="hit-tag hit-tok">← t${state.focusPos}</span>`;
      } else if (isUsed) {
        const hitPositions = sc.ids.map((x, p) => (x === id ? `t${p}` : null)).filter(Boolean).join(",");
        tag = `<span class="hit-tag used-tag">${hitPositions}</span>`;
      }
      tokHtml += `<tr class="${cls}" data-tok-id="${id}">
        <td class="row-label">[${id}] ${escapeHtml(vocabMap[id])}${tag}</td>
        ${row.map((v) => `<td style="${heatStyle(v)}">${fmt(v)}</td>`).join("")}
      </tr>`;
    });
    tokHtml += `</tbody></table>`;
    const tokWrap = document.getElementById("tok-weight-table");
    tokWrap.innerHTML = tokHtml;
    tokWrap.querySelectorAll("tr[data-tok-id]").forEach((tr) => {
      tr.addEventListener("click", () => {
        const id = Number(tr.dataset.tokId);
        const idx = sc.ids.indexOf(id);
        if (idx !== -1) {
          state.focusPos = idx;
          renderAll();
        }
      });
    });

    const posRows = DATA.weights.pos_emb.values;
    let posHtml = `<table class="matrix"><thead><tr><th style="text-align:left">位置行</th><th>d0</th><th>d1</th><th>d2</th><th>d3</th></tr></thead><tbody>`;
    posRows.forEach((row, p) => {
      const isFocus = p === state.focusPos && (state.overview || state.step >= 3);
      const isUsed = p < sc.seq_len && (state.overview || state.step >= 3);
      const cls = isFocus ? "focus-pos clickable-row" : (isUsed ? "used-pos clickable-row" : "");
      let tag = "";
      if (isFocus) {
        tag = `<span class="hit-tag hit-pos">← pos=${p}</span>`;
      } else if (isUsed) {
        tag = `<span class="hit-tag used-tag">已用</span>`;
      }
      posHtml += `<tr class="${cls}" data-pos-row="${p}">
        <td class="row-label">pos[${p}]${tag}</td>
        ${row.map((v) => `<td style="${heatStyle(v)}">${fmt(v)}</td>`).join("")}
      </tr>`;
    });
    posHtml += `</tbody></table>`;
    const posWrap = document.getElementById("pos-weight-table");
    posWrap.innerHTML = posHtml;
    posWrap.querySelectorAll("tr[data-pos-row]").forEach((tr) => {
      tr.addEventListener("click", () => {
        const p = Number(tr.dataset.posRow);
        if (p < sc.seq_len) {
          state.focusPos = p;
          renderAll();
        }
      });
    });
  }

  function renderTensorFlow(sc) {
    const T = sc.seq_len;
    const D = DATA.meta.config.emb_dim;
    document.getElementById("shape-tok").textContent = `[1, ${T}, ${D}]`;
    document.getElementById("shape-pos").textContent = `[${T}, ${D}] → 广播 [1, ${T}, ${D}]`;
    document.getElementById("shape-sum").textContent = `[1, ${T}, ${D}]`;

    const boxTok = document.getElementById("box-tok");
    const boxPos = document.getElementById("box-pos");
    const boxSum = document.getElementById("box-sum");

    boxTok.className = "tensor-box";
    boxPos.className = "tensor-box";
    boxSum.className = "tensor-box";

    if (!state.overview) {
      if (state.step === 1) {
        boxTok.classList.add("dimmed");
        boxPos.classList.add("dimmed");
        boxSum.classList.add("dimmed");
      } else if (state.step === 2) {
        boxTok.classList.add("highlighted-tok");
        boxPos.classList.add("dimmed");
        boxSum.classList.add("dimmed");
      } else if (state.step === 3) {
        boxPos.classList.add("highlighted-pos");
        boxSum.classList.add("dimmed");
      } else if (state.step >= 4) {
        boxSum.classList.add("highlighted-sum");
      }
    }

    function buildTensorTable(rows, rowLabelFn) {
      let html = `<table class="matrix"><thead><tr><th style="text-align:left">位置</th><th>d0</th><th>d1</th><th>d2</th><th>d3</th></tr></thead><tbody>`;
      rows.forEach((row, p) => {
        const cls = p === state.focusPos ? "focus-sum clickable-row" : "clickable-row";
        html += `<tr class="${cls}" data-tpos="${p}">
          <td class="row-label">${rowLabelFn(p)}</td>
          ${row.map((v) => `<td style="${heatStyle(v)}">${fmt(v)}</td>`).join("")}
        </tr>`;
      });
      html += `</tbody></table>`;
      return html;
    }

    document.getElementById("tensor-tok").innerHTML = buildTensorTable(
      sc.tok_embeds,
      (p) => `t${p} '${escapeHtml(sc.tokens[p])}'`
    );
    document.getElementById("tensor-pos").innerHTML = buildTensorTable(
      sc.pos_embeds,
      (p) => `pos=${p}`
    );
    document.getElementById("tensor-sum").innerHTML = buildTensorTable(
      sc.x_emb,
      (p) => `t${p} 融合`
    );

    ["tensor-tok", "tensor-pos", "tensor-sum"].forEach((id) => {
      document.getElementById(id).querySelectorAll("tr[data-tpos]").forEach((tr) => {
        tr.addEventListener("click", () => {
          state.focusPos = Number(tr.dataset.tpos);
          renderAll();
        });
      });
    });

    const dropBar = document.getElementById("dropout-bar");
    const dropActive = state.overview || state.step === 5;
    dropBar.style.opacity = dropActive ? "1" : "0.55";
    dropBar.innerHTML = `
      <div>
        <strong><code>x = self.drop_emb(x_emb)</code></strong>：
        形状保持 <code>[1, ${T}, ${D}]</code>，当前 <code>drop_rate = ${DATA.meta.config.drop_rate}</code> 且 <code>eval()</code> 模式 → <strong>数值与 <code>x_emb</code> 完全一致</strong>。
      </div>
      <span class="badge sum">送入 TransformerBlock[0]</span>
    `;
  }

  function renderFocusBreakdown(sc) {
    const p = state.focusPos;
    const tokId = sc.ids[p];
    const tokStr = sc.tokens[p];
    const tVec = sc.tok_embeds[p];
    const pVec = sc.pos_embeds[p];
    const xVec = sc.x_emb[p];

    document.getElementById("focus-subtitle").textContent =
      `当前聚焦：pos=${p}，词元 '${tokStr}' (ID=${tokId})`;

    const maxAbs = Math.max(
      2.5,
      ...tVec.map(Math.abs),
      ...pVec.map(Math.abs),
      ...xVec.map(Math.abs)
    );

    function makeBar(val, color) {
      const pct = Math.min(Math.abs(val) / maxAbs, 1) * 50;
      const left = val >= 0 ? 50 : 50 - pct;
      return `<div class="bar-track"><div class="bar-zero"></div><div class="bar-fill" style="left:${left.toFixed(2)}%;width:${pct.toFixed(2)}%;background:${color};"></div></div>`;
    }

    const html = [0, 1, 2, 3].map((d) => {
      const tv = tVec[d];
      const pv = pVec[d];
      const xv = xVec[d];
      return `
        <div class="dim-row">
          <div class="dim-name">d${d}</div>
          <div class="dim-eq">
            <span class="val-tok">${fmt(tv)}</span>
            + <span class="val-pos">${fmt(pv)}</span>
            = <span class="val-sum">${fmt(xv)}</span>
          </div>
          <div class="bars-stack">
            <div class="bar-line"><span class="bar-lbl">tok</span>${makeBar(tv, "var(--tok)")}</div>
            <div class="bar-line"><span class="bar-lbl">pos</span>${makeBar(pv, "var(--pos)")}</div>
            <div class="bar-line"><span class="bar-lbl">sum</span>${makeBar(xv, "var(--sum)")}</div>
          </div>
        </div>
      `;
    }).join("");

    document.getElementById("focus-breakdown").innerHTML = html;
  }

  function renderSourceCode(sc) {
    const activeLines = state.overview
      ? new Set([264, 265, 284, 286, 287, 289, 290])
      : new Set(STEPS[state.step - 1].lines);
    if (sc.window_start > 0) activeLines.add(323);

    const html = SOURCE_LINES.map((item) => {
      const cls = activeLines.has(item.ln) ? "code-line active-line" : "code-line";
      return `<span class="${cls}"><span class="code-ln">${String(item.ln).padStart(3, " ")}</span>${escapeHtml(item.text)}</span>`;
    }).join("\n");
    document.getElementById("source-code").innerHTML = html;
  }

  function renderProbePanel(sc) {
    const card = document.getElementById("probe-card");
    const pairs = findRepeatedPairs(sc);
    if (pairs.length === 0) {
      card.style.display = "none";
      return;
    }
    card.style.display = "block";
    if (state.probePairIdx >= pairs.length) state.probePairIdx = 0;
    const pair = pairs[state.probePairIdx];

    const tokA = sc.tok_embeds[pair.posA];
    const tokB = sc.tok_embeds[pair.posB];
    const posA = sc.pos_embeds[pair.posA];
    const posB = sc.pos_embeds[pair.posB];
    const sumA = sc.x_emb[pair.posA];
    const sumB = sc.x_emb[pair.posB];

    const tokDiff = l2Distance(tokA, tokB);
    const posDiff = l2Distance(posA, posB);
    const sumDiff = l2Distance(sumA, sumB);
    const sumCos = cosineSim(sumA, sumB);

    const pairBtns = pairs.length > 1
      ? `<div style="margin-bottom:10px;display:flex;gap:6px;flex-wrap:wrap;">` +
        pairs.map((pr, idx) =>
          `<button class="${idx === state.probePairIdx ? "active" : ""}" data-pair="${idx}">对比 '${escapeHtml(pr.token)}' (pos=${pr.posA} vs pos=${pr.posB})</button>`
        ).join("") + `</div>`
      : "";

    let logitsHtml = "";
    if (sc.logits && sc.predictions) {
      const logA = sc.logits[pair.posA];
      const logB = sc.logits[pair.posB];
      const predA = sc.predictions[pair.posA];
      const predB = sc.predictions[pair.posB];
      const logDiff = l2Distance(logA, logB);
      logitsHtml = `
        <tr>
          <td class="row-label">最终 <code>logits</code> (L2 差异 ${fmt(logDiff)})</td>
          <td style="text-align:left">${logA.map(fmt).join(", ")} → 预测 <strong>'${escapeHtml(predA.pred_token)}'</strong></td>
          <td style="text-align:left">${logB.map(fmt).join(", ")} → 预测 <strong>'${escapeHtml(predB.pred_token)}'</strong></td>
        </tr>
      `;
    }

    document.getElementById("probe-hint").textContent =
      `检测到重复词元 '${pair.token}' (ID=${pair.id}) 出现在 pos=${pair.posA} 与 pos=${pair.posB}`;

    document.getElementById("probe-content").innerHTML = `
      ${pairBtns}
      <div class="probe-metrics">
        <div class="metric-box"><div class="k">tok_embeds L2 差异</div><div class="v" style="color:var(--tok)">${fmt(tokDiff)} (完全相同)</div></div>
        <div class="metric-box"><div class="k">pos_embeds L2 差异</div><div class="v" style="color:var(--pos)">${fmt(posDiff)}</div></div>
        <div class="metric-box"><div class="k">融合后 x_emb L2 差异</div><div class="v" style="color:var(--sum)">${fmt(sumDiff)}</div></div>
        <div class="metric-box"><div class="k">融合后余弦相似度</div><div class="v">${fmt(sumCos)}</div></div>
      </div>
      <div class="table-wrap">
        <table class="matrix">
          <thead>
            <tr>
              <th style="text-align:left">阶段张量</th>
              <th style="text-align:left">位置 pos=${pair.posA} ('${escapeHtml(pair.token)}')</th>
              <th style="text-align:left">位置 pos=${pair.posB} ('${escapeHtml(pair.token)}')</th>
            </tr>
          </thead>
          <tbody>
            <tr class="used-tok">
              <td class="row-label"><code>tok_embeds</code></td>
              <td style="text-align:left">[${tokA.map(fmt).join(", ")}]</td>
              <td style="text-align:left">[${tokB.map(fmt).join(", ")}]</td>
            </tr>
            <tr class="used-pos">
              <td class="row-label"><code>pos_embeds</code></td>
              <td style="text-align:left">[${posA.map(fmt).join(", ")}]</td>
              <td style="text-align:left">[${posB.map(fmt).join(", ")}]</td>
            </tr>
            <tr>
              <td class="row-label"><code>x_emb = tok + pos</code></td>
              <td style="text-align:left"><strong>[${sumA.map(fmt).join(", ")}]</strong></td>
              <td style="text-align:left"><strong>[${sumB.map(fmt).join(", ")}]</strong></td>
            </tr>
            ${logitsHtml}
          </tbody>
        </table>
      </div>
    `;

    document.getElementById("probe-content").querySelectorAll("button[data-pair]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.probePairIdx = Number(btn.dataset.pair);
        renderProbePanel(sc);
      });
    });
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function stopAuto() {
    if (state.autoTimer) {
      clearInterval(state.autoTimer);
      state.autoTimer = null;
    }
  }

  function renderAll() {
    const sc = activeScenario();
    if (state.focusPos >= sc.seq_len) state.focusPos = sc.seq_len - 1;
    if (state.focusPos < 0) state.focusPos = 0;

    renderHeaderBadges();
    renderScenarioControls();
    renderStepControls();
    renderTokenStrip(sc);
    renderWeightTables(sc);
    renderTensorFlow(sc);
    renderFocusBreakdown(sc);
    renderSourceCode(sc);
    renderProbePanel(sc);
  }

  document.getElementById("btn-sandbox-pop").addEventListener("click", () => {
    state.sandboxIds.pop();
    renderSandboxPreview();
  });
  document.getElementById("btn-sandbox-clear").addEventListener("click", () => {
    state.sandboxIds = [];
    renderSandboxPreview();
  });
  document.getElementById("btn-sandbox-load").addEventListener("click", () => {
    const sc = activeScenario();
    state.sandboxIds = sc.full_ids.slice();
    renderSandboxPreview();
  });
  document.getElementById("btn-sandbox-apply").addEventListener("click", () => {
    if (state.sandboxIds.length === 0) return;
    state.customScenario = buildCustomScenario(state.sandboxIds);
    state.customMode = true;
    state.focusPos = 0;
    state.probePairIdx = 0;
    renderAll();
  });

  document.getElementById("btn-prev").addEventListener("click", () => {
    stopAuto();
    state.overview = false;
    state.step = Math.max(1, state.step - 1);
    renderAll();
  });
  document.getElementById("btn-next").addEventListener("click", () => {
    stopAuto();
    state.overview = false;
    state.step = Math.min(STEPS.length, state.step + 1);
    renderAll();
  });
  document.getElementById("btn-overview").addEventListener("click", () => {
    stopAuto();
    state.overview = !state.overview;
    renderAll();
  });
  document.getElementById("btn-precision").addEventListener("click", () => {
    state.precision = state.precision === 4 ? 8 : 4;
    renderAll();
  });
  document.getElementById("btn-heatmap").addEventListener("click", () => {
    state.heatmap = !state.heatmap;
    renderAll();
  });
  document.getElementById("btn-auto").addEventListener("click", () => {
    if (state.autoTimer) {
      stopAuto();
      renderStepControls();
      return;
    }
    state.overview = false;
    state.step = 1;
    renderAll();
    state.autoTimer = setInterval(() => {
      if (state.step >= STEPS.length) {
        stopAuto();
        renderStepControls();
        return;
      }
      state.step += 1;
      renderAll();
    }, 1700);
    renderStepControls();
  });

  renderAll();
})();
</script>
</body>
</html>
"""


def build_html(payload, out_path):
    """将采集数据安全嵌入 HTML 模板并写入目标文件。"""
    json_str = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__EMBEDDED_DATA__", json_str)
    out_path.write_text(html, encoding="utf-8")
    return out_path


def main():
    payload = collect_demo_payload()
    out_path = SCRIPT_DIR / "embeddings_demo.html"
    build_html(payload, out_path)
    print(f"[OK] 已生成交互式演示文件: {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
