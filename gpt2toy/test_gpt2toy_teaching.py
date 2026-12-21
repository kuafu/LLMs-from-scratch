import contextlib
import copy
import io
import json
import os
import tempfile
import unittest

import torch

from gpt2toy import GPTModel
from gpt2toy_data import SimpleTokenizerV2
from gpt2toy_diagnostics import (
    analyze_and_print_cross_step_insights,
    collect_same_token_example,
)
from run_gpt2toy import (
    REPEATED_CONTEXT,
    SEED,
    TOY_CONFIG,
    TOY_VOCAB,
    main,
    run,
)


def make_default_model_and_tokenizer(seed=SEED):
    """建立与教学入口一致的 eval 模型和微型分词器，便于独立数值验算。"""
    torch.manual_seed(seed)
    model = GPTModel(TOY_CONFIG).eval()
    return model, SimpleTokenizerV2(TOY_VOCAB)


def embedded_trace(html):
    """从 HTML 面板读取内嵌的剖析数据，检查导出过程是否保留真实模型信息。"""
    marker = "const TRACE = "
    start = html.index(marker) + len(marker)
    end = html.index(";\n", start)
    return json.loads(html[start:end])


class GPTToyTeachingTests(unittest.TestCase):
    """验证教学入口、独立重复词探针、比较结论及 Markdown/HTML 导出。"""

    def test_default_run_exports_exact_console_and_independent_repeat_example(self):
        """完整运行应生成正确容量的模型、独立探针和与终端一致的日志。"""
        with tempfile.TemporaryDirectory() as output_dir:
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                payload = run(output_dir)

            console = stdout.getvalue()
            with open(os.path.join(output_dir, "gpt2toy.txt"), encoding="utf-8") as stream:
                saved_console = stream.read()
            self.assertEqual(console, saved_console)

            md_path = os.path.join(output_dir, "gpt2toy_dissection.md")
            html_path = os.path.join(output_dir, "gpt2toy_inspector.html")
            self.assertTrue(os.path.isfile(md_path))
            self.assertTrue(os.path.isfile(html_path))
            with open(md_path, encoding="utf-8") as stream:
                markdown = stream.read()
            with open(html_path, encoding="utf-8") as stream:
                html = stream.read()
            html_payload = embedded_trace(html)

        self.assertEqual(payload["config"]["context_length"], 5)
        self.assertEqual(payload["param_stats"]["total_p"], 308)
        self.assertEqual(len(payload["weights"]["pos_emb_weight"]), 5)
        self.assertEqual(len(payload["weights"]["pos_emb_weight"][0]), 4)
        self.assertEqual(len(payload["weights"]["blocks"][0]["causal_mask"]), 5)
        self.assertEqual(len(payload["weights"]["blocks"][0]["causal_mask"][0]), 5)

        steps = payload["steps"]
        self.assertEqual([len(step["input_ids"]) for step in steps], [4, 5])
        self.assertEqual([step["full_seq_len"] for step in steps], [4, 5])
        self.assertTrue(all(step["training"] is False for step in steps))
        self.assertEqual(len(payload["final_ids"]), 6)
        self.assertEqual(steps[1]["input_ids"][-1], TOY_VOCAB["<|endoftext|>"])
        self.assertEqual(steps[1]["input_tokens"][-1], "<|endoftext|>")

        repeat = payload["comparisons"]["same_token_diff_pos"]
        self.assertTrue(repeat["available"], repeat.get("reason"))
        self.assertEqual(repeat["input_text"], REPEATED_CONTEXT)
        self.assertEqual(repeat["input_ids"], [2, 3, 4, 5, 4])
        self.assertEqual((repeat["pos_a"], repeat["pos_b"]), (2, 4))
        self.assertEqual((repeat["token_id"], repeat["token_str"]), (4, "I"))
        self.assertEqual(repeat["token_labels"][2], "t2[ID=4:'I']")
        self.assertEqual(repeat["token_labels"][4], "t4[ID=4:'I']")

        decoded = SimpleTokenizerV2(TOY_VOCAB).decode(payload["final_ids"])
        self.assertEqual(payload["final_text"], decoded)
        for generated in (step["prediction"]["next_token_str"] for step in steps):
            self.assertIn(generated, console)
            self.assertIn(generated, markdown)
        self.assertIn(payload["final_text"], console)
        normalized_markdown = markdown.replace("\\|", "|")
        self.assertIn(payload["final_text"], normalized_markdown)
        self.assertEqual(html_payload["final_text"], payload["final_text"])
        self.assertEqual(
            [step["prediction"]["next_token_str"] for step in html_payload["steps"]],
            [step["prediction"]["next_token_str"] for step in steps],
        )
        self.assertIn("t2[ID=4", markdown)
        self.assertIn("t4[ID=4", html_payload["comparisons"]["same_token_diff_pos"]["token_labels"][4])

    def test_fixed_repeat_snapshot_matches_a_direct_quiet_forward_and_argmax_labels(self):
        """固定重复词快照及 Argmax 预测必须来自该输入的真实前向计算。"""
        model, tokenizer = make_default_model_and_tokenizer()
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            example = collect_same_token_example(model, tokenizer, REPEATED_CONTEXT)
        self.assertEqual(stdout.getvalue(), "")
        self.assertTrue(example["available"], example.get("reason"))

        ids = torch.tensor([example["input_ids"]], dtype=torch.long)
        with torch.no_grad():
            direct_logits = model(ids)[0]
        recorded_logits = torch.tensor(example["trace"]["output_stage"]["logits_all"])
        torch.testing.assert_close(recorded_logits, direct_logits)

        self.assertEqual(example["trace"]["training"], False)
        self.assertTrue(example["token_embeddings_equal"])
        self.assertFalse(example["position_embeddings_equal"])
        self.assertFalse(example["logits_equal"])
        for field, position in (("prediction_a", example["pos_a"]), ("prediction_b", example["pos_b"])):
            token_id = int(direct_logits[position].argmax().item())
            self.assertEqual(example[field]["id"], token_id)
            self.assertEqual(example[field]["token"], tokenizer.int_to_str[token_id])

    def test_comparison_reports_verified_different_and_not_comparable_truthfully(self):
        """数值超差、训练模式或窗口移位时，不得误报 KV Cache 前缀验证成功。"""
        with tempfile.TemporaryDirectory() as output_dir, contextlib.redirect_stdout(io.StringIO()):
            payload = main(output_dir)
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            verified = analyze_and_print_cross_step_insights(payload["steps"])
        self.assertEqual(verified["invariance"]["status"], "verified")
        self.assertTrue(verified["invariance_checks"])
        self.assertTrue(all(check["passed"] for check in verified["invariance_checks"]))
        self.assertEqual(verified["same_token_diff_pos"]["available"], False)

        changed_steps = copy.deepcopy(payload["steps"])
        changed_steps[1]["output_stage"]["logits_all"][0][0] += 1.0
        with contextlib.redirect_stdout(io.StringIO()):
            changed = analyze_and_print_cross_step_insights(changed_steps)
        self.assertEqual(changed["invariance"]["status"], "different")
        self.assertTrue(any(not check["passed"] for check in changed["invariance_checks"]))

        training_steps = copy.deepcopy(payload["steps"])
        training_steps[1]["training"] = True
        with contextlib.redirect_stdout(io.StringIO()):
            training_mismatch = analyze_and_print_cross_step_insights(training_steps)
        self.assertEqual(training_mismatch["invariance"]["status"], "not_comparable")

        cropped_context = "Hello, I am Hello, I am"
        with tempfile.TemporaryDirectory() as output_dir, contextlib.redirect_stdout(io.StringIO()):
            cropped_payload = main(output_dir, start_context=cropped_context)
        with contextlib.redirect_stdout(io.StringIO()):
            cropped = analyze_and_print_cross_step_insights(cropped_payload["steps"])
        self.assertEqual(cropped["invariance"]["status"], "not_comparable")
        self.assertNotEqual(cropped["invariance"]["reason"], "")

    def test_alternate_configuration_drives_report_dimensions_and_parameter_labels(self):
        """替换模型规格后，报告尺寸、参数量与内嵌数据应随实际配置变化。"""
        vocab = {**TOY_VOCAB, "extra": 6}
        config = {**TOY_CONFIG, "vocab_size": 7, "context_length": 6, "emb_dim": 6, "n_heads": 3}
        with tempfile.TemporaryDirectory() as output_dir:
            with contextlib.redirect_stdout(io.StringIO()):
                payload = main(output_dir, config=config, vocab=vocab)

            with open(os.path.join(output_dir, "gpt2toy_dissection.md"), encoding="utf-8") as stream:
                markdown = stream.read()
            with open(os.path.join(output_dir, "gpt2toy_inspector.html"), encoding="utf-8") as stream:
                html = stream.read()

        self.assertEqual(payload["config"]["context_length"], 6)
        self.assertEqual(payload["config"]["emb_dim"], 6)
        self.assertEqual(payload["config"]["n_heads"], 3)
        self.assertEqual(payload["config"]["head_dim"], 2)
        self.assertEqual(payload["config"]["ffn_hidden_dim"], 24)
        self.assertEqual(payload["param_stats"]["total_p"], 624)
        self.assertEqual(len(payload["weights"]["pos_emb_weight"]), 6)
        self.assertEqual(len(payload["weights"]["pos_emb_weight"][0]), 6)
        self.assertEqual(len(payload["weights"]["blocks"][0]["causal_mask"]), 6)
        self.assertEqual(len(payload["weights"]["tok_emb_weight"]), 7)
        self.assertIn("Dim 5", markdown)
        self.assertIn("Head 2", markdown)
        self.assertIn("624", markdown)
        self.assertIn("624", html)
        self.assertIn("24", markdown)
        self.assertNotIn("**312**", markdown)
        html_payload = embedded_trace(html)
        self.assertEqual(html_payload["config"]["context_length"], 6)
        self.assertEqual(html_payload["config"]["emb_dim"], 6)
        self.assertEqual(html_payload["config"]["n_heads"], 3)
        self.assertEqual(html_payload["param_stats"]["total_p"], 624)
        self.assertEqual(len(html_payload["weights"]["pos_emb_weight"]), 6)
        self.assertEqual(len(html_payload["weights"]["pos_emb_weight"][0]), 6)

    def test_invalid_repeat_positions_and_nonmatching_tokens_raise(self):
        """同词异位探针拒绝越界、负索引和两个 Token ID 不同的位置。"""
        model, tokenizer = make_default_model_and_tokenizer()
        with self.assertRaises(ValueError):
            collect_same_token_example(model, tokenizer, "Hello I", positions=(2, 4))
        with self.assertRaises(ValueError):
            collect_same_token_example(model, tokenizer, REPEATED_CONTEXT, positions=(2, 3))
        with self.assertRaises(ValueError):
            collect_same_token_example(model, tokenizer, REPEATED_CONTEXT, positions=(-1, 4))

    def test_structured_json_trace_schema_and_values(self):
        """run() 应导出结构化 gpt2toy_trace.json，包含张量信封、手算抽验与增量前缀标记。"""
        with tempfile.TemporaryDirectory() as output_dir, contextlib.redirect_stdout(io.StringIO()):
            payload = run(output_dir)
            json_path = os.path.join(output_dir, "gpt2toy_trace.json")
            self.assertTrue(os.path.isfile(json_path))
            with open(json_path, encoding="utf-8") as stream:
                trace_json = json.load(stream)

        self.assertEqual(trace_json["schema_version"], "1.0")
        self.assertEqual(trace_json["meta"]["seed"], SEED)
        self.assertEqual(trace_json["meta"]["mode"], "eval")
        self.assertEqual(trace_json["meta"]["run_summary"]["final_text"], payload["final_text"])
        self.assertEqual(trace_json["meta"]["run_summary"]["total_params"], 308)

        tok_w = trace_json["weights"]["tok_emb.weight"]
        self.assertEqual(tok_w["shape"], [6, 4])
        self.assertEqual(tok_w["axes"], ["vocab_id", "emb_dim"])
        self.assertEqual(len(tok_w["values"]), 6)
        self.assertIn("min", tok_w["stats"])

        steps = trace_json["steps"]
        self.assertEqual(len(steps), 2)
        self.assertEqual(steps[0]["input"]["reusable_prefix_len"], 0)
        self.assertEqual(steps[1]["input"]["reusable_prefix_len"], 4)
        self.assertEqual(steps[1]["input"]["new_positions"], [4])
        embed_stage = steps[0]["stages"][0]
        self.assertEqual(embed_stage["id"], "embed")
        self.assertIn("expression", embed_stage["worked_example"])
        self.assertTrue(trace_json["insights"]["causal_invariance"]["all_passed"])
        self.assertTrue(trace_json["insights"]["same_token_different_pos"]["available"])

    def test_markdown_human_readable_layout_and_diff_first_step2(self):
        """Markdown 报告应包含单 Token 导读、手算抽验、进度条、增量 Step 2 与文末权重附录。"""
        with tempfile.TemporaryDirectory() as output_dir, contextlib.redirect_stdout(io.StringIO()):
            run(output_dir)
            with open(os.path.join(output_dir, "gpt2toy_dissection.md"), encoding="utf-8") as stream:
                markdown = stream.read()

        self.assertIn("## 2. 主线导读：追踪单个 Token 的一生", markdown)
        self.assertIn("手算抽验", markdown)
        self.assertIn("█", markdown)
        self.assertIn("| · |", markdown)
        self.assertIn("增量焦点（Diff-First 视图）", markdown)
        self.assertIn("展开完整 T=5 位置矩阵（含与前步一致的前缀 t0..t3）", markdown)
        self.assertNotIn("-0.0000", markdown)
        self.assertNotIn("logits_equal=false，两个位置的 Logits 不同", markdown)

        step2_idx = markdown.index("## 4. 自回归 Step 2")
        comp_idx = markdown.index("## 5. 关键机制实证")
        app_idx = markdown.index("## 附录 A：全模块初始权重矩阵速查表")
        self.assertLess(step2_idx, comp_idx)
        self.assertLess(comp_idx, app_idx)

    def test_console_verbosity_modes(self):
        """终端输出应支持 summary / standard / debug 三档，并拒绝非法值。"""
        outputs = {}
        for mode in ("summary", "standard", "debug"):
            with tempfile.TemporaryDirectory() as output_dir:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    payload = run(output_dir, verbosity=mode)
                outputs[mode] = buf.getvalue()
                self.assertIn(payload["final_text"], outputs[mode])
                self.assertIn(payload["steps"][0]["prediction"]["next_token_str"], outputs[mode])

        self.assertNotIn("[Block 0 逐行", outputs["standard"])
        reference_title = "[推理参数与固定数据 (Initialized Weights)]"
        for mode in ("standard", "debug"):
            self.assertEqual(outputs[mode].count(reference_title), 1)
            self.assertLess(outputs[mode].index(reference_title), outputs[mode].index("[IN: 输入准备阶段]"))
        reference = outputs["standard"].split(reference_title)[1].split("[IN: 输入准备阶段]")[0]
        for label in ("tok_emb.weight", "pos_emb.weight", "att.W_query.weight",
                      "att.W_key.weight", "att.W_value.weight", "att.out_proj.bias",
                      "Query Pos=0: [0, 1, 1, 1, 1]", "norm1.scale", "norm2.shift",
                      "ff.layers[0].weight", "ff.layers[2].bias", "final_norm.scale",
                      "out_head.weight", "ε=1.000e-05", "sqrt(2) ≈ 1.414"):
            self.assertIn(label, reference)
        self.assertNotIn(reference_title, outputs["summary"])
        self.assertIn("KV Cache 可复用", outputs["standard"])
        summary, trace = outputs["standard"].split("┌── 调用〈GPTModel.forward〉", 1)
        self.assertIn("25.942%", summary)
        self.assertIn("27.497%", summary)
        self.assertIn("各模块参数量组织分布", summary)
        self.assertIn("逐词映射明细", summary)
        self.assertIn("┌── 调用〈MultiHeadAttention.forward〉", trace)
        self.assertIn("多头空间拆分", trace)
        self.assertIn("新增位置的词表 Softmax 概率分布", trace)
        self.assertIn("20.714%", trace)
        self.assertEqual(outputs["standard"].count("本步重算全部 5 个位置"), 1)
        self.assertIn("15/15 项，最大绝对差值 0.000", outputs["standard"])
        self.assertIn("QKᵀ → 因果遮罩 → 缩放 → Softmax", outputs["standard"])
        self.assertNotIn("完全一致，因果不变", outputs["standard"])
        self.assertNotIn("调用〈", outputs["summary"])

        for mode in ("standard", "debug"):
            text = outputs[mode]
            self.assertNotIn(">>>", text)
            self.assertNotIn("<<<", text)
            steps = text.split("┌── 调用〈GPTModel.forward〉")[1:]
            self.assertEqual(len(steps), 2)
            for step in steps:
                forward, decision = step.split("└── 返回〈GPTModel.forward〉")
                self.assertIn("[4. 自回归生成决策分析", decision)
                for name, title in (("nn.Linear[升维]", "1. 升维投影"),
                                    ("GELU", "2. 非线性激活"),
                                    ("nn.Linear[降维]", "3. 降维投影")):
                    body = forward.split(f"┌── 调用〈{name}.forward〉")[1].split(f"└── 返回〈{name}.forward〉")[0]
                    self.assertIn(title, body)
                    self.assertIn("[ID=", body)

        self.assertIn("[Block 0 逐行 01]", outputs["debug"])
        self.assertIn("Initialized Weights", outputs["debug"])
        self.assertLess(outputs["debug"].index("(3b) 因果遮罩"),
                        outputs["debug"].index("(3c) 缩放得分"))
        self.assertLess(outputs["debug"].index("(3d) Softmax"),
                        outputs["debug"].index("辅助对照：无遮罩缩放"))

        self.assertLess(len(outputs["summary"]), len(outputs["standard"]))
        self.assertLess(len(outputs["standard"]), len(outputs["debug"]))

        with tempfile.TemporaryDirectory() as output_dir:
            with self.assertRaises(ValueError):
                run(output_dir, verbosity="verbose")


if __name__ == "__main__":
    unittest.main()
