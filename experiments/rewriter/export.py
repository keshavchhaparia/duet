"""Export a trained student to the ONNX layout models/fast_t5.py runs (the rcd1 layout), fp32 and int8.

    uv run python experiments/rewriter/export.py <run_name> [--out models/rewriter-duet-v1]

Why this layout: fast_t5.SpecT5 already gives exact greedy output with span-copy speculative
decoding and an fp32 "headless" vocab projection, which is how rcd1 fits ~50 ms on 2 CPU
threads. Reusing it means the new student and rcd1 are timed with the same decoder loop.

Files written (fp32 in <out>/fp32/, int8 in <out>/):
  encoder_model.onnx            (input_ids, attention_mask) -> last_hidden_state
  decoder_model.onnx            (encoder_attention_mask, input_ids, encoder_hidden_states)
                                -> hidden, present.{i}.{decoder,encoder}.{key,value}
  decoder_with_past_model.onnx  (encoder_attention_mask, input_ids, past_key_values.*) -> hidden, present.{i}.decoder.*
  lm_head.npy                   (d_model, vocab) fp32; vocab_map.json; tokenizer.json

The decoder is written out here in plain torch (from the HF weights) instead of tracing HF's
cache classes, which change between transformers versions. check() compares it to HF generate.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoTokenizer, T5ForConditionalGeneration

from common import DATA, MODEL_DIR

NEG = -1e9


def rms(ln, x):
    return ln.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + ln.variance_epsilon))


def ffn(ff, x, cfg):
    x = rms(ff.layer_norm, x)
    d = ff.DenseReluDense
    h = F.gelu(d.wi_0(x), approximate="tanh") * d.wi_1(x) if cfg.is_gated_act else F.relu(d.wi(x))
    return d.wo(h)


def heads(x, n, dk):  # (b, s, n*dk) -> (b, n, s, dk)
    return x.view(x.shape[0], -1, n, dk).transpose(1, 2)


class Decoder(nn.Module):
    """T5 decoder stack with explicit KV tensors; returns the hidden state fed to the lm_head."""

    def __init__(self, model: T5ForConditionalGeneration, with_past: bool):
        super().__init__()
        self.m, self.cfg, self.with_past = model, model.config, with_past
        self.n, self.dk = model.config.num_heads, model.config.d_kv
        self.scale = model.config.d_model ** -0.5 if model.config.tie_word_embeddings else 1.0

    def bias(self, q_len, past_len):
        cfg = self.cfg
        ctx = torch.arange(q_len)[:, None] + past_len
        mem = torch.arange(q_len + past_len)[None, :]
        rp = -torch.clamp(mem - ctx, max=0)  # unidirectional buckets
        exact = cfg.relative_attention_num_buckets // 2
        large = exact + (torch.log(rp.float().clamp(min=1) / exact) / math.log(cfg.relative_attention_max_distance / exact)
                         * (cfg.relative_attention_num_buckets - exact)).long()
        large = torch.clamp(large, max=cfg.relative_attention_num_buckets - 1)
        bucket = torch.where(rp < exact, rp, large)
        rab = self.m.decoder.block[0].layer[0].SelfAttention.relative_attention_bias
        b = rab(bucket).permute(2, 0, 1).unsqueeze(0)  # (1, n, q, k)
        return b + torch.where(mem > ctx, NEG, 0.0)  # causal within the new tokens too (speculative drafts)

    def forward(self, enc_mask, input_ids, *rest):
        n, dk = self.n, self.dk
        x = self.m.decoder.embed_tokens(input_ids)
        cross_bias = ((1.0 - enc_mask[:, None, None, :].float()) * NEG)
        if self.with_past:
            past = rest
            past_len = past[0].shape[2]
        else:
            enc_h = rest[0]
            past_len = 0
        sb = self.bias(input_ids.shape[1], past_len)
        presents = []
        for i, blk in enumerate(self.m.decoder.block):
            sa, ca = blk.layer[0].SelfAttention, blk.layer[1].EncDecAttention
            h = rms(blk.layer[0].layer_norm, x)
            q, k, v = heads(sa.q(h), n, dk), heads(sa.k(h), n, dk), heads(sa.v(h), n, dk)
            if self.with_past:
                k, v = torch.cat([past[4 * i], k], 2), torch.cat([past[4 * i + 1], v], 2)
            a = torch.softmax((q @ k.transpose(-1, -2) + sb).float(), -1) @ v
            x = x + sa.o(a.transpose(1, 2).reshape(x.shape[0], -1, n * dk))
            h = rms(blk.layer[1].layer_norm, x)
            if self.with_past:
                ek, ev = past[4 * i + 2], past[4 * i + 3]
            else:
                ek, ev = heads(ca.k(enc_h), n, dk), heads(ca.v(enc_h), n, dk)
            q = heads(ca.q(h), n, dk)
            a = torch.softmax((q @ ek.transpose(-1, -2) + cross_bias).float(), -1) @ ev
            x = x + ca.o(a.transpose(1, 2).reshape(x.shape[0], -1, n * dk))
            x = x + ffn(blk.layer[2], x, self.cfg)
            presents += [k, v] if self.with_past else [k, v, ek, ev]
        x = rms(self.m.decoder.final_layer_norm, x) * self.scale
        return (x, *presents)


class Encoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.enc = model.encoder

    def forward(self, input_ids, attention_mask):
        return self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state


def export(run_dir: Path, out: Path):
    model = T5ForConditionalGeneration.from_pretrained(run_dir).eval()
    L = model.config.num_decoder_layers
    fp32 = out / "fp32"
    fp32.mkdir(parents=True, exist_ok=True)
    ids = torch.tensor([[13, 8, 25, 7, 1]])
    am = torch.ones_like(ids)
    kw = dict(opset_version=17, dynamo=False, do_constant_folding=True)
    b, s, t, p = "batch_size", "encoder_sequence_length", "decoder_sequence_length", "past_decoder_sequence_length"
    with torch.no_grad():
        torch.onnx.export(Encoder(model), (ids, am), fp32 / "encoder_model.onnx", input_names=["input_ids", "attention_mask"],
                          output_names=["last_hidden_state"],
                          dynamic_axes={"input_ids": {0: b, 1: s}, "attention_mask": {0: b, 1: s},
                                        "last_hidden_state": {0: b, 1: s}}, **kw)
        enc_h = model.encoder(input_ids=ids, attention_mask=am).last_hidden_state
        dec_ids = torch.tensor([[0, 5]])
        names = [f"present.{i}.{part}.{kv}" for i in range(L) for part in ("decoder", "encoder") for kv in ("key", "value")]
        axes = {"encoder_attention_mask": {0: b, 1: s}, "input_ids": {0: b, 1: t}, "encoder_hidden_states": {0: b, 1: s},
                "hidden": {0: b, 1: t}}
        axes |= {n: {0: b, 2: (s if ".encoder." in n else t)} for n in names}
        torch.onnx.export(Decoder(model, False), (am, dec_ids, enc_h), fp32 / "decoder_model.onnx",
                          input_names=["encoder_attention_mask", "input_ids", "encoder_hidden_states"],
                          output_names=["hidden", *names], dynamic_axes=axes, **kw)
        outs = Decoder(model, False)(am, dec_ids, enc_h)
        past_names = [n.replace("present", "past_key_values") for n in names]
        dec_names = [n for n in names if ".decoder." in n]
        axes = {"encoder_attention_mask": {0: b, 1: s}, "input_ids": {0: b, 1: t}, "hidden": {0: b, 1: t}}
        axes |= {n: {0: b, 2: (s if ".encoder." in n else p)} for n in past_names}
        axes |= {n: {0: b, 2: "total_sequence_length"} for n in dec_names}
        torch.onnx.export(Decoder(model, True), (am, torch.tensor([[7, 9]]), *outs[1:]), fp32 / "decoder_with_past_model.onnx",
                          input_names=["encoder_attention_mask", "input_ids", *past_names],
                          output_names=["hidden", *dec_names], dynamic_axes=axes, **kw)
    W = model.lm_head.weight.detach().numpy().T.astype(np.float32)  # (d_model, vocab)
    tok = AutoTokenizer.from_pretrained(run_dir)
    for d in (fp32, out):
        np.save(d / "lm_head.npy", np.ascontiguousarray(W))
        tok.backend_tokenizer.save(str(d / "tokenizer.json"))
        shutil.copy(run_dir / "vocab_map.json", d / "vocab_map.json")
        shutil.copy(run_dir / "config.json", d / "config.json")
    quantize(fp32, out)
    for meta in ("selected.json", "rewriter.json"):
        if (run_dir / meta).exists():
            shutil.copy(run_dir / meta, out / meta)


def quantize(src: Path, dst: Path):
    """Dynamic int8 weights for the encoder/decoders; the vocab head stays fp32 (rcd1's lesson:
    an int8 lm_head cost most of the quality). Per-channel scales: on 150 dev conversations they
    kept 109/150 outputs identical to fp32, against 90/150 per-tensor."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    for f in ("encoder_model.onnx", "decoder_model.onnx", "decoder_with_past_model.onnx"):
        quantize_dynamic(str(src / f), str(dst / f), weight_type=QuantType.QInt8, per_channel=True)


def check(run_dir: Path, out: Path, n=40):
    """Greedy output of the ONNX files (via fast_t5.SpecT5) vs HF generate on dev conversations."""
    from fast_t5 import SpecT5
    from train import load_pairs
    from common import MAX_TGT_TOKENS, student_input
    model = T5ForConditionalGeneration.from_pretrained(run_dir).eval()
    tok = AutoTokenizer.from_pretrained(run_dir)
    _, dev = load_pairs()
    res = {}
    for name, d in (("fp32", out / "fp32"), ("int8", out)):
        rw = SpecT5(str(d), 2, str(d / "vocab_map.json"))
        same = 0
        for r in dev[:n]:
            src = student_input(r["messages"])
            ids = torch.tensor([tok(src).input_ids[-384:]])
            with torch.no_grad():
                ref = tok.decode(model.generate(input_ids=ids, max_new_tokens=MAX_TGT_TOKENS, num_beams=1, do_sample=False)[0],
                                 skip_special_tokens=True)
            same += rw.run(src, MAX_TGT_TOKENS)[0].strip() == ref.strip()
        res[name] = f"{same}/{n} identical to HF greedy"
    print(res)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default=str(MODEL_DIR))
    a = ap.parse_args()
    run_dir = DATA / "runs" / a.run / "best"
    export(run_dir, Path(a.out))
    check(run_dir, Path(a.out))
