# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Crea un 'Qwen3' finto minuscolo (pesi casuali) + tokenizer BPE byte-level con il chat template di Qwen3.
Serve solo per le prove a secco su CPU degli script (nessun download possibile qui)."""
import json, sys, glob, random
from pathlib import Path
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
import torch

out = Path(sys.argv[1]) / "Qwen3-finto"
out.mkdir(parents=True, exist_ok=True)
testi = []
for f in glob.glob(str(Path(__file__).resolve().parents[1] / "experiments" / "**" / "*.py"), recursive=True):
    testi += open(f, encoding="utf-8").read().splitlines()
testi += ["àèéìòù ÀÈ «» ’ — ° € 0123456789"] * 5
SPEC = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
tk = Tokenizer(models.BPE())
tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tk.decoder = decoders.ByteLevel()
tr = trainers.BpeTrainer(vocab_size=3000, special_tokens=SPEC, initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
tk.train_from_iterator(testi, tr)
TEMPLATE = (
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}"
    "{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}{%- endif %}"
    "{%- endif %}")
tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                              additional_special_tokens=["<|im_start|>", "<think>", "</think>"])
tok.chat_template = TEMPLATE
tok.save_pretrained(out)
cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=4096,
                  eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"), pad_token_id=tok.pad_token_id,
                  bos_token_id=None, tie_word_embeddings=True, torch_dtype="bfloat16")
torch.manual_seed(0)
m = Qwen3ForCausalLM(cfg).to(torch.bfloat16)
m.save_pretrained(out)
print("ok", out, len(tok), sum(p.numel() for p in m.parameters()))
