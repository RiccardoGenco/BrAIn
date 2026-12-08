# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
# brAIn v0 - corteccia: Qwen3.5-2B con occhio integrato (testo + immagini). BRAIN_FINTO=1 per provare senza modello.
import os, threading, gc

MODELLO = os.environ.get("BRAIN_MODELLO", r"models/Qwen3.5-2B")


def _processore_senza_torchvision():
    from transformers import AutoTokenizer
    from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
    from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor

    class P(Qwen3VLProcessor):
        def check_argument_for_proper_class(self, nome, arg):
            if nome == "video_processor" and arg is None:
                return
            return super().check_argument_for_proper_class(nome, arg)

    tpl = open(os.path.join(MODELLO, "chat_template.jinja"), encoding="utf-8").read()
    return P(image_processor=Qwen2VLImageProcessorPil.from_pretrained(MODELLO),
             tokenizer=AutoTokenizer.from_pretrained(MODELLO), video_processor=None, chat_template=tpl)


class Corteccia:
    def __init__(self):
        self.finto = os.environ.get("BRAIN_FINTO") == "1"
        self.m = self.proc = None
        self.lock = threading.Lock()
        self.errore = None

    @property
    def sveglia(self):
        return self.finto or self.m is not None

    def carica(self):
        if self.finto or self.m is not None:
            return
        import torch
        from transformers import AutoProcessor
        try:
            from transformers import AutoModelForImageTextToText as Auto
        except ImportError:
            from transformers import AutoModelForVision2Seq as Auto
        try:
            self.proc = AutoProcessor.from_pretrained(MODELLO)
        except ImportError:  # senza torchvision: processore immagini PIL e niente video
            self.proc = _processore_senza_torchvision()
        self.m = Auto.from_pretrained(MODELLO, dtype=torch.bfloat16, device_map="cuda").eval()

    def scarica(self):
        """Libera la GPU (quando serve ad altri programmi)."""
        if self.finto:
            return
        import torch
        self.m = self.proc = None
        gc.collect(); torch.cuda.empty_cache()

    def rispondi(self, sistema, storia, immagine=None, max_token=400):
        """storia: lista di (ruolo, testo); immagine: PIL.Image facoltativa, legata all'ultimo messaggio."""
        if self.finto:
            ultimo = storia[-1][1] if storia else ""
            occhio = " (vedo un'immagine %dx%d)" % immagine.size if immagine is not None else ""
            return f"[modello finto] Ho letto: «{ultimo[:120]}»{occhio}. Ricordi nel contesto: {sistema.count('- ')}"
        with self.lock:
            self.carica()
            import torch
            msg = [{"role": "system", "content": [{"type": "text", "text": sistema}]}]
            for i, (ruolo, testo) in enumerate(storia):
                c = [{"type": "text", "text": testo}]
                if immagine is not None and i == len(storia) - 1:
                    c = [{"type": "image", "image": immagine}] + c
                msg.append({"role": ruolo, "content": c})
            try:
                x = self.proc.apply_chat_template(msg, add_generation_prompt=True, tokenize=True, return_dict=True,
                                                  return_tensors="pt", enable_thinking=False).to(self.m.device)
            except TypeError:
                x = self.proc.apply_chat_template(msg, add_generation_prompt=True, tokenize=True, return_dict=True,
                                                  return_tensors="pt").to(self.m.device)
            with torch.no_grad():
                y = self.m.generate(**x, max_new_tokens=max_token, do_sample=True, temperature=0.7, top_p=0.9)
            t = self.proc.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True)
            return t.split("</think>")[-1].strip()
