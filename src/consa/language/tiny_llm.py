"""A tiny language model that runs on small machines and learns from experience.

Default model: Qwen2.5-0.5B-Instruct (about 1 GB in fp16; runs on a 4 GB GPU or
a CPU). Any Hugging Face causal LM with a chat template works. Needs the
optional dependencies: ``pip install consa[llm]``.

Learning from the environment (consolidation):
  1. after each decision the agent calls :meth:`TinyLLM.remember` with the
     prompt it built and the candidate the person actually wanted;
  2. when ``every`` new items have accumulated, :meth:`consolidate` trains a
     LoRA adapter (rank 8 on attention projections; base frozen) for one pass
     over the replay buffer except the newest 20 %;
  3. the update is kept only if held-out accuracy does not fall and the rate
     of answers with valid citations drops by at most 2 points; otherwise the
     adapter is rolled back.
Only the adapter (a few MB) changes, so it can be shared (e.g. federated)
while the experience stays on the robot.
"""
from __future__ import annotations

import os
import random

from consa.language.deliberation import parse, target_answer, valid_citation
from consa.learning.gate import ExperienceBuffer


class TinyLLM:
    def __init__(self, model_id: str = "Qwen/Qwen2.5-0.5B-Instruct", device: str | None = None,
                 lora_r: int = 8, max_new_tokens: int = 96, every: int = 50, replay: int = 400,
                 lr: float = 2e-4, seed: int = 0, model=None, tokenizer=None):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tok = tokenizer or AutoTokenizer.from_pretrained(model_id)
        base = model or AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
        targets = [n for n in ("q_proj", "v_proj") if any(n in k for k, _ in base.named_modules())] or None
        self.model = get_peft_model(base, LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05,
                                                     target_modules=targets, task_type="CAUSAL_LM")).to(self.device)
        self.max_new_tokens, self.lr = max_new_tokens, lr
        self.buffer = ExperienceBuffer(capacity=replay, every=every)
        self.rng = random.Random(seed)
        self.log: list[dict] = []

    # ---------------------------------------------------------------- decide
    def _text(self, prompt: str, answer: str | None = None):
        msgs = [{"role": "user", "content": prompt}]
        if getattr(self.tok, "chat_template", None):
            head = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            head = f"User: {prompt}\nAssistant: "
        return head if answer is None else (head, answer + (self.tok.eos_token or ""))

    def __call__(self, prompt: str) -> str:
        self.model.eval()
        with self.torch.no_grad():
            ids = self.tok(self._text(prompt), return_tensors="pt").to(self.device)
            out = self.model.generate(**ids, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        return self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)

    # ----------------------------------------------------------------- learn
    def remember(self, prompt: str, candidates, n_lines: int, wanted: str | None) -> None:
        self.buffer.add(dict(prompt=prompt, candidates=list(candidates), n=n_lines, wanted=wanted,
                             answer=target_answer(prompt, wanted, n_lines)))

    @property
    def fill(self) -> float:
        return self.buffer.fill

    def ready(self) -> bool:
        return self.buffer.ready()

    def _loss(self, ex):
        torch = self.torch
        head, ans = self._text(ex["prompt"], ex["answer"])
        h = self.tok(head, return_tensors="pt")["input_ids"]
        a = self.tok(ans, return_tensors="pt", add_special_tokens=False)["input_ids"]
        ids = torch.cat([h, a], 1).to(self.device)
        labels = ids.clone()
        labels[:, :h.shape[1]] = -100                      # learn the answer only
        return self.model(input_ids=ids, labels=labels).loss

    def evaluate(self, exs) -> tuple[float, float]:
        ok = valid = 0
        for ex in exs:
            idx, info = parse(self(ex["prompt"]), ex["candidates"], ex["n"])
            choice = ex["candidates"][idx] if idx < len(ex["candidates"]) else None
            ok += int(choice == ex["wanted"])
            v = valid_citation(info, ex["prompt"])
            valid += int(v is True or (v is None and info["ids_valid"]))
        n = max(1, len(exs))
        return ok / n, valid / n

    def consolidate(self, epochs: int = 1) -> dict:
        """Train a candidate adapter; keep it only if it passes the held-out gate."""
        torch = self.torch
        train, hold = self.buffer.split(0.2)
        before = self.evaluate(hold)
        saved = self.adapter_state()
        opt = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=self.lr)
        self.model.train()
        for _ in range(epochs):
            self.rng.shuffle(train)
            for ex in train:
                loss = self._loss(ex)
                opt.zero_grad()
                loss.backward()
                opt.step()
        after = self.evaluate(hold)
        accepted = after[0] >= before[0] and after[1] >= before[1] - 0.02
        if not accepted:
            self.load_adapter(saved)
        row = dict(n_train=len(train), n_hold=len(hold), acc_before=before[0], acc_after=after[0],
                   valid_before=before[1], valid_after=after[1], accepted=accepted)
        self.log.append(row)
        self.buffer.new_since_update = 0
        return row

    # --------------------------------------------------------------- adapter
    def adapter_state(self) -> dict:
        return {n: p.detach().cpu().clone() for n, p in self.model.named_parameters() if p.requires_grad}

    def load_adapter(self, state_or_path, expect: dict | None = None) -> None:
        torch = self.torch
        st = torch.load(state_or_path, map_location="cpu") if isinstance(state_or_path, str) else state_or_path
        if isinstance(st, dict) and "state" in st:
            if expect is not None and st.get("meta") != expect:
                raise ValueError(f"adapter settings {st.get('meta')} differ from {expect}")
            st = st["state"]
        own = dict(self.model.named_parameters())
        with torch.no_grad():
            for n, v in st.items():
                own[n].copy_(v.to(own[n].dtype))

    def save_adapter(self, path: str, meta: dict | None = None) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.torch.save({"meta": meta or {}, "state": self.adapter_state()}, path)
