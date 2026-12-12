"""Scoring multiple-choice answers with a causal language model.

Instead of generating free text, we read the model's next-token distribution right
after the prompt and compare the probabilities of the four option letters. This is
deterministic, cheap on a CPU, and gives a continuous outcome (the probability of
each option) in addition to the discrete prediction (the arg-max letter).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import LETTERS, MCItem
from .prompts import build_base_prompt, build_chat_messages


@dataclass
class ScoreResult:
    probs: list[float]      # renormalised over A-D
    letter_mass: float      # total probability the model puts on the 4 letters
    n_tokens: int


class LetterScorer:
    """Wraps a Hugging Face causal LM and scores the options A-D of an item."""

    def __init__(self, model_path: str, chat: bool, dtype=torch.bfloat16, threads: int | None = None,
                 device: str = "cpu"):
        if threads:
            torch.set_num_threads(threads)
        self.chat = chat
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype).to(device)
        self.model.eval()
        # Base prompts end with "Answer:" so the next token is " A"; chat prompts end
        # with the assistant header so the next token is "A".
        prefix = "" if chat else " "
        self.letter_ids = []
        for L in LETTERS:
            ids = self.tok.encode(prefix + L, add_special_tokens=False)
            assert len(ids) == 1, f"letter {L!r} is not a single token: {ids}"
            self.letter_ids.append(ids[0])

    def render(self, item: MCItem, condition: str, template: int = 0) -> str:
        if self.chat:
            return self.tok.apply_chat_template(
                build_chat_messages(item, condition, template),
                tokenize=False, add_generation_prompt=True)
        return build_base_prompt(item, condition, template)

    @torch.inference_mode()
    def score_texts(self, texts: list[str]) -> list[ScoreResult]:
        """Score a batch of fully rendered prompts (left-padded)."""
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        logits = self.model(**enc).logits[:, -1, :].float()
        logp = torch.log_softmax(logits, dim=-1)
        lp = logp[:, self.letter_ids]
        mass = lp.exp().sum(-1)
        probs = torch.softmax(lp, dim=-1)
        n_tok = enc["attention_mask"].sum(-1)
        return [ScoreResult(probs[i].tolist(), float(mass[i]), int(n_tok[i])) for i in range(len(texts))]
