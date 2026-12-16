"""Optional vLLM logits processor that caps the number of thinking tokens of each request.

Loaded inside the vLLM server, never by the runners: `runs/qwen_h100_serve.sh` adds
`--logits-processors scripts.data_audit.vllm_thinking_budget_lp:ThinkingBudgetLogitsProcessor`
when the server has no native `thinking_token_budget` (and speculative decoding is off,
`--mtp-tokens 0`). When a request has written its budget of thinking tokens, the processor
forces the `</think>` token, so the answer starts within the budget
(`extra_args["thinking_budget"]` of the request).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

try:
    from vllm.v1.sample.logits_processor import LogitsProcessor as _BaseLogitsProcessor
except ImportError:  # CPU / unit-test environments without vLLM installed
    _BaseLogitsProcessor = object  # type: ignore[assignment,misc]


PROMPT_SUFFIX_WINDOW = 4


@dataclass
class ThinkingBudgetRequestState:
    """Mutable per-request reasoning token counter."""

    budget: int
    in_thinking: bool
    output_tok_ids: Any
    thinking_tokens: int = 0
    finished_thinking: bool = False
    seen_output_len: int = 0


def _prompt_suffix_opens_thinking(
    prompt_tok_ids: Any,
    think_start_id: int,
    think_end_id: int,
) -> bool:
    """Inspect ONLY the final 4 prompt tokens so mid-document `<think>` text never
    false-triggers."""
    if not prompt_tok_ids:
        return False
    tail = prompt_tok_ids[-PROMPT_SUFFIX_WINDOW:]
    in_thinking = False
    for tok in tail:
        if tok == think_start_id:
            in_thinking = True
        elif tok == think_end_id:
            in_thinking = False
    return in_thinking


class ThinkingBudgetController:
    """Pure-Python batch state manager for prompt-suffix-aware thinking budget enforcement."""

    def __init__(self, *, think_start_id: int, think_end_id: int) -> None:
        """Remember the ids of `<think>` and `</think>` and start with no requests."""
        if type(think_start_id) is not int or think_start_id < 0:
            raise ValueError(f"think_start_id must be a non-negative int (got {think_start_id!r})")
        if type(think_end_id) is not int or think_end_id < 0:
            raise ValueError(f"think_end_id must be a non-negative int (got {think_end_id!r})")
        self.think_start_id = think_start_id
        self.think_end_id = think_end_id
        self.requests: dict[int, ThinkingBudgetRequestState] = {}

    def _advance(self, state: ThinkingBudgetRequestState) -> None:
        """Count the new output tokens of a request that fall inside its thinking block."""
        out = state.output_tok_ids
        if not out:
            return
        cur_len = len(out)
        if cur_len <= state.seen_output_len:
            return
        for tok in out[state.seen_output_len : cur_len]:
            if state.finished_thinking:
                break
            if not state.in_thinking:
                if tok == self.think_start_id:
                    state.in_thinking = True
            elif tok == self.think_end_id:
                state.in_thinking = False
                state.finished_thinking = True
            else:
                state.thinking_tokens += 1
        state.seen_output_len = cur_len

    def add_request(
        self,
        index: int,
        budget: int | None,
        prompt_tok_ids: Any,
        output_tok_ids: Any,
    ) -> None:
        """Track a request of the batch at `index` with its thinking budget (None: untracked)."""
        if budget is None:
            self.requests.pop(index, None)
            return
        if type(budget) is not int or budget < 1:
            raise ValueError(f"thinking_budget must be a positive int (got {budget!r})")
        state = ThinkingBudgetRequestState(
            budget=budget,
            in_thinking=_prompt_suffix_opens_thinking(
                prompt_tok_ids, self.think_start_id, self.think_end_id
            ),
            output_tok_ids=output_tok_ids,
        )
        self._advance(state)
        self.requests[index] = state

    def update_state(self, batch_update: Any) -> None:
        """Follow vLLM's batch changes: removed, added and moved requests."""
        if batch_update is None:
            return
        for idx in getattr(batch_update, "removed", ()):
            self.requests.pop(idx, None)
        for entry in getattr(batch_update, "added", ()):
            if len(entry) >= 4:
                idx, params, prompt_tok_ids, output_tok_ids = entry[0], entry[1], entry[2], entry[3]
            else:
                idx, params, prompt_tok_ids = entry[0], entry[1], entry[2]
                output_tok_ids = ()
            if output_tok_ids is None:
                output_tok_ids = ()
            extra_args = getattr(params, "extra_args", None) if params is not None else None
            raw_budget = extra_args.get("thinking_budget") if isinstance(extra_args, dict) else None
            self.add_request(idx, raw_budget, prompt_tok_ids, output_tok_ids)
        for move in getattr(batch_update, "moved", ()):
            src, dst, direction = move[0], move[1], move[2]
            dir_name = getattr(direction, "name", str(direction)).upper()
            if "SWAP" in dir_name:
                a = self.requests.pop(src, None)
                b = self.requests.pop(dst, None)
                if a is not None:
                    self.requests[dst] = a
                if b is not None:
                    self.requests[src] = b
            else:
                a = self.requests.pop(src, None)
                if a is not None:
                    self.requests[dst] = a
                else:
                    self.requests.pop(dst, None)

    def should_force_think_end(self, index: int) -> bool:
        """True when the request is still thinking and has used its whole budget."""
        state = self.requests.get(index)
        if state is None:
            return False
        self._advance(state)
        return (
            state.in_thinking
            and not state.finished_thinking
            and state.thinking_tokens >= state.budget
        )

    def apply(self, logits: Any) -> Any:
        """Leave only `</think>` possible in the logits of requests over budget."""
        if not self.requests:
            return logits
        neg_inf = -math.inf
        for idx in tuple(self.requests):
            if not self.should_force_think_end(idx):
                continue
            row = logits[idx]
            if hasattr(row, "fill_"):
                row.fill_(neg_inf)
                logits[idx, self.think_end_id] = 0.0
            else:
                row[:] = [neg_inf] * len(row)
                row[self.think_end_id] = 0.0
        return logits


def _resolve_think_token_ids(vllm_config: Any) -> tuple[int, int]:
    """Resolve `<think>` and `</think>` token IDs from a vLLM config/tokenizer."""
    model_cfg = vllm_config.model_config
    tok: Any = None
    try:
        from vllm.tokenizers import cached_tokenizer_from_config

        tok = cached_tokenizer_from_config(model_cfg)
    except (ImportError, AttributeError):
        pass
    if tok is None:
        try:
            from vllm.transformers_utils.tokenizer import get_tokenizer

            tok = get_tokenizer(
                model_cfg.tokenizer,
                revision=getattr(model_cfg, "tokenizer_revision", None),
                tokenizer_mode=getattr(model_cfg, "tokenizer_mode", "auto"),
                trust_remote_code=getattr(model_cfg, "trust_remote_code", False),
            )
        except ImportError:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(
                model_cfg.tokenizer,
                revision=getattr(model_cfg, "tokenizer_revision", None),
                trust_remote_code=getattr(model_cfg, "trust_remote_code", False),
            )
    start_id = tok.convert_tokens_to_ids("<think>")
    end_id = tok.convert_tokens_to_ids("</think>")
    if type(start_id) is not int or start_id < 0 or type(end_id) is not int or end_id < 0:
        raise ValueError(
            f"tokenizer {model_cfg.tokenizer!r} does not define valid <think>/</think> IDs "
            f"(got start={start_id!r}, end={end_id!r})"
        )
    return start_id, end_id


class ThinkingBudgetLogitsProcessor(_BaseLogitsProcessor):
    """vLLM v1 LogitsProcessor enforcing `extra_args['thinking_budget']` via clean `</think>`
    masking."""

    def __init__(
        self,
        vllm_config: Any,
        device: Any = None,
        is_pin_memory: bool = False,
        *,
        think_start_id: int | None = None,
        think_end_id: int | None = None,
    ) -> None:
        """Find the thinking token ids; refuse speculative decoding (MTP), which is unsupported."""
        super().__init__()
        if getattr(vllm_config, "speculative_config", None) is not None:
            raise ValueError(
                "ThinkingBudgetLogitsProcessor is incompatible with speculative decoding / MTP "
                "(vllm_config.speculative_config must be None; launch with --mtp-tokens 0)"
            )
        self.device = device
        self.is_pin_memory = is_pin_memory
        if think_start_id is None or think_end_id is None:
            start_id, end_id = _resolve_think_token_ids(vllm_config)
        else:
            start_id, end_id = think_start_id, think_end_id
        self.controller = ThinkingBudgetController(think_start_id=start_id, think_end_id=end_id)

    def is_argmax_invariant(self) -> bool:
        return False

    def update_state(self, batch_update: Any) -> None:
        self.controller.update_state(batch_update)

    def apply(self, logits: Any) -> Any:
        return self.controller.apply(logits)
