"""Ask for the answer only while the model is still reasoning."""

from __future__ import annotations

import numpy as np

from bigrabbit.core import Req

# Qwen's "Thinking Budget", https://qwen.readthedocs.io/en/stable/getting_started/quickstart.html
EARLY_STOP_TEXT = ("\n\nConsidering the limited time by the user, I have to give the solution "
                   "based on the thinking directly now.\n</think>\n\n")


class ThinkingBudget:
    def __init__(self, start_id: int, end_id: int, early_stop_ids: tuple[int, ...], ratio: float):
        self.start_id, self.end_id, self.early_stop_ids, self.ratio = start_id, end_id, early_stop_ids, ratio

    def _budget(self, req: Req) -> int | None:
        """Output tokens the reply may use before the answer is forced. The default leaves the
        answer min(max(512, (1 - ratio) * cap), cap / 2) of the request's output cap (Strata's
        answer room), and none below a 1024-token cap."""
        params = req.sampling_params
        if params.thinking_budget is not None:
            return params.thinking_budget
        cap = params.max_tokens  # already cut to the context the prompt leaves
        if self.ratio <= 0 or cap < 1024:
            return None
        return cap - min(max(512, int((1 - self.ratio) * cap)), cap // 2)

    def start(self, req: Req) -> None:
        """Before a request's first output: a prompt that leaves a block open starts it thinking."""
        prompt = req.input_ids[: req.prompt_len]
        opened, closed = ((prompt == t).nonzero() for t in (self.start_id, self.end_id))
        if len(opened) and (not len(closed) or int(opened[-1]) > int(closed[-1])):
            req.thinking_left = self._budget(req)

    def observe(self, req: Req, token: int) -> None:
        """Count an emitted token; once the reply has used its budget inside a block, queue the
        end of thinking."""
        if req.thinking_left is None:
            budget = self._budget(req) if token == self.start_id else None
            if budget is None:
                return
            req.thinking_left = budget - (req.input_ids.numel() - req.prompt_len)
        elif token == self.end_id:
            req.thinking_left = None
            return
        else:
            req.thinking_left -= 1
        if req.thinking_left <= 0:
            req.thinking_left = None
            req.forced_ids, req.forced_taken = self.early_stop_ids, 0


class SegmentedBudget:
    """Only a private message can be closed early. All messages share one output cap."""

    def __init__(self, tokenizer, encoder, ratio: float):
        self.controls = set(tokenizer.convert_tokens_to_ids(list(encoder.output_control_tokens)))
        self.prefix = tokenizer.encode(encoder.assistant_prefix, add_special_tokens=False)
        self.header = tokenizer.encode(encoder.reasoning_header, add_special_tokens=False)
        self.next_header = len(self.prefix) + len(self.header)
        self.final = tokenizer.encode(encoder.answer_header, add_special_tokens=False)
        self.answer = tuple(tokenizer.encode(encoder.answer_transition, add_special_tokens=False))
        self.ratio = ratio

    def needs_commit(self, req: Req) -> bool:
        # A raw completion can start inside reasoning, with just one token to spare.
        if req.device_len == req.prompt_len + 1 and len(req.input_ids) == req.prompt_len:
            self.start(req)
        return req.draft_until is not None and req.device_len >= req.draft_until

    def start(self, req: Req) -> None:
        if req.draft_until is not None:
            return
        ids = req.input_ids
        if ids[-len(self.prefix):].tolist() == self.prefix:
            self._limit(req, len(self.header))
            return
        if int(ids[-1]) not in self.controls:
            # A raw prompt can end inside a message. Only the last control can leave it open.
            controls = np.flatnonzero(np.isin(ids.numpy(), tuple(self.controls)))
            if not controls.size:
                return
            ids = ids[:controls[-1] + 1]
        if ids[-len(self.header):].tolist() == self.header:
            self._limit(req, 0)
        elif int(ids[-1]) == self.header[-1] and ids[-len(self.final):].tolist() != self.final:
            self._limit(req, self.next_header)

    def _limit(self, req: Req, header_left: int) -> None:
        params = req.sampling_params
        limit = params.thinking_budget
        if limit is None and self.ratio:
            cap = params.max_tokens
            limit = min(int(cap * self.ratio), cap - len(self.answer) - 1)
        elif not limit:
            return
        # A draft can contain the entire header and cross the budget in one round.
        # Hold it at the boundary, but only a confirmed private message can be closed.
        end = req.prompt_len + limit
        if header_left:
            req.draft_until = max(end, len(req.input_ids) + header_left)
        else:
            req.draft_until = end
            req.thinking_left = end - len(req.input_ids)

    def observe(self, req: Req, token: int) -> None:
        if token in self.controls:
            req.draft_until = req.thinking_left = None
            # An already launched round can contain the natural end of this message.
            if not req.forced_taken:
                req.forced_ids = ()
            if req.forced_taken < len(req.forced_ids):
                return
            if token == self.prefix[0]:
                self._limit(req, self.next_header - 1)
            elif token == self.answer[0]:
                self._limit(req, self.next_header)
            elif token == self.header[-1]:
                self.start(req)
        elif req.thinking_left is not None:
            req.thinking_left -= 1
        if req.thinking_left is None:
            if req.draft_until is not None and len(req.input_ids) >= req.draft_until:
                # Progress and tool messages can be followed by another private message.
                req.draft_until = len(req.input_ids) + self.next_header
            return
        if req.thinking_left > 0:
            return
        if req.max_device_len - len(req.input_ids) > len(self.answer):
            req.forced_ids, req.forced_taken = self.answer, 0
        else:
            req.draft_until = req.thinking_left = None
            req.forced_ids = ()


def load_thinking_budget(tokenizer, config) -> ThinkingBudget | SegmentedBudget | None:
    if getattr(config, "segmented", False):
        from bigrabbit.models.register import text_protocol
        from bigrabbit.tokenizer.tokenize import encoder_class

        encoder = encoder_class(text_protocol(config.model_path))
        return SegmentedBudget(tokenizer, encoder, config.thinking_budget_ratio)
    if not getattr(config, "reasoning_parser", None):
        return None
    ids = [tokenizer.encode(t, add_special_tokens=False) for t in ("<think>", "</think>")]
    if any(len(i) != 1 for i in ids):
        return None
    return ThinkingBudget(ids[0][0], ids[1][0], tuple(tokenizer.encode(EARLY_STOP_TEXT, add_special_tokens=False)),
                          config.thinking_budget_ratio)
