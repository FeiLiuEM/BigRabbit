"""Map model execution to request positions for the Safety monitor."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch


def build(config):
    from bigrabbit.guards import offers_guard
    from bigrabbit.safety.config import NO_PLAN, configured_plan, load_config
    from bigrabbit.safety.runtime import Monitor

    from .resolve import dense_precision

    path = configured_plan(config.safety_config)
    if path == "off":
        return None
    if path is None:
        if config.use_dummy_weight or config.nowag_expert_path is not None:
            raise ValueError(NO_PLAN)
        if not Path(config.model_path).exists() and not offers_guard(config.model_path):
            raise ValueError(NO_PLAN)
    experts = config.bundled_expert_path if path is None else None
    model = config.model_config
    layers = tuple(i for i in range(model.num_layers)
                   if getattr(model.attention_group_for_layer(i), "index_ratio", 1) == 4)
    precision = None if model.expert_quant == "gguf" else dense_precision(config)
    plan = load_config(path, hidden_size=model.hidden_size, num_layers=model.num_layers,
                       attention_layers=layers, model_path=config.model_path, expert_quant=model.expert_quant,
                       dense_precision=precision, expert_path=experts)
    monitor = Monitor(plan, reasoning_parser=getattr(config, "reasoning_parser", "auto"))
    return Observations(monitor, config.tp_info)


@dataclass(slots=True)
class CommittedRows:
    uid: int
    tokens: torch.Tensor
    start: int
    end: int
    finished: bool
    prefix: list | None


class Observations:
    def __init__(self, backend, tp):
        self.backend, self.tp = backend, tp
        config = backend.config
        # "active" holds each turn until its verdict; "monitor" streams as tokens arrive.
        self.delivery = "active" if config.policies.active and config.mode == "active" else "monitor"
        self.attention_layers = backend.attention_layers
        self.full_prompt = backend.full_prompt

    @property
    def timing(self):
        """What the commits cost this process so far, by phase. Zero except on the primary rank."""
        return self.backend.timing

    def bind(self, dmi, device, group):
        self.group = group
        if self.tp.is_primary():
            self.backend.bind(device, dmi)

    def bind_tokenizer(self, tokenizer, parser):
        if self.tp.is_primary():
            self.backend.bind_tokenizer(tokenizer, parser)

    def start(self, msg):
        if self.tp.is_primary():
            images = [span for item in msg.mm_input.items for span in item.offsets] if msg.mm_input else []
            self.backend.start(msg.uid, msg.input_ids, msg.prompt_roles, msg.tool_spans,
                               msg.tools, msg.rejected_calls, images)

    def drain(self):
        if self.tp.is_primary():
            self.backend.drain()

    def finish(self, uid, status, error=None):
        if self.tp.is_primary():
            self.backend.finish(uid, status, error)

    def close(self):
        if self.tp.is_primary():
            self.backend.close()

    def commit(self, batch, retained, finished):
        steps, cache = [], []
        for req, count in zip(batch.reqs, retained, strict=True):
            if count:
                # The last sampled token hasn't been read by the target yet.
                end = len(req.input_ids) - 1
            elif req in finished and not req.aborted and req.sampling_params.prefill_only:
                end = req.prompt_len
            else:
                continue
            first = len(req.input_ids) - count == req.prompt_len
            start = 0 if first else end - count
            steps.append(CommittedRows(req.uid, req.input_ids, start, end, req in finished, req.reused_prefix))
            req.reused_prefix = None
            if count and self.full_prompt and (first or req in finished):
                cache.append((req, end))

        errors, decisions, data = {}, {}, {}
        if steps and self.tp.is_primary():
            errors, decisions, data = self.backend.commit(steps)
        if self.tp.size > 1:
            shared = [errors]
            torch.distributed.broadcast_object_list(shared, src=0, group=self.group)
            errors = shared[0]
        for req, end in cache:
            # All ranks agree on prefix eligibility. Only rank zero retains rows. A failed
            # step retained none, so it must not offer a rows-less prefix to later requests.
            if req.uid not in errors:
                req.prefix_data = self.backend.prefix(end, data.get(req.uid))
        return errors, decisions
