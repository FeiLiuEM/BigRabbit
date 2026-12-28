"""Greedy device commits captured over two reusable sets of round buffers."""

from copy import copy
from time import perf_counter

import torch
import triton

from bigrabbit.distributed import DistributedCommunicator
from bigrabbit.kernel.triton.speculative_metadata import (
    commit_argmax_tiles, greedy_commit_kernel, stage_commit_rows,
)


def proposal_slots(cu, requests, batch, width):
    row = torch.arange(requests.numel(), device=requests.device)
    return torch.where(row < cu[-1], requests * width + row - cu.long()[requests], batch * width)


def accepted_output(proposals, accepted, token, counts, comm):
    positions = torch.arange(proposals.shape[1], device=proposals.device)[None, :]
    output = proposals.clone()
    output.scatter_(1, accepted[:, None], token)
    output.masked_fill_((positions > accepted[:, None]) | (counts[:, None] == 0), -1)
    if comm is not None:
        comm.broadcast(output)
    return output, ((output >= 0).sum(1) - 1).clamp_min(0).int()


def greedy_accept(logits, proposals, counts, cu, requests, comm):
    size, width = proposals.shape
    slots = proposal_slots(cu, requests, size, width)
    target = torch.full((size * width + 1,), -1, dtype=torch.int32, device=logits.device)
    target.index_copy_(0, slots, logits.argmax(-1).to(torch.int32))
    target = target[:-1].view(size, width)
    live = torch.arange(width - 1, device=logits.device)[None, :] < (counts - 1).clamp_min(0)[:, None]
    accepted = ((proposals[:, :-1] == target[:, :-1]) & live).int().cumprod(1).sum(1)
    return accepted_output(proposals, accepted, target.gather(1, accepted[:, None]), counts, comm)


def retain_tokens(output, accepted, counts, firsts, limits, ignore_eos, eos):
    width = output.shape[1]
    positions = torch.arange(width, device=output.device)[None, :]
    remain = (limits - firsts - 1).clamp_min(0)
    eos &= ~ignore_eos[:, None].bool()
    eos_end = torch.where(eos, positions + 1, width + 1).amin(1)
    retained = torch.minimum(torch.minimum(accepted + 1, remain), eos_end).int()
    retained *= (counts > 0).int()
    output.masked_fill_(positions >= retained[:, None], -1)
    terminal = (counts == 0) | (retained >= remain) | (retained >= eos_end)
    return retained, firsts + retained, terminal


class _Buffers:
    def __init__(self, engine, batch, rows, width):
        device = engine.device
        zeros = lambda shape, dtype=torch.int32: torch.zeros(shape, dtype=dtype, device=device)
        self.metadata = zeros(4 * batch, torch.int64)
        self.starts, self.counts, self.retained, self.next_starts = (zeros(batch) for _ in range(4))
        self.cu = zeros(batch + 1)
        self.requests = zeros(rows, torch.int64)
        self.positions = zeros(rows)
        self.out_loc = torch.full((rows,), engine.dummy_location, dtype=torch.int32, device=device)
        self.proposals = zeros((batch, width))
        self.packet = zeros((batch, width + 2))
        self.terminal = zeros(batch, torch.bool)
        pool = engine.linear_state_pool
        self.states = pool.create_commit_buffers(batch, rows) if pool is not None else None
        self.history = engine.mtp.create_commit_buffers(batch, rows) if engine.mtp is not None else None
        if self.history is not None:
            self.history["features"].zero_()
        self.graphs = {}
        self.busy = False


class SpeculativeCommitGraphs:
    def __init__(self, engine, runner):
        started = perf_counter()
        before = torch.cuda.memory_reserved(engine.device)
        self.engine, self.runner = engine, runner
        self.pool = engine.linear_state_pool
        self.comm = DistributedCommunicator() if engine.config.tp_info.size > 1 else None
        self.bound_pool = None
        self.token_pointer = torch.zeros(1, dtype=torch.uint64, device=engine.device)
        self.eos = torch.zeros(engine.sampler.vocab_size, dtype=torch.bool, device=engine.device)
        sizes = sorted(runner.speculative.verify_sizes)
        self.max_rows = runner.speculative.max_tokens
        width = engine.config.speculative_num_steps + 1
        self.buffers = [_Buffers(engine, sizes[-1], self.max_rows, width) for _ in range(2)]
        for buffers in self.buffers:
            for size in reversed(sizes):
                source = runner.speculative.verify_batch(size)
                for columns in range(engine.config.draft_steps(size) + 1, 0, -1):
                    self._capture(buffers, source, size, columns)
        runner.capture_seconds += perf_counter() - started
        runner.speculative_reserved_bytes += max(0, torch.cuda.memory_reserved(engine.device) - before)

    def _capture(self, buffers, source, size, width):
        rows = min(size * width, self.max_rows)
        tables, limits, ignore_eos, slots = buffers.metadata[:4 * size].view(4, size)
        slots.fill_(self.pool.padding_slot if self.pool is not None else 0)
        state = self.pool.commit_buffer_views(buffers.states, size, rows) if self.pool is not None else None
        history = None
        if self.engine.mtp is not None:
            verify = copy(source)
            verify.positions, verify.out_loc = buffers.positions[:rows], buffers.out_loc[:rows]
            verify.query_starts_device, verify.query_lengths_device = buffers.starts[:size], buffers.counts[:size]
            verify.query_requests_device, verify.query_indptr_device = buffers.requests[:rows], buffers.cu[:size + 1]
            history = self.engine.mtp.bind_commit_history(verify, tables, slots, buffers.history)
        packet, retained = buffers.packet[:size, :width + 2], buffers.retained[:size]

        def run():
            logits = self.runner.speculative.buffer.logits[:rows]
            parts = 0
            if history is None and self.comm is None:
                # The confidence gate can leave far fewer real rows than the packet width.
                tile = 2048 if size == 1 else 4096
                parts = triton.cdiv(logits.shape[1], tile)
                target = logits.new_empty((rows, 2, parts), dtype=torch.int32)
                commit_argmax_tiles[(parts, rows)](logits, buffers.cu[size:], target, logits.shape[1], tile)
            else:
                target = logits.argmax(-1).int()
                if self.comm is not None:
                    self.comm.broadcast(target)
            greedy_commit_kernel[(size,)](target, buffers.proposals, buffers.counts, buffers.cu, buffers.starts,
                limits, ignore_eos, self.eos.view(torch.int8), self.token_pointer, tables, packet, retained,
                buffers.next_starts, buffers.terminal.view(torch.int8), buffers.proposals.stride(0),
                packet.stride(0), self.engine.page_table.shape[1], width, triton.next_power_of_2(width), parts)
            if state is not None:
                self.pool.commit_speculative(retained, state)
            if history is not None:
                history.commit_device(retained)

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.runner.pool, stream=self.runner.stream):
            run()
        buffers.graphs[size, width] = graph, history, packet

    def replay(self, round_, logits, token_pool, eos_ids):
        size, width = round_.proposals.shape
        key = size, width
        buffers = next((b for b in self.buffers if not b.busy and key in b.graphs), None)
        if buffers is None or logits.shape[0] > self.max_rows:
            return None
        if self.bound_pool is not token_pool:
            self.token_pointer.fill_(token_pool.data_ptr())
            self.eos.zero_().index_fill_(0, eos_ids.long(), True)
            self.bound_pool = token_pool
        reqs, verify = round_.batch.reqs, round_.verify
        graph, history, packet = buffers.graphs[key]
        real = verify.positions.numel()
        if size == 1 and history is None:
            req = reqs[0]
            table, limit, ignore = req.table_idx, req.max_device_len, int(req.sampling_params.ignore_eos)
        else:
            table = limit = ignore = None
            values = ([req.table_idx for req in reqs] + [req.max_device_len for req in reqs]
                      + [req.sampling_params.ignore_eos for req in reqs])
            if history is not None:
                values.extend(req.linear_slot_idx if req.linear_slot_idx is not None else req.table_idx for req in reqs)
            host = torch.tensor(values, dtype=torch.int64, pin_memory=True)
            buffers.metadata[:len(values)].copy_(host, non_blocking=True)
        copies = ()
        if round_.state is not None:
            pairs = zip(buffers.states, round_.state.commit_buffers, strict=True)
            copies = tuple((dst, src, src.numel()) for dst, src in pairs)
        if history is None:
            stage_commit_rows[(size,)](
                verify.query_starts_device, verify.query_indptr_device, round_.proposals,
                buffers.metadata, buffers.starts, buffers.counts, buffers.cu, buffers.proposals,
                table, limit, ignore, width, buffers.proposals.stride(0),
                triton.next_power_of_2(buffers.proposals.shape[1]), copies, num_warps=1)
        else:
            buffers.starts[:size].copy_(verify.query_starts_device)
            buffers.counts[:size].copy_(verify.query_lengths_device)
            buffers.cu[:size + 1].copy_(verify.query_indptr_device)
            buffers.proposals[:size, :width].copy_(round_.proposals)
        target_logits = self.runner.speculative.buffer.logits
        if logits.data_ptr() != target_logits.data_ptr():
            target_logits[:real].copy_(logits)
        if history is not None:
            for target, source, n in copies:
                target[:n].copy_(source)
            buffers.requests.zero_()
            buffers.requests[:real].copy_(verify.query_requests_device)
            buffers.positions.zero_()
            buffers.positions[:real].copy_(verify.positions)
            buffers.out_loc[:real].copy_(verify.out_loc)
            history.features[:real].copy_(verify.draft_features[:real])
            history.tokens[:real].copy_(verify.input_ids)
        graph.replay()
        self.runner.record_replay(verify, "commit", min(size * width, self.max_rows))
        buffers.busy = True
        return packet, buffers.next_starts[:size], buffers.terminal[:size], copy(history), buffers

    @staticmethod
    def release(buffers):
        buffers.busy = False
