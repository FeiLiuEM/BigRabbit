"""Physical blocks and execution memory required by one serving configuration."""

from __future__ import annotations

from bisect import bisect_left

from bigrabbit.attention import attention_backend_info
from bigrabbit.kvcache.linear_state_pool import record_banks, state_banks
from bigrabbit.kvcache.prefix_policy import POLICIES
from bigrabbit.kvcache.prefix_store import host_budget_bytes
from bigrabbit.kvcache.runtime_pool import RuntimeLayout
from bigrabbit.utils import align_ceil, div_ceil, mem_GB

from .config import MAX_AUTO_RUNNING
from .table import table_blocks

_COUNT_BOUND = 4096


def _page_table_width(context: int, page_size: int) -> int:
    # A trailing write covers the whole page, which can exceed 32 columns.
    return align_ceil(align_ceil(context, page_size), 32)


def graph_rows(config, running: int) -> int:
    if config.cuda_graph_bs is not None:
        return max(config.cuda_graph_bs, default=0)
    return min(160 if config.cuda_graph_max_bs is None else config.cuda_graph_max_bs, running)


def draft_graph_rows(config, running: int) -> int:
    return min(graph_rows(config, running), running, config.speculative_max_requests or running)


def graph_row_bytes(config, width: int) -> int:
    """FP32 logits plus a private int32 index row if the decode backend stages one."""
    backend = attention_backend_info(config.attention_backend.split(",")[-1])
    return 4 * (config.model_config.vocab_size + (width if backend.copies_decode_page_table else 0))


def _largest(high, fits):
    return bisect_left(range(1, high + 1), True, key=lambda n: not fits(n))


class RuntimeCapacity:
    """Price the same request state for startup, capture, resizing and idle rebuild."""

    def __init__(self, config, pool, draft, granularity, tables, sampling, workspace, context=None):
        self.config, self.pool, self.draft = config, pool, draft
        self.sampling, self.workspace = sampling, workspace
        self.context = context or config.max_seq_len
        self.g = granularity
        self.fixed = tables.dummy if tables is not None else 1
        self.width = tables.width if tables is not None else _page_table_width(self.context, config.page_size)
        self.layout = RuntimeLayout(
            granularity, pages=pool.runtime_banks(config) + (draft.page_banks() if draft else []),
            windows=pool.runtime_window_banks(config) + (draft.window_banks() if draft else []),
            scratch=pool.runtime_scratch_banks(config), writable=pool.runtime_write_banks(config),
            states=state_banks(config), rows=record_banks(config))
        window = max(pool.runtime_request_window(config),
                     draft.request_window() if draft and draft.window_layers else 0)
        self.window = min(window, self._pages(self.context))
        self.checkpoints = 0
        if config.cache_type != "naive":
            self.checkpoints = 1 + POLICIES[getattr(config, "prefix_cache_policy", "baseline")].max_prefill_checkpoints
        self.host = self.host_page = 0
        if self.layout.unit_bytes("writable"):
            # The draft fit check precedes the final host budget after weight loading.
            self.host = host_budget_bytes(config)
            self.host_page = pool.page_bytes(config)
            if draft:
                self.host_page += sum(banks * unit for banks, unit in draft.page_banks())

    def _pages(self, length):
        return div_ceil(length + 1, self.config.page_size)

    def address_pages(self, budget):
        index, payload = self.layout.unit_bytes("pages"), self.layout.unit_bytes("writable")
        pages = budget // index
        return min(pages, (budget + self.host) // (index + payload)) if payload else pages

    def _blocks(self, rows, capacity, pages, windows, states, writable):
        dummy = max(capacity, self.fixed)
        return (table_blocks(rows, dummy, self.width, self.g)
                + self.layout.blocks(pages=pages + 1, windows=windows + 1, states=states + 1,
                                     rows=rows, scratch=dummy + 1, writable=writable))

    def _host_history(self, pages, window):
        return (pages * self.host_page + window * self.layout.unit_bytes("windows")
                + self.layout.unit_bytes("states")) <= self.host

    def history(self, length, capacity=1, *, resident=False):
        """One request at full length, including padding, checkpoints and a writable tail."""
        pages = self._pages(length)
        window = min(pages, self.window)
        if self.host and not resident and self._host_history(pages, window):
            return (self._blocks(1, capacity, pages, window, 1 + self.checkpoints, 0)
                    + self.layout.blocks_at("writable", (0, pages))) * self.g
        return self._blocks(1, capacity, pages, window, 1 + self.checkpoints, pages + 1) * self.g

    def readout_tile(self, budget, limit):
        """One fixed readout tile with no other requests running."""
        # The borrowed checkpoint stays locked alongside the live state. No new checkpoints.
        states = 1 + int(bool(self.checkpoints))
        ps = self.config.page_size
        pages = div_ceil(self.context, ps)
        tile = limit // ps
        host = self.host and self._host_history(pages, self.window)
        while tile > 1:
            # Window slots are claimed before the preceding tile's old slots are released.
            window = min(pages, self.window + 2 * (tile - 1))
            if self._blocks(1, self.fixed, pages, window, states, pages + 1) * self.g <= budget:
                break
            if host:
                # Page zero stays pinned. Later writes can straddle different physical blocks.
                for start in range(0, pages, tile):
                    end = min(start + tile, pages)
                    blocks = self._blocks(1, self.fixed, end, min(end, window), states, 0)
                    blocks += self.layout.blocks_at("writable", (0, *range(start + 1, end + 1)))
                    if blocks * self.g > budget:
                        break
                else:
                    break
            tile //= 2
        return tile * ps if tile else limit

    def requests(self, count):
        """All running requests making minimum progress, with their live windows."""
        return self._blocks(count, count, count, count * self.window, count, count + 1) * self.g

    def short_rows(self):
        """Estimate simultaneous short requests from one full history's storage.

        Only the short rows are packed contiguously. Price the actual padding
        row for the chosen count in minimum(), before reserving any blocks.
        """
        budget = self.minimum(1)
        return _largest(min(self.config.running_bound, _COUNT_BOUND),
                        lambda n: self.requests(n) <= budget)

    def capture_bytes(self, count):
        """Single-token pages need separate scratch for verification during capture."""
        pages = 1
        if self.config.speculative_graphs and self.config.page_size == 1:
            pages = self.config.verify_rows(draft_graph_rows(self.config, count))
        return self._blocks(1, count, max(pages - 1, 0), 0, 1, 1) * self.g

    def minimum(self, count, *, resident=False):
        # A long request and a full batch of short ones reuse the same blocks.
        return max(self.history(self.context, count, resident=resident), self.requests(count))

    def execution(self, count, addresses):
        config = self.config
        pages = self.address_pages(addresses)
        # Capture fixes the storage shapes even if a later probe lowers admission.
        allocated = max(count, self.fixed)
        draft = sum(self.draft.execution_bytes(pages, allocated, self.context).values()) if self.draft else 0
        return (self.sampling(count)
                + self.pool.runtime_metadata_bytes(config, pages) + draft + self.workspace(allocated)
                + graph_rows(config, allocated) * graph_row_bytes(config, self.width))

    def compact(self, room):
        """Keep a full GPU history when possible, using host storage only if necessary."""
        budget = self.minimum(1, resident=True)
        if self.host and budget + self.execution(1, budget) > room:
            budget = self.minimum(1)
        return budget

    def automatic(self, room, *, limit, reserved=0, ceiling=None, fill=True, resident_limit=None):
        """Maximize runnable rows, then give history every remaining whole block.
        Reserved expert blocks share the same address range, but cannot hold requests.
        Borrowed prefill blocks may extend the address range beyond the resident limit.
        """
        addresses = (room if ceiling is None else min(room, ceiling)) - reserved
        cap = addresses if resident_limit is None else min(addresses, resident_limit - reserved)
        room -= reserved
        for resident in (True, False) if self.host else (True,):
            # A distant dummy row can straddle a block. Enumerate counts, not splits:
            # for a fixed count only, execution plus storage is monotone in pool bytes.
            for count in range(min(limit, _COUNT_BOUND), 0, -1):
                floor = self.minimum(count, resident=resident)
                if floor > cap or floor + self.execution(count, floor + reserved) > room:
                    continue
                if not fill:
                    return floor, self.limits(floor, room - floor, requested=count)
                blocks = _largest(addresses // self.g, lambda n:
                                  n * self.g + self.execution(count, n * self.g + reserved) <= room)
                budget = blocks * self.g
                return budget, self.limits(budget, room - budget, requested=count, addresses=budget + reserved)
        # Keep the same capacity error and actionable length as an explicit pool.
        budget = cap // self.g * self.g
        if budget <= 0 and reserved:
            raise ValueError(f"common cache {mem_GB(cap + reserved)} cannot hold its "
                             f"{mem_GB(reserved)} expert execution minimum and request state")
        self._check_context(budget)
        raise ValueError(f"{mem_GB(room)} beside the weights and experts cannot hold one request "
                         f"at the configured context of {self.context} tokens and its execution buffers. "
                         "Free GPU memory, raise --memory-ratio or lower the requested context")

    def _check_context(self, budget):
        if self.history(self.context) <= budget:
            return
        length = _largest(self.context, lambda n: self.history(n) <= budget)
        suggestion = f" or set --max-seq-len-override to at most {length}" if length else ""
        raise ValueError(f"configured context is {self.context} tokens; {mem_GB(budget)} of runtime "
                         f"with the configured KV placement and host budget holds one request of "
                         f"{length} tokens. Increase cache memory{suggestion}")

    def limits(self, budget, execution, *, requested=None, addresses=None, prior=None):
        """Validate a fixed pool without changing context or dropping rows during a rebuild."""
        self._check_context(budget)
        if prior is not None:
            requested = prior["max_running_requests"]

        def cost(n):
            return self.execution(n, budget if addresses is None else addresses)

        resource = _largest(_COUNT_BOUND, lambda n: self.requests(n) <= budget and cost(n) <= execution)
        count = min(MAX_AUTO_RUNNING if requested is None else requested, resource)
        while count and self.history(self.context, count) > budget:
            count -= 1
        if not count and cost(1) > execution:
            raise ValueError(f"{mem_GB(max(execution, 0))} of GPU memory beside the weights, the expert cache "
                             f"and the {mem_GB(budget)} runtime cannot hold one request's execution buffers "
                             f"({mem_GB(cost(1))}); free GPU memory, e.g. with a smaller --moe-cache-size")
        if not count or (prior is not None and count < requested):
            raise ValueError(f"{mem_GB(budget)} of runtime holds {count} requests at their minimum; "
                             f"{requested if prior is not None else 1} are required"
                             + (" (the concurrency the server started with is kept; start it with a lower "
                                "--max-running-requests to allow a smaller runtime)" if prior is not None else ""))

        def holds(length):
            pages = self._pages(length)
            return _largest(_COUNT_BOUND, lambda n: self._blocks(
                n, max(n, count), n * pages, n * min(pages, self.window),
                n * (1 + self.checkpoints), n * pages + 1) * self.g <= budget)

        lengths = [n for n in (8192, 32768, 131072) if n <= self.context] or [self.context]
        limits = dict(context_tokens=self.context, max_running_requests=count,
                      running_requests_at_context={str(n): holds(n) for n in lengths},
                      resource_running_requests=resource, execution_bytes=cost(count),
                      context_floor_bytes=self.history(self.context, count))
        if prior is not None:
            limits.update((k, prior[k]) for k in ("requested_context_tokens", "model_context_tokens",
                                                   "requested_running_requests", "default_running_requests"))
        return limits
