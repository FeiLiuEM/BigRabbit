"""Muse Glimmer 1.5 with a DFlash2 draft for at most 4 requests at a time. The concurrency control is off, because it may let
fewer requests decode than were sent."""

import time
from concurrent.futures import ThreadPoolExecutor

from client import CHAT, MESSAGES, RESPONSES
from muse_api import count_lines
from test_muse_dflash import DFLASH, ENV, NEEDS, counters  # noqa: F401  ENV and NEEDS are for the server

FLAGS = [*DFLASH, "--speculative-max-requests", "4", "--concurrency-control", "off", "--text-model-only"]


def labels(server, api, code, lines):
    """A streamed long text, easy to guess, is exact."""
    turns = count_lines(code, lines, "I need numbered labels for the boxes in a warehouse. ")
    reply = server.ask(api, server.body(api, turns, lines * 14 + 512, stream=True))
    assert reply.text.strip().split("\n") == [f"{i} {code}" for i in range(1, lines + 1)]


def while_running(server, requests):
    """(drafts, requests in rounds without drafts because of the limit) in 3 s in which so many requests decode. The 2 s before
    do not count: the status is up to a second old, and a round in flight is still finished."""
    end = time.monotonic() + 120
    while server.get("stats")["requests"]["running"] != requests:
        assert time.monotonic() < end, f"never {requests} at once"
        time.sleep(0.2)
    seen = []
    for pause in (2, 3):
        time.sleep(pause)
        stats = server.get("stats")
        assert stats["requests"]["running"] == requests, "the texts are too short"
        seen.append((stats["speculative"]["draft_tokens"], stats["speculative"]["fallback_requests"].get("request_limit", 0)))
    return [b - a for a, b in zip(*seen, strict=True)]


def test_four_requests_draft_and_five_do_not(server):
    """The fifth request comes and goes while the others go on. Every drafted round runs in a CUDA graph, and there are none for
    more than 4 requests."""
    stats, (_, eager) = server.get("stats"), counters(server)
    assert stats["execution"]["effective"]["speculative_max_requests"] == 4
    assert "request_limit" not in stats["speculative"]["fallback_requests"]
    with ThreadPoolExecutor(5) as pool:
        texts = [pool.submit(labels, server, api, f"amber-delta-{300 + k}", 1000) for k, api in enumerate((CHAT, RESPONSES, MESSAGES, CHAT))]
        first = while_running(server, 4)
        texts.append(pool.submit(labels, server, RESPONSES, "amber-delta-304", 100))
        above, again = while_running(server, 5), while_running(server, 4)
        for text in texts:
            text.result()
    for drafts, limited in (first, again):
        assert drafts and not limited, (first, above, again)
    assert not above[0] and above[1], (first, above, again)
    assert counters(server)[1] == eager
    largest = {}
    for shape in server.get("stats")["cuda_graph"]["replay_shapes"]:
        largest[shape["phase"]] = max(shape["batch_size"], largest.get(shape["phase"], 0))
    assert largest.pop("target_decode") == 5 and set(largest.values()) == {4}, largest
