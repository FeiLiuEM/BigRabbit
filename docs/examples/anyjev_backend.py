"""AnyJev backend for a running BigRabbit text server with /v1/score."""

import os

import httpx
import numpy as np


class BigRabbitBackend:
    name = "bigrabbit"

    def __init__(self, tokenizer, url="http://127.0.0.1:1919"):
        self.tokenizer = tokenizer
        self.url = url.rstrip("/") + "/v1/score"

    def next_token_logprobs(self, prompts, token_ids):
        if len(prompts) != len(token_ids):
            raise ValueError("Supply one list of IDs per prompt")
        scores = []
        for i in range(0, len(prompts), 64):
            response = httpx.post(self.url, timeout=120, json={
                "prompt": list(prompts[i:i + 64]),
                "token_ids": [list(map(int, row)) for row in token_ids[i:i + 64]],
            })
            response.raise_for_status()
            for row in response.json()["results"]:
                scores.append(np.array([x["logprob"] for x in row["logprobs"]], dtype=np.float32))
        return scores


if __name__ == "__main__":
    from anyjev import Decider, Question
    from bigrabbit.utils import load_tokenizer

    tokenizer = load_tokenizer(os.environ["BR_MODEL"])
    backend = BigRabbitBackend(tokenizer, os.getenv("BIGRABBIT_URL", "http://127.0.0.1:1919"))
    team = Question.choice("Who should handle the ticket?", ["billing", "delivery"], name="team")
    result = Decider(backend).decide("I was charged twice for the same order.", [team])
    print(result["team"].distribution)
