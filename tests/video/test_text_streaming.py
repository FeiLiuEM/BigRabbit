"""Checkpoint-backed token lookup and Wan classifier-free guidance."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

pytest.importorskip("accelerate")
pytest.importorskip("diffusers")

from bigrabbit.video import VideoRequest, Wan
from bigrabbit.video.weights import CheckpointEmbedding, StreamedLayer


def test_checkpoint_embedding(tmp_path):
    table = torch.randn(12, 8)
    key = "language_model.embed_tokens.weight"
    save_file({key: table}, tmp_path / "model.safetensors")
    embedding = CheckpointEmbedding(tmp_path, key, torch.device("cpu"))
    for ids in (torch.tensor([[3, 0, 3]]), torch.tensor([[9], [1]])):
        assert torch.equal(embedding(ids), table[ids].bfloat16())
    assert not embedding.state_dict()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_wan_streamed_prompt_pair(tmp_path, monkeypatch):
    from tokenizers import Tokenizer, models, processors
    from transformers import PreTrainedTokenizerFast, UMT5Config, UMT5EncoderModel

    config = UMT5Config(vocab_size=16, d_model=128, d_ff=256, d_kv=32, num_heads=4,
                        num_layers=3, feed_forward_proj="gated-gelu")
    UMT5EncoderModel(config).save_pretrained(tmp_path / "text_encoder", max_shard_size="100KB")
    tokenizer = Tokenizer(models.WordLevel({"<pad>": 0, "bird": 1, "<unk>": 2}, unk_token="<unk>"))
    tokenizer.post_processor = processors.TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 3)])
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="<pad>", unk_token="<unk>").save_pretrained(
        tmp_path / "tokenizer")
    worker = SimpleNamespace(device=torch.device("cuda"))

    def pipeline(mode):
        request = VideoRequest(tmp_path, "bird", tmp_path / "out.mp4", 1, 3, execution=mode)
        return Wan(request, worker)

    reference = pipeline("streamed-eager").encode()
    monkeypatch.setenv("BR_VIDEO_CACHE_MIB", "8")
    wan = pipeline("streamed-disk")
    actual = wan.encode()
    encoder = wan.active.text_encoder
    assert isinstance(encoder.get_input_embeddings(), CheckpointEmbedding)
    first, second, third = encoder.encoder.block
    assert isinstance(first, StreamedLayer)
    assert first.stream is second.stream is third.stream
    full_size = sum(p.nbytes for p in encoder.parameters())
    assert first.stream.device_bytes < full_size
    assert first.stream.host_bytes < full_size
    assert not torch.equal(*reference)
    for expected, result in zip(reference, actual, strict=True):
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
