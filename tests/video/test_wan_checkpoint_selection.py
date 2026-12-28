from shutil import copyfile

import pytest


@pytest.mark.parametrize("device_name, layers", [("cpu", 0), ("cuda", 1)])
def test_wan_streamed_encoder_prefers_single_file(tmp_path, device_name, layers):
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    transformers = pytest.importorskip("transformers")
    if device_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required for streamed layers")

    from bigrabbit.video import Wan

    config = transformers.UMT5Config(
        vocab_size=32, d_model=16, d_ff=32, d_kv=8, num_heads=2, num_layers=layers
    )
    clean, mixed = tmp_path / "clean", tmp_path / "mixed"
    transformers.UMT5EncoderModel(config).save_pretrained(clean)
    transformers.UMT5EncoderModel(config).save_pretrained(mixed, max_shard_size="1KB")
    assert (mixed / "model.safetensors.index.json").is_file()
    copyfile(clean / "model.safetensors", mixed / "model.safetensors")

    device = torch.device(device_name)
    tokens = torch.tensor([[1, 2, 3]], device=device)

    def encode(folder):
        encoder = Wan.streamed_text_encoder(folder, device).eval()
        return encoder(input_ids=tokens).last_hidden_state

    with torch.inference_mode():
        torch.testing.assert_close(encode(mixed), encode(clean))
