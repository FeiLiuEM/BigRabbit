import torch

from bigrabbit.moe.fused_nvfp4 import fused_experts_nvfp4
from bigrabbit.moe.offload_cache import OffloadMoeCache
from check_nvfp4003 import params, reference


KEYS = ("gate_up_packed", "gate_up_scale", "gate_up_global",
        "down_packed", "down_scale", "down_global")
M, H, I, K, E = 8, 256, 128, 2, 8


def check_layer(cache, cycle, layer, dense):
    banks = cache.wait_prefill_layer(layer)
    mapped = torch.arange(E + 1, dtype=torch.int32, device="cuda")
    mapped[-1] = -1
    cache.map_prefill_experts(layer, mapped)
    slots = mapped[:E]
    x = torch.randn(M, H, dtype=torch.bfloat16, device="cuda")
    scores = torch.randn(M, E, device="cuda")
    ids = scores.topk(K).indices.sort().values
    w = scores.gather(1, ids).softmax(dim=1)
    ids = ids.int()
    out = fused_experts_nvfp4(x, *banks, w, ids, E, expert_map=slots)
    direct = fused_experts_nvfp4(x, *dense, w, ids, E)
    ref = reference(x, dense[:3], dense[3:], w, ids)[0]
    mismatched = [name for name, bank, src in zip(KEYS, banks, dense)
                  if not torch.equal(bank.view(torch.uint8)[slots], src.view(torch.uint8))]
    mapping = mapped.tolist()
    changed = (out.view(torch.int16) != direct.view(torch.int16)).sum().item()
    diff = out.float() - ref
    rel = (diff.norm() / ref.norm()).item()
    peak = diff.abs().max().item()
    print(f"{cycle=} {layer=} {mapping=} {mismatched=} {changed=} "
          f"rel_l2={rel:.7g} max_abs={peak:.7g}", flush=True)
    return not (mapping[-1] == -1 and not mismatched and changed == 0 and rel <= 0.02)


def main():
    torch.manual_seed(206)
    torch.backends.cuda.matmul.allow_tf32 = False
    layers = [params(E, 2 * I, H, False) + params(E, H, I, False) for _ in range(3)]
    sources = {name: [layer[j].cpu().pin_memory() for layer in layers]
               for j, name in enumerate(KEYS)}
    cache = OffloadMoeCache(num_layers=3, num_experts=E, cache_size=2 * E,
                            device=torch.device("cuda", 0), moe_layer_ids=(0, 1, 2),
                            model_layers=3, prefill_overlap=True, quant_format="nvfp4")
    cache.set_bank_sources(sources)
    failed = 0
    for cycle in range(2):
        cache.begin_prefill()
        for layer, dense in enumerate(layers):
            cache.prefetch_prefill_layer(layer)
            if layer + 1 < len(layers):
                cache.prefetch_prefill_layer(layer + 1)
            failed += check_layer(cache, cycle, layer, dense)
            cache.release_prefill_layer(layer)
    print(f"layers=6 {failed=}")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
