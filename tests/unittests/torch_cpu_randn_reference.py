"""Print the reference literals used by test_torch_cpu_random.cpp.

torch.randn on a CPU generator in float32 (reference values from torch
2.10.0). Run on an x86-64 CPU with AVX2: torch's CPU normal_ gives different
low bits without it. Needs only torch.

    python tests/unittests/torch_cpu_randn_reference.py
"""

from __future__ import annotations

import torch


def fnv1a64(data: bytes) -> int:
    value = 0xCBF29CE484222325
    for byte in data:
        value = ((value ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return value


def main() -> None:
    print(f"// torch {torch.__version__}, {torch.backends.cpu.get_cpu_capability()}")
    for seed, count in ((0, 3200), (1234, 3200), (4294967295, 3200), (1234, 35), (7, 16), (7, 17)):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn(count, generator=generator, dtype=torch.float32)
        indices = sorted({0, 8, 15, min(16, count - 1), count - 16, count - 1})
        spots = ", ".join(f"{{{i}, {noise[i].item().hex()}F}}" for i in indices)
        checksum = fnv1a64(noise.numpy().astype("<f4").tobytes())
        print(f"    {{{seed}U, {count}, 0x{checksum:016X}ULL, {{{spots}}}}},")


if __name__ == "__main__":
    main()
