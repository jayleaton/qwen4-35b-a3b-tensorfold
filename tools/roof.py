"""The GB10's achievable ceilings for the roof table: DRAM read and copy GB/s, BF16, FP8 and NVFP4 dense TFLOP/s.

roof.py [OUT.json]  (run under the shared GPU lock; torch with CUDA)

Each figure is the median of timed repeats after a warm-up, with CUDA events. DRAM: a 4 GiB bf16 tensor summed (read
only) and copied (read plus write counted). GEMMs: 8192^3 (M = N = K); NVFP4 through torch._scaled_mm with E4M3 scales
a 16-wide block (swizzled as cuBLASLt wants them); a figure the build cannot run is reported as null with the error.
"""

import json
import statistics
import sys

import torch

REPS = 20


def timed(fn, reps=REPS):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        out.append(a.elapsed_time(b) / 1e3)
    return statistics.median(out)


def dram():
    x = torch.ones(2 << 30, dtype=torch.bfloat16, device="cuda")  # 4 GiB
    y = torch.empty_like(x)
    nbytes = x.numel() * 2
    read = nbytes / timed(lambda: x.sum(dtype=torch.float32)) / 1e9
    copy = 2 * nbytes / timed(lambda: y.copy_(x)) / 1e9
    return {"read_gbps": read, "copy_gbps": copy}


def gemm_tflops(fn, n):
    return 2 * n**3 / timed(fn) / 1e12


def swizzle(scale):
    # cuBLASLt's block-scale layout: 128 x 4 tiles, each as 32 x 4 x 4 (rows r, r+32, r+64, r+96 interleaved)
    rows, cols = scale.shape
    t = scale.view(rows // 128, 4, 32, cols // 4, 4).permute(0, 3, 2, 1, 4)
    return t.reshape(-1).contiguous()


def main():
    n = 8192
    out = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda}
    out.update(dram())
    a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    out["bf16_tflops"] = gemm_tflops(lambda: a @ b, n)
    try:
        a8, b8 = a.to(torch.float8_e4m3fn), b.to(torch.float8_e4m3fn).t().contiguous().t()
        one = torch.tensor(1.0, device="cuda")
        out["fp8_tflops"] = gemm_tflops(lambda: torch._scaled_mm(a8, b8, one, one, out_dtype=torch.bfloat16), n)
    except Exception as e:  # noqa: BLE001 — report what the build lacks
        out["fp8_tflops"], out["fp8_error"] = None, str(e)[:300]
    try:
        a4 = torch.randint(0, 255, (n, n // 2), device="cuda", dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        b4 = torch.randint(0, 255, (n, n // 2), device="cuda", dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        sa = swizzle(torch.full((n, n // 16), 1.0, device="cuda").to(torch.float8_e4m3fn))
        sb = swizzle(torch.full((n, n // 16), 1.0, device="cuda").to(torch.float8_e4m3fn))
        out["nvfp4_tflops"] = gemm_tflops(lambda: torch._scaled_mm(a4, b4.t(), sa, sb, out_dtype=torch.bfloat16), n)
    except Exception as e:  # noqa: BLE001
        out["nvfp4_tflops"], out["nvfp4_error"] = None, str(e)[:300]
    print(json.dumps(out, indent=2))
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
