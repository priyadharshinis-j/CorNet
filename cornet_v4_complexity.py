#!/usr/bin/env python
r"""
CorNet v4 - model complexity for the paper table (about 2 minutes).
Run it when NOTHING else uses the GPU (after the ablation), otherwise the times are too slow:
    conda activate cornet
    cd C:\cornet
    python -u cornet_v4_complexity.py
Measures, for the final model and one 512x512 image:
  parameters (total and trainable), GFLOPs of one forward pass (PyTorch FLOP counter),
  inference time per image (mean of 200 runs after 20 warm-up runs, FP16 as in testing, batch 1),
  peak GPU memory at inference.
Writes C:\cornet\runs\cornet_v4\complexity.json and prints the numbers for the table.
"""
import os, json, time
import torch
import cornet_v4_model as cv

CKPT = r"C:\cornet\runs\cornet_v4\cornet_best.pt"
OUT = os.path.join(os.path.dirname(CKPT), "complexity.json")


def main():
    dev = cv.get_device()
    st = torch.load(CKPT, map_location=dev, weights_only=False)
    cfg = cv.cfg
    for k, v in st.get("cfg", {}).items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    model = cv.CorNet(cfg).to(dev).eval()
    model.load_state_dict(st["model"])
    n_all = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    x = torch.rand(1, 3, 512, 512, device=dev)

    # FLOPs (multiply-add counted as 2 FLOPs by PyTorch's counter)
    gflops = None
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model(x)
        gflops = fc.get_total_flops() / 1e9
    except Exception as ex:                                  # older PyTorch
        print(f"[complexity] FLOP counter not available: {ex}")

    amp = dev.type == "cuda"
    with torch.no_grad():
        for _ in range(20):                                  # warm-up
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                model(x)
        if amp:
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(200):
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                model(x)
        if amp:
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / 200 * 1000
    peak = torch.cuda.max_memory_allocated() / 2**30 if amp else None
    gpu = torch.cuda.get_device_name(0) if amp else "CPU"
    r = dict(params_total=n_all, params_trainable=n_train, gflops_per_image=gflops, ms_per_image=ms,
             images_per_second=1000 / ms, peak_inference_memory_gb=peak, device=gpu, input="1x3x512x512, FP16")
    json.dump(r, open(OUT, "w"), indent=1)
    print(f"\nparameters        : {n_all / 1e6:.2f} M (trainable {n_train / 1e6:.2f} M)")
    print(f"GFLOPs / image    : {gflops:.1f}" if gflops else "GFLOPs / image    : n/a")
    print(f"inference time    : {ms:.1f} ms per 512x512 image ({1000 / ms:.1f} images/s) on {gpu}")
    if peak is not None:
        print(f"inference memory  : {peak:.2f} GB peak")
    print(f"[complexity] saved {OUT}")


if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    main()
