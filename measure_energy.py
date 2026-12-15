"""Measure GPU energy per inference with NVML, idle-subtracted.

Question: does the proxy's SNN-vs-CNN energy ordering show up in real GPU energy?
Usage on Colab (T4):
    !pip -q install pynvml spikingjelly==0.0.0.0.14
    !python measure_energy.py --demo            # harness check only (stand-in models, NOT a result)
    !python measure_energy.py --pipeline <snn_pipeline dir> --runs <runs dir> --cache <binned_cache dir>
Writes energy_raw.csv and prints a median summary. Needs spikingjelly==0.0.0.0.14 (the version the models were trained with).
"""
import argparse, csv, os, platform, random, statistics as st, threading, time
import torch, torch.nn as nn, pynvml as nv

# ---------- NVML energy windows ----------
def gpu_handle():
    nv.nvmlInit(); h = nv.nvmlDeviceGetHandleByIndex(0)
    try: nv.nvmlDeviceGetTotalEnergyConsumption(h); mode = "counter"   # mJ counter (Volta+)
    except nv.NVMLError: mode = "sampled"                               # fallback: integrate power
    return h, mode

class Sampler(threading.Thread):
    def __init__(s, h, dt=0.02): super().__init__(daemon=True); s.h, s.dt, s.on, s.j = h, dt, True, 0.0
    def run(s):
        t = time.perf_counter()
        while s.on:
            time.sleep(s.dt); n = time.perf_counter()
            s.j += nv.nvmlDeviceGetPowerUsage(s.h) / 1000 * (n - t); t = n   # mW -> W -> J

def window(h, mode, fn, secs):
    """Call fn (synchronised) repeatedly for >= secs. Returns (joules, seconds, calls)."""
    torch.cuda.synchronize()
    if mode == "sampled": s = Sampler(h); s.start()
    else: e0 = nv.nvmlDeviceGetTotalEnergyConsumption(h)
    t0, n = time.perf_counter(), 0
    while time.perf_counter() - t0 < secs: fn(); torch.cuda.synchronize(); n += 1
    dt = time.perf_counter() - t0
    if mode == "sampled": s.on = False; s.join(); j = s.j
    else: j = (nv.nvmlDeviceGetTotalEnergyConsumption(h) - e0) / 1000
    return j, dt, n

# ---------- snn_pipeline wiring (imported from a local copy; the pipeline itself is not in this repo) ----------
ARGS = None

def build(kind, T):
    """Trained model + one real test sample, on CUDA. SNN runs as the pipeline's stateless SNNInfer
    (same arithmetic as eval-mode LIF; the version the paper's latency study timed); CNN-F as CNNF."""
    import sys; sys.path.insert(0, ARGS.pipeline); from src.models import build as mk
    tag = f"snn_T{T}_s{ARGS.seed}_w1" if kind == "snn" else f"cnnf_T1_s{ARGS.seed}_w1"
    m = mk("snninfer" if kind == "snn" else "cnnf")
    m.load_state_dict(torch.load(os.path.join(ARGS.runs, tag + ".pt"), map_location="cpu", weights_only=False)["model"], strict=False)
    rec = torch.load(os.path.join(ARGS.cache, f"T{1 if kind == 'cnnf' else T}_test.pt"), weights_only=False)
    x = rec["X"][ARGS.sample].float()                                   # [T,2,64,64]
    x = x[0].unsqueeze(0) if kind == "cnnf" else x.unsqueeze(1)         # CNN-F: [1,2,64,64]; SNN: [T,1,2,64,64]
    return m.cuda().eval(), x.cuda()

def demo_build(kind, T):  # stand-ins to test the harness ONLY
    from spikingjelly.activation_based import neuron, layer, functional
    if kind == "snn":
        m = nn.Sequential(layer.Conv2d(2, 16, 3, padding=1), neuron.LIFNode(tau=2.), layer.AdaptiveAvgPool2d(1),
                          layer.Flatten(), layer.Linear(16, 11))
        functional.set_step_mode(m, "m"); x = (torch.rand(T, 1, 2, 64, 64) < 0.05).float()
    else:
        m = nn.Sequential(nn.Conv2d(2, 16, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 11))
        x = torch.rand(1, 2, 64, 64)
    return m.cuda().eval(), x.cuda()

def runner(kind, m, x):
    if kind != "snn": return lambda: m(x)
    from spikingjelly.activation_based import functional
    def f(): functional.reset_net(m); m(x)   # fresh membrane state every inference
    return f

# ---------- main ----------
def main():
    p = argparse.ArgumentParser()
    global ARGS
    p.add_argument("--demo", action="store_true"); p.add_argument("--pipeline", default="snn_pipeline")
    p.add_argument("--runs", default="runs"); p.add_argument("--cache", default="binned_cache")
    p.add_argument("--seed", type=int, default=0); p.add_argument("--sample", type=int, default=0)
    p.add_argument("--configs", default="snn:5,snn:20,cnnf:1"); p.add_argument("--secs", type=float, default=20)
    p.add_argument("--warm", type=float, default=3); p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", default="energy_raw.csv"); a = ARGS = p.parse_args()
    torch.backends.cudnn.benchmark = True; h, mode = gpu_handle(); mk = demo_build if a.demo else build
    cfgs = [(k, int(t)) for k, t in (c.split(":") for c in a.configs.split(","))]
    meta = dict(gpu=nv.nvmlDeviceGetName(h), driver=nv.nvmlSystemGetDriverVersion(), torch=torch.__version__,
                py=platform.python_version(), mode=mode, demo=a.demo)
    print(meta)
    idle = lambda: window(h, mode, lambda: time.sleep(0.05), a.secs)
    i0 = idle(); rows = []
    plan = [(k, T, r) for r in range(a.repeats) for k, T in random.sample(cfgs, len(cfgs))]   # shuffled order
    with torch.inference_mode():
        for k, T, r in plan:
            m, x = mk(k, T); f = runner(k, m, x)
            window(h, mode, f, a.warm)                      # warm-up (cudnn autotune, clocks)
            j, dt, n = window(h, mode, f, a.secs)
            rows.append(dict(config=f"{k}_T{T}", repeat=r, calls=n, seconds=round(dt, 3), joules=round(j, 4),
                             ms_per_inf=dt / n * 1e3, mJ_total=j / n * 1e3, **meta))
            del m, x; torch.cuda.empty_cache()
    i1 = idle(); p_idle = (i0[0] / i0[1] + i1[0] / i1[1]) / 2      # watts, before/after average
    for r in rows: r.update(idle_W=p_idle, mJ_dynamic=(r["joules"] - p_idle * r["seconds"]) / r["calls"] * 1e3)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as fh: w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)
    print(f"\nidle ~{p_idle:.1f} W | mode={mode} | {'DEMO: harness test, not a result' if a.demo else 'trained models'}")
    for c in sorted({r['config'] for r in rows}):
        g = [r for r in rows if r["config"] == c]
        med = lambda key: st.median(r[key] for r in g)
        print(f"{c:10s} {med('ms_per_inf'):8.3f} ms/inf  {med('mJ_total'):9.4f} mJ total  {med('mJ_dynamic'):9.4f} mJ dynamic  (n={len(g)} repeats)")

if __name__ == "__main__": main()
