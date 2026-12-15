"""Step 1 of the INT8 study: post-training W8 quantisation of the trained FP32 SNN.

Question: does INT8 change the SNN's firing behaviour (and so the energy model's inputs), not just accuracy?
For each T: evaluate FP32 and W8 (per-channel symmetric INT8 weights, fake-quantised) on the test set and
record accuracy, per-layer firing rate, dead-neuron fraction, and the Earth Mover's Distance between the
FP32 and INT8 per-neuron firing-rate distributions (Smith et al., arXiv:2604.14487).
Membrane-potential quantisation (W8U8) and QAT are the next steps; this script does W8 PTQ only.

    python ptq_snn.py --demo                       # harness check on a stand-in model (NOT a result)
    python ptq_snn.py --T 2 5 10 12 16 20          # after wiring load_model() and test_loader()
"""
import argparse, copy, csv, os
import torch, torch.nn as nn
from scipy.stats import wasserstein_distance
from spikingjelly.activation_based import functional, neuron

# ---------- wire these to snn_pipeline ----------
def load_model(T):
    """Return the trained FP32 SNN for timestep T (e.g. runs/snn_T{T}_s0_w1 best checkpoint), eval mode."""
    raise NotImplementedError

def test_loader(T):
    """Return a DataLoader of (x, y) DVS128 Gesture test samples binned at T."""
    raise NotImplementedError

def logits(model, x):
    """Map one batch to class logits. Default assumes x is [B,T,C,H,W] and a multi-step model -> [T,B,K]."""
    return model(x.transpose(0, 1)).mean(0)

# ---------- quantisation + measurement ----------
@torch.no_grad()
def w8(model):
    m = copy.deepcopy(model)
    for mod in m.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            w = mod.weight; s = w.abs().flatten(1).amax(1).clamp_min(1e-12) / 127
            s = s.view(-1, *[1] * (w.dim() - 1)); w.copy_((w / s).round().clamp(-127, 127) * s)
    return m

@torch.no_grad()
def evaluate(model, loader, dev):
    nodes = {n: m for n, m in model.named_modules() if isinstance(m, neuron.BaseNode)}
    acc = {n: [0., 0] for n in nodes}                       # per-neuron spike sums, sample-steps
    def hook(n):
        def f(_, __, out):                                   # out: [T,B,...] multi-step
            acc[n][0] = acc[n][0] + out.flatten(2).sum((0, 1)); acc[n][1] += out.shape[0] * out.shape[1]
        return f
    hs = [m.register_forward_hook(hook(n)) for n, m in nodes.items()]
    correct = total = 0
    for x, y in loader:
        x, y = x.to(dev).float(), y.to(dev); functional.reset_net(model)
        correct += (logits(model, x).argmax(1) == y).sum().item(); total += y.numel()
    for h in hs: h.remove()
    rates = {n: (s / c).cpu() for n, (s, c) in acc.items()}   # per-neuron firing rate
    return correct / total, rates

def main():
    p = argparse.ArgumentParser(); p.add_argument("--demo", action="store_true")
    p.add_argument("--T", type=int, nargs="+", default=[2, 5, 10, 12, 16, 20]); p.add_argument("--out", default="results/ptq_w8.csv")
    a = p.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"; rows = []
    for T in a.T:
        m, ld = (demo(T) if a.demo else (load_model(T), test_loader(T)))
        m = m.to(dev).eval(); res = {k: evaluate(mm.to(dev).eval(), ld, dev) for k, mm in [("fp32", m), ("w8", w8(m))]}
        for n in res["fp32"][1]:
            r0, r1 = res["fp32"][1][n], res["w8"][1][n]
            rows.append(dict(T=T, layer=n, acc_fp32=res["fp32"][0], acc_w8=res["w8"][0],
                             rate_fp32=r0.mean().item(), rate_w8=r1.mean().item(),
                             dead_fp32=(r0 == 0).float().mean().item(), dead_w8=(r1 == 0).float().mean().item(),
                             emd=wasserstein_distance(r0.numpy(), r1.numpy()), demo=a.demo))
        print(f"T={T}: acc fp32 {res['fp32'][0]:.4f}  w8 {res['w8'][0]:.4f}")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f: w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
    print(f"wrote {a.out} ({'DEMO: harness test, not a result' if a.demo else 'trained models'})")

def demo(T):  # untrained stand-in + random data: checks the plumbing only
    from spikingjelly.activation_based import layer
    m = nn.Sequential(layer.Conv2d(2, 8, 3, padding=1), neuron.LIFNode(tau=2., v_threshold=0.05), layer.Conv2d(8, 8, 3, padding=1),
                      neuron.LIFNode(tau=2., v_threshold=0.05), layer.AdaptiveAvgPool2d(1), layer.Flatten(), layer.Linear(8, 11))
    functional.set_step_mode(m, "m")
    ds = torch.utils.data.TensorDataset((torch.rand(32, T, 2, 32, 32) < 0.3).float(), torch.randint(0, 11, (32,)))
    return m, torch.utils.data.DataLoader(ds, batch_size=8)

if __name__ == "__main__": main()
