"""Step 1 of the INT8 study: post-training weight quantisation (W8, and lower bit-widths) of the trained FP32 SNN.

Question: does INT8 change the SNN's firing behaviour (and so the energy model's inputs), not just accuracy?
For each T: evaluate FP32 and W8 (per-channel symmetric INT8 weights, fake-quantised) on the test set and
record accuracy, per-layer firing rate, dead-neuron fraction, and the Earth Mover's Distance between the
FP32 and INT8 per-neuron firing-rate distributions (Smith et al., arXiv:2604.14487).
Membrane-potential quantisation (W8U8) and QAT are the next steps; this script does W8 PTQ only.

    python ptq_snn.py --demo                       # harness check on a stand-in model (NOT a result)
    python ptq_snn.py --pipeline <snn_pipeline dir> --runs <runs dir> --cache <binned_cache dir> --seeds 0 1 2
"""
import argparse, copy, csv, os
import torch, torch.nn as nn
from scipy.stats import wasserstein_distance
from spikingjelly.activation_based import functional, neuron

# ---------- snn_pipeline wiring (imported from a local copy; the pipeline itself is not in this repo) ----------
ARGS = None

def load_model(T, seed=0):
    """Trained FP32 SNN for timestep T: best-validation checkpoint runs/snn_T{T}_s{seed}_w1.pt."""
    import sys; sys.path.insert(0, ARGS.pipeline); from src.models import build
    m = build("snn"); ck = torch.load(os.path.join(ARGS.runs, f"snn_T{T}_s{seed}_w1.pt"), map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model"]); return m.eval()

def test_loader(T):
    """DVS128 Gesture test split, pre-binned at T: {cache}/T{T}_test.pt with X [N,T,2,64,64], y [N]."""
    rec = torch.load(os.path.join(ARGS.cache, f"T{T}_test.pt"), weights_only=False)
    return torch.utils.data.DataLoader(torch.utils.data.TensorDataset(rec["X"], rec["y"]), batch_size=ARGS.batch)

def logits(model, x):
    """x is [B,T,C,H,W]; the pipeline SNN takes [T,B,C,H,W] and returns time-averaged logits [B,K]."""
    return model(x.transpose(0, 1))

# ---------- quantisation + measurement ----------
@torch.no_grad()
def wq(model, bits=8):
    """Per-output-channel symmetric weight fake-quantisation. Per-channel scales commute with eval-mode BN,
    so this equals quantising the BN-folded weights (only the BN bias stays in float)."""
    m, q = copy.deepcopy(model), 2 ** (bits - 1) - 1
    for mod in m.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            w = mod.weight; s = w.abs().flatten(1).amax(1).clamp_min(1e-12) / q
            s = s.view(-1, *[1] * (w.dim() - 1)); w.copy_((w / s).round().clamp(-q, q) * s)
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
    global ARGS
    p = argparse.ArgumentParser(); p.add_argument("--demo", action="store_true")
    p.add_argument("--pipeline", default="snn_pipeline"); p.add_argument("--runs", default="runs"); p.add_argument("--cache", default="binned_cache")
    p.add_argument("--seeds", type=int, nargs="+", default=[0]); p.add_argument("--batch", type=int, default=16)
    p.add_argument("--bits", type=int, nargs="+", default=[8])
    p.add_argument("--T", type=int, nargs="+", default=[2, 5, 10, 12, 16, 20]); p.add_argument("--out", default="ptq_weights.csv")
    a = ARGS = p.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"; rows = []
    for T, seed in [(T, sd) for T in a.T for sd in a.seeds]:
        m, ld = (demo(T) if a.demo else (load_model(T, seed), test_loader(T)))
        m = m.to(dev).eval(); acc0, r0s = evaluate(m, ld, dev)
        for b in a.bits:
            acc1, r1s = evaluate(wq(m, b).to(dev).eval(), ld, dev)
            for n in r0s:
                r0, r1 = r0s[n], r1s[n]
                rows.append(dict(T=T, seed=seed, bits=b, layer=n, acc_fp32=acc0, acc_q=acc1,
                                 rate_fp32=r0.mean().item(), rate_q=r1.mean().item(),
                                 dead_fp32=(r0 == 0).float().mean().item(), dead_q=(r1 == 0).float().mean().item(),
                                 emd=wasserstein_distance(r0.numpy(), r1.numpy()), demo=a.demo))
            print(f"T={T} s{seed} W{b}: acc fp32 {acc0:.4f}  quant {acc1:.4f}", flush=True)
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
