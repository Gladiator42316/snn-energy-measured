# snn-energy-measured

**Status: in progress.** This is a follow-up to our SNN energy study (manuscript in preparation, VIT Chennai).

## Question

Our study prices SNN and CNN energy with an analytical 45 nm proxy. It counts membrane-state traffic, the leak and SRAM size. Under that proxy, the SNN beats its matched CNN only up to a certain number of timesteps.

The proxy models an event-driven accelerator. A GPU runs dense kernels, so spike sparsity should save little there. This repo measures real GPU energy for the same trained models, to see how far a GPU's numbers sit from the proxy's ordering.

## Method

- **What is measured:** NVML board energy (`nvmlDeviceGetTotalEnergyConsumption`). If the counter is unavailable, the script integrates power samples instead.
- **How a run works:** each configuration runs for a fixed time window, not a fixed count, because NVML updates slowly. The order of configurations is shuffled.
- **Settling the GPU:** each window is preceded by a warm-up, and every inference is synchronised.
- **Idle power:** measured before and after the runs and averaged. Results are reported both as total energy and as dynamic energy, with idle subtracted.
- **Configurations:** trained SNN at T = 5 and T = 20, and CNN-F. Batch size 1. Membrane state is reset for each inference.

## Step 2: INT8 firing-rate drift (`ptq_snn.py`)

Our study modelled the INT8 SNN but never quantised a real one. This step quantises the trained SNN's weights to INT8 (per-channel, symmetric). It then measures the following against FP32 at each T:

- accuracy
- firing rate per layer
- dead-neuron fraction
- Earth Mover's Distance between the firing distributions

Using Earth Mover's Distance to measure firing drift follows Smith et al., arXiv:2604.14487.

Next: quantisation-aware training with INT8 weights and membrane potentials.

## Results

### Step 2: weight quantisation (done 15 Dec 2026)

Raw data: `ptq_weights.csv`, one row per T × seed × bit-width × layer.

**Setup**
- The trained SNNs from our study: 8 timestep counts (T = 2–60) × 3 seeds = 24 models.
- Data: the DVS128 Gesture test split (264 samples).
- Quantisation: per-channel symmetric weights, post-training, with no retraining.
- Sanity check: FP32 accuracy reproduced the original training logs exactly for all 24 models.

| Weights | Accuracy change (mean, min to max) | Firing-rate change per layer (mean, max) |
|---|---|---|
| INT8 | −0.4 pp (−1.9 to +1.1) | 0.14 %, 0.42 % |
| INT6 | −1.0 pp (−3.4 to +1.9) | 0.52 %, 2.3 % |
| INT4 | −17.1 pp (−48.9 to +6.1) | 2.8 %, 13.3 % |

**What this shows so far**
- INT8 weights barely move the firing rates. The energy model's inputs are essentially unchanged.
- At 4 bits, accuracy collapses while firing rates move only a few percent. Firing rate alone is therefore a poor signal of quantisation damage.
- Changes of ±1–2 pp are within the noise of 3 seeds and 264 test samples (1 sample = 0.38 pp).

**Not yet done**
- Quantising the membrane state (W8U8).
- Quantisation-aware training.
- Feeding these rates through the energy model.

### Step 1: GPU energy

Not yet measured. It needs a GPU run, and nothing is reported here until `energy_raw.csv` comes from the trained models.

## Known limits

- This is GPU board energy, so it covers the whole board, not a per-layer or per-operation breakdown.
- Measurements were taken on a shared cloud T4.
- A GPU does not represent the neuromorphic hardware that the proxy models.

## Run

```
pip install pynvml scipy spikingjelly==0.0.0.0.14   # version the models were trained with
python measure_energy.py --demo
python measure_energy.py --pipeline <pipeline dir> --runs <runs dir> --cache <binned_cache dir>
python ptq_snn.py --demo
python ptq_snn.py --pipeline <pipeline dir> --runs <runs dir> --cache <binned_cache dir> --T 2 5 10 12 16 20 40 60 --seeds 0 1 2 --bits 8 6 4
```
