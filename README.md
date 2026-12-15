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

Not yet. Nothing here is a result until the CSVs in `results/` come from the trained checkpoints. `--demo` runs only check the harness.

## Known limits

- This is GPU board energy, so it covers the whole board, not a per-layer or per-operation breakdown.
- Measurements were taken on a shared cloud T4.
- A GPU does not represent the neuromorphic hardware that the proxy models.

## Run

```
pip install pynvml spikingjelly scipy
python measure_energy.py --demo
python measure_energy.py --ckpt-dir <runs dir>
python ptq_snn.py --demo
python ptq_snn.py --T 2 5 10 12 16 20
```
