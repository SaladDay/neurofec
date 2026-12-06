# NeuroFEC

[中文](README_zh.md)

NeuroFEC adds learned forward error correction to WebRTC without touching the browser. A transparent proxy on each end protects outgoing video with Cauchy GF(256) parity, and a 20 KB integer-only recurrent network decides, frame by frame, how much parity to send.

- **No browser changes.** Chrome's UDP traffic is redirected to the proxy with `iptables` DNAT. The proxy classifies packets from plaintext RTP headers and never decrypts DTLS or SRTP.
- **20,476-byte controller.** An INT8 recurrent network with integer-only inference, about 3 µs per frame on one CPU core, no GPU.
- **Bit-exact deployment.** The C inference code and the Python reference implementation ([`ml/fixed_point.py`](ml/fixed_point.py)) produce identical outputs on 1,000 of 1,000 test vectors, on x86-64 and Apple Silicon.

## Results

All runs use unmodified Google Chrome 153 on Linux 5.15. Each run sends one 720p30 WebRTC video stream between three network namespaces, with link conditions set by `tc netem` and `tc tbf`. The test page adds the same SDP bitrate hints to every method (`x-google-start-bitrate=2000`, `x-google-max-bitrate=3200`). We measured 10 network conditions, and each method in the tables ran 3 times per condition. The freeze rate is the growth of Chrome's `totalFreezesDuration` (from `RTCInboundRtpStreamStats`) divided by the measurement window, which is 15 to 20 s depending on the condition.

| Method | Freeze, 10 conditions | Freeze, 4 burst-loss conditions | Avg. resolution | Parity on clean links |
|---|---:|---:|---:|---:|
| Stock Chrome | 5.96% | 9.43% | 586p | 0.0% |
| Proxy without parity | 5.86% | 10.02% | 579p | 0.0% |
| Fixed 20% parity | 6.74% | 8.16% | 582p | 19.9% |
| Fixed 35% parity | 5.60% | 4.54% | 624p | 35.2% |
| NeuroFEC, hidden state reset each frame | 5.88% | 6.78% | 604p | 2.8% |
| **NeuroFEC** | **3.52%** | **3.00%** | **611p** | **0.7%** |

The four burst-loss conditions are the 145 ms, 220 ms, 80 ms and satellite-handoff rows below. "Clean links" means the five conditions without forward random loss: clean, near capacity, bandwidth drop without loss, competing TCP and reverse-only loss. Stock Chrome negotiated RED/ULPFEC but sent no FEC packets in any run, so its loss recovery relied on NACK retransmission. The table lists the main methods; per-run records for every method are in [`results/chrome153/`](results/chrome153).

Freeze rate per condition, mean ± std over 3 runs:

| Condition | Stock Chrome | Fixed 35% parity | NeuroFEC |
|---|---:|---:|---:|
| Clean, 24 ms RTT | 0.00 ± 0.00% | 0.00 ± 0.00% | 0.00 ± 0.00% |
| Near capacity, 40 ms, 3 Mbps | 0.75 ± 0.65% | 0.00 ± 0.00% | 0.85 ± 0.74% |
| 145 ms, 8% burst loss | 5.95 ± 4.92% | 2.37 ± 0.84% | 2.63 ± 0.43% |
| 220 ms, 12% burst loss | 16.98 ± 0.63% | 7.55 ± 2.04% | 3.54 ± 1.12% |
| 80 ms, 13.7% burst loss | 11.89 ± 5.17% | 5.44 ± 3.03% | 2.00 ± 1.22% |
| Satellite handoff with burst loss, 65 to 105 ms | 2.88 ± 2.51% | 2.80 ± 2.48% | 3.82 ± 0.86% |
| Bandwidth drop, no loss | 13.62 ± 1.45% | 18.09 ± 2.12% | 13.88 ± 0.84% |
| Bandwidth drop with burst loss | 3.77 ± 1.79% | 17.06 ± 0.56% | 3.10 ± 1.14% |
| Competing bulk TCP (CUBIC) | 3.73 ± 3.49% | 2.70 ± 2.36% | 5.39 ± 1.09% |
| 10% reverse-path loss | 0.00 ± 0.00% | 0.00 ± 0.00% | 0.00 ± 0.00% |

Generalization checks, one run each:

| Check | Condition | Stock Chrome | Fixed 35% parity | NeuroFEC |
|---|---|---:|---:|---:|
| Clip not used for model selection | Clean, 24 ms | 0.00% | 0.00% | 0.00% |
| | 220 ms, 12% burst loss | 21.90% | 2.51% | 3.08% |
| | Bandwidth drop, no loss | 7.57% | 23.65% | 13.16% |
| H.264 (OpenH264) instead of VP8 | Clean, 24 ms | 0.00% | 0.00% | 0.00% |
| | 220 ms, 12% burst loss | 17.70% | 6.52% | 4.39% |
| | Bandwidth drop, no loss | 1.60% | 7.30% | 2.51% |

## How it works

```
Chrome (send) ─DNAT─> TX proxy ──── link ────> RX proxy ─DNAT─> Chrome (receive)
                         ^                        │
                         └── 50 Hz feedback ──────┘
```

The TX proxy forwards media packets immediately and detects frame boundaries from RTP headers. After each frame is forwarded, the controller reads 16 integer features and sets the parity for that frame:

- loss rate at two time scales
- last burst length and its moving average
- queueing delay and its trend
- RTT and its variation
- delivery shortfall, unrecovered loss and recovery ratio
- frame size in packets and relative to the mean
- current parity, feedback age and send rate

Most of these come from the RX proxy, which sends a 44-byte feedback message every 20 ms. The controller outputs a parity ratio and a window span of 1 to 3 frames. The RX proxy repairs lost packets from parity and releases them to Chrome after a short, bounded reordering hold. STUN, DTLS and RTCP pass through untouched.

The network is `(16 features + 32 hidden) -> 112 -> 112 -> 3` in INT8 weights with INT32 accumulation and shift-based requantization. Two outputs set the parity ratio and the span; the third, a rate trim, is not used by the proxy. The 32-unit hidden state is split into four bands with different update rates. The fastest band tracks roughly the current frame, and the slowest keeps about one second of history at 30 fps. Resetting the hidden state every frame raises the average freeze rate from 3.52% to 5.88%.

## Training

Training runs in a vectorized closed-loop environment on the GPU. It models Chrome's GCC rate control, `tc tbf` queueing and tail drop, Gilbert-Elliott burst loss, the hybrid GF(256) decoder and feedback delayed by up to 300 ms. Each GPU runs 4,096 links in parallel across 8 training regimes. The 16 features use the same formulas as the C proxy.

**Stage 1: supervised warm start.** Parity between 1% and 8% costs bandwidth but cannot repair bursts of four or five packets, so reward dips in that range. Reinforcement learning from scratch tends to settle at zero parity. The actor first imitates a loss-proportional parity schedule for 90 steps, which places it past the dip.

**Stage 2: quantization-aware PPO.** The actor's forward pass applies the same integer shifts as the C code, with straight-through gradients and truncated backpropagation through time over 30 frames. The critic additionally sees the current training regime. It is discarded at deployment.

**Stage 3: integer evolution strategies.** The PPO policy is frozen to INT8 and refined directly in integer weight space. A single batched matrix multiply evaluates 128 antithetic candidates on 64 environments that share random seeds. The objective is the deployed integer forward pass, so there is no quantization gap between training and deployment.

**Stage 4: selection in Chrome.** Seven configurations were trained on seven RTX 5090 GPUs ([`scripts/train_sweep.sh`](scripts/train_sweep.sh)). Candidates were screened against stock Chrome in real Chrome under 5 of the 10 benchmark conditions, using the main benchmark clip. The best one is [`weights/neurofec_proxy_20kb.bin`](weights/neurofec_proxy_20kb.bin) (SHA-256 `f4299ce9…6d1e2f`).

## Usage

### Build and verify

```bash
make
./build/parity_check weights/neurofec_proxy_20kb.bin weights/parity_vectors_proxy_20kb.bin
```

`parity_check` tests the GF(256) codec, compares C inference against the Python reference on 1,000 vectors, and reports per-frame inference time.

### Run the proxy

Run one proxy on each host. `--local-bind` is where Chrome's redirected packets arrive, and `--wan-bind` / `--wan-peer` connect the two proxies:

```bash
# sender host 10.0.0.1
./build/neurofec_udp_proxy --role tx --mode neurofec --weights weights/neurofec_proxy_20kb.bin \
  --local-bind 10.0.0.1:40000 --wan-bind 10.0.0.1:41000 --wan-peer 10.0.0.2:41000
iptables -t nat -A OUTPUT -p udp -d 10.0.0.2 ! --dport 41000 -j DNAT --to-destination 10.0.0.1:40000

# receiver host 10.0.0.2
./build/neurofec_udp_proxy --role rx --mode neurofec \
  --local-bind 10.0.0.2:40000 --wan-bind 10.0.0.2:41000 --wan-peer 10.0.0.1:41000
iptables -t nat -A OUTPUT -p udp -d 10.0.0.1 ! --dport 41000 -j DNAT --to-destination 10.0.0.2:40000
```

[`bench/chrome_webrtc_harness.py`](bench/chrome_webrtc_harness.py) sets up exactly this inside network namespaces.

### Train

Requires PyTorch and a CUDA GPU (it falls back to CPU, which is only practical for smoke tests). `--batch-size` must be at least 1024, because the warm start samples 1024 links. The configuration that produced the released weights:

```bash
python3 ml/train_proxy_neurofec.py --gpu 0 --out-dir runs/c2_burst --seed 50922 \
  --iters 120 --es-iters 120 --es-pop 128 --batch-size 4096 --minibatch-envs 1024 \
  --horizon 240 --bptt-len 30 --eval-every 20 --lr-actor 0.30 --lr-critic 2e-3 \
  --shift1 8 --shift2 9 --shift3 9 --h-alphas 224,112,32,8 \
  --warmstart-steps 90 --b3-parity-init -72 \
  --bw-weight 3.8 --freeze-weight 20.0 --unrec-weight 25.0 --q-weight 2.6 --ovhd-weight 1.25 \
  --clean-ovhd-weight 28.0 --cong-ovhd-weight 20.0 --quiet-ovhd-weight 7.0 --span-weight 0.12
```

The run writes the final weights `neurofec_proxy_20kb.bin`, their parity vectors `parity_vectors_20kb.bin`, the best intermediate checkpoint `best_weights.bin` and `train_summary.json` to `--out-dir`. Check the result with `parity_check` as above. `scripts/train_sweep.sh` runs all seven configurations on GPUs 1 to 7.

### Benchmark in Chrome

Requires Linux, root, `google-chrome`, `iproute2`, `iptables`, `iperf3` (for the competing-TCP condition) and `ffmpeg`. Test clips are not distributed. Stamp a clip of up to 17 s with frame IDs first; it is looped twice, and `--repeat 1` accepts clips up to 34 s:

```bash
python3 scripts/prepare_chrome_clips.py --input your_clip.mp4 --out traces/chrome/clip_24s

# one condition, one method
sudo python3 bench/chrome_webrtc_harness.py --scenario transpacific_220ms --mode neurofec \
  --weights weights/neurofec_proxy_20kb.bin --video traces/chrome/clip_24s.mjpeg --out-dir runs/one

# every condition x every method, 3 trials, method order rotated each trial
sudo python3 bench/run_full_chrome_eval.py --weights weights/neurofec_proxy_20kb.bin \
  --video traces/chrome/clip_24s.mjpeg --out-root runs/full --trials 3
```

The published records follow the same design but were collected in two batches: one trial with video recording (`t0_runs.json`) and two without (`t12_runs.json`, order rotated in its second trial). `merged_n3_summary.json` and `video_psnr_ssim.json` are summaries computed from those records.

[`scripts/eval_chrome_video.py`](scripts/eval_chrome_video.py) computes frame-aligned and 30 Hz timeline PSNR/SSIM from a recorded WebM against `clip_24s_ref.mp4`. It needs ffmpeg 5.1 or newer.

## Limitations

- **Bandwidth overhead under burst loss.** On the four burst-loss conditions NeuroFEC sends 9.18 MB per run on average against 5.34 MB for stock Chrome. The extra bytes come from parity and from Chrome keeping a higher bitrate once loss is repaired. The link needs headroom for this.
- **Competing bulk TCP.** Freeze rises to 5.39% against 3.73% for stock Chrome. CUBIC's periodic tail drops trigger short parity bursts that recover nothing but still engage the receiver's reordering hold.
- **Sudden bandwidth drops.** Without loss, NeuroFEC roughly matches stock Chrome on the main clip (13.88% against 13.62%) but is worse on the held-out clip (13.16% against 7.57%) and with H.264 (2.51% against 1.60%), both single runs.
- **Lossless long-RTT links.** The training regimes include no lossless link above 140 ms RTT. An offline sweep of the released weights at zero loss (not included in this repository) shows proactive parity rising above 120 ms RTT, to about 24% at 220 ms.
- **Feedback traffic.** The 50 Hz feedback channel adds about 33 kbit/s on the reverse path.
- **Satellite handoff.** Mean freeze is about 1 point higher than stock Chrome (3.82% against 2.88%), though with lower variance.
- **Scope.** All conditions are produced with `tc` on one Linux host; there are no measurements on public Internet paths. Model selection used 5 of the 10 benchmark conditions on the main clip, so the benchmark is not independent of selection; the held-out clip check changes the video but not the conditions.

## Repository layout

```
src/        proxy, GF(256) codec, parity checker, video metric evaluator (C)
include/    weight format and integer inference (header-only C)
ml/         training environment, PPO and ES (PyTorch), Python reference inference
bench/      Chrome benchmark harness and full evaluation runner
scripts/    training sweep, clip preparation, video metrics
weights/    released controller and its parity vectors
results/    per-run records and summaries of the published benchmark
```

## License

[MIT](LICENSE)
