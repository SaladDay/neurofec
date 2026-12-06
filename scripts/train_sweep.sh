#!/usr/bin/env bash
# Seven-configuration training sweep, one configuration per GPU (GPUs 1-7).
# Each run: supervised warm start -> QAT-PPO -> integer CRN-ES; outputs land in runs/sweep/<name>/.
set -euo pipefail

mkdir -p runs/sweep
COMMON="--iters 120 --es-iters 120 --es-pop 128 --batch-size 4096 --minibatch-envs 1024 --horizon 240 --bptt-len 30 --eval-every 20 --lr-actor 0.30 --lr-critic 2e-3 --shift1 8 --shift2 9 --shift3 9 --h-alphas 224,112,32,8"

# GPU 1: balanced reward weights
python3 ml/train_proxy_neurofec.py --gpu 1 --out-dir runs/sweep/c1_balanced $COMMON --seed 50921 --warmstart-steps 90 --b3-parity-init -72 \
  --bw-weight 3.4 --freeze-weight 16.0 --unrec-weight 20.0 --q-weight 2.8 --ovhd-weight 1.6 --clean-ovhd-weight 26.0 --cong-ovhd-weight 18.0 --quiet-ovhd-weight 7.5 --span-weight 0.16 \
  > runs/sweep/c1_balanced.log 2>&1 &

# GPU 2: burst-weighted rewards (this run produced weights/neurofec_proxy_20kb.bin)
python3 ml/train_proxy_neurofec.py --gpu 2 --out-dir runs/sweep/c2_burst $COMMON --seed 50922 --warmstart-steps 90 --b3-parity-init -72 \
  --bw-weight 3.8 --freeze-weight 20.0 --unrec-weight 25.0 --q-weight 2.6 --ovhd-weight 1.25 --clean-ovhd-weight 28.0 --cong-ovhd-weight 20.0 --quiet-ovhd-weight 7.0 --span-weight 0.12 \
  > runs/sweep/c2_burst.log 2>&1 &

# GPU 3: higher overhead penalty
python3 ml/train_proxy_neurofec.py --gpu 3 --out-dir runs/sweep/c3_lean $COMMON --seed 50923 --warmstart-steps 90 --b3-parity-init -72 \
  --bw-weight 3.3 --freeze-weight 15.0 --unrec-weight 19.0 --q-weight 3.0 --ovhd-weight 2.3 --clean-ovhd-weight 28.0 --cong-ovhd-weight 20.0 --quiet-ovhd-weight 9.0 --span-weight 0.22 \
  > runs/sweep/c3_lean.log 2>&1 &

# GPU 4: congestion-weighted rewards
python3 ml/train_proxy_neurofec.py --gpu 4 --out-dir runs/sweep/c4_congestion $COMMON --seed 50924 --warmstart-steps 90 --b3-parity-init -72 \
  --bw-weight 3.5 --freeze-weight 17.5 --unrec-weight 22.0 --q-weight 3.8 --ovhd-weight 1.5 --clean-ovhd-weight 30.0 --cong-ovhd-weight 26.0 --quiet-ovhd-weight 8.5 --q-ovhd-mult 4.5 --span-weight 0.18 \
  > runs/sweep/c4_congestion.log 2>&1 &

# GPU 5: no warm start, from-scratch RL control
python3 ml/train_proxy_neurofec.py --gpu 5 --out-dir runs/sweep/c5_scratch $COMMON --seed 50925 --warmstart-steps 0 --b3-parity-init 10 --lr-actor 0.45 \
  --bw-weight 3.6 --freeze-weight 18.0 --unrec-weight 22.0 --q-weight 2.8 --ovhd-weight 1.5 --clean-ovhd-weight 26.0 --cong-ovhd-weight 18.0 --quiet-ovhd-weight 7.5 --span-weight 0.16 \
  > runs/sweep/c5_scratch.log 2>&1 &

# GPU 6: no warm start, higher overhead penalty
python3 ml/train_proxy_neurofec.py --gpu 6 --out-dir runs/sweep/c6_scratch_lean $COMMON --seed 50926 --warmstart-steps 0 --b3-parity-init 5 --lr-actor 0.45 \
  --bw-weight 3.4 --freeze-weight 16.0 --unrec-weight 20.0 --q-weight 3.0 --ovhd-weight 2.1 --clean-ovhd-weight 28.0 --cong-ovhd-weight 20.0 --quiet-ovhd-weight 8.5 --span-weight 0.20 \
  > runs/sweep/c6_scratch_lean.log 2>&1 &

# GPU 7: freeze-weighted rewards
python3 ml/train_proxy_neurofec.py --gpu 7 --out-dir runs/sweep/c7_freeze $COMMON --seed 50927 --warmstart-steps 90 --b3-parity-init -72 \
  --bw-weight 4.0 --freeze-weight 24.0 --unrec-weight 28.0 --q-weight 2.5 --ovhd-weight 1.0 --clean-ovhd-weight 30.0 --cong-ovhd-weight 22.0 --quiet-ovhd-weight 7.5 --span-weight 0.10 \
  > runs/sweep/c7_freeze.log 2>&1 &

wait
chmod -R a+rX runs/sweep
echo "All 7 sweep runs finished."
