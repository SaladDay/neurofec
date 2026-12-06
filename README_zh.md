# NeuroFEC

[English](README.md)

NeuroFEC 在不改动浏览器的前提下，为 WebRTC 加入一套由神经网络控制的前向纠错。收发两端各运行一个透明代理，用 GF(256) 柯西码为发出的视频生成冗余包；每一帧发送多少冗余，由一个 20 KB、只用整数运算的循环神经网络决定。

- **不改浏览器。** Chrome 的 UDP 流量通过 `iptables` DNAT 转给代理。代理只读取明文的 RTP 包头来分类数据包，不解密 DTLS 或 SRTP。
- **20,476 字节的控制器。** INT8 循环神经网络，推理只用整数运算，单个 CPU 核心上每帧约 3 微秒，不需要 GPU。
- **训练与部署逐位一致。** C 推理代码与 Python 参考实现（[`ml/fixed_point.py`](ml/fixed_point.py)）在 1,000 组测试向量上的输出完全相同，x86-64 和 Apple Silicon 上均已验证。

## 测试结果

所有测试都使用未修改的 Google Chrome 153，运行在 Linux 5.15 上。每次测试在三个网络命名空间之间传输一路 720p30 的 WebRTC 视频，链路条件由 `tc netem` 和 `tc tbf` 设置。测试页面为所有方法加上相同的 SDP 码率提示（`x-google-start-bitrate=2000`，`x-google-max-bitrate=3200`）。测试覆盖 10 种网络条件，表中每种方法在每种条件下运行 3 次。卡顿占比为 Chrome `RTCInboundRtpStreamStats` 中 `totalFreezesDuration` 的增量除以测量窗口，窗口长度随网络条件不同在 15 到 20 秒之间。

| 方法 | 卡顿占比，10 种条件 | 卡顿占比，4 种突发丢包条件 | 平均分辨率 | 干净链路上的冗余比例 |
|---|---:|---:|---:|---:|
| 原版 Chrome | 5.96% | 9.43% | 586p | 0.0% |
| 只接入代理、不加冗余 | 5.86% | 10.02% | 579p | 0.0% |
| 固定 20% 冗余 | 6.74% | 8.16% | 582p | 19.9% |
| 固定 35% 冗余 | 5.60% | 4.54% | 624p | 35.2% |
| NeuroFEC，每帧清零隐藏状态 | 5.88% | 6.78% | 604p | 2.8% |
| **NeuroFEC** | **3.52%** | **3.00%** | **611p** | **0.7%** |

4 种突发丢包条件是下表中的 145 ms、220 ms、80 ms 和卫星切换四行。“干净链路”指正向没有随机丢包的 5 种条件：无损链路、接近带宽上限、无丢包的带宽骤降、与 TCP 竞争、仅反向丢包。原版 Chrome 协商了 RED/ULPFEC，但在所有测试中都没有发送 FEC 包，丢包恢复依赖 NACK 重传。上表只列出主要方法，所有方法的逐次记录见 [`results/chrome153/`](results/chrome153)。

各网络条件下的卡顿占比，3 次运行的均值 ± 标准差：

| 网络条件 | 原版 Chrome | 固定 35% 冗余 | NeuroFEC |
|---|---:|---:|---:|
| 无损链路，24 ms 往返时延 | 0.00 ± 0.00% | 0.00 ± 0.00% | 0.00 ± 0.00% |
| 接近带宽上限，40 ms，3 Mbps | 0.75 ± 0.65% | 0.00 ± 0.00% | 0.85 ± 0.74% |
| 145 ms，8% 突发丢包 | 5.95 ± 4.92% | 2.37 ± 0.84% | 2.63 ± 0.43% |
| 220 ms，12% 突发丢包 | 16.98 ± 0.63% | 7.55 ± 2.04% | 3.54 ± 1.12% |
| 80 ms，13.7% 突发丢包 | 11.89 ± 5.17% | 5.44 ± 3.03% | 2.00 ± 1.22% |
| 卫星切换叠加突发丢包，65 至 105 ms | 2.88 ± 2.51% | 2.80 ± 2.48% | 3.82 ± 0.86% |
| 带宽骤降，无丢包 | 13.62 ± 1.45% | 18.09 ± 2.12% | 13.88 ± 0.84% |
| 带宽骤降叠加突发丢包 | 3.77 ± 1.79% | 17.06 ± 0.56% | 3.10 ± 1.14% |
| 与大流量 TCP（CUBIC）竞争 | 3.73 ± 3.49% | 2.70 ± 2.36% | 5.39 ± 1.09% |
| 10% 反向丢包 | 0.00 ± 0.00% | 0.00 ± 0.00% | 0.00 ± 0.00% |

泛化检查，各运行 1 次：

| 检查项 | 网络条件 | 原版 Chrome | 固定 35% 冗余 | NeuroFEC |
|---|---|---:|---:|---:|
| 换用未参与模型筛选的视频 | 无损链路，24 ms | 0.00% | 0.00% | 0.00% |
| | 220 ms，12% 突发丢包 | 21.90% | 2.51% | 3.08% |
| | 带宽骤降，无丢包 | 7.57% | 23.65% | 13.16% |
| 改用 H.264（OpenH264）编码 | 无损链路，24 ms | 0.00% | 0.00% | 0.00% |
| | 220 ms，12% 突发丢包 | 17.70% | 6.52% | 4.39% |
| | 带宽骤降，无丢包 | 1.60% | 7.30% | 2.51% |

## 工作原理

```
Chrome（发送）─DNAT─> 发送端代理 ──── 链路 ────> 接收端代理 ─DNAT─> Chrome（接收）
                          ^                          │
                          └────── 50 Hz 反馈 ────────┘
```

发送端代理立即转发媒体包，并根据 RTP 包头识别帧的边界。每一帧转发完成后，控制器读取 16 个整数特征，确定这一帧的冗余：

- 两个时间尺度上的丢包率
- 最近一次突发的长度及其滑动平均
- 排队时延及其变化趋势
- 往返时延及其波动
- 投递速率缺口、未恢复丢包和恢复比例
- 帧的包数，以及帧大小相对均值的比例
- 当前冗余比例、反馈时效和发送码率

其中大部分来自接收端代理每 20 毫秒发回的 44 字节反馈。控制器输出冗余比例，以及跨 1 到 3 帧的纠错窗口。接收端代理用冗余包恢复丢失的数据，经过一段有上限的短暂重排等待后交给 Chrome。STUN、DTLS 和 RTCP 数据包直接放行。

网络结构为 `(16 个特征 + 32 维隐藏状态) -> 112 -> 112 -> 3`，权重为 INT8，累加为 INT32，层间用移位完成重新量化。其中两个输出决定冗余比例和窗口跨度，第三个输出是码率调整量，代理没有使用。32 维隐藏状态分为四组，各组更新速率不同：最快的一组大致对应当前帧，最慢的一组在 30 fps 下保留约一秒的历史。如果每帧清零隐藏状态，平均卡顿占比从 3.52% 升至 5.88%。

## 训练

训练在 GPU 上的向量化闭环环境中进行。环境建模了 Chrome 的 GCC 码率控制、`tc tbf` 的排队与队尾丢包、Gilbert-Elliott 突发丢包、混合 GF(256) 解码，以及最长 300 毫秒的反馈时延。每张 GPU 并行运行 4,096 条链路，覆盖 8 类训练环境。16 个特征的计算公式与 C 代理相同。

**阶段一：监督式热启动。** 冗余比例在 1% 到 8% 之间时，冗余包占用了带宽，却不足以恢复连续四五个包的突发丢失，回报在这一区间出现低谷。从零开始的强化学习容易停在 0% 冗余。因此先让策略网络模仿一个按丢包率分配冗余的示范策略 90 步，使其越过这个低谷。

**阶段二：量化感知 PPO。** 策略网络的前向传播执行与 C 代码相同的整数移位，梯度通过直通估计器回传，并以 30 帧为长度做截断的时间反向传播。价值网络在训练时额外获得当前所属训练环境的信息，部署时不使用。

**阶段三：整数空间的进化策略。** PPO 训练结束后，策略冻结为 INT8 权重，再直接在整数权重空间中优化。一次批量矩阵乘同时评估 128 个正负对称的候选，64 个环境共享随机种子。优化目标就是部署时的整数前向计算，训练与部署之间不存在量化误差。

**阶段四：在 Chrome 中筛选。** 7 组配置分别在 7 张 RTX 5090 上训练（[`scripts/train_sweep.sh`](scripts/train_sweep.sh)）。候选模型使用主测试视频，在真实的 Chrome 中于 10 种测试条件里的 5 种下与原版对比，表现最好的一个即 [`weights/neurofec_proxy_20kb.bin`](weights/neurofec_proxy_20kb.bin)（SHA-256 `f4299ce9…6d1e2f`）。

## 使用方法

### 编译与校验

```bash
make
./build/parity_check weights/neurofec_proxy_20kb.bin weights/parity_vectors_proxy_20kb.bin
```

`parity_check` 测试 GF(256) 编解码，在 1,000 组向量上比对 C 推理与 Python 参考实现，并报告每帧推理耗时。

### 运行代理

两台主机各运行一个代理。`--local-bind` 接收 Chrome 被重定向的数据包，`--wan-bind` 和 `--wan-peer` 连接两端代理：

```bash
# 发送端主机 10.0.0.1
./build/neurofec_udp_proxy --role tx --mode neurofec --weights weights/neurofec_proxy_20kb.bin \
  --local-bind 10.0.0.1:40000 --wan-bind 10.0.0.1:41000 --wan-peer 10.0.0.2:41000
iptables -t nat -A OUTPUT -p udp -d 10.0.0.2 ! --dport 41000 -j DNAT --to-destination 10.0.0.1:40000

# 接收端主机 10.0.0.2
./build/neurofec_udp_proxy --role rx --mode neurofec \
  --local-bind 10.0.0.2:40000 --wan-bind 10.0.0.2:41000 --wan-peer 10.0.0.1:41000
iptables -t nat -A OUTPUT -p udp -d 10.0.0.1 ! --dport 41000 -j DNAT --to-destination 10.0.0.2:40000
```

[`bench/chrome_webrtc_harness.py`](bench/chrome_webrtc_harness.py) 在网络命名空间内做的就是同样的配置。

### 训练

需要 PyTorch 和一张 CUDA GPU；没有 GPU 时会退回 CPU，但只适合做冒烟测试。`--batch-size` 至少为 1024，因为热启动阶段会抽取 1024 条链路。发布权重所用的配置：

```bash
python3 ml/train_proxy_neurofec.py --gpu 0 --out-dir runs/c2_burst --seed 50922 \
  --iters 120 --es-iters 120 --es-pop 128 --batch-size 4096 --minibatch-envs 1024 \
  --horizon 240 --bptt-len 30 --eval-every 20 --lr-actor 0.30 --lr-critic 2e-3 \
  --shift1 8 --shift2 9 --shift3 9 --h-alphas 224,112,32,8 \
  --warmstart-steps 90 --b3-parity-init -72 \
  --bw-weight 3.8 --freeze-weight 20.0 --unrec-weight 25.0 --q-weight 2.6 --ovhd-weight 1.25 \
  --clean-ovhd-weight 28.0 --cong-ovhd-weight 20.0 --quiet-ovhd-weight 7.0 --span-weight 0.12
```

训练结束后，`--out-dir` 中会有最终权重 `neurofec_proxy_20kb.bin`、对应的校验向量 `parity_vectors_20kb.bin`、训练过程中最好的检查点 `best_weights.bin`，以及 `train_summary.json`。可以按上文用 `parity_check` 校验。`scripts/train_sweep.sh` 在 1 到 7 号 GPU 上同时运行全部 7 组配置。

### 在 Chrome 中测试

需要 Linux、root 权限、`google-chrome`、`iproute2`、`iptables`、`iperf3`（用于 TCP 竞争条件）和 `ffmpeg`。仓库不附带测试视频，先给一段不超过 17 秒的视频打上帧号；脚本会把视频循环两次，加 `--repeat 1` 时可用不超过 34 秒的视频：

```bash
python3 scripts/prepare_chrome_clips.py --input your_clip.mp4 --out traces/chrome/clip_24s

# 单个网络条件、单个方法
sudo python3 bench/chrome_webrtc_harness.py --scenario transpacific_220ms --mode neurofec \
  --weights weights/neurofec_proxy_20kb.bin --video traces/chrome/clip_24s.mjpeg --out-dir runs/one

# 全部条件 × 全部方法，3 轮，每轮调换方法顺序
sudo python3 bench/run_full_chrome_eval.py --weights weights/neurofec_proxy_20kb.bin \
  --video traces/chrome/clip_24s.mjpeg --out-root runs/full --trials 3
```

发布的记录采用相同的设计，但分两批采集：一轮带视频录制（`t0_runs.json`），两轮不录制（`t12_runs.json`，其中第二轮调换了顺序）。`merged_n3_summary.json` 和 `video_psnr_ssim.json` 是由这些记录计算出的汇总。

[`scripts/eval_chrome_video.py`](scripts/eval_chrome_video.py) 以 `clip_24s_ref.mp4` 为参考，从录制的 WebM 计算按帧号对齐的 PSNR/SSIM 和 30 Hz 时间线 PSNR/SSIM，需要 ffmpeg 5.1 或更新版本。

## 局限

- **突发丢包下的带宽开销。** 在 4 种突发丢包条件下，NeuroFEC 平均每次发送 9.18 MB，原版 Chrome 为 5.34 MB。多出的流量一部分是冗余包，另一部分来自丢包被修复后 Chrome 维持了更高的码率，因此链路需要留有余量。
- **与大流量 TCP 竞争。** 卡顿占比为 5.39%，高于原版 Chrome 的 3.73%。CUBIC 周期性的队尾丢包会触发短时冗余，这些冗余没有恢复任何数据包，却触发了接收端的重排等待。
- **带宽骤降。** 无丢包时，NeuroFEC 在主测试视频上与原版 Chrome 基本持平（13.88% 对 13.62%），但换用另一段视频（13.16% 对 7.57%）和改用 H.264（2.51% 对 1.60%）时更差，这两项各只运行了 1 次。
- **无丢包的长时延链路。** 训练环境中没有往返时延超过 140 ms 的无损链路。对发布权重做的离线扫描（扫描脚本不在本仓库中）显示，丢包为零时，往返时延超过 120 ms 后控制器会主动增加冗余，220 ms 时约为 24%。
- **反馈流量。** 50 Hz 的反馈通道在反向链路上增加约 33 kbit/s。
- **卫星切换。** 平均卡顿占比比原版 Chrome 高约 1 个百分点（3.82% 对 2.88%），但波动更小。
- **测试范围。** 所有网络条件都由同一台 Linux 主机上的 `tc` 产生，没有在公网路径上测量。模型筛选使用了主测试视频和 10 种测试条件中的 5 种，因此测试结果与筛选并不独立；换视频的检查换了视频，但网络条件没有换。

## 目录结构

```
src/        代理、GF(256) 编解码、逐位校验、视频质量评估（C）
include/    权重格式与整数推理（仅头文件的 C）
ml/         训练环境、PPO 与进化策略（PyTorch）、Python 参考推理
bench/      Chrome 测试框架与完整评测脚本
scripts/    训练扫描、测试视频准备、视频质量评估
weights/    发布的控制器权重及其校验向量
results/    已发布测试的逐次记录与汇总
```

## 许可证

[MIT](LICENSE)
