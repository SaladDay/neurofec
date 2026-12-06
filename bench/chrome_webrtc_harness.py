#/usr/bin/env python3
"""
Real Unmodified Google Chrome 153 (libwebrtc) 3-Netns WebRTC Benchmark Harness.

Topology (strictly isolated ephemeral Linux network namespaces — zero host leakage):
  [nf_tx: 10.88.1.1/24] --v_tx <--> v_rtx-- [nf_rtr: 10.88.1.2 / 10.88.2.2] --v_rrx <--> v_rx-- [nf_rx: 10.88.2.1/24]
    - nf_tx  egress v_tx : tc netem (forward propagation delay + jitter + loss / gemodel)
    - nf_rtr egress v_rrx: tc tbf   (forward bottleneck rate + queue, updated ONLY via `tc qdisc change`)
    - nf_rx  egress v_rx : tc netem (reverse propagation delay + optional reverse loss)

Zero-HTTP-during-measurement invariant:
  Signaling runs over 10.88.{1,2}.2:18080 (inside nf_rtr) BEFORE impairments start.
  During [warmup_s + measure_s], Chrome TX/RX send ZERO HTTP requests; all stats and
  optional MediaRecorder blobs stay in memory until tc impairments are cleared at test end.

Transparent Drop-In Proxy Mode (for neurofec-udp):
  Uses netns-local `iptables -t nat -A OUTPUT` DNAT so unmodified Chrome TX/RX route
  all WebRTC UDP datagrams through neurofec_udp_proxy without Chrome patches or SDP hacks.
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import shutil
import signal
import socketserver
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Embedded HTML/JS pages for unmodified Google Chrome 153 TX & RX
# ---------------------------------------------------------------------------

COMMON_JS = r"""
const params = new URLSearchParams(window.location.search);
const WARMUP_MS = parseInt(params.get('warmup_ms') || '3000', 10);
const MEASURE_MS = parseInt(params.get('measure_ms') || '15000', 10);
const CODEC_PREF = (params.get('codec') || 'default').toLowerCase();
const RECORD_VIDEO = (params.get('record') || '1') === '1';
const START_BITRATE_KBPS = parseInt(params.get('start_kbps') || '2000', 10);
const MAX_BITRATE_KBPS = parseInt(params.get('max_kbps') || '3200', 10);
const BASE = window.location.origin;

function addStartBitrateSdp(sdp, startKbps, maxKbps) {
  if (!startKbps || startKbps <= 0) return sdp;
  const lines = sdp.split('\r\n');
  const videoPts = [];
  for (const l of lines) {
    const m = /^a=rtpmap:(\d+) (VP8|H264|VP9|AV1)\/90000/i.exec(l);
    if (m) videoPts.push(m[1]);
  }
  const out = [];
  const seenFmtp = new Set();
  for (const l of lines) {
    const fm = /^a=fmtp:(\d+) (.*)$/.exec(l);
    if (fm && videoPts.includes(fm[1])) {
      seenFmtp.add(fm[1]);
      out.push(l + ';x-google-start-bitrate=' + startKbps + ';x-google-max-bitrate=' + maxKbps);
    } else {
      out.push(l);
    }
  }
  const finalLines = [];
  for (const l of out) {
    finalLines.push(l);
    const m = /^a=rtpmap:(\d+) (VP8|H264|VP9|AV1)\/90000/i.exec(l);
    if (m && !seenFmtp.has(m[1])) {
      finalLines.push('a=fmtp:' + m[1] + ' x-google-start-bitrate=' + startKbps + ';x-google-max-bitrate=' + maxKbps);
    }
  }
  return finalLines.join('\r\n');
}

function applyCodecPreference(transceiver, codecPref) {
  if (!codecPref || codecPref === 'default') return;
  if (!RTCRtpSender.getCapabilities) return;
  const caps = RTCRtpSender.getCapabilities('video');
  if (!caps || !caps.codecs) return;
  const targetMime = 'video/' + codecPref;
  const primary = [];
  const helpers = [];
  const rest = [];
  for (const c of caps.codecs) {
    const m = (c.mimeType || '').toLowerCase();
    if (m === targetMime) {
      primary.push(c);
    } else if (m === 'video/rtx' || m === 'video/red' || m === 'video/ulpfec' || m === 'video/flexfec-03') {
      helpers.push(c);
    } else {
      rest.push(c);
    }
  }
  if (primary.length > 0) {
    try {
      transceiver.setCodecPreferences([...primary, ...helpers, ...rest]);
    } catch (e) {
      console.error('setCodecPreferences failed:', e);
    }
  }
}

async function postJSON(path, obj) {
  for (let attempt = 0; attempt < 5; attempt++) {
    try {
      const res = await fetch(BASE + path, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(obj),
      });
      if (res.ok) return true;
    } catch (e) {
      if (attempt === 4) throw e;
    }
    await new Promise(r => setTimeout(r, 120));
  }
  return false;
}

async function pollJSON(path, timeoutMs = 20000) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeoutMs) {
    try {
      const res = await fetch(BASE + path);
      if (res.status === 200) {
        return await res.json();
      }
    } catch (_) {}
    await new Promise(r => setTimeout(r, 50));
  }
  throw new Error('Timed out polling ' + path);
}

async function collectStatsSnapshot(pc, tRelMs) {
  const report = await pc.getStats();
  const snap = { t_ms: Math.round(tRelMs * 10) / 10, wall_ms: Date.now(), reports: {} };
  report.forEach((v, k) => {
    if (
      v.type === 'outbound-rtp' ||
      v.type === 'inbound-rtp' ||
      v.type === 'remote-inbound-rtp' ||
      v.type === 'remote-outbound-rtp' ||
      v.type === 'candidate-pair' ||
      v.type === 'transport' ||
      v.type === 'media-source' ||
      v.type === 'codec' ||
      v.type === 'local-candidate' ||
      v.type === 'remote-candidate'
    ) {
      snap.reports[k] = Object.assign({}, v);
    }
  });
  return snap;
}
"""

TX_HTML = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>NeuroFEC Chrome TX</title></head>
<body>
<video id="localVideo" autoplay playsinline muted width="1280" height="720"></video>
<pre id="log"></pre>
<script>
{COMMON_JS}

(async () => {{
  const logEl = document.getElementById('log');
  const log = (m) => {{ console.log('[TX]', m); logEl.textContent += m + '\\n'; }};
  const txData = {{
    role: 'tx',
    codec_pref: CODEC_PREF,
    user_agent: navigator.userAgent,
    offer_sdp: null,
    answer_sdp: null,
    ice_connected_wall_ms: null,
    start_wall_ms: null,
    stats: [],
    errors: [],
  }};

  try {{
    const stream = await navigator.mediaDevices.getUserMedia({{
      video: {{ width: {{ ideal: 1280 }}, height: {{ ideal: 720 }}, frameRate: {{ ideal: 30 }} }},
      audio: false,
    }});
    document.getElementById('localVideo').srcObject = stream;
    const track = stream.getVideoTracks()[0];
    txData.track_settings = track.getSettings();
    log('Got camera track: ' + JSON.stringify(txData.track_settings));

    const pc = new RTCPeerConnection({{
      iceServers: [],
      bundlePolicy: 'max-bundle',
      rtcpMuxPolicy: 'require',
    }});

    const transceiver = pc.addTransceiver(track, {{ direction: 'sendonly', streams: [stream] }});
    applyCodecPreference(transceiver, CODEC_PREF);

    const localCands = [];
    let candDoneResolve;
    const candDone = new Promise(r => candDoneResolve = r);
    pc.onicecandidate = (e) => {{
      if (e.candidate) {{
        localCands.push(e.candidate.toJSON());
      }} else {{
        candDoneResolve();
      }}
    }};

    const offer = await pc.createOffer();
    await pc.setLocalDescription(offer);
    await Promise.race([candDone, new Promise(r => setTimeout(r, 1500))]);

    txData.offer_sdp = pc.localDescription.sdp;
    await postJSON('/signal/offer', {{
      sdp: pc.localDescription.sdp,
      type: pc.localDescription.type,
      candidates: localCands,
    }});
    log('Posted offer (' + localCands.length + ' ICE cands)');

    const ans = await pollJSON('/signal/answer', 25000);
    txData.answer_sdp = ans.sdp;
    await pc.setRemoteDescription({{ type: ans.type, sdp: addStartBitrateSdp(ans.sdp, START_BITRATE_KBPS, MAX_BITRATE_KBPS) }});
    for (const c of (ans.candidates || [])) {{
      try {{ await pc.addIceCandidate(c); }} catch (e) {{ txData.errors.push('addIce: ' + e); }}
    }}
    log('Applied answer (' + (ans.candidates || []).length + ' remote cands)');

    await new Promise((resolve, reject) => {{
      const timer = setTimeout(() => reject(new Error('ICE connect timeout')), 20000);
      const check = () => {{
        if (pc.iceConnectionState === 'connected' || pc.iceConnectionState === 'completed') {{
          clearTimeout(timer);
          resolve();
        }}
      }};
      pc.oniceconnectionstatechange = check;
      check();
    }});

    txData.ice_connected_wall_ms = Date.now();
    await postJSON('/event/tx_ready', {{ wall_ms: txData.ice_connected_wall_ms }});
    log('ICE connected; entering zero-HTTP measurement window');

    const tStart = performance.now();
    txData.start_wall_ms = Date.now();
    const totalMs = WARMUP_MS + MEASURE_MS;

    // Sample RTCStatsReport at 5 Hz (in-memory only, zero network traffic)
    while (true) {{
      const elapsed = performance.now() - tStart;
      try {{
        txData.stats.push(await collectStatsSnapshot(pc, elapsed));
      }} catch (e) {{
        txData.errors.push('stats: ' + e);
      }}
      if (elapsed >= totalMs + 300) break;
      await new Promise(r => setTimeout(r, 200));
    }}

    // Brief pause so orchestrator clears tc qdiscs before HTTP upload
    await new Promise(r => setTimeout(r, 500));
    pc.close();
    await postJSON('/upload/tx_stats', txData);
    log('Uploaded TX stats (' + txData.stats.length + ' samples)');
  }} catch (err) {{
    txData.errors.push('fatal: ' + (err && err.stack ? err.stack : String(err)));
    try {{ await postJSON('/upload/tx_stats', txData); }} catch (_) {{}}
  }}
}})();
</script></body></html>
"""

RX_HTML = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>NeuroFEC Chrome RX</title></head>
<body>
<video id="remoteVideo" autoplay playsinline muted width="1280" height="720"></video>
<pre id="log"></pre>
<script>
{COMMON_JS}

(async () => {{
  const logEl = document.getElementById('log');
  const log = (m) => {{ console.log('[RX]', m); logEl.textContent += m + '\\n'; }};
  const rxData = {{
    role: 'rx',
    codec_pref: CODEC_PREF,
    record_video: RECORD_VIDEO,
    user_agent: navigator.userAgent,
    ice_connected_wall_ms: null,
    first_frame_wall_ms: null,
    start_wall_ms: null,
    recorder_mime: null,
    stats: [],
    rvfc: [],
    errors: [],
  }};

  try {{
    const pc = new RTCPeerConnection({{
      iceServers: [],
      bundlePolicy: 'max-bundle',
      rtcpMuxPolicy: 'require',
    }});

    const videoEl = document.getElementById('remoteVideo');
    let remoteStream = null;
    let firstFrameResolve;
    const firstFramePromise = new Promise(r => firstFrameResolve = r);
    let firstFrameSeen = false;
    let tStart = 0;

    let mediaRecorder = null;
    const recordedChunks = [];

    pc.ontrack = (ev) => {{
      remoteStream = (ev.streams && ev.streams[0]) ? ev.streams[0] : new MediaStream([ev.track]);
      videoEl.srcObject = remoteStream;
      videoEl.play().catch(() => {{}});

      if (RECORD_VIDEO && typeof MediaRecorder !== 'undefined') {{
        const candidates = [
          'video/webm;codecs=vp8',
          'video/webm;codecs=vp9',
          'video/webm',
        ];
        const mime = candidates.find(m => MediaRecorder.isTypeSupported(m)) || '';
        rxData.recorder_mime = mime;
        try {{
          mediaRecorder = new MediaRecorder(remoteStream, mime ? {{ mimeType: mime, videoBitsPerSecond: 10000000 }} : {{ videoBitsPerSecond: 10000000 }});
          mediaRecorder.ondataavailable = (e) => {{
            if (e.data && e.data.size > 0) recordedChunks.push(e.data);
          }};
        }} catch (e) {{
          rxData.errors.push('MediaRecorder init: ' + e);
        }}
      }}
    }};

    const onVideoFrame = (now, meta) => {{
      if (!firstFrameSeen) {{
        firstFrameSeen = true;
        rxData.first_frame_wall_ms = Date.now();
        tStart = now;
        rxData.start_wall_ms = rxData.first_frame_wall_ms;
        if (mediaRecorder && mediaRecorder.state === 'inactive') {{
          try {{ mediaRecorder.start(1000); }} catch (e) {{ rxData.errors.push('rec start: ' + e); }}
        }}
        firstFrameResolve();
      }}
      rxData.rvfc.push({{
        t_ms: Math.round((now - tStart) * 100) / 100,
        presented: meta.presentedFrames,
        media_time: Math.round((meta.mediaTime || 0) * 10000) / 10000,
        rtp_ts: meta.rtpTimestamp || 0,
        w: meta.width || videoEl.videoWidth || 0,
        h: meta.height || videoEl.videoHeight || 0,
        recv_ms: meta.receiveTime ? Math.round((meta.receiveTime - tStart) * 100) / 100 : null,
        proc_ms: meta.processingDuration ? Math.round(meta.processingDuration * 10000) / 10 : null,
      }});
      if (videoEl.requestVideoFrameCallback) {{
        videoEl.requestVideoFrameCallback(onVideoFrame);
      }}
    }};
    if (videoEl.requestVideoFrameCallback) {{
      videoEl.requestVideoFrameCallback(onVideoFrame);
    }}

    const offer = await pollJSON('/signal/offer', 25000);
    await pc.setRemoteDescription({{ type: offer.type, sdp: offer.sdp }});
    for (const c of (offer.candidates || [])) {{
      try {{ await pc.addIceCandidate(c); }} catch (e) {{ rxData.errors.push('addIce: ' + e); }}
    }}

    const localCands = [];
    let candDoneResolve;
    const candDone = new Promise(r => candDoneResolve = r);
    pc.onicecandidate = (e) => {{
      if (e.candidate) {{
        localCands.push(e.candidate.toJSON());
      }} else {{
        candDoneResolve();
      }}
    }};

    const answer = await pc.createAnswer();
    await pc.setLocalDescription(answer);
    await Promise.race([candDone, new Promise(r => setTimeout(r, 1500))]);

    await postJSON('/signal/answer', {{
      sdp: pc.localDescription.sdp,
      type: pc.localDescription.type,
      candidates: localCands,
    }});
    log('Posted answer (' + localCands.length + ' ICE cands)');

    pc.oniceconnectionstatechange = () => {{
      if (pc.iceConnectionState === 'connected' || pc.iceConnectionState === 'completed') {{
        if (!rxData.ice_connected_wall_ms) rxData.ice_connected_wall_ms = Date.now();
      }}
    }};

    await Promise.race([firstFramePromise, new Promise((_, rej) => setTimeout(() => rej(new Error('first frame timeout')), 25000))]);
    await postJSON('/event/rx_ready', {{ wall_ms: rxData.first_frame_wall_ms }});
    log('First video frame rendered; entering zero-HTTP measurement window');

    const totalMs = WARMUP_MS + MEASURE_MS;
    while (true) {{
      const elapsed = performance.now() - tStart;
      try {{
        rxData.stats.push(await collectStatsSnapshot(pc, elapsed));
      }} catch (e) {{
        rxData.errors.push('stats: ' + e);
      }}
      if (elapsed >= totalMs + 300) break;
      await new Promise(r => setTimeout(r, 200));
    }}

    let videoBlob = null;
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {{
      await new Promise(resolve => {{
        mediaRecorder.onstop = resolve;
        try {{ mediaRecorder.stop(); }} catch (_) {{ resolve(); }}
      }});
      videoBlob = new Blob(recordedChunks, {{ type: rxData.recorder_mime || 'video/webm' }});
      rxData.recorded_bytes = videoBlob.size;
    }}

    // Brief pause so orchestrator clears tc qdiscs before HTTP upload
    await new Promise(r => setTimeout(r, 600));
    pc.close();

    if (videoBlob && videoBlob.size > 0) {{
      await fetch(BASE + '/upload/rx_video', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/octet-stream' }},
        body: videoBlob,
      }});
    }}
    await postJSON('/upload/rx_stats', rxData);
    log('Uploaded RX stats (' + rxData.stats.length + ' samples, ' + rxData.rvfc.length + ' frames)');
  }} catch (err) {{
    rxData.errors.push('fatal: ' + (err && err.stack ? err.stack : String(err)));
    try {{ await postJSON('/upload/rx_stats', rxData); }} catch (_) {{}}
  }}
}})();
</script></body></html>
"""


# ---------------------------------------------------------------------------
# Stdlib Signaling + Telemetry HTTP Server (runs inside nf_rtr)
# ---------------------------------------------------------------------------

def run_signaling_server(run_dir: Path, port: int) -> None:
    state: Dict[str, Any] = {
        "offer": None,
        "answer": None,
    }
    lock = threading.Lock()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send(self, code: int, body: bytes, ctype: str = "text/plain") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/tx.html":
                self._send(200, TX_HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/rx.html":
                self._send(200, RX_HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/signal/offer":
                with lock:
                    obj = state["offer"]
                if obj is None:
                    self._send(204, b"")
                else:
                    self._send(200, json.dumps(obj).encode("utf-8"), "application/json")
            elif path == "/signal/answer":
                with lock:
                    obj = state["answer"]
                if obj is None:
                    self._send(204, b"")
                else:
                    self._send(200, json.dumps(obj).encode("utf-8"), "application/json")
            elif path == "/health":
                self._send(200, b"ok")
            else:
                self._send(404, b"not found")

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            clen = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(clen) if clen > 0 else b""

            if path == "/signal/offer":
                obj = json.loads(body.decode("utf-8"))
                with lock:
                    state["offer"] = obj
                (run_dir / "offer.sdp").write_text(obj.get("sdp", ""), encoding="utf-8")
                (run_dir / "offer_signal.json").write_bytes(body)
                self._send(200, b"ok")
            elif path == "/signal/answer":
                obj = json.loads(body.decode("utf-8"))
                with lock:
                    state["answer"] = obj
                (run_dir / "answer.sdp").write_text(obj.get("sdp", ""), encoding="utf-8")
                (run_dir / "answer_signal.json").write_bytes(body)
                self._send(200, b"ok")
            elif path == "/event/tx_ready":
                (run_dir / "tx_ready.json").write_bytes(body)
                self._send(200, b"ok")
            elif path == "/event/rx_ready":
                (run_dir / "rx_ready.json").write_bytes(body)
                self._send(200, b"ok")
            elif path == "/upload/tx_stats":
                tmp = run_dir / "tx_stats.json.tmp"
                tmp.write_bytes(body)
                tmp.replace(run_dir / "tx_stats.json")
                self._send(200, b"ok")
            elif path == "/upload/rx_stats":
                tmp = run_dir / "rx_stats.json.tmp"
                tmp.write_bytes(body)
                tmp.replace(run_dir / "rx_stats.json")
                self._send(200, b"ok")
            elif path == "/upload/rx_video":
                tmp = run_dir / "rx_video.webm.tmp"
                tmp.write_bytes(body)
                tmp.replace(run_dir / "rx_video.webm")
                self._send(200, b"ok")
            else:
                self._send(404, b"not found")

    class ThreadedTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
        allow_reuse_address = True
        daemon_threads = True

    with ThreadedTCPServer(("0.0.0.0", port), Handler) as srv:
        srv.serve_forever()


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------

@dataclass
class Phase:
    duration_s: float
    cap_mbps: float
    fwd_delay_ms: float
    fwd_jitter_ms: float = 0.0
    # Gilbert-Elliott: loss gemodel p r (p=good->bad %, r=bad->good %)
    # Steady-state loss = p / (p + r), mean burst length = 100 / r packets
    ge_p_pct: float = 0.0
    ge_r_pct: float = 100.0
    rev_delay_ms: float = 0.0
    rev_loss_pct: float = 0.0
    buf_bytes: int = 120000


@dataclass
class Scenario:
    name: str
    description: str
    warmup_s: float
    phases: List[Phase]
    competing_tcp: Optional[str] = None  # None, "tcp_first", "webrtc_first"


SCENARIOS: Dict[str, Scenario] = {
    "clean_fiber": Scenario(
        name="clean_fiber",
        description="Ample clean fiber (50 Mbps, 24 ms RTT, 0% loss) — tests overhead & zero-parity restraint",
        warmup_s=3.0,
        phases=[Phase(15.0, cap_mbps=50.0, fwd_delay_ms=12.0, rev_delay_ms=12.0, buf_bytes=250000)],
    ),
    "clean_near_cap": Scenario(
        name="clean_near_cap",
        description="Clean near-capacity link (3.0 Mbps, 40 ms RTT, 0% loss)",
        warmup_s=3.0,
        phases=[Phase(18.0, cap_mbps=3.0, fwd_delay_ms=20.0, rev_delay_ms=20.0, buf_bytes=60000)],
    ),
    "cross_ocean_145ms": Scenario(
        name="cross_ocean_145ms",
        description="Trans-Pacific / cross-ocean burst loss (145 ms RTT, 6.0 Mbps, GE p=2.2% r=25% -> ~8.1% loss, 4-pkt bursts, 0 reordering)",
        warmup_s=3.0,
        phases=[
            Phase(20.0, cap_mbps=6.0, fwd_delay_ms=72.5, fwd_jitter_ms=0.0,
                  ge_p_pct=2.2, ge_r_pct=25.0, rev_delay_ms=72.5, buf_bytes=160000),
        ],
    ),
    "transpacific_220ms": Scenario(
        name="transpacific_220ms",
        description="Heavy intercontinental / congested subsea burst loss (220 ms RTT, 6.0 Mbps, GE p=3.0% r=22% -> ~12.0% loss, 4.5-pkt bursts, 0 reordering)",
        warmup_s=3.0,
        phases=[
            Phase(20.0, cap_mbps=6.0, fwd_delay_ms=110.0, fwd_jitter_ms=0.0,
                  ge_p_pct=3.0, ge_r_pct=22.0, rev_delay_ms=110.0, buf_bytes=200000),
        ],
    ),
    "wifi_storm_80ms": Scenario(
        name="wifi_storm_80ms",
        description="Crowded WiFi / cellular RF burst storm (80 ms RTT, 6.5 Mbps, GE p=3.5% r=22% -> ~13.7% loss, 4.5-pkt bursts, 0 reordering)",
        warmup_s=3.0,
        phases=[
            Phase(20.0, cap_mbps=6.5, fwd_delay_ms=40.0, fwd_jitter_ms=0.0,
                  ge_p_pct=3.5, ge_r_pct=22.0, rev_delay_ms=40.0, buf_bytes=160000),
        ],
    ),
    "wifi_burst_interf": Scenario(
        name="wifi_burst_interf",
        description="Congested WiFi interference bursts (40 ms RTT, 6.5 Mbps, alternating mild/heavy GE bursts, 0 reordering)",
        warmup_s=3.0,
        phases=[
            Phase(5.0, cap_mbps=6.5, fwd_delay_ms=20.0, fwd_jitter_ms=0.0, ge_p_pct=1.0, ge_r_pct=30.0, rev_delay_ms=20.0, buf_bytes=140000),
            Phase(10.0, cap_mbps=6.5, fwd_delay_ms=20.0, fwd_jitter_ms=0.0, ge_p_pct=3.0, ge_r_pct=22.0, rev_delay_ms=20.0, buf_bytes=140000),
            Phase(5.0, cap_mbps=6.5, fwd_delay_ms=20.0, fwd_jitter_ms=0.0, ge_p_pct=1.0, ge_r_pct=30.0, rev_delay_ms=20.0, buf_bytes=140000),
        ],
    ),
    "starlink_blackout": Scenario(
        name="starlink_blackout",
        description="Starlink LEO handover & severe bursts (65->105->65 ms RTT, 5.5->3.8->5.5 Mbps, GE p=2.8% r=20%, 0 reordering)",
        warmup_s=3.0,
        phases=[
            Phase(6.0, cap_mbps=5.5, fwd_delay_ms=32.5, fwd_jitter_ms=0.0, ge_p_pct=1.8, ge_r_pct=25.0, rev_delay_ms=32.5, buf_bytes=150000),
            Phase(8.0, cap_mbps=3.8, fwd_delay_ms=52.5, fwd_jitter_ms=0.0, ge_p_pct=2.8, ge_r_pct=20.0, rev_delay_ms=52.5, buf_bytes=150000),
            Phase(6.0, cap_mbps=5.5, fwd_delay_ms=32.5, fwd_jitter_ms=0.0, ge_p_pct=1.5, ge_r_pct=25.0, rev_delay_ms=32.5, buf_bytes=150000),
        ],
    ),
    "congestion_fade_noloss": Scenario(
        name="congestion_fade_noloss",
        description="No-loss capacity fade (5.5 -> 1.6 -> 5.5 Mbps, 60 ms RTT, 0% random loss, tight 45 KB queue)",
        warmup_s=3.0,
        phases=[
            Phase(5.0, cap_mbps=5.5, fwd_delay_ms=30.0, rev_delay_ms=30.0, buf_bytes=45000),
            Phase(10.0, cap_mbps=1.6, fwd_delay_ms=30.0, rev_delay_ms=30.0, buf_bytes=45000),
            Phase(5.0, cap_mbps=5.5, fwd_delay_ms=30.0, rev_delay_ms=30.0, buf_bytes=45000),
        ],
    ),
    "congestion_fade_mixed": Scenario(
        name="congestion_fade_mixed",
        description="Mixed congestion fade + moderate burst loss (5.5 -> 2.0 -> 5.5 Mbps, 80 ms RTT, GE p=1.2% r=30%, 0 reordering)",
        warmup_s=3.0,
        phases=[
            Phase(5.0, cap_mbps=5.5, fwd_delay_ms=40.0, fwd_jitter_ms=0.0, ge_p_pct=1.2, ge_r_pct=30.0, rev_delay_ms=40.0, buf_bytes=60000),
            Phase(10.0, cap_mbps=2.0, fwd_delay_ms=40.0, fwd_jitter_ms=0.0, ge_p_pct=1.2, ge_r_pct=30.0, rev_delay_ms=40.0, buf_bytes=60000),
            Phase(5.0, cap_mbps=5.5, fwd_delay_ms=40.0, fwd_jitter_ms=0.0, ge_p_pct=1.2, ge_r_pct=30.0, rev_delay_ms=40.0, buf_bytes=60000),
        ],
    ),
    "competing_tcp_cubic": Scenario(
        name="competing_tcp_cubic",
        description="Competing bulk Linux TCP CUBIC on shared 6.0 Mbps bottleneck (60 ms RTT, 0% random loss)",
        warmup_s=3.0,
        phases=[Phase(18.0, cap_mbps=6.0, fwd_delay_ms=30.0, rev_delay_ms=30.0, buf_bytes=90000)],
        competing_tcp="webrtc_first",
    ),
    "reverse_loss": Scenario(
        name="reverse_loss",
        description="Reverse-path impairment (10% reverse RTCP/feedback loss, clean forward 6 Mbps, 100 ms RTT)",
        warmup_s=3.0,
        phases=[Phase(18.0, cap_mbps=6.0, fwd_delay_ms=50.0, rev_delay_ms=50.0, rev_loss_pct=10.0, buf_bytes=120000)],
    ),
}


# ---------------------------------------------------------------------------
# Shell / Netns / TC helpers
# ---------------------------------------------------------------------------

def sh(cmd: List[str], check: bool = True, quiet: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        check=check,
        stdout=subprocess.PIPE if quiet else None,
        stderr=subprocess.PIPE if quiet else None,
        text=True,
    )


def ns_cmd(ns: str, args: List[str]) -> List[str]:
    return ["ip", "netns", "exec", ns] + args


def cleanup_netns(prefix: str) -> None:
    for suffix in ("tx", "rtr", "rx"):
        ns = f"{prefix}_{suffix}"
        subprocess.run(["ip", "netns", "del", ns], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def setup_netns(prefix: str, subnet_octet: int = 88) -> Dict[str, str]:
    cleanup_netns(prefix)
    tx, rtr, rx = f"{prefix}_tx", f"{prefix}_rtr", f"{prefix}_rx"
    ip_tx = f"10.{subnet_octet}.1.1"
    ip_rtx = f"10.{subnet_octet}.1.2"
    ip_rrx = f"10.{subnet_octet}.2.2"
    ip_rx = f"10.{subnet_octet}.2.1"

    for ns in (tx, rtr, rx):
        sh(["ip", "netns", "add", ns])
        sh(ns_cmd(ns, ["ip", "link", "set", "lo", "up"]))

    v_tx, v_rtx = f"{prefix}_vtx", f"{prefix}_vrtx"
    v_rrx, v_rx = f"{prefix}_vrrx", f"{prefix}_vrx"

    sh(["ip", "link", "add", v_tx, "type", "veth", "peer", "name", v_rtx])
    sh(["ip", "link", "add", v_rrx, "type", "veth", "peer", "name", v_rx])

    sh(["ip", "link", "set", v_tx, "netns", tx])
    sh(["ip", "link", "set", v_rtx, "netns", rtr])
    sh(["ip", "link", "set", v_rrx, "netns", rtr])
    sh(["ip", "link", "set", v_rx, "netns", rx])

    sh(ns_cmd(tx, ["ip", "addr", "add", f"{ip_tx}/24", "dev", v_tx]))
    sh(ns_cmd(tx, ["ip", "link", "set", v_tx, "mtu", "1500", "up"]))
    sh(ns_cmd(tx, ["ip", "route", "add", "default", "via", ip_rtx]))

    sh(ns_cmd(rtr, ["ip", "addr", "add", f"{ip_rtx}/24", "dev", v_rtx]))
    sh(ns_cmd(rtr, ["ip", "addr", "add", f"{ip_rrx}/24", "dev", v_rrx]))
    sh(ns_cmd(rtr, ["ip", "link", "set", v_rtx, "mtu", "1500", "up"]))
    sh(ns_cmd(rtr, ["ip", "link", "set", v_rrx, "mtu", "1500", "up"]))
    sh(ns_cmd(rtr, ["sysctl", "-q", "-w", "net.ipv4.ip_forward=1"]))

    sh(ns_cmd(rx, ["ip", "addr", "add", f"{ip_rx}/24", "dev", v_rx]))
    sh(ns_cmd(rx, ["ip", "link", "set", v_rx, "mtu", "1500", "up"]))
    sh(ns_cmd(rx, ["ip", "route", "add", "default", "via", ip_rrx]))

    # Disable offloads on veths for clean MTU=1500 packet behavior
    for ns, dev in ((tx, v_tx), (rtr, v_rtx), (rtr, v_rrx), (rx, v_rx)):
        subprocess.run(
            ns_cmd(ns, ["ethtool", "-K", dev, "tso", "off", "gso", "off", "gro", "off"]),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    return {
        "tx": tx, "rtr": rtr, "rx": rx,
        "v_tx": v_tx, "v_rtx": v_rtx, "v_rrx": v_rrx, "v_rx": v_rx,
        "ip_tx": ip_tx, "ip_rtx": ip_rtx, "ip_rrx": ip_rrx, "ip_rx": ip_rx,
    }


def apply_tc_phase(topo: Dict[str, str], phase: Phase, first_apply: bool) -> None:
    op = "add" if first_apply else "change"

    # Forward netem on nf_tx egress v_tx
    fwd_cmd = ns_cmd(topo["tx"], ["tc", "qdisc", op, "dev", topo["v_tx"], "root", "netem",
                                  "limit", "2000", "delay", f"{phase.fwd_delay_ms:.1f}ms"])
    if phase.fwd_jitter_ms > 0.0:
        fwd_cmd += [f"{phase.fwd_jitter_ms:.1f}ms", "distribution", "normal"]
    if phase.ge_p_pct > 0.0:
        fwd_cmd += ["loss", "gemodel", f"{phase.ge_p_pct:.3f}%", f"{phase.ge_r_pct:.3f}%"]
    sh(fwd_cmd)

    # Forward bottleneck TBF on nf_rtr egress v_rrx (ALWAYS `change` after init -> preserves FIFO queue)
    burst_bytes = max(3200, int(phase.cap_mbps * 1000.0 / 8.0 * 4.0))  # ~4ms burst, >= 2 MTUs
    tbf_cmd = ns_cmd(topo["rtr"], [
        "tc", "qdisc", op, "dev", topo["v_rrx"], "root", "tbf",
        "rate", f"{phase.cap_mbps:.3f}mbit",
        "burst", str(burst_bytes),
        "limit", str(phase.buf_bytes),
    ])
    sh(tbf_cmd)

    # Reverse netem on nf_rx egress v_rx
    rev_cmd = ns_cmd(topo["rx"], ["tc", "qdisc", op, "dev", topo["v_rx"], "root", "netem",
                                  "limit", "2000", "delay", f"{phase.rev_delay_ms:.1f}ms"])
    if phase.rev_loss_pct > 0.0:
        rev_cmd += ["loss", f"{phase.rev_loss_pct:.3f}%"]
    sh(rev_cmd)


def clear_tc(topo: Dict[str, str]) -> None:
    for ns, dev in ((topo["tx"], topo["v_tx"]), (topo["rtr"], topo["v_rrx"]), (topo["rx"], topo["v_rx"])):
        subprocess.run(ns_cmd(ns, ["tc", "qdisc", "del", "dev", dev, "root"]),
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def read_if_counters(topo: Dict[str, str]) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    for label, ns, dev in (
        ("v_tx", topo["tx"], topo["v_tx"]),
        ("v_rrx", topo["rtr"], topo["v_rrx"]),
        ("v_rx", topo["rx"], topo["v_rx"]),
    ):
        res = sh(ns_cmd(ns, [
            "bash", "-c",
            f"for k in tx_bytes tx_packets rx_bytes rx_packets tx_dropped rx_dropped; do "
            f"echo $k $(cat /sys/class/net/{dev}/statistics/$k); done"
        ]), quiet=True)
        d: Dict[str, int] = {}
        for line in res.stdout.strip().splitlines():
            parts = line.split()
            if len(parts) == 2:
                d[parts[0]] = int(parts[1])
        out[label] = d
    return out


def read_tc_stats(topo: Dict[str, str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for label, ns, dev in (
        ("v_tx", topo["tx"], topo["v_tx"]),
        ("v_rrx", topo["rtr"], topo["v_rrx"]),
        ("v_rx", topo["rx"], topo["v_rx"]),
    ):
        res = sh(ns_cmd(ns, ["tc", "-s", "qdisc", "show", "dev", dev]), check=False, quiet=True)
        out[label] = res.stdout.strip()
    return out


# ---------------------------------------------------------------------------
# Summary parser for Chrome RTCStatsReport + RVFC + Wire Counters
# ---------------------------------------------------------------------------

def summarize_run(run_dir: Path, warmup_s: float, measure_s: float) -> Dict[str, Any]:
    tx_path = run_dir / "tx_stats.json"
    rx_path = run_dir / "rx_stats.json"
    summary: Dict[str, Any] = {"ok": False}
    if not tx_path.exists() or not rx_path.exists():
        summary["error"] = f"missing stats files (tx={tx_path.exists()}, rx={rx_path.exists()})"
        return summary

    tx = json.loads(tx_path.read_text(encoding="utf-8"))
    rx = json.loads(rx_path.read_text(encoding="utf-8"))

    warmup_ms = warmup_s * 1000.0
    end_ms = (warmup_s + measure_s) * 1000.0 - 150.0

    def find_video_report(snap: Dict[str, Any], rtype: str) -> Optional[Dict[str, Any]]:
        for rep in snap.get("reports", {}).values():
            if rep.get("type") == rtype and rep.get("kind", rep.get("mediaType", "")) == "video":
                return rep
        return None

    def find_active_pair(snap: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        for rep in snap.get("reports", {}).values():
            if rep.get("type") == "candidate-pair" and (rep.get("nominated") or rep.get("state") == "succeeded"):
                return rep
        return None

    def find_codec(snap: Dict[str, Any], codec_id: Optional[str]) -> Optional[Dict[str, Any]]:
        if not codec_id:
            return None
        return snap.get("reports", {}).get(codec_id)

    rx_snaps = rx.get("stats", [])
    tx_snaps = tx.get("stats", [])
    if len(rx_snaps) < 2 or len(tx_snaps) < 2:
        summary["error"] = "insufficient stats snapshots"
        return summary

    # Split strictly inside [warmup_ms, end_ms] BEFORE clear_tc() teardown
    rx_s0 = next((s for s in rx_snaps if s["t_ms"] >= warmup_ms), rx_snaps[0])
    rx_s1 = next((s for s in reversed(rx_snaps) if s["t_ms"] <= end_ms), rx_snaps[-1])
    tx_s0 = next((s for s in tx_snaps if s["t_ms"] >= warmup_ms), tx_snaps[0])
    tx_s1 = next((s for s in reversed(tx_snaps) if s["t_ms"] <= end_ms), tx_snaps[-1])

    in0 = find_video_report(rx_s0, "inbound-rtp") or {}
    in1 = find_video_report(rx_s1, "inbound-rtp") or {}
    out0 = find_video_report(tx_s0, "outbound-rtp") or {}
    out1 = find_video_report(tx_s1, "outbound-rtp") or {}
    rem_in1 = find_video_report(tx_s1, "remote-inbound-rtp") or {}
    pair1 = find_active_pair(tx_s1) or find_active_pair(rx_s1) or {}

    meas_s = max(0.001, (rx_s1["t_ms"] - rx_s0["t_ms"]) / 1000.0)
    tx_meas_s = max(0.001, (tx_s1["t_ms"] - tx_s0["t_ms"]) / 1000.0)

    def delta(d1: Dict[str, Any], d0: Dict[str, Any], key: str) -> float:
        return float(d1.get(key, 0) or 0) - float(d0.get(key, 0) or 0)

    # Time-weighted resolution & fps over measured window
    res_samples = []
    fps_samples = []
    for s in rx_snaps:
        if warmup_ms <= s["t_ms"] <= end_ms:
            rep = find_video_report(s, "inbound-rtp")
            if rep and rep.get("frameWidth") and rep.get("frameHeight"):
                res_samples.append((int(rep["frameWidth"]), int(rep["frameHeight"])))
            if rep and rep.get("framesPerSecond") is not None:
                fps_samples.append(float(rep["framesPerSecond"]))

    # RVFC inter-frame gap freeze metrics (strictly inside measured window)
    rvfc_meas = [f for f in rx.get("rvfc", []) if warmup_ms <= f["t_ms"] <= end_ms]
    gaps_ms = []
    if len(rvfc_meas) >= 2:
        for a, b in zip(rvfc_meas[:-1], rvfc_meas[1:]):
            gaps_ms.append(b["t_ms"] - a["t_ms"])
    # WebRTC standard freeze definition: inter-frame gap >= max(3*avg_dur, avg_dur+150ms) ~ >= 183ms at 30fps
    rvfc_freeze_ms = sum(max(0.0, g - 33.33) for g in gaps_ms if g >= 180.0)
    rvfc_longest_gap_ms = max(gaps_ms) if gaps_ms else 0.0

    freeze_dur_s = delta(in1, in0, "totalFreezesDuration")
    freeze_cnt = int(delta(in1, in0, "freezeCount"))
    jb_delay_d = delta(in1, in0, "jitterBufferDelay")
    jb_emit_d = max(1.0, delta(in1, in0, "jitterBufferEmittedCount"))

    codec_in = find_codec(rx_s1, in1.get("codecId"))
    codec_out = find_codec(tx_s1, out1.get("codecId"))

    # SDP capabilities audit
    offer_sdp = tx.get("offer_sdp", "") or ""
    answer_sdp = tx.get("answer_sdp", "") or ""
    sdp_caps = {
        "has_transport_cc": "transport-cc" in answer_sdp,
        "has_nack": "rtcp-fb:" in answer_sdp and " nack" in answer_sdp,
        "has_pli": "nack pli" in answer_sdp,
        "has_rtx": "rtx/90000" in answer_sdp,
        "has_red": "red/90000" in answer_sdp,
        "has_ulpfec": "ulpfec/90000" in answer_sdp,
        "has_flexfec": "flexfec-03/90000" in answer_sdp,
    }

    summary = {
        "ok": True,
        "measured_s": round(meas_s, 3),
        "codec_tx": (codec_out or {}).get("mimeType"),
        "codec_rx": (codec_in or {}).get("mimeType"),
        "encoder_impl": out1.get("encoderImplementation"),
        "decoder_impl": in1.get("decoderImplementation"),
        "sdp_caps": sdp_caps,
        "rx": {
            "frames_received": int(delta(in1, in0, "framesReceived")),
            "frames_decoded": int(delta(in1, in0, "framesDecoded")),
            "frames_dropped": int(delta(in1, in0, "framesDropped")),
            "keyframes_decoded": int(delta(in1, in0, "keyFramesDecoded")),
            "avg_fps": round(delta(in1, in0, "framesDecoded") / meas_s, 2),
            "avg_width": round(sum(w for w, _ in res_samples) / max(1, len(res_samples)), 1),
            "avg_height": round(sum(h for _, h in res_samples) / max(1, len(res_samples)), 1),
            "min_height": min((h for _, h in res_samples), default=0),
            "max_height": max((h for _, h in res_samples), default=0),
            "freeze_count": freeze_cnt,
            "freeze_duration_s": round(freeze_dur_s, 3),
            "freeze_pct": round(100.0 * freeze_dur_s / meas_s, 2),
            "rvfc_frames": len(rvfc_meas),
            "rvfc_freeze_pct": round(100.0 * (rvfc_freeze_ms / 1000.0) / meas_s, 2),
            "rvfc_longest_gap_ms": round(rvfc_longest_gap_ms, 1),
            "jitter_buffer_ms": round(1000.0 * jb_delay_d / jb_emit_d, 1),
            "packets_received": int(delta(in1, in0, "packetsReceived")),
            "packets_lost": int(delta(in1, in0, "packetsLost")),
            "fec_packets_received": int(delta(in1, in0, "fecPacketsReceived")),
            "rtx_packets_received": int(delta(in1, in0, "retransmittedPacketsReceived")),
            "nack_count": int(delta(in1, in0, "nackCount")),
            "pli_count": int(delta(in1, in0, "pliCount")),
            "rx_bitrate_kbps": round(8.0 * delta(in1, in0, "bytesReceived") / (meas_s * 1000.0), 1),
            "avg_qp": round(delta(in1, in0, "qpSum") / max(1.0, delta(in1, in0, "framesDecoded")), 2),
        },
        "tx": {
            "frames_encoded": int(delta(out1, out0, "framesEncoded")),
            "keyframes_encoded": int(delta(out1, out0, "keyFramesEncoded")),
            "packets_sent": int(delta(out1, out0, "packetsSent")),
            "rtx_packets_sent": int(delta(out1, out0, "retransmittedPacketsSent")),
            "nack_count": int(delta(out1, out0, "nackCount")),
            "pli_count": int(delta(out1, out0, "pliCount")),
            "tx_bitrate_kbps": round(8.0 * delta(out1, out0, "bytesSent") / (tx_meas_s * 1000.0), 1),
            "quality_limitation": out1.get("qualityLimitationReason"),
            "remote_rtt_ms": round(1000.0 * float(rem_in1.get("roundTripTime", 0) or 0), 1),
            "remote_fraction_lost": rem_in1.get("fractionLost"),
            "available_out_bw_kbps": round(float(pair1.get("availableOutgoingBitrate", 0) or 0) / 1000.0, 1),
        },
        "tx_errors": tx.get("errors", []),
        "rx_errors": rx.get("errors", []),
        "recorded_bytes": rx.get("recorded_bytes", 0),
    }
    return summary


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def run_experiment(args: argparse.Namespace) -> int:
    sc = SCENARIOS[args.scenario]
    total_measure_s = sum(p.duration_s for p in sc.phases)
    warmup_s = sc.warmup_s if args.warmup_s is None else args.warmup_s

    run_dir = Path(args.out_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    # Chrome runs as non-root user if requested, make run_dir writable
    os.chmod(run_dir, 0o777)

    prefix = args.ns_prefix
    topo = setup_netns(prefix, subnet_octet=args.subnet_octet)
    procs: List[subprocess.Popen] = []

    try:
        # 1. Start stdlib signaling server inside nf_rtr
        srv_proc = subprocess.Popen(
            ns_cmd(topo["rtr"], [
                sys.executable, str(Path(__file__).resolve()),
                "--server-only", "--run-dir", str(run_dir), "--port", str(args.port),
            ]),
            stdout=open(run_dir / "signal_server.log", "w"),
            stderr=subprocess.STDOUT,
        )
        procs.append(srv_proc)
        time.sleep(0.35)

        # 2. Optional transparent drop-in neurofec-udp proxy via netns-local iptables OUTPUT DNAT
        if args.proxy_mode and args.proxy_mode != "stock":
            proxy_bin = Path(args.proxy_bin).resolve()
            if not proxy_bin.exists():
                raise FileNotFoundError(f"Proxy binary not found: {proxy_bin}")
            wan_port = 41000
            loc_port = 40000

            tx_proxy_cmd = ns_cmd(topo["tx"], [
                str(proxy_bin),
                "--role", "tx",
                "--mode", args.proxy_mode,
                "--local-bind", f"{topo['ip_tx']}:{loc_port}",
                "--wan-bind", f"{topo['ip_tx']}:{wan_port}",
                "--wan-peer", f"{topo['ip_rx']}:{wan_port}",
                "--stats-out", str(run_dir / "proxy_tx_stats.json"),
            ])
            if args.weights:
                tx_proxy_cmd += ["--weights", str(Path(args.weights).resolve())]
            if args.parity_pct is not None:
                tx_proxy_cmd += ["--parity-pct", str(args.parity_pct)]
            if args.span is not None:
                tx_proxy_cmd += ["--span", str(args.span)]

            rx_proxy_cmd = ns_cmd(topo["rx"], [
                str(proxy_bin),
                "--role", "rx",
                "--mode", args.proxy_mode,
                "--local-bind", f"{topo['ip_rx']}:{loc_port}",
                "--wan-bind", f"{topo['ip_rx']}:{wan_port}",
                "--wan-peer", f"{topo['ip_tx']}:{wan_port}",
                "--stats-out", str(run_dir / "proxy_rx_stats.json"),
            ])

            procs.append(subprocess.Popen(tx_proxy_cmd, stdout=open(run_dir / "proxy_tx.log", "w"), stderr=subprocess.STDOUT))
            procs.append(subprocess.Popen(rx_proxy_cmd, stdout=open(run_dir / "proxy_rx.log", "w"), stderr=subprocess.STDOUT))
            time.sleep(0.25)

            # Transparently intercept all Chrome TX<->RX UDP datagrams except the proxy's own WAN port
            sh(ns_cmd(topo["tx"], [
                "iptables", "-t", "nat", "-A", "OUTPUT",
                "-p", "udp", "-d", topo["ip_rx"], "!", "--dport", str(wan_port),
                "-j", "DNAT", "--to-destination", f"{topo['ip_tx']}:{loc_port}",
            ]))
            sh(ns_cmd(topo["rx"], [
                "iptables", "-t", "nat", "-A", "OUTPUT",
                "-p", "udp", "-d", topo["ip_tx"], "!", "--dport", str(wan_port),
                "-j", "DNAT", "--to-destination", f"{topo['ip_rx']}:{loc_port}",
            ]))

        # 3. Optional tcpdump packet-size & IP-fragment audit on v_tx
        pcap_proc = None
        if args.tcpdump:
            pcap_proc = subprocess.Popen(
                ns_cmd(topo["tx"], ["tcpdump", "-i", topo["v_tx"], "-nn", "-s", "96", "udp", "-w", str(run_dir / "wire_vtx.pcap")]),
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            procs.append(pcap_proc)

        # 3b. Apply clean warmup tc qdiscs BEFORE launching Chrome so OWD min latches at true base RTT
        base_p = sc.phases[0]
        warmup_phase = Phase(
            duration_s=warmup_s,
            cap_mbps=max(base_p.cap_mbps, 8.0),
            fwd_delay_ms=base_p.fwd_delay_ms,
            rev_delay_ms=base_p.rev_delay_ms,
            buf_bytes=max(base_p.buf_bytes, 160000),
        )
        apply_tc_phase(topo, warmup_phase, first_apply=True)

        # 4. Launch unmodified Google Chrome 153 RX and TX in their isolated netns
        tx_profile = run_dir / "chrome_tx_profile"
        rx_profile = run_dir / "chrome_rx_profile"
        tx_profile.mkdir(exist_ok=True)
        rx_profile.mkdir(exist_ok=True)

        q = (
            f"warmup_ms={int(warmup_s*1000)}&measure_ms={int(total_measure_s*1000)}"
            f"&codec={args.codec}&record={1 if args.record else 0}"
            f"&start_kbps={args.start_bitrate_kbps}&max_kbps={args.max_bitrate_kbps}"
        )
        tx_url = f"http://{topo['ip_rtx']}:{args.port}/tx.html?{q}"
        rx_url = f"http://{topo['ip_rrx']}:{args.port}/rx.html?{q}"

        chrome_common = [
            args.chrome_bin,
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu",
            "--disable-dev-shm-usage",
            "--disable-background-timer-throttling",
            "--disable-renderer-backgrounding",
            "--disable-backgrounding-occluded-windows",
            "--autoplay-policy=no-user-gesture-required",
            "--use-fake-ui-for-media-stream",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-sync",
            "--disable-extensions",
            "--enable-logging=stderr",
            "--v=0",
        ]

        rx_cmd = ns_cmd(topo["rx"], chrome_common + [
            f"--user-data-dir={rx_profile}",
            f"--unsafely-treat-insecure-origin-as-secure=http://{topo['ip_rrx']}:{args.port}",
            rx_url,
        ])
        tx_cmd = ns_cmd(topo["tx"], chrome_common + [
            f"--user-data-dir={tx_profile}",
            f"--unsafely-treat-insecure-origin-as-secure=http://{topo['ip_rtx']}:{args.port}",
            "--use-fake-device-for-media-stream",
            f"--use-file-for-fake-video-capture={Path(args.video).resolve()}",
            tx_url,
        ])

        rx_chrome = subprocess.Popen(rx_cmd, stdout=open(run_dir / "chrome_rx.log", "w"), stderr=subprocess.STDOUT)
        procs.append(rx_chrome)
        time.sleep(0.4)
        tx_chrome = subprocess.Popen(tx_cmd, stdout=open(run_dir / "chrome_tx.log", "w"), stderr=subprocess.STDOUT)
        procs.append(tx_chrome)

        # Wait for Chrome RX first rendered video frame
        t_wait = time.monotonic()
        while not (run_dir / "rx_ready.json").exists():
            if time.monotonic() - t_wait > 30.0:
                raise TimeoutError("Timed out waiting for Chrome RX first video frame")
            time.sleep(0.05)

        # Optional competing TCP server ready inside nf_rx
        iperf_srv = None
        iperf_cli = None
        if sc.competing_tcp:
            iperf_srv = subprocess.Popen(
                ns_cmd(topo["rx"], ["iperf3", "-s", "-p", "5201", "-1"]),
                stdout=open(run_dir / "iperf_srv.log", "w"), stderr=subprocess.STDOUT,
            )
            procs.append(iperf_srv)

        time.sleep(warmup_s)

        # Snapshot interface & tc counters right at measurement start
        if_start = read_if_counters(topo)
        tc_timeline: List[Dict[str, Any]] = []
        meas_t0 = time.monotonic()

        if sc.competing_tcp == "tcp_first":
            iperf_cli = subprocess.Popen(
                ns_cmd(topo["tx"], ["iperf3", "-c", topo["ip_rx"], "-p", "5201", "-C", "cubic", "-t", str(int(total_measure_s)), "-J"]),
                stdout=open(run_dir / "iperf_cli.json", "w"), stderr=subprocess.STDOUT,
            )
            procs.append(iperf_cli)

        # Execute each scenario phase using ONLY non-flushing `tc qdisc change`
        tcp_started = (sc.competing_tcp == "tcp_first")
        for idx, ph in enumerate(sc.phases):
            apply_tc_phase(topo, ph, first_apply=False)
            ph_end = time.monotonic() + ph.duration_s
            while time.monotonic() < ph_end:
                elapsed = time.monotonic() - meas_t0
                if sc.competing_tcp == "webrtc_first" and not tcp_started and elapsed >= 3.0:
                    tcp_started = True
                    rem_t = max(3, int(total_measure_s - elapsed))
                    iperf_cli = subprocess.Popen(
                        ns_cmd(topo["tx"], ["iperf3", "-c", topo["ip_rx"], "-p", "5201", "-C", "cubic", "-t", str(rem_t), "-J"]),
                        stdout=open(run_dir / "iperf_cli.json", "w"), stderr=subprocess.STDOUT,
                    )
                    procs.append(iperf_cli)
                tc_timeline.append({
                    "t_s": round(elapsed, 2),
                    "phase": idx,
                    "tc": read_tc_stats(topo),
                })
                sleep_dt = min(1.0, max(0.05, ph_end - time.monotonic()))
                time.sleep(sleep_dt)

        # Snapshot counters right at measurement end BEFORE clearing tc
        if_end = read_if_counters(topo)
        tc_end = read_tc_stats(topo)
        clear_tc(topo)

        # Wait for Chrome TX & RX to finish uploading stats & WebM over the cleared link
        t_up = time.monotonic()
        while not ((run_dir / "tx_stats.json").exists() and (run_dir / "rx_stats.json").exists()):
            if time.monotonic() - t_up > 25.0:
                break
            time.sleep(0.1)

        # Gracefully stop proxy processes so they flush their JSON byte-breakdown stats
        for p in procs:
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)
        time.sleep(0.4)
        for p in procs:
            if p.poll() is None:
                p.kill()

        # Wire-level bidirectional byte accounting (measured window only)
        wire_delta: Dict[str, Dict[str, int]] = {}
        for dev in if_start:
            wire_delta[dev] = {
                k: if_end[dev][k] - if_start[dev][k] for k in if_start[dev]
            }

        summary = summarize_run(run_dir, warmup_s, total_measure_s)
        summary["scenario"] = sc.name
        summary["mode"] = args.proxy_mode
        summary["codec_pref"] = args.codec
        summary["wire_bytes"] = wire_delta
        summary["tc_end"] = tc_end

        # Merge proxy stats if present
        for role in ("tx", "rx"):
            pstat = run_dir / f"proxy_{role}_stats.json"
            if pstat.exists():
                try:
                    summary[f"proxy_{role}"] = json.loads(pstat.read_text(encoding="utf-8"))
                except Exception:
                    pass

        (run_dir / "tc_timeline.json").write_text(json.dumps(tc_timeline, indent=2), encoding="utf-8")
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        # Clean heavy Chrome user profiles so run_dir stays compact
        shutil.rmtree(tx_profile, ignore_errors=True)
        shutil.rmtree(rx_profile, ignore_errors=True)

        print(json.dumps(summary, indent=2))
        return 0 if summary.get("ok") else 1

    finally:
        for p in procs:
            try:
                if p.poll() is None:
                    p.kill()
            except Exception:
                pass
        cleanup_netns(prefix)


def main() -> None:
    ap = argparse.ArgumentParser(description="Real Google Chrome 153 3-Netns WebRTC Benchmark Harness")
    ap.add_argument("--server-only", action="store_true", help="Internal: run HTTP signaling server inside nf_rtr")
    ap.add_argument("--run-dir", type=str, default="/tmp/nf_chrome_run")
    ap.add_argument("--port", type=int, default=18080)

    ap.add_argument("--scenario", type=str, default="cross_ocean_145ms", choices=sorted(SCENARIOS.keys()))
    ap.add_argument("--mode", dest="proxy_mode", type=str, default="stock",
                    help="stock | uncoded | static20 | static35 | heuristic | neurofec | ablation_no_h | ablation_fixed")
    ap.add_argument("--codec", type=str, default="default", choices=["default", "vp8", "h264", "vp9"])
    ap.add_argument("--video", type=str, default=str(REPO_ROOT / "traces" / "chrome" / "clip_24s.mjpeg"))
    ap.add_argument("--chrome-bin", type=str, default="/usr/bin/google-chrome")
    ap.add_argument("--proxy-bin", type=str, default=str(REPO_ROOT / "build" / "neurofec_udp_proxy"))
    ap.add_argument("--weights", type=str, default=None)
    ap.add_argument("--parity-pct", type=int, default=None)
    ap.add_argument("--span", type=int, default=None)
    ap.add_argument("--warmup-s", type=float, default=None)
    ap.add_argument("--out-dir", type=str, default="/tmp/nf_chrome_run")
    ap.add_argument("--ns-prefix", type=str, default="nf")
    ap.add_argument("--subnet-octet", type=int, default=88)
    ap.add_argument("--record", type=int, default=1)
    ap.add_argument("--tcpdump", type=int, default=0)
    ap.add_argument("--start-bitrate-kbps", type=int, default=2000)
    ap.add_argument("--max-bitrate-kbps", type=int, default=3200)
    args = ap.parse_args()

    if args.server_only:
        run_signaling_server(Path(args.run_dir), args.port)
        return

    sys.exit(run_experiment(args))


if __name__ == "__main__":
    main()
