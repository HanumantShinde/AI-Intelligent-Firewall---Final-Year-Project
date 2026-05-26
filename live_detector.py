# live_detector.py
# AI-Driven Intelligent Firewall - Live Network Traffic Detector

import pyshark
import joblib
import json
import pandas as pd
import numpy as np
import time
import threading
import argparse
import os
import asyncio
from firewall_blocker import block_ip

# =========================
# Load Model + Features
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

print("[+] Loading model...")
model         = joblib.load(os.path.join(BASE_DIR, "xgb_firewall_model.pkl"))
label_encoder = joblib.load(os.path.join(BASE_DIR, "label_encoder.pkl"))

with open(os.path.join(BASE_DIR, "feature_list.json"), "r") as f:
    FEATURE_NAMES = json.load(f)

print(f"[+] Model loaded. Expects {len(FEATURE_NAMES)} features.")
print(f"[+] Classes: {list(label_encoder.classes_)}\n")


# =========================
# Flow Record
# =========================
class FlowRecord:
    def __init__(self, timestamp):
        self.start_time   = timestamp
        self.last_time    = timestamp
        self.fwd_packets  = []
        self.bwd_packets  = []
        self.fwd_iat      = []
        self.bwd_iat      = []
        self.fwd_last_ts  = None
        self.bwd_last_ts  = None
        self.fwd_psh_flags = 0
        self.bwd_psh_flags = 0
        self.fwd_urg_flags = 0
        self.bwd_urg_flags = 0
        self.fin_flags = 0
        self.syn_flags = 0
        self.rst_flags = 0
        self.psh_flags = 0
        self.ack_flags = 0
        self.urg_flags = 0
        self.fwd_header_len = 0
        self.bwd_header_len = 0
        self.all_timestamps = [timestamp]

    def add_packet(self, length, timestamp, is_forward, tcp_flags=None, header_len=0):
        self.last_time = timestamp
        self.all_timestamps.append(timestamp)
        if is_forward:
            self.fwd_packets.append(length)
            if self.fwd_last_ts is not None:
                self.fwd_iat.append(timestamp - self.fwd_last_ts)
            self.fwd_last_ts = timestamp
            self.fwd_header_len += header_len
        else:
            self.bwd_packets.append(length)
            if self.bwd_last_ts is not None:
                self.bwd_iat.append(timestamp - self.bwd_last_ts)
            self.bwd_last_ts = timestamp
            self.bwd_header_len += header_len
        if tcp_flags is not None:
            try:
                flags = int(tcp_flags, 16) if isinstance(tcp_flags, str) else int(tcp_flags)
                if flags & 0x01: self.fin_flags += 1
                if flags & 0x02: self.syn_flags += 1
                if flags & 0x04: self.rst_flags += 1
                if flags & 0x08:
                    self.psh_flags += 1
                    if is_forward: self.fwd_psh_flags += 1
                    else: self.bwd_psh_flags += 1
                if flags & 0x10: self.ack_flags += 1
                if flags & 0x20:
                    self.urg_flags += 1
                    if is_forward: self.fwd_urg_flags += 1
                    else: self.bwd_urg_flags += 1
            except:
                pass

    def extract_features(self, dst_port):
        fwd = self.fwd_packets
        bwd = self.bwd_packets
        all_pkts = fwd + bwd
        duration_us = max(1, (self.last_time - self.start_time) * 1_000_000)
        duration_s  = max(1e-6, self.last_time - self.start_time)

        def safe_stats(arr):
            if not arr:
                return 0, 0, 0, 0, 0
            a = np.array(arr, dtype=float)
            return float(a.max()), float(a.min()), float(a.mean()), float(a.std()) if len(a) > 1 else 0.0, float(a.sum())

        fwd_max, fwd_min, fwd_mean, fwd_std, fwd_sum = safe_stats(fwd)
        bwd_max, bwd_min, bwd_mean, bwd_std, bwd_sum = safe_stats(bwd)
        all_max, all_min, all_mean, all_std, all_sum = safe_stats(all_pkts)
        fwd_iat_max, fwd_iat_min, fwd_iat_mean, fwd_iat_std, fwd_iat_sum = safe_stats(self.fwd_iat)
        bwd_iat_max, bwd_iat_min, bwd_iat_mean, bwd_iat_std, bwd_iat_sum = safe_stats(self.bwd_iat)
        all_ts   = sorted(self.all_timestamps)
        flow_iat = [all_ts[i+1] - all_ts[i] for i in range(len(all_ts)-1)]
        flow_iat_max, flow_iat_min, flow_iat_mean, flow_iat_std, _ = safe_stats(flow_iat)
        total_pkts       = len(fwd) + len(bwd)
        flow_bytes_per_s = all_sum / duration_s
        flow_pkts_per_s  = total_pkts / duration_s

        return {
            "destination_port":             dst_port,
            "flow_duration":                duration_us,
            "total_fwd_packets":            len(fwd),
            "total_backward_packets":       len(bwd),
            "total_length_of_fwd_packets":  fwd_sum,
            "total_length_of_bwd_packets":  bwd_sum,
            "fwd_packet_length_max":        fwd_max,
            "fwd_packet_length_min":        fwd_min,
            "fwd_packet_length_mean":       fwd_mean,
            "fwd_packet_length_std":        fwd_std,
            "bwd_packet_length_max":        bwd_max,
            "bwd_packet_length_min":        bwd_min,
            "bwd_packet_length_mean":       bwd_mean,
            "bwd_packet_length_std":        bwd_std,
            "flow_bytes/s":                 flow_bytes_per_s,
            "flow_packets/s":               flow_pkts_per_s,
            "flow_iat_mean":                flow_iat_mean * 1_000_000,
            "flow_iat_std":                 flow_iat_std  * 1_000_000,
            "flow_iat_max":                 flow_iat_max  * 1_000_000,
            "flow_iat_min":                 flow_iat_min  * 1_000_000,
            "fwd_iat_total":                fwd_iat_sum   * 1_000_000,
            "fwd_iat_mean":                 fwd_iat_mean  * 1_000_000,
            "fwd_iat_std":                  fwd_iat_std   * 1_000_000,
            "fwd_iat_max":                  fwd_iat_max   * 1_000_000,
            "fwd_iat_min":                  fwd_iat_min   * 1_000_000,
            "bwd_iat_total":                bwd_iat_sum   * 1_000_000,
            "bwd_iat_mean":                 bwd_iat_mean  * 1_000_000,
            "bwd_iat_std":                  bwd_iat_std   * 1_000_000,
            "bwd_iat_max":                  bwd_iat_max   * 1_000_000,
            "bwd_iat_min":                  bwd_iat_min   * 1_000_000,
            "fwd_psh_flags":                self.fwd_psh_flags,
            "bwd_psh_flags":                self.bwd_psh_flags,
            "fwd_urg_flags":                self.fwd_urg_flags,
            "bwd_urg_flags":                self.bwd_urg_flags,
            "fwd_header_length":            self.fwd_header_len,
            "bwd_header_length":            self.bwd_header_len,
            "fwd_packets/s":                len(fwd) / duration_s,
            "bwd_packets/s":                len(bwd) / duration_s,
            "min_packet_length":            all_min,
            "max_packet_length":            all_max,
            "packet_length_mean":           all_mean,
            "packet_length_std":            all_std,
            "packet_length_variance":       all_std ** 2,
            "fin_flag_count":               self.fin_flags,
            "syn_flag_count":               self.syn_flags,
            "rst_flag_count":               self.rst_flags,
            "psh_flag_count":               self.psh_flags,
            "ack_flag_count":               self.ack_flags,
            "urg_flag_count":               self.urg_flags,
            "cwe_flag_count":               0,
            "ece_flag_count":               0,
            "down/up_ratio":                bwd_sum / fwd_sum if fwd_sum > 0 else 0,
            "average_packet_size":          all_mean,
            "avg_fwd_segment_size":         fwd_mean,
            "avg_bwd_segment_size":         bwd_mean,
            "fwd_header_length.1":          self.fwd_header_len,
            "fwd_avg_bytes/bulk":           0,
            "fwd_avg_packets/bulk":         0,
            "fwd_avg_bulk_rate":            0,
            "bwd_avg_bytes/bulk":           0,
            "bwd_avg_packets/bulk":         0,
            "bwd_avg_bulk_rate":            0,
            "subflow_fwd_packets":          len(fwd),
            "subflow_fwd_bytes":            fwd_sum,
            "subflow_bwd_packets":          len(bwd),
            "subflow_bwd_bytes":            bwd_sum,
            "init_win_bytes_forward":       0,
            "init_win_bytes_backward":      0,
            "act_data_pkt_fwd":             len(fwd),
            "min_seg_size_forward":         fwd_min,
            "active_mean":                  0,
            "active_std":                   0,
            "active_max":                   0,
            "active_min":                   0,
            "idle_mean":                    0,
            "idle_std":                     0,
            "idle_max":                     0,
            "idle_min":                     0,
        }


# =========================
# Live Detector
# =========================
class LiveDetector:
    def __init__(self, iface=None, window=10.0, auto_block=False, prob_threshold=0.7):
        self.iface           = iface
        self.window          = window
        self.auto_block      = auto_block
        self.prob_threshold  = prob_threshold
        self.flows           = {}
        self.lock            = threading.Lock()
        self.running         = False
        self.blocked_ips     = set()
        log_dir              = os.path.join(BASE_DIR, "logs")
        os.makedirs(log_dir, exist_ok=True)
        self.log_file        = os.path.join(log_dir, "live_detection_log.txt")
        print(f"[+] Log file: {self.log_file}")

    def _write_log(self, line):
        """Write a line to the log file."""
        try:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()          # ← force write to disk immediately
        except Exception as e:
            print(f"[!] Log write error: {e}")

    def _flow_key(self, pkt):
        try:
            src   = pkt.ip.src
            dst   = pkt.ip.dst
            proto = pkt.transport_layer or "OTHER"
            sport, dport = 0, 0
            if proto in ("TCP", "UDP"):
                sport = int(getattr(pkt[proto], "srcport", 0))
                dport = int(getattr(pkt[proto], "dstport", 0))
            return (src, dst, sport, dport, proto)
        except:
            return None

    def _capture_loop(self):
        asyncio.set_event_loop(asyncio.new_event_loop())
        print(f"[+] Capturing on: {self.iface or 'default'}")
        try:
            cap = pyshark.LiveCapture(interface=self.iface) if self.iface else pyshark.LiveCapture()
            for pkt in cap.sniff_continuously():
                if not self.running:
                    break
                try:
                    key = self._flow_key(pkt)
                    if not key:
                        continue
                    ts         = float(pkt.sniff_timestamp)
                    length     = int(getattr(pkt, "length", 0) or 0)
                    proto      = key[4]
                    tcp_flags  = None
                    header_len = 0
                    if proto == "TCP":
                        try:
                            tcp_flags  = pkt.tcp.flags
                            header_len = int(pkt.tcp.hdr_len) if hasattr(pkt.tcp, "hdr_len") else 20
                        except:
                            pass
                    with self.lock:
                        if key not in self.flows:
                            self.flows[key] = FlowRecord(ts)
                        self.flows[key].add_packet(length, ts, True, tcp_flags, header_len)
                        rev = (key[1], key[0], key[3], key[2], key[4])
                        if rev in self.flows:
                            self.flows[rev].add_packet(length, ts, False, tcp_flags, header_len)
                except:
                    continue
        except Exception as e:
            print(f"[!] Capture error: {e}")

    def _predict_loop(self):
        while self.running:
            time.sleep(self.window)
            self._run_predictions()

    def _run_predictions(self):
        with self.lock:
            snapshot = dict(self.flows)
            self.flows.clear()

        if not snapshot:
            print(f"[~] No flows in last {self.window}s")
            return

        records, metas = [], []
        for key, flow in snapshot.items():
            if len(flow.fwd_packets) + len(flow.bwd_packets) < 2:
                continue
            try:
                records.append(flow.extract_features(dst_port=key[3]))
                metas.append({"src": key[0], "dst": key[1], "sport": key[2], "dport": key[3], "proto": key[4]})
            except:
                continue

        if not records:
            print("[~] No complete flows.")
            return

        df = pd.DataFrame(records)
        for col in FEATURE_NAMES:
            if col not in df.columns:
                df[col] = 0
        df = df[FEATURE_NAMES]
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.fillna(0, inplace=True)

        preds  = model.predict(df.values)
        labels = label_encoder.inverse_transform(preds)

        print(f"\n[→] Analyzed {len(labels)} flows:")
        attacks = 0

        for i, label in enumerate(labels):
            meta = metas[i]
            ts   = time.strftime("%Y-%m-%d %H:%M:%S")

            if label != "BENIGN":
                attacks += 1
                line = (f"[ALERT] {ts} | "
                        f"{meta['src']}:{meta['sport']} -> "
                        f"{meta['dst']}:{meta['dport']} | "
                        f"Proto: {meta['proto']} | "
                        f"Attack: {label}")
                print(f"  ⚠  {line}")
                self._write_log(line)

                if self.auto_block and meta["src"] not in self.blocked_ips:
                    try:
                        block_ip(meta["src"])
                        self.blocked_ips.add(meta["src"])
                        print(f"  🔒 Blocked: {meta['src']}")
                    except Exception as e:
                        print(f"  [!] Block failed: {e}")
            else:
                # ✅ THIS IS THE KEY FIX — log BENIGN flows too
                line = f"[OK] {meta['src']} -> {meta['dst']} | Proto: {meta['proto']} | BENIGN"
                print(f"  ✓  {line}")
                self._write_log(line)

        if attacks == 0:
            print(f"[✓] All {len(labels)} flows BENIGN. Network clean.")
        else:
            print(f"[⚠] {attacks} ATTACK(S) in {len(labels)} flows!")

    def start(self):
        # ✅ Clear log file on every fresh start
        try:
            open(self.log_file, "w").close()
            print(f"[+] Log cleared: {self.log_file}")
        except Exception as e:
            print(f"[!] Could not clear log: {e}")

        self.running = True
        t1 = threading.Thread(target=self._capture_loop, daemon=True)
        t2 = threading.Thread(target=self._predict_loop, daemon=True)
        t1.start()
        t2.start()
        try:
            while self.running:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n[+] Stopping...")
            self.running = False


# =========================
# Main
# =========================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--iface",  type=str,   default=None)
    parser.add_argument("--window", type=float, default=10.0)
    parser.add_argument("--block",  action="store_true")
    parser.add_argument("--prob",   type=float, default=0.7)
    args = parser.parse_args()

    print("=" * 55)
    print("  AI-Driven Intelligent Firewall — Live Detector")
    print("=" * 55)
    print(f"  Interface : {args.iface or 'auto-detect'}")
    print(f"  Window    : {args.window}s")
    if args.block:
        print("  ⚠  Auto-block ENABLED — run as Administrator!")
    print("=" * 55 + "\n")

    LiveDetector(
        iface=args.iface,
        window=args.window,
        auto_block=args.block,
        prob_threshold=args.prob
    ).start()