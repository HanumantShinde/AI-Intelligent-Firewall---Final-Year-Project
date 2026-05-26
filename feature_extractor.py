import sys
import pandas as pd
from scapy.all import PcapReader, TCP, UDP, ICMP
from collections import defaultdict
import time

def extract_features(pcap_path, out_csv, max_packets=None):
    print(f"\n[+] Starting extraction: {pcap_path}")

    flows = defaultdict(lambda: {
        "packets": 0,
        "bytes": 0,
        "min_pkt": float('inf'),
        "max_pkt": 0,
        "timestamps": []
    })

    start = time.time()
    reader = PcapReader(pcap_path)

    for i, pkt in enumerate(reader):
        if max_packets and i >= max_packets:
            break

        if not hasattr(pkt, "time"):
            continue

        # Get protocol
        if TCP in pkt:
            proto = "TCP"
            sport = pkt[TCP].sport
            dport = pkt[TCP].dport
        elif UDP in pkt:
            proto = "UDP"
            sport = pkt[UDP].sport
            dport = pkt[UDP].dport
        else:
            proto = "OTHER"
            sport = 0
            dport = 0

        # Try to get IPs
        try:
            src_ip = pkt.src
            dst_ip = pkt.dst
        except:
            src_ip = "0.0.0.0"
            dst_ip = "0.0.0.0"

        key = (src_ip, dst_ip, sport, dport, proto)

        size = len(pkt)
        flows[key]["packets"] += 1
        flows[key]["bytes"] += size
        flows[key]["min_pkt"] = min(flows[key]["min_pkt"], size)
        flows[key]["max_pkt"] = max(flows[key]["max_pkt"], size)
        flows[key]["timestamps"].append(pkt.time)

        if i % 50000 == 0:
            print(f"Processed {i} packets...")

    reader.close()

    # Convert flows to rows
    rows = []
    for (src_ip, dst_ip, sport, dport, proto), data in flows.items():
        duration = data["timestamps"][-1] - data["timestamps"][0] if len(data["timestamps"]) > 1 else 0
        rows.append({
            "src_ip": src_ip,
            "dst_ip": dst_ip,
            "sport": sport,
            "dport": dport,
            "protocol": proto,
            "packets": data["packets"],
            "bytes": data["bytes"],
            "min_pkt": data["min_pkt"],
            "max_pkt": data["max_pkt"],
            "duration": duration
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"\n[+] Saved: {out_csv}")
    print(f"[+] Time taken: {round(time.time() - start, 2)} seconds")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage:")
        print("python fast_extractor.py <input.pcap> <output.csv> [--max MAX_PACKETS]")
        sys.exit(1)

    pcap_file = sys.argv[1]
    out_csv = sys.argv[2]
    max_packets = int(sys.argv[3]) if len(sys.argv) == 4 else None

    extract_features(pcap_file, out_csv, max_packets)
