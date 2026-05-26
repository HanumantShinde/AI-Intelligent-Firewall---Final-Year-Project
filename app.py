from flask import Flask, request, render_template, send_file, url_for, jsonify
import pandas as pd
import joblib
import json
import os
import datetime
import threading
import numpy as np

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

LOG_FILE = os.path.join("logs", "live_detection_log.txt")
os.makedirs("logs", exist_ok=True)

# ── Load model ──
print("[+] Loading model...")
model         = joblib.load("xgb_firewall_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")

with open("feature_list.json", "r") as f:
    FEATURE_NAMES = json.load(f)

print(f"[+] Model ready · {len(FEATURE_NAMES)} features · {len(label_encoder.classes_)} classes")

# ── Live detector state ──
detector_thread  = None
detector_running = False
detector_obj     = None


# ══════════════════════════════════════════
#  CSV SCAN ROUTES
# ══════════════════════════════════════════

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return "No file uploaded", 400
    file = request.files["file"]
    if file.filename == "":
        return "No file selected", 400

    try:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename  = os.path.join(UPLOAD_FOLDER, f"{timestamp}_{file.filename}")
        file.save(filename)
        print(f"[+] File saved: {filename}")

        df = pd.read_csv(filename, low_memory=False)
        df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
        print(f"[+] Loaded {len(df)} rows")

        for col in FEATURE_NAMES:
            if col not in df.columns:
                df[col] = 0

        X = df[FEATURE_NAMES].copy()
        X.replace([np.inf, -np.inf], np.nan, inplace=True)
        X.fillna(0, inplace=True)

        y_pred           = model.predict(X.values)
        predicted_labels = label_encoder.inverse_transform(y_pred)
        df["Predicted_Label"] = predicted_labels

        output_file = filename.replace(".csv", "_predicted.csv")
        df.to_csv(output_file, index=False)

        # Stats
        total_count  = len(df)
        label_counts = df["Predicted_Label"].value_counts().to_dict()
        benign_count = label_counts.get("BENIGN", 0)
        attack_count = total_count - benign_count
        threat_pct   = round(attack_count / total_count * 100, 1) if total_count > 0 else 0

        sorted_labels = sorted(label_counts.keys(), key=lambda x: (x != "BENIGN", -label_counts[x]))
        chart_labels  = sorted_labels
        chart_data    = [label_counts[l] for l in sorted_labels]

        # Preview columns
        possible_cols = [
            "destination_port", "flow_duration", "total_fwd_packets",
            "total_backward_packets", "flow_bytes/s", "flow_packets/s",
            "syn_flag_count", "rst_flag_count", "psh_flag_count"
        ]
        display_cols = [c for c in possible_cols if c in df.columns]
        preview_df   = df[display_cols + ["Predicted_Label"]].head(50).copy()

        for col in preview_df.select_dtypes(include=[float]).columns:
            preview_df[col] = preview_df[col].round(2)

        preview_cols = [c.replace("_", " ").upper() for c in display_cols] + ["PREDICTION"]
        preview_rows = preview_df.values.tolist()

        return render_template(
            "result.html",
            total_count  = total_count,
            benign_count = benign_count,
            attack_count = attack_count,
            threat_pct   = threat_pct,
            label_counts = label_counts,
            chart_labels = chart_labels,
            chart_data   = chart_data,
            preview_cols = preview_cols,
            preview_rows = preview_rows,
            download_url = url_for("download_file", filename=os.path.basename(output_file))
        )

    except Exception as e:
        import traceback
        print("[!] Error:", traceback.format_exc())
        return f"<pre style='color:red;background:#111;padding:20px'>Error:\n{traceback.format_exc()}</pre>", 500


@app.route("/download/<filename>")
def download_file(filename):
    return send_file(os.path.join(UPLOAD_FOLDER, filename), as_attachment=True)


# ══════════════════════════════════════════
#  LIVE MONITOR ROUTES
# ══════════════════════════════════════════

@app.route("/live")
def live_page():
    return render_template("live.html")


@app.route("/live/start", methods=["POST"])
def live_start():
    global detector_thread, detector_running, detector_obj

    if detector_running:
        return jsonify({"status": "already_running", "message": "Detector is already running."})

    data     = request.get_json() or {}
    iface    = data.get("iface", "Wi-Fi")
    window_s = float(data.get("window", 10))
    autoblock= bool(data.get("autoblock", False))

    try:
        # Import here so Flask still works if pyshark not installed
        from live_detector import LiveDetector

        detector_obj    = LiveDetector(iface=iface, window=window_s, auto_block=autoblock)
        detector_running = True

        def run():
            global detector_running
            try:
                detector_obj.start()
            except Exception as e:
                print(f"[!] Detector error: {e}")
            finally:
                detector_running = False

        detector_thread = threading.Thread(target=run, daemon=True)
        detector_thread.start()

        return jsonify({"status": "started", "message": f"Live detector started on {iface} · window={window_s}s"})

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/live/stop", methods=["POST"])
def live_stop():
    global detector_running, detector_obj

    if detector_obj:
        detector_obj.running = False

    detector_running = False
    return jsonify({"status": "stopped", "message": "Detector stopped successfully."})


@app.route("/live/status")
def live_status():
    blocked_count = 0
    if detector_obj and hasattr(detector_obj, 'blocked_ips'):
        blocked_count = len(detector_obj.blocked_ips)

    return jsonify({
        "running":       detector_running,
        "blocked_count": blocked_count
    })


@app.route("/live/log")
def live_log():
    """Return new log lines since last poll."""
    since = int(request.args.get("since", 0))

    if not os.path.exists(LOG_FILE):
        return jsonify({"lines": [], "total_lines": 0})

    with open(LOG_FILE, "r", encoding="utf-8", errors="replace") as f:
        all_lines = f.readlines()

    new_lines   = [l.strip() for l in all_lines[since:] if l.strip()]
    total_lines = len(all_lines)

    return jsonify({"lines": new_lines, "total_lines": total_lines})


# ══════════════════════════════════════════
if __name__ == "__main__":
    print("\n" + "="*50)
    print("  AI Intelligent Firewall — Web Dashboard")
    print("  CSV Scan  : http://127.0.0.1:5000")
    print("  Live Mon. : http://127.0.0.1:5000/live")
    print("="*50 + "\n")
    app.run(debug=True)