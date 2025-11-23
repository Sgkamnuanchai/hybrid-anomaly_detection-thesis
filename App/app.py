from flask import Flask, request, jsonify
from datetime import datetime, timezone, timedelta
from threading import Lock
import re, json, os
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
import requests, time
from datetime import datetime


app = Flask(__name__)

import os, csv
from threading import Lock
from datetime import datetime, timezone

LOG_DIR = os.getenv("PREDICT_LOG_DIR", "./pred_logs")  # โฟลเดอร์เก็บ CSV
os.makedirs(LOG_DIR, exist_ok=True)

_csv_lock = Lock()
_current_log_date = None  # YYYYMMDD ของไฟล์ล่าสุด
_csv_header = [
    "@timestamp","srcip","dstip","proto","state","log_event",
    "sbytes","dbytes","dur","sport",
    "rf_pred","rf_prob_all","iso_score","rec_error","feature_set"
]

# ===================== Config =====================
PROTOCOL_MAP = {6:"tcp",17:"udp",1:"icmp",46:"rsvp",47:"gre",89:"ospf",0:"icmp"}
SYSLOG_TOLERANCE = timedelta(seconds=60)
SYSLOG_RETENTION = timedelta(minutes=10)

# ---- model paths (เปลี่ยนได้ตามจริง หรือ override ด้วย ENV) ----
RF_PATH      = os.getenv("RF_PATH",      "../model/rf_best_v6-1.pkl")
ISO_PATH     = os.getenv("ISO_PATH",     "../model/iso_v6-1.pkl")
AE_PATH      = os.getenv("AE_PATH",      "../model/autoencoder_v6-1.pth")
PREPROC_PATH = os.getenv("PREPROC_PATH", "../model/preproc_v6-1.pkl")  # ColumnTransformer(MinMax+OHE)


ES_URL   = os.getenv("ES_URL",   "http://localhost:9200")
ES_USER  = os.getenv("ES_USER",  "")
ES_PASS  = os.getenv("ES_PASS",  "")
ES_INDEX = os.getenv("ES_INDEX", "hybrid-v6")
# ES_INDEX = os.getenv("ES_INDEX", "Hybrid-ml-v1")
ES_VERIFY_SSL = os.getenv("ES_VERIFY_SSL", "false").lower() == "true"  # true/false

#==============================================

def ip_to_features(series: pd.Series, prefix: str, mask: int = 24) -> pd.DataFrame:
    """
    แปลงคอลัมน์ IP (string) เป็นฟีเจอร์ {prefix}_oct1..4 และ {prefix}_subnet
    ใช้วิธีคูณด้วย 256 แทน bitshift เพื่อเลี่ยง error เรื่อง dtype
    """
    parts = series.astype(str).str.split('.', expand=True)

    # แปลงเป็นตัวเลขล้วน (ผิดรูปให้เป็น 0) และบังคับเป็น int64
    for i in range(4):
        parts[i] = pd.to_numeric(parts[i], errors='coerce').fillna(0).astype(np.int64)

    out = pd.DataFrame({
        f"{prefix}_oct1": parts[0],
        f"{prefix}_oct2": parts[1],
        f"{prefix}_oct3": parts[2],
        f"{prefix}_oct4": parts[3],
    })

    if mask == 8:
        out[f"{prefix}_subnet"] = parts[0]
    elif mask == 16:
        # A.B.xxx.xxx  ->  A*256 + B
        out[f"{prefix}_subnet"] = (parts[0] * 256) + parts[1]
    elif mask == 24:
        # A.B.C.xxx    ->  A*65536 + B*256 + C
        out[f"{prefix}_subnet"] = (parts[0] * 65536) + (parts[1] * 256) + parts[2]
    else:
        raise ValueError("mask ต้องเป็น 8, 16 หรือ 24")

    return out

def _csv_path_for_today():
    d = datetime.now(timezone.utc).strftime("%Y%m%d")
    return os.path.join(LOG_DIR, f"hybrid_pred_{d}.csv"), d

def append_predictions_csv(rows: list):
    """
    rows: list ของ dict (ผลที่แสดงในจอ) — บันทึกทุกแถวลง CSV ของวันนั้น
    """
    global _current_log_date
    path, today = _csv_path_for_today()

    # เตรียมข้อมูลให้อยู่ตาม header
    def _rowify(r: dict):
        ts = r.get("@timestamp") or datetime.now(timezone.utc).isoformat()
        probs = r.get("rf_prob") or r.get("rf_prob_all")  # อาจเป็น list/multiclass
        if isinstance(probs, (list, tuple)):
            probs = json.dumps(probs, ensure_ascii=False)
        return {
            "@timestamp": ts,
            "srcip": r.get("ipv4_src_addr"),
            "dstip": r.get("ipv4_dst_addr"),
            "proto": r.get("proto"),
            "state": r.get("state"),
            "log_event": r.get("log_event"),
            "sbytes": r.get("sbytes"),
            "dbytes": r.get("dbytes"),
            "dur": r.get("dur"),
            "sport": r.get("sport"),
            "rf_pred": r.get("rf_pred"),
            "rf_prob_all": probs
            # "iso_score": r.get("iso_score"),
            # "rec_error": r.get("rec_error"),
            # "feature_set": r.get("used_feature_set"),
        }

    with _csv_lock:
        # เช็คเปลี่ยนวัน/ไฟล์
        rotate = (_current_log_date != today)
        _current_log_date = today

        # เขียนไฟล์ (ถ้าไฟล์ใหม่จะเขียน header ให้ด้วย)
        file_exists = os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=_csv_header)
            if rotate or not file_exists:
                w.writeheader()
            for r in rows:
                w.writerow(_rowify(r))

        print(f"📝 saved {len(rows)} rows to {os.path.basename(path)}")

# ===================== Utilities =====================
def to_int(x, default=None):
    try: return int(float(x))
    except Exception: return default

def to_float(x, default=None):
    try: return float(x)
    except Exception: return default

def to_utc_dt(value):
    if value is None: return None
    if isinstance(value, str):
        try:
            if value.endswith("Z"): value = value[:-1] + "+00:00"
            return datetime.fromisoformat(value).astimezone(timezone.utc)
        except Exception:
            pass
    try:
        num = float(value)
        if num > 1e12: num = num / 1000.0  # ms -> s
        return datetime.fromtimestamp(num, tz=timezone.utc)
    except Exception:
        return None

def proto_name(num): 
    return PROTOCOL_MAP.get(num, str(num)) if num is not None else "unknown"

def extract_syslog_code(msg):
    if msg is None: return "unknown"
    m = re.search(r'%([A-Z0-9_-]+)', str(msg))
    return m.group(1) if m else "unknown"

def derive_state(proto_str: str, tcp_flags_val):
    p = (proto_str or "").lower()
    if p != "tcp": 
        return "INT"
    if tcp_flags_val is None or (isinstance(tcp_flags_val,float) and np.isnan(tcp_flags_val)):
        return "UNK"
    f = int(tcp_flags_val)
    if f == 2:                 # SYN
        return "INT"
    elif f in (18, 24, 25, 26):
        return "CON"           # established/data-ish
    elif f == 17:
        return "FIN"
    elif f in (4, 20, 28):
        return "RST"
    elif f == 16:
        return "ACK"
    elif f == 0:
        return "UNK"
    else:
        return "UNK"

# ===================== Caches/State =====================
syslog_cache = {}
syslog_lock = Lock()
reverse_bytes_cache = {}
bytes_lock = Lock()

def syslog_add(srcip, ts, code):
    if not srcip or ts is None: return
    with syslog_lock:
        arr = syslog_cache.get(srcip, [])
        arr.append((ts, code))
        cutoff = ts - SYSLOG_RETENTION
        arr = [x for x in arr if x[0] >= cutoff]
        syslog_cache[srcip] = arr

def syslog_match(srcip, ts):
    if (not srcip) or (ts is None): return None
    with syslog_lock:
        arr = syslog_cache.get(srcip, [])
        if not arr: return None
        best = None; best_dt = None
        for (t, code) in arr:
            if abs(t - ts) <= SYSLOG_TOLERANCE:
                if (best_dt is None) or (abs(best_dt - ts) > abs(t - ts)):
                    best, best_dt = code, t
        return best

# ===================== NetFlow transform =====================
def transform_netflow_event(ev):
    """
    รับ event จาก Logstash (codec netflow) แล้วทำให้เป็นแถวที่โมเดล v6 ใช้ได้:
    - sbytes = in_bytes
    - dbytes = in_bytes ของ flow ฝั่งกลับ (หากเจอ), ไม่เจอ = 0
    - dur    = last_switched - first_switched (วินาที; ไม่มี = 0)
    - sport  = l4_src_port
    - proto  = map จาก protocol number
    - state  = map จาก tcp_flags (INT/CON/FIN/RST/ACK/UNK)
    - log_event = จาก syslog_match (หรือ "normal_traffic")
    """
    # nf = ev.get("netflow", ev)
    def _clean_placeholder(x):
        return None if isinstance(x, str) and x.startswith("%{") and x.endswith("}") else x

    nf = ev
    # srcip = nf.get("ipv4_src_addr") or nf.get("srcip") or nf.get("source_ipv4")
    # dstip = nf.get("ipv4_dst_addr") or nf.get("dstip") or nf.get("destination_ipv4")
    srcip = _clean_placeholder(nf.get("ipv4_src_addr") or nf.get("srcip") or nf.get("source_ipv4"))
    dstip = _clean_placeholder(nf.get("ipv4_dst_addr") or nf.get("dstip") or nf.get("destination_ipv4"))
    protocol_num = to_int(nf.get("protocol"))
    in_bytes = to_float(nf.get("in_bytes"), 0.0)
    in_pkts  = to_float(nf.get("in_pkts"), 0.0)  # ไม่ได้ใช้ใน v6 แต่อยู่เผื่อ debug
    tcp_flags = to_int(nf.get("tcp_flags"))
    sport = to_int(nf.get("l4_src_port") or nf.get("src_port"))
    dport = to_int(nf.get("l4_dst_port") or nf.get("dst_port"))

    first_sw = to_utc_dt(nf.get("first_switched") or nf.get("first_sw"))
    last_sw  = to_utc_dt(nf.get("last_switched") or nf.get("last_sw"))
    if first_sw and last_sw:
        dur = max((last_sw - first_sw).total_seconds(), 0.0)
        ts_for_match = last_sw
    else:
        ts_for_match = to_utc_dt(ev.get("@timestamp") or nf.get("@timestamp"))
        dur = 0.0

    proto = proto_name(protocol_num)
    state = derive_state(proto, tcp_flags)

    # dbytes จากฝั่ง reverse 5-tuple
    key  = (srcip, dstip, protocol_num, sport, dport)
    rkey = (dstip, srcip, protocol_num, dport, sport)
    with bytes_lock:
        dbytes = reverse_bytes_cache.pop(rkey, None)
        reverse_bytes_cache[key] = in_bytes

    log_code  = syslog_match(srcip, ts_for_match)
    log_event = log_code if log_code else "normal_traffic"

    # เผื่อกรณีฝั่ง Logstash ตั้งชื่อ "long_event" พิมพ์ตก ให้ map มาเป็น log_event
    long_event = ev.get("long_event")
    if long_event and isinstance(long_event, str):
        log_event = long_event

    row = {
        # fields raw (เผื่อ debug/ดูย้อนหลัง)
        "ipv4_src_addr": srcip,
        "ipv4_dst_addr": dstip,
        "protocol": float(protocol_num) if protocol_num is not None else None,
        "in_bytes": in_bytes,
        "in_pkts": in_pkts,
        "tcp_flags": float(tcp_flags) if tcp_flags is not None else None,
        "dur": dur,
        "sport": sport,
        "proto": proto,
        "dbytes": float(dbytes) if dbytes is not None else 0.0,
        "log_event": log_event,
        # ====== features ที่โมเดล v6 ใช้ ======
        "sbytes": in_bytes,
        "state": state,

        "@timestamp": (ts_for_match or datetime.now(timezone.utc)).isoformat()
    }
    row["srcip"] = row["ipv4_src_addr"]
    row["dstip"] = row["ipv4_dst_addr"]
    return row

def normalize_payload(p):
    if isinstance(p, list): return p
    if isinstance(p, dict): return [p]
    return []

# ===================== Model (v6) =====================
class Autoencoder(nn.Module):
    def __init__(self, in_dim, latent_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 64), nn.ReLU(),
            nn.Linear(64, 32),     nn.ReLU(),
            nn.Linear(32, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32), nn.ReLU(),
            nn.Linear(32, 64),         nn.ReLU(),
            nn.Linear(64, in_dim),     nn.Sigmoid()
        )
    def forward(self, x):
        z = self.encoder(x)
        xr = self.decoder(z)
        return xr, z

device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
rf      = joblib.load(RF_PATH)
iso     = joblib.load(ISO_PATH)
preproc = joblib.load(PREPROC_PATH)   # รวม MinMax + OHE (fit ด้วยฟีเจอร์ v6)

# ฟีเจอร์ที่ต้องมีตรงกับตอนเทรน v6
NUM_COLS = [
    "sbytes", "dur", "dbytes", "sport",
    "srcip_oct1","srcip_oct2","srcip_oct3","srcip_subnet",
    "dstip_oct1","dstip_oct2","dstip_oct3","dstip_subnet"
]

CAT_COLS = ["state","proto","log_event"]



# หา input_dim ของ AE จาก preproc
_sample_df = pd.DataFrame([{**{c:0 for c in NUM_COLS}, **{c:"UNK" for c in CAT_COLS}}])
input_dim  = preproc.transform(_sample_df).shape[1]
latent_dim = 16

ae = Autoencoder(input_dim, latent_dim).to(device)
ae.load_state_dict(torch.load(AE_PATH, map_location=device))
ae.eval()

@torch.no_grad()
def ae_forward(x_np):
    xt = torch.tensor(x_np, dtype=torch.float32, device=device)
    xr, z = ae(xt)
    rec = torch.mean((xt - xr)**2, dim=1).cpu().numpy()
    z   = z.cpu().numpy()
    return z, rec

def build_feature_df(rows_df: pd.DataFrame) -> pd.DataFrame:
    df = rows_df.copy()

    # ----- เตรียมคอลัมน์ srcip / dstip จากข้อมูลดิบ -----
    # ถ้ามี dsip แต่ไม่มี dstip ให้ rename ให้ก่อน (เผื่อกรณีอื่น ๆ)
    if "dsip" in df.columns and "dstip" not in df.columns:
        df = df.rename(columns={"dsip": "dstip"})

    # map จาก field ที่ transform_netflow_event สร้างไว้
    if "srcip" not in df.columns:
        if "ipv4_src_addr" in df.columns:
            df["srcip"] = df["ipv4_src_addr"]
        else:
            df["srcip"] = ""

    if "dstip" not in df.columns:
        if "ipv4_dst_addr" in df.columns:
            df["dstip"] = df["ipv4_dst_addr"]
        else:
            df["dstip"] = ""

    # เติมค่า missing IP ให้เป็น 0.0.0.0 กัน error
    df["srcip"] = df["srcip"].fillna("0.0.0.0")
    df["dstip"] = df["dstip"].fillna("0.0.0.0")

    # ----- สร้างฟีเจอร์ IP ตามฟังก์ชัน ip_to_features -----
    src_feats = ip_to_features(df["srcip"], prefix="srcip", mask=24)
    dst_feats = ip_to_features(df["dstip"], prefix="dstip", mask=24)

    # รวมกลับเข้า DataFrame
    df = pd.concat([df, src_feats, dst_feats], axis=1)

    # ----- จัดการ numeric / categorical columns ให้พร้อมใช้ -----
    for c in NUM_COLS:
        if c not in df.columns:
            df[c] = 0
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    for c in CAT_COLS:
        if c not in df.columns:
            df[c] = "UNK"
        df[c] = df[c].astype(str)

    return df[NUM_COLS + CAT_COLS]


def run_hybrid_predict(rows: list):
    df_rows = pd.DataFrame(rows)
    feat_df = build_feature_df(df_rows)

    # 1) Preproc (MinMax+OHE)
    X_pre = preproc.transform(feat_df)  # ndarray (N, input_dim)

    # 2) AE -> latent + reconstruction error
    z, rec_err = ae_forward(X_pre)

    # 3) ISO score (กลับสัญญาณให้ "สูง=สงสัย")
    iso_score = -iso.score_samples(z).reshape(-1, 1)

    # 4) ฟีเจอร์เข้า RF: ลองจับคู่อัตโนมัติกับขนาดโมเดล
    X_latent       = z
    X_latent_ifre  = np.hstack([z, iso_score, rec_err.reshape(-1,1)])
    want = rf.n_features_in_
    candidates = [("latent", X_latent), ("latent+iso+rec", X_latent_ifre), ("preproc_out", X_pre)]

    picked_name, X_used = None, None
    for name, Xc in candidates:
        if Xc.shape[1] == want:
            picked_name, X_used = name, Xc
            break
    if X_used is None:
        raise ValueError(f"RF expects {want} features, but got latent={X_latent.shape[1]}, latent+2={X_latent_ifre.shape[1]}, preproc_out={X_pre.shape[1]}.")

    X_for_rf = X_used
    if hasattr(rf, "feature_names_in_"):
        X_for_rf = pd.DataFrame(X_used, columns=list(rf.feature_names_in_))

    y_pred  = rf.predict(X_for_rf)
    # y_prob  = rf.predict_proba(X_for_rf)[:, 1] if hasattr(rf,"predict_proba") else np.zeros(len(y_pred))
    y_pred = rf.predict(X_for_rf)

    if hasattr(rf, "predict_proba"):
        proba = rf.predict_proba(X_for_rf)
        # เก็บทุกคลาส (0,1,2)
        y_prob_all = proba.tolist()
    else:
        y_prob_all = [[0,0,0]] * len(y_pred)


    # แนบผลลง rows + print สรุป
    enriched = []
    for i, r in enumerate(rows):
        out = dict(r)
        # out.update({
        #     "used_feature_set": picked_name,
        #     "rf_pred": int(y_pred[i]) if np.ndim(y_pred[i])==0 else y_pred[i],
        #     "rf_prob_attack": float(y_prob[i]),
        #     "iso_score": float(iso_score[i,0]),
        #     "rec_error": float(rec_err[i]),
        # })
        out.update({
            "rf_pred": int(y_pred[i]),
            "rf_prob": y_prob_all[i],  # [p0, p1, p2]
            "iso_score": float(iso_score[i,0]),
            "rec_error": float(rec_err[i]),
        })
        enriched.append(out)
    return enriched

def es_bulk_index(rows: list):
    """
    ส่งเอกสารเข้า Elasticsearch ด้วย _bulk (NDJSON)
    ต้องมี ES_URL, ES_INDEX, ES_USER, ES_PASS
    """
    if not rows:
        return {"took": 0, "errors": False, "items": []}

    lines = []
    for doc in rows:
        lines.append(json.dumps({ "index": { "_index": ES_INDEX } }))
        lines.append(json.dumps(doc, default=str))
    payload = "\n".join(lines) + "\n"

    try:
        r = requests.post(
            f"{ES_URL}/_bulk",
            data=payload.encode("utf-8"),
            headers={"Content-Type": "application/x-ndjson"},
            auth=(ES_USER, ES_PASS) if ES_USER or ES_PASS else None,
            verify=ES_VERIFY_SSL,
            timeout=10
        )
        ok = r.status_code in (200, 201)
        if not ok:
            print(f"❌ ES bulk failed: HTTP {r.status_code} {r.text[:500]}")
        else:
            resp = r.json()
            if resp.get("errors"):
                print("⚠️ ES bulk has item errors")
            else:
                print(f"✅ ES bulk ok: took={resp.get('took')}ms items={len(rows)}")
        return r.json() if ok else {"errors": True, "status": r.status_code}
    except Exception as e:
        print(f"❌ ES bulk exception: {e}")
        return {"errors": True, "exception": str(e)}


# ===================== ROUTES =====================
@app.get("/health")
def health():
    print("Flask health check OK")
    return jsonify({"status":"ok"})

@app.post("/ingest/syslog")
def ingest_syslog():
    data = request.get_json(force=True, silent=True)
    events = normalize_payload(data)
    added = 0
    for ev in events:
        host_field = ev.get("host")
        srcip = (ev.get("host_ip")
                 or (host_field.get("ip") if isinstance(host_field, dict) else None)
                 or ev.get("host")
                 or ev.get("srcip"))
        msg = (ev.get("event_original")
               or (ev.get("event", {}).get("original") if isinstance(ev.get("event"), dict) else None)
               or ev.get("message") or ev.get("log"))
        ts = to_utc_dt(ev.get("@timestamp") or ev.get("timestamp"))
        code = extract_syslog_code(msg)
        if srcip and ts:
            syslog_add(srcip, ts, code)
            added += 1
    print(f"[SYSLOG] received {added} events, cache={len(syslog_cache)}")
    return jsonify({"ok": True, "cached": added})

@app.post("/ingest/netflow")
def ingest_netflow():
    data = request.get_json(force=True, silent=True)
    events = normalize_payload(data)
    
    # 1) แปลงเป็นคอลัมน์ที่ต้องใช้
    base_rows = [transform_netflow_event(ev) for ev in events]

    # 2) รัน hybrid model v6
    try:
        rows = run_hybrid_predict(base_rows)
    except Exception as e:
        print(f"inference error: {e}")
        return jsonify({"ok": False, "error": str(e), "rows": base_rows}), 500

    # 3) พิมพ์ผลทำนายบางแถวเพื่อยืนยันทุกครั้ง
    print(f"predicted {len(rows)} flow(s)")
    for r in rows[:2]:
        print("  ", json.dumps({
            "src": r.get("ipv4_src_addr"), "dst": r.get("ipv4_dst_addr"),
            "proto": r.get("proto"), "state": r.get("state"),
            "log_event": r.get("log_event"),
            "sbytes": r.get("sbytes"), "dbytes": r.get("dbytes"),
            "dur": r.get("dur"), "sport": r.get("sport"),
            "rf_pred": r.get("rf_pred"), "prob": r.get("rf_prob")
            # "iso": r.get("iso_score"), "rec": r.get("rec_error"),
            # "feat": r.get("used_feature_set")
        }, indent=2, default=str))
    # บันทึกผลทำนายทุกแถวลง CSV รายวัน
    append_predictions_csv(rows)

    # 4) === ส่งเฉพาะคลาส 1 และ 2 เข้า Elasticsearch ===
    #    แปลงเอกสารให้อยู่ในรูปพร้อมแสดงใน Kibana
    to_es = []
    for r in rows:
        pred = int(r.get("rf_pred", -1))
        src  = r.get("ipv4_src_addr")
        dst  = r.get("ipv4_dst_addr")

        reasons = []
        if pred not in (1, 2):
            reasons.append(f"pred={pred}")
        if not src:
            reasons.append("src=None")
        if not dst:
            reasons.append("dst=None")
        if isinstance(src, str) and src.startswith("%{"):
            reasons.append(f"src=placeholder:{src}")
        if isinstance(dst, str) and dst.startswith("%{"):
            reasons.append(f"dst=placeholder:{dst}")

        # if not r.get("ipv4_src_addr") or not r.get("ipv4_dst_addr"):
        #     print("⚠️ skip send to ES: missing real src/dst (placeholder?)", r.get("ipv4_src_addr"), r.get("ipv4_dst_addr"))
        #     continue
        if reasons:
            # print("⚠️ skip because:", ", ".join(reasons), "| raw:", json.dumps(r, default=str))
            continue
        
        pred = int(r.get("rf_pred", -1))
        if pred in (1, 2):
            severity = "critical" if pred == 1 else "suspicious"    # ตามโจทย์: 1=critical, 2=suspicious
            doc = {
                "@timestamp": r.get("@timestamp") or datetime.now(timezone.utc).isoformat(),
                "srcip": r.get("ipv4_src_addr"),
                "dstip": r.get("ipv4_dst_addr"),
                "proto": r.get("proto"),
                "state": r.get("state"),
                "log_event": r.get("log_event"),
                "sbytes": r.get("sbytes"),
                "dbytes": r.get("dbytes"),
                "dur": r.get("dur"),
                "sport": r.get("sport"),
                "rf_pred": pred,
                "severity": severity
                # proba: ถ้าเป็น multiclass เก็บทั้งแถวไว้ดูใน Discover
                # "rf_prob_all": r.get("rf_prob", None),
                # สำหรับกราฟ/alert
                # "iso_score": r.get("iso_score"),
                # "rec_error": r.get("rec_error"),
                # "feature_set": r.get("used_feature_set")
            }
            to_es.append(doc)

    if to_es:
        es_bulk_index(to_es)
        print(f"✅ sent to ES: {len(to_es)} docs")
    else:
        print("ℹ️ no docs to send to ES (filtered out).")

    return jsonify({"ok": True, "count": len(rows), "rows": rows})

if __name__ == "__main__":
    print("Flask v6 server on http://0.0.0.0:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
