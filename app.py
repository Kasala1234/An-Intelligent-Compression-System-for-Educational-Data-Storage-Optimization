# app.py - SmartCompression single-file Streamlit application
# Requirements: streamlit pillow brotli pandas plotly
# Run: streamlit run app.py

import os
import io
import json
import time
import uuid
import zipfile
import sqlite3
import heapq
import zlib
from collections import Counter, namedtuple
from datetime import datetime
from typing import List, Dict

import streamlit as st
from PIL import Image
import brotli
import pandas as pd
import plotly.express as px

# ----------------------------
# Config & directories
# ----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
COMPRESS_DIR = os.path.join(BASE_DIR, "compressed")
TEMP_DIR = os.path.join(BASE_DIR, "temp")
DB_PATH = os.path.join(BASE_DIR, "history.db")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(COMPRESS_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)

# ----------------------------
# Page config & modern CSS
# ----------------------------
st.set_page_config(page_title="SmartCompression", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
    <style>
    /* Card */
    .card {
        background: #f9fafc;
        border-radius: 12px;
        padding: 16px;
        box-shadow: 0 6px 20px rgba(15,23,36,0.04);
        border: 1px solid rgba(15,23,36,0.04);
    }

    /* Buttons */
    .stButton>button {
        background: linear-gradient(90deg, #4facfe, #00f2fe);
        color: white;
        font-weight: 600;
        border-radius: 10px;
        padding: 10px 18px;
        border: none;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: scale(1.05);
        box-shadow: 0 10px 25px rgba(124,58,237,0.25);
    }

    /* Footer */
    .footer {
        position: fixed;
        left: 0;
        right: 0;
        bottom: 0;
        background: linear-gradient(90deg, #667eea, #764ba2);
        color: white;
        text-align: center;
        padding: 12px;
        font-size: 14px;
        font-weight: 500;
    }
    </style>
""", unsafe_allow_html=True)

st.title("📦 SmartCompression — Educational Data Lab")

st.write("Lightweight interactive lab to compress/decompress research & educational files with per-file algorithm selection, history and analytics.")

# Add footer with names
st.markdown("""
    <div class="footer">
        Vamsi Krishna K (22MID0122) · Koushik J (22MID0235) · Keerthana P (22MID0184) · 
        Bhanuja V (22MIC0133)<br>
        <i>Under the Guidance of Prof. MALINI S</i>
    </div>
""", unsafe_allow_html=True)

# Footer HTML (sticky)
FOOTER_HTML = """
<div class="app-footer">
  <div style="text-align:center;line-height:1.2;">
    <div style="font-weight:700">Vamsi Krishna K (22MID0122) &nbsp; • &nbsp; Koushik J (22MID0235) &nbsp; • &nbsp; Keerthana P (22MID0184) &nbsp; • &nbsp; Bhanuja V (22MIC0133)</div>
    <div style="font-size:12px;margin-top:4px">Under the Guidance of Prof. MALINI S</div>
  </div>
</div>
"""
# ----------------------------
# Database helpers
# ----------------------------
def _connect_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = _connect_db()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            is_folder INTEGER,
            algorithms TEXT,
            orig_size INTEGER,
            comp_size INTEGER,
            ratio REAL,
            time_taken REAL,
            stored_path TEXT,
            created_at TEXT
        )
    """)
    conn.commit()
    conn.close()

def add_history(name, is_folder, algorithms, orig_size, comp_size, time_taken, stored_path):
    conn = _connect_db()
    cur = conn.cursor()
    ratio = round((comp_size / orig_size) * 100, 2) if orig_size > 0 else 0.0
    cur.execute("""
        INSERT INTO history (name,is_folder,algorithms,orig_size,comp_size,ratio,time_taken,stored_path,created_at)
        VALUES (?,?,?,?,?,?,?,?,?)
    """, (name, int(is_folder), json.dumps(algorithms), orig_size, comp_size, ratio, time_taken, stored_path, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    conn.commit()
    conn.close()

def fetch_history(limit=500):
    conn = _connect_db()
    cur = conn.cursor()
    cur.execute("SELECT * FROM history ORDER BY id DESC LIMIT ?", (limit,))
    rows = cur.fetchall()
    conn.close()
    return rows

init_db()

# ----------------------------
# Huffman (custom)
# ----------------------------
HuffmanNode = namedtuple("HuffmanNode", ["freq", "symbol", "left", "right"])

def build_huffman_tree(data: bytes):
    if not data:
        return None, {}, {}
    freq = Counter(data)
    heap = []
    for b, f in freq.items():
        heapq.heappush(heap, (f, id(b), HuffmanNode(f, b, None, None)))
    if len(heap) == 1:
        f, _, node = heapq.heappop(heap)
        heapq.heappush(heap, (f, id(node), HuffmanNode(f, None, node, None)))
    while len(heap) > 1:
        f1, _, n1 = heapq.heappop(heap)
        f2, _, n2 = heapq.heappop(heap)
        merged = HuffmanNode(f1+f2, None, n1, n2)
        heapq.heappush(heap, (merged.freq, id(merged), merged))
    _, _, root = heapq.heappop(heap)
    codes = {}
    def assign(node, prefix):
        if node is None: return
        if node.symbol is not None:
            codes[node.symbol] = prefix or "0"
        else:
            assign(node.left, prefix + "0")
            assign(node.right, prefix + "1")
    assign(root, "")
    return root, codes, freq

def pack_bits(bitstring: str) -> bytes:
    if not bitstring:
        return b""
    out = bytearray()
    cur = 0; count = 0
    for ch in bitstring:
        cur = (cur << 1) | (1 if ch == "1" else 0)
        count += 1
        if count == 8:
            out.append(cur); cur = 0; count = 0
    if count > 0:
        cur <<= (8 - count); out.append(cur)
    return bytes(out)

def unpack_bits(packed: bytes, total_bits: int) -> str:
    bits = []
    for byte in packed:
        for i in range(7, -1, -1):
            bits.append('1' if ((byte >> i) & 1) else '0')
            if len(bits) == total_bits:
                return ''.join(bits)
    return ''.join(bits)

def compress_huffman_bytes(data: bytes) -> bytes:
    if not data:
        return b"HUF0" + (0).to_bytes(4, "big") + (0).to_bytes(4, "big")
    _, codes, freq = build_huffman_tree(data)
    bitstring = "".join(codes[b] for b in data)
    packed = pack_bits(bitstring)
    out = io.BytesIO()
    out.write(b"HUF0")
    out.write(len(freq).to_bytes(4, "big"))
    for sym, f in freq.items():
        out.write(bytes([sym]))
        out.write(int(f).to_bytes(4, "big"))
    out.write(len(data).to_bytes(4, "big"))
    out.write(len(bitstring).to_bytes(8, "big"))
    out.write(packed)
    return out.getvalue()

def decompress_huffman_bytes(blob: bytes) -> bytes:
    bio = io.BytesIO(blob)
    magic = bio.read(4)
    if magic != b"HUF0":
        raise ValueError("Not a Huffman file")
    n = int.from_bytes(bio.read(4), "big")
    freq = {}
    for _ in range(n):
        sym = bio.read(1)[0]
        f = int.from_bytes(bio.read(4), "big")
        freq[sym] = f
    orig_len = int.from_bytes(bio.read(4), "big")
    total_bits = int.from_bytes(bio.read(8), "big")
    packed = bio.read()
    # rebuild tree
    heap = []
    for b, f in freq.items():
        heapq.heappush(heap, (f, id(b), HuffmanNode(f, b, None, None)))
    if len(heap) == 0:
        return b""
    if len(heap) == 1:
        f, _, node = heapq.heappop(heap)
        heapq.heappush(heap, (f, id(node), HuffmanNode(f, None, node, None)))
    while len(heap) > 1:
        f1, _, n1 = heapq.heappop(heap)
        f2, _, n2 = heapq.heappop(heap)
        merged = HuffmanNode(f1 + f2, None, n1, n2)
        heapq.heappush(heap, (merged.freq, id(merged), merged))
    _, _, root = heapq.heappop(heap)
    bitstring = unpack_bits(packed, total_bits)
    out = bytearray()
    node = root
    for bit in bitstring:
        node = node.left if bit == '0' else node.right
        if node is None:
            raise ValueError("Corrupt Huffman data")
        if node.symbol is not None:
            out.append(node.symbol)
            node = root
    return bytes(out)

# ----------------------------
# Other compression helpers
# ----------------------------
def compress_pdf_deflate_bytes(data: bytes) -> bytes:
    comp = zlib.compress(data, level=9)
    return b"PDFZ" + len(data).to_bytes(8, "big") + comp

def decompress_pdf_deflate_bytes(blob: bytes) -> bytes:
    if not blob.startswith(b"PDFZ"):
        raise ValueError("Not a PDFZ")
    comp = blob[12:]
    return zlib.decompress(comp)

def compress_png_lossless_bytes(data: bytes) -> bytes:
    img = Image.open(io.BytesIO(data))
    out = io.BytesIO()
    img.save(out, format="PNG", optimize=True)
    return out.getvalue()

def compress_brotli_bytes(data: bytes) -> bytes:
    return b"BRL0" + brotli.compress(data)

def decompress_brotli_bytes(blob: bytes) -> bytes:
    if not blob.startswith(b"BRL0"):
        raise ValueError("Not a Brotli blob")
    return brotli.decompress(blob[4:])

# ----------------------------
# High-level auto compress/decompress
# ----------------------------
def auto_compress_file_bytes(filename: str, data: bytes):
    ext = os.path.splitext(filename)[1].lower()
    if ext in [".txt", ".csv"]:
        out = compress_huffman_bytes(data); algo = "Huffman"; ext_out = ".huf"
    elif ext == ".pdf":
        out = compress_pdf_deflate_bytes(data); algo = "DEFLATE"; ext_out = ".pdfz"
    elif ext == ".png":
        out = compress_png_lossless_bytes(data); algo = "PNG (lossless)"; ext_out = ".png"
    elif ext in [".json", ".xml"]:
        out = compress_brotli_bytes(data); algo = "Brotli"; ext_out = ".br"
    else:
        mem = io.BytesIO()
        with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(filename, data)
        out = mem.getvalue(); algo = "ZIP(default)"; ext_out = ".zip"
    return out, algo, ext_out

def auto_decompress_file_bytes(filename: str, data: bytes):
    if data.startswith(b"HUF0"):
        return decompress_huffman_bytes(data), "Huffman"
    if data.startswith(b"PDFZ"):
        return decompress_pdf_deflate_bytes(data), "DEFLATE"
    if data.startswith(b"BRL0"):
        return decompress_brotli_bytes(data), "Brotli"
    # PNG: attempt to open
    try:
        Image.open(io.BytesIO(data))
        return data, "PNG"
    except Exception:
        pass
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            names = zf.namelist()
            if names:
                return zf.read(names[0]), "ZIP"
    except Exception:
        pass
    raise ValueError("Unknown compressed format")

# ----------------------------
# Folder compression & decompression
# ----------------------------
def compress_folder(files: List[tuple], folder_name: str, progress_callback=None) -> (bytes, Dict):
    algos = {}
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as zf:
        total = len(files)
        for idx, (fname, fbytes) in enumerate(files):
            out_bytes, algo, out_ext = auto_compress_file_bytes(fname, fbytes)
            internal_name = f"compressed/{fname}{out_ext}"
            zf.writestr(internal_name, out_bytes)
            algos[fname] = {"algorithm": algo, "internal_name": internal_name, "orig_size": len(fbytes), "comp_size": len(out_bytes)}
            if progress_callback:
                progress_callback(idx + 1, total)
        manifest = {"created_at": datetime.now().isoformat(), "folder_name": folder_name, "files": algos}
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))
    return mem.getvalue(), algos

def decompress_folder_zip_bytes(zip_blob: bytes) -> Dict[str, bytes]:
    result = {}
    with zipfile.ZipFile(io.BytesIO(zip_blob)) as zf:
        if "manifest.json" not in zf.namelist():
            for name in zf.namelist():
                if name.endswith("/"): continue
                result[name] = zf.read(name)
            return result
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        files = manifest.get("files", {})
        for orig_name, meta in files.items():
            internal = meta.get("internal_name")
            if internal and internal in zf.namelist():
                comp_blob = zf.read(internal)
                try:
                    decompressed, algo_used = auto_decompress_file_bytes(internal, comp_blob)
                except Exception:
                    decompressed, algo_used = comp_blob, "unknown"
                result[orig_name] = decompressed
            else:
                if orig_name in zf.namelist():
                    result[orig_name] = zf.read(orig_name)
    return result

# ----------------------------
# Utilities
# ----------------------------
def human_size(n: int) -> str:
    if n is None: return "-"
    for unit in ["B","KB","MB","GB","TB"]:
        if n < 1024:
            return f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} PB"

# ----------------------------
# Sidebar navigation
# ----------------------------
PAGES = ["Home", "Compress File", "Compress Folder", "Decompress File", "Decompress Folder", "History", "Analytics", "About"]
page = st.sidebar.selectbox("Navigation", PAGES)

# Add a small brand in sidebar
st.sidebar.markdown("---")
st.sidebar.markdown("**Mode:** `Educational Lab`")
st.sidebar.markdown("**Tip:** Mix CSV/TXT for best Huffman savings.")
st.sidebar.markdown("---")

# ----------------------------
# Pages (UI improved)
# ----------------------------
# Add hero header (common)
st.markdown('<div class="hero"><h1>🗜️ SmartCompression — Educational Data Lab</h1><p>Lightweight interactive lab to compress/decompress research & educational files with per-file algorithm selection, history and analytics.</p></div>', unsafe_allow_html=True)
# ensure we don't get overlapped by footer
st.markdown('<div class="main-padding"></div>', unsafe_allow_html=True)

# ---- Home ----
if page == "Home":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Overview & Quick Actions")
    hist = fetch_history(1000)
    total_saved = sum((r["orig_size"] - r["comp_size"]) for r in hist) if hist else 0
    col1, col2, col3 = st.columns([1,1,1])
    col1.metric("Archives/Files", len(hist))
    col2.metric("Total Saved", human_size(total_saved))
    col3.metric("Stored Items", len(os.listdir(COMPRESS_DIR)))
    st.markdown("**Quick actions:**")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Compress one file**")
        st.button("Open → Compress File", key="quick_compress_file")
    with c2:
        st.markdown("**Compress multiple**")
        st.button("Open → Compress Folder", key="quick_compress_folder")
    with c3:
        st.markdown("**Decompress**")
        st.button("Open → Decompress", key="quick_decompress")
    st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("---")
    st.info("Try mixing .csv/.txt/.pdf/.png/.json files to see different algorithms and size impacts.")

# ---- Compress File ----
elif page == "Compress File":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("Compress Single File")
    uploaded = st.file_uploader("Select a file to compress", type=None)
    if uploaded:
        raw = uploaded.read()
        st.markdown(f"**{uploaded.name}** — {human_size(len(raw))}")
        st.caption("Algorithm will be chosen automatically based on file type.")
        if st.button("Compress now"):
            t0 = time.time()
            out_blob, algo, ext_out = auto_compress_file_bytes(uploaded.name, raw)
            t1 = time.time()
            out_name = f"{os.path.splitext(uploaded.name)[0]}{ext_out}"
            out_path = os.path.join(COMPRESS_DIR, f"{uuid.uuid4().hex}_{out_name}")
            with open(out_path, "wb") as f: f.write(out_blob)
            add_history(out_name, False, {uploaded.name: algo}, len(raw), len(out_blob), t1 - t0, out_path)
            st.success(f"Compressed with {algo} — {human_size(len(raw))} → {human_size(len(out_blob))}")
            st.download_button("Download compressed file", out_blob, file_name=out_name)
    else:
        st.markdown("Upload a file to see auto-chosen algorithm and compress it.")
    st.markdown("</div>", unsafe_allow_html=True)

# ---- Compress Folder ----
elif page == "Compress Folder":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("Compress Folder (Multiple Files)")
    uploaded_files = st.file_uploader("Upload multiple files", accept_multiple_files=True)
    folder_name = st.text_input("Archive name", value=f"archive_{datetime.now().strftime('%Y%m%d_%H%M')}")
    if uploaded_files and folder_name:
        st.markdown(f"{len(uploaded_files)} file(s) queued")
        if st.button("Compress folder now"):
            files = [(f.name, f.read()) for f in uploaded_files]
            progress = st.progress(0)
            status = st.empty()
            def p_cb(done, total): progress.progress(int(done/total*100))
            t0 = time.time()
            zip_blob, algo_dict = compress_folder(files, folder_name, progress_callback=p_cb)
            t1 = time.time()
            out_name = f"{folder_name}.zip"
            out_path = os.path.join(COMPRESS_DIR, f"{uuid.uuid4().hex}_{out_name}")
            with open(out_path, "wb") as f: f.write(zip_blob)
            orig_total = sum(meta["orig_size"] for meta in algo_dict.values())
            comp_total = len(zip_blob)
            add_history(folder_name, True, algo_dict, orig_total, comp_total, t1 - t0, out_path)
            st.success(f"Folder compressed: {human_size(orig_total)} → {human_size(comp_total)}")
            st.download_button("Download archive", zip_blob, file_name=out_name)
            st.subheader("Algorithm summary")
            alg_tab = pd.DataFrame([{"file": k, "algorithm": v["algorithm"], "orig": human_size(v["orig_size"]), "comp": human_size(v["comp_size"])} for k,v in algo_dict.items()])
            st.table(alg_tab)
    else:
        st.markdown("Upload multiple files (CSV, TXT, PDF, PNG, JSON, etc.) and give the archive a name.")
    st.markdown("</div>", unsafe_allow_html=True)

# ---- Decompress File ----
elif page == "Decompress File":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("Decompress Single File")
    uploaded = st.file_uploader("Upload compressed file (.huf, .pdfz, .br, .png, .zip)", type=None)
    if uploaded:
        blob = uploaded.read()
        st.markdown(f"{uploaded.name} — {human_size(len(blob))}")
        if st.button("Decompress now"):
            with st.spinner("Decompressing..."):
                try:
                    decompressed, algo = auto_decompress_file_bytes(uploaded.name, blob)
                    fname = os.path.splitext(uploaded.name)[0] + "_decompressed"
                    st.success(f"Decompressed using {algo}")
                    st.download_button("Download decompressed file", decompressed, file_name=fname)
                except Exception as e:
                    st.error(f"Decompression failed: {e}")
    else:
        st.markdown("Upload a compressed file produced by this app to decompress it.")
    st.markdown("</div>", unsafe_allow_html=True)

# ---- Decompress Folder ----
elif page == "Decompress Folder":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("Decompress Folder Archive (created by this app)")
    uploaded = st.file_uploader("Upload archive (.zip) produced by this app", type=["zip"])
    if uploaded:
        blob = uploaded.read()
        st.markdown(f"{uploaded.name} — {human_size(len(blob))}")
        if st.button("Decompress folder now"):
            with st.spinner("Decompressing folder..."):
                try:
                    dec_map = decompress_folder_zip_bytes(blob)
                    out_mem = io.BytesIO()
                    with zipfile.ZipFile(out_mem, "w", zipfile.ZIP_DEFLATED) as outz:
                        for name, content in dec_map.items():
                            outz.writestr(name, content)
                    st.success("Folder decompressed — download reconstructed archive")
                    st.download_button("Download reconstructed folder (ZIP)", out_mem.getvalue(), file_name=f"decompressed_{uploaded.name}")
                    # preview restored files
                    preview = pd.DataFrame([{"file": k, "size": human_size(len(v))} for k,v in dec_map.items()])
                    st.subheader("Restored files")
                    st.table(preview)
                except Exception as e:
                    st.error(f"Folder decompression failed: {e}")
    else:
        st.markdown("Upload a `.zip` archive created by this app to restore original files.")
    st.markdown("</div>", unsafe_allow_html=True)

# ---- History ----
# ---- History ----
elif page == "History":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("📜 Compression History")

    rows = fetch_history(1000)
    if not rows:
        st.info("No history found.")
    else:
        df = pd.DataFrame([dict(r) for r in rows])
        df["created_at"] = pd.to_datetime(df["created_at"])
        df = df.sort_values("created_at", ascending=False)

        st.subheader("All Records")
        styled_table = df[["id", "name", "orig_size", "comp_size", "ratio", "time_taken", "created_at"]].copy()
        styled_table["orig_size"] = styled_table["orig_size"].apply(human_size)
        styled_table["comp_size"] = styled_table["comp_size"].apply(human_size)

        # Show cleaner dataframe
        st.dataframe(styled_table, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.subheader("📂 Selected Entry Details")

        sel = st.selectbox(
            "Choose record",
            options=df["id"].tolist(),
            format_func=lambda i: f"{i} • {df.loc[df['id']==i,'name'].values[0]}"
        )

        if sel:
            rec = df.loc[df["id"]==sel].iloc[0]
            st.markdown(f"### 🔹 {rec['name']} (Folder: {'Yes' if rec['is_folder'] else 'No'})")

            try:
                algs = json.loads(rec["algorithms"]) if isinstance(rec["algorithms"], str) else rec["algorithms"]
                st.json(algs)
            except Exception:
                st.text(str(rec["algorithms"]))

            # Metadata
            col1, col2, col3 = st.columns(3)
            col1.metric("Original Size", human_size(rec["orig_size"]))
            col2.metric("Compressed Size", human_size(rec["comp_size"]))
            col3.metric("Ratio", f"{rec['ratio']}%")

            st.markdown(f"⏱️ Time Taken: **{rec['time_taken']}s**")
            st.markdown(f"📅 Date: **{rec['created_at']}**")

            # File downloads
            st.markdown("### ⬇️ Downloads")
            c1, c2, c3 = st.columns(3)

            # Original (if exists in uploads)
            orig_path = os.path.join(UPLOAD_DIR, rec["name"].replace(".zip", ""))
            if os.path.exists(orig_path):
                with open(orig_path, "rb") as f:
                    c1.download_button("Download Original", f.read(), file_name=os.path.basename(orig_path), key=f"orig_{sel}")

            # Compressed
            if rec["stored_path"] and os.path.exists(rec["stored_path"]):
                with open(rec["stored_path"], "rb") as f:
                    c2.download_button("Download Compressed", f.read(), file_name=os.path.basename(rec["stored_path"]), key=f"comp_{sel}")

            # Decompressed (rebuild on-the-fly)
            try:
                with open(rec["stored_path"], "rb") as f:
                    blob = f.read()
                if rec["is_folder"]:
                    dec_map = decompress_folder_zip_bytes(blob)
                    out_mem = io.BytesIO()
                    with zipfile.ZipFile(out_mem, "w", zipfile.ZIP_DEFLATED) as outz:
                        for name, content in dec_map.items():
                            outz.writestr(name, content)
                    c3.download_button("Download Decompressed", out_mem.getvalue(), file_name=f"decompressed_{rec['name']}.zip", key=f"dec_{sel}")
                else:
                    decompressed, algo = auto_decompress_file_bytes(rec["name"], blob)
                    c3.download_button("Download Decompressed", decompressed, file_name=f"decompressed_{rec['name']}", key=f"dec_{sel}")
            except Exception as e:
                st.warning(f"Decompressed version unavailable: {e}")
    st.markdown("</div>", unsafe_allow_html=True)


# ---- Analytics ----
elif page == "Analytics":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("Analytics & Insights")
    rows = fetch_history(2000)
    if not rows:
        st.info("No history to analyze yet.")
    else:
        df = pd.DataFrame([dict(r) for r in rows])
        df["created_at"] = pd.to_datetime(df["created_at"])
        df["saved_bytes"] = df["orig_size"] - df["comp_size"]
        timeseries = df.groupby(pd.Grouper(key="created_at", freq="D")).agg({"saved_bytes":"sum"}).reset_index()
        fig = px.bar(timeseries, x="created_at", y="saved_bytes", labels={"saved_bytes":"Bytes saved", "created_at":"Date"})
        st.plotly_chart(fig, use_container_width=True)
        # algorithm counts
        algo_counts = {}
        for r in rows:
            try:
                algs = r["algorithms"]
                if isinstance(algs, str): algs = json.loads(algs)
                if isinstance(algs, dict):
                    for v in algs.values():
                        a = v["algorithm"] if isinstance(v, dict) and "algorithm" in v else v
                        algo_counts[a] = algo_counts.get(a, 0) + 1
                else:
                    algo_counts[str(algs)] = algo_counts.get(str(algs), 0) + 1
            except Exception:
                pass
        if algo_counts:
            ac_df = pd.DataFrame({"algorithm": list(algo_counts.keys()), "count": list(algo_counts.values())})
            fig2 = px.pie(ac_df, names="algorithm", values="count", title="Algorithm Usage")
            st.plotly_chart(fig2, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ---- About ----
elif page == "About":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("About")
    st.markdown("""
    **SmartCompression** — an educational lab to experiment with compression algorithms, tailored for research & educational data.
    - **Huffman** for text (lossless)
    - **DEFLATE (zlib)** for PDF
    - **PNG optimize** (lossless)
    - **Brotli** for JSON/XML
    - **ZIP fallback** for other types

    Folder archives store compressed bytes per file + `manifest.json` so decompression restores the correct algorithm per file.
    """)
    st.markdown("---")
    st.markdown("Built with ❤️ using Streamlit. Save original files before experimenting.")
    st.markdown("</div>", unsafe_allow_html=True)

# Footer injection (sticky)
st.markdown(FOOTER_HTML, unsafe_allow_html=True)
