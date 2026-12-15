#!/usr/bin/env python3
"""Minimal web UI for running the Shapley Boolean Network analysis.

Uses only Python stdlib so it can run without extra dependencies.
Run from the repository root:

    python3 webapp.py

Then open http://localhost:8000
"""

from __future__ import annotations

import html
import json
import mimetypes
import os
import re
import subprocess
import sys
import tempfile
import threading
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
# Ensure repo imports work when webapp is launched directly.
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

UPLOAD_DIR = Path(tempfile.gettempdir()) / "shapley-bn-uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

HOST = os.environ.get("SHAPLEY_WEB_HOST", "127.0.0.1")
PORT = int(os.environ.get("SHAPLEY_WEB_PORT", "8000"))
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB

# In-memory job store: job_id -> dict
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()


def _field_text(fields: dict[str, list[bytes]], name: str, default: str = "") -> str:
    vals = fields.get(name)
    if not vals:
        return default
    return vals[0].decode("utf-8", errors="replace").strip()


def _field_bool(fields: dict[str, list[bytes]], name: str) -> bool:
    return name in fields


def _safe_name(name: str) -> str:
    # keep it simple and filesystem-safe
    cleaned = "".join(ch for ch in name if ch.isalnum() or ch in ("-", "_", "."))
    return cleaned.strip(".") or "model"


def _parse_content_disposition(header: str) -> dict[str, str]:
    """Parse a Content-Disposition header into params (name, filename, etc.)."""
    out: dict[str, str] = {}
    for i, seg in enumerate(header.split(";")):
        seg = seg.strip()
        if not seg:
            continue
        if i == 0:
            out["__type__"] = seg.lower()
            continue
        if "=" in seg:
            k, v = seg.split("=", 1)
            out[k.strip().lower()] = v.strip().strip('"')
    return out


def parse_multipart(handler: BaseHTTPRequestHandler) -> tuple[dict[str, list[bytes]], dict[str, tuple[str, bytes]]]:
    """Return (form_fields, files) where files[name] = (filename, content)."""
    ctype = handler.headers.get("Content-Type", "")
    if "multipart/form-data" not in ctype:
        raise ValueError("Expected multipart/form-data")
    # extract boundary
    boundary = None
    for part in ctype.split(";"):
        part = part.strip()
        if part.lower().startswith("boundary="):
            boundary = part.split("=", 1)[1].strip('"')
            break
    if not boundary:
        raise ValueError("Missing multipart boundary")

    length = int(handler.headers.get("Content-Length", "0"))
    if length > MAX_UPLOAD_BYTES:
        raise ValueError(f"Upload too large (max {MAX_UPLOAD_BYTES // (1024*1024)} MB)")
    body = handler.rfile.read(length)

    fields: dict[str, list[bytes]] = {}
    files: dict[str, tuple[str, bytes]] = {}

    boundary_bytes = ("--" + boundary).encode("utf-8")
    # Split body into parts; ignore preamble/epilogue.
    parts = body.split(boundary_bytes)
    for raw_part in parts:
        if not raw_part or raw_part in (b"--", b"--\r\n"):
            continue
        # Trim leading CRLF after boundary and trailing closing markers/CRLF
        if raw_part.startswith(b"\r\n"):
            raw_part = raw_part[2:]
        if raw_part.startswith(b"--"):
            # closing boundary
            continue
        if raw_part.endswith(b"\r\n"):
            raw_part = raw_part[:-2]
        if raw_part.endswith(b"--"):
            raw_part = raw_part[:-2]
            if raw_part.endswith(b"\r\n"):
                raw_part = raw_part[:-2]

        # Split headers and content
        sep = b"\r\n\r\n"
        if sep not in raw_part:
            continue
        header_blob, data = raw_part.split(sep, 1)
        # Parse headers
        headers: dict[str, str] = {}
        for line in header_blob.decode("utf-8", errors="replace").split("\r\n"):
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
        disp = headers.get("content-disposition", "")
        if "form-data" not in disp.lower():
            continue
        params = _parse_content_disposition(disp)
        name = params.get("name")
        if not name:
            continue
        filename = params.get("filename")
        # Strip a single trailing CRLF that belongs to the boundary delimiter
        if data.endswith(b"\r\n"):
            # keep as-is? multipart payload ends before CRLF preceding next boundary;
            # after split this usually leaves no extra CRLF, but be safe only for empty-ish cases.
            pass
        if filename:
            files[name] = (filename, data)
        else:
            fields.setdefault(name, []).append(data)
    return fields, files


def build_command(fields: dict[str, list[bytes]], files: dict[str, tuple[str, bytes]]) -> tuple[list[str], Path | None, str]:
    """Validate inputs and build the Shapley CLI command.

    Returns (cmd, upload_path, display_name).
    """
    errors = []

    expr_file = files.get("expression_file")
    expr_path_text = _field_text(fields, "expression_path")
    upload_path: Path | None = None

    if expr_file and expr_file[0] and expr_file[1]:
        filename, content = expr_file
        if not content:
            errors.append("Uploaded expression file is empty.")
        safe = _safe_name(Path(filename).name)
        upload_path = UPLOAD_DIR / f"{uuid.uuid4().hex}_{safe}"
        upload_path.write_bytes(content)
        expr_path = str(upload_path)
        default_name = Path(filename).stem
    elif expr_path_text:
        # Allow using a local path (useful for existing repo files)
        p = Path(expr_path_text).expanduser()
        if not p.is_absolute():
            p = (REPO_ROOT / p).resolve()
        if not p.exists() or not p.is_file():
            errors.append(f"Expression file not found: {expr_path_text}")
        expr_path = str(p)
        default_name = p.stem
    else:
        errors.append("Please upload an expression file (or provide a local path).")
        expr_path = ""
        default_name = "model"

    name = _field_text(fields, "name") or default_name or "model"
    output = _field_text(fields, "output")
    if not output:
        errors.append("Output node name is required (-o/--output).")

    sampling = _field_text(fields, "sampling", "all")
    if sampling not in {"all", "uniform", "antithetic", "stratified"}:
        errors.append("Invalid sampling strategy.")

    scheme = _field_text(fields, "scheme", "Shapley")
    if scheme not in {"Shapley", "Uniform"}:
        errors.append("Invalid scheme.")

    mode = _field_text(fields, "mode", "Propagation")
    if mode not in {"Propagation", "Simulation"}:
        errors.append("Invalid mode.")

    def _float(name: str, default: float, lo: float, hi: float) -> float:
        raw = _field_text(fields, name, str(default))
        try:
            val = float(raw)
        except ValueError:
            errors.append(f"{name} must be a number.")
            return default
        if not (lo <= val <= hi):
            errors.append(f"{name} must be between {lo} and {hi}.")
        return val

    sample_per = _float("samplePer", 60.0, 0.0, 100.0)
    sim_per = _float("simPer", 0.0, 0.0, 100.0)
    simprop = _float("simprop", 0.3, 0.0, 1.0)

    verbose = _field_bool(fields, "verbose")
    decimal = _field_bool(fields, "decimal")
    test = _field_bool(fields, "test")

    if errors:
        raise ValueError(" ".join(errors))

    cmd = [
        sys.executable,
        "-m",
        "Shapley",
        "-n",
        name,
        "-e",
        expr_path,
        "-o",
        output,
        "-r",
        sampling,
        "-p",
        str(sample_per),
        "-c",
        str(sim_per),
        "-k",
        scheme,
        "-m",
        mode,
        "-s",
        str(simprop),
    ]
    if verbose:
        cmd.append("-v")
    if decimal:
        cmd.append("-d")
    if test:
        cmd.append("-t")

    return cmd, upload_path, name


def start_shapley_job(cmd: list[str], upload_path: Path | None, meta: dict) -> str:
    """Create a job and start background execution."""
    job_id = uuid.uuid4().hex
    run_dir = Path(tempfile.mkdtemp(prefix="shapley-run-", dir=str(UPLOAD_DIR)))
    log_path = run_dir / "run.log"

    with JOBS_LOCK:
        JOBS[job_id] = {
            "status": "queued",
            "output": "",
            "output_truncated": False,
            "returncode": None,
            "command": " ".join(cmd),
            "run_dir": str(run_dir),
            "upload_path": str(upload_path) if upload_path else None,
            "full_output_path": str(log_path),
            "result": None,
            "meta": meta,
        }

    def runner():
        env = os.environ.copy()
        existing = env.get("PYTHONPATH", "")
        parts = [str(SRC_DIR), str(REPO_ROOT)]
        if existing:
            parts.append(existing)
        env["PYTHONPATH"] = os.pathsep.join(parts)
        env.setdefault("BROWSER", "true")
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(run_dir),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            with JOBS_LOCK:
                JOBS[job_id]["pid"] = proc.pid
                JOBS[job_id]["status"] = "running"
            assert proc.stdout is not None
            with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
                for line in proc.stdout:
                    lf.write(line)
                    lf.flush()
                    with JOBS_LOCK:
                        job = JOBS[job_id]
                        job["output"] += line
                        if len(job["output"]) > 400_000:
                            job["output"] = job["output"][-300_000:]
                            job["output_truncated"] = True
            proc.wait()
            rc = proc.returncode
            log_text = log_path.read_text(errors="replace") if log_path.exists() else ""
            result = parse_analysis_output(log_text)
            with JOBS_LOCK:
                JOBS[job_id]["returncode"] = rc
                JOBS[job_id]["status"] = "done" if rc == 0 else "error"
                JOBS[job_id]["result"] = result
        except Exception as e:
            with JOBS_LOCK:
                JOBS[job_id]["status"] = "error"
                JOBS[job_id]["returncode"] = 1
                JOBS[job_id]["output"] += f"\n[ERROR] Failed to run command: {e}\n"
                JOBS[job_id]["result"] = {"chart": {"labels": [], "ko": [], "ki": []}, "rows": [], "error": str(e)}
        finally:
            if upload_path:
                try:
                    Path(upload_path).unlink(missing_ok=True)
                except OSError:
                    pass

    t = threading.Thread(target=runner, daemon=True, name=f"shapley-job-{job_id[:8]}")
    t.start()
    return job_id



# -------------------- Result parsing / visualization helpers --------------------

def parse_analysis_output(log_text: str) -> dict:
    """Parse KO/KI values and common input-state table from program output."""
    chart = {"labels": [], "ko": [], "ki": []}
    val_re = re.compile(r"^(\S+)\s+KO:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*\|\s*KI:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$")
    seen = set()
    for line in log_text.splitlines():
        m = val_re.match(line.strip())
        if not m:
            continue
        node, ko_s, ki_s = m.group(1), m.group(2), m.group(3)
        try:
            ko, ki = float(ko_s), float(ki_s)
        except ValueError:
            continue
        # if a new result block appears, reset (keep last block)
        if node in seen:
            chart = {"labels": [], "ko": [], "ki": []}
            seen = set()
        seen.add(node)
        if ko != 0.0 or ki != 0.0:
            chart["labels"].append(node)
            chart["ko"].append(ko)
            chart["ki"].append(ki)

    rows = parse_common_input_states(log_text)
    return {"chart": chart, "rows": rows}


def parse_common_input_states(log_text: str) -> list[dict]:
    """Return rows for non-zero KO/KI: {output,node,type,value,n_rows,always_on,always_off}."""
    map_re = re.compile(r"(\d+): \[(.*)\]\s*$")
    node_re = re.compile(r"-{2,}([^\s-]+)-{2,}\s*$")
    val_re = re.compile(r"(\S+)\s+KO:\s*(\S+)\s*\|\s*KI:\s*(\S+)")
    bit: dict[str, int] = {}
    mapping: dict[int, int] = {}
    stats: dict[tuple[str, str], tuple[int, int, int]] = {}
    masks = None
    output = None
    node = None
    out_rows: list[dict] = []

    for line in log_text.splitlines():
        if line and line[0].isdigit() and (m := map_re.match(line)):
            mask = 0
            for name in re.findall(r"'([^']+)'", m.group(2)):
                if name not in bit:
                    bit[name] = len(bit)
                mask |= 1 << bit[name]
            mapping[int(m.group(1))] = mask
        elif "RESULT for output" in line:
            output = line.split("RESULT for output")[1].strip(" -\n")
            stats = {}
            if masks is None and mapping:
                max_idx = max(mapping)
                masks = np.zeros(max_idx + 1, dtype=np.uint64)
                for idx, mask in mapping.items():
                    masks[idx] = np.uint64(mask)
        elif output is None:
            continue
        elif m := node_re.match(line):
            node = m.group(1)
        elif line.startswith(("KO\t", "KI\t", "KO ", "KI ")) and "[" in line:
            if masks is None or node is None:
                continue
            kind = line[:2]
            try:
                body = line[line.index("[") + 1 : line.rindex("]")]
            except ValueError:
                continue
            if body.strip():
                try:
                    idxs = np.fromstring(body, dtype=np.int64, sep=",")
                    idxs = idxs[(idxs >= 0) & (idxs < len(masks))]
                    if idxs.size == 0:
                        stats[(node, kind)] = (0, 0, 0)
                    else:
                        sel = masks[idxs]
                        stats[(node, kind)] = (int(sel.size), int(np.bitwise_and.reduce(sel)), int(np.bitwise_or.reduce(sel)))
                except Exception:
                    stats[(node, kind)] = (0, 0, 0)
            else:
                stats[(node, kind)] = (0, 0, 0)
        elif m := val_re.match(line.strip()):
            node_name = m.group(1)
            for kind, value in (("KO", m.group(2)), ("KI", m.group(3))):
                try:
                    fv = float(value)
                except ValueError:
                    continue
                if fv == 0.0:
                    continue
                n, all_on, any_on = stats.get((node_name, kind), (0, 0, 0))
                on = [k for k, b in bit.items() if n and ((all_on >> b) & 1)]
                off = [k for k, b in bit.items() if n and not ((any_on >> b) & 1)]
                out_rows.append({
                    "output": output or "",
                    "node": node_name,
                    "type": kind,
                    "value": value,
                    "n_rows": n,
                    "always_on": ",".join(sorted(on)) if on else "-",
                    "always_off": ",".join(sorted(off)) if off else "-",
                })
    return out_rows


def build_original_network_html(expr_path: str) -> str:
    """Build a full HTML page for the original network graph (for iframe srcdoc)."""
    try:
        from pyvis.network import Network
        from Shapley.speciesHandler import getSpeciesName, getInputNames
        from Shapley.booleanFormulaHandler import parseFormula, getFormula
        from Shapley.networkHandler import convertBooleanFormulas2Network
        from Shapley.utilities import readfile

        lines = readfile(expr_path, False)
        speciesnames = getSpeciesName(lines, False)
        inputnames = getInputNames(lines, speciesnames, False)
        strformulas = getFormula(lines, False)
        formulas = {}
        for strformula in strformulas:
            root = parseFormula(strformula, False)
            formulas[strformula['left']] = root
        orinet, _ = convertBooleanFormulas2Network(formulas, inputnames, speciesnames, debug=False)

        net = Network(directed=True, height='420px', width='100%', bgcolor='#ffffff', font_color='#1f2937', cdn_resources='remote')
        net.toggle_physics(True)
        net.set_options("""{
          "physics": {"enabled": true, "solver": "forceAtlas2Based", "stabilization": {"iterations": 120},
                      "forceAtlas2Based": {"gravitationalConstant": -35, "springLength": 110, "springConstant": 0.05}},
          "edges": {"arrows": {"to": {"enabled": true, "scaleFactor": 0.7}}, "color": {"color": "#8aa3a0"}, "smooth": false},
          "nodes": {"shape": "dot", "size": 14, "font": {"size": 13}}
        }""")
        for n in orinet.nodes():
            is_input = n in inputnames
            net.add_node(n, label=str(n),
                         color={'background': '#e7f1ee' if is_input else '#f7f4ea',
                                'border': '#1f6a5a' if is_input else '#9a8b5a'},
                         borderWidth=2)
        for u, v in orinet.edges():
            net.add_edge(u, v)
        return net.generate_html()
    except Exception as e:
        return "<html><body><pre style='font-family:monospace;padding:16px;color:#b91c1c'>Could not render network: " + html.escape(str(e)) + "</pre></body></html>"


def page(title: str, body: str) -> bytes:
    html_doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(title)}</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
  <style>
    :root {{
      --bg: #f6f7fb; --card: #ffffff; --ink: #1f2937; --muted: #6b7280;
      --accent: #1f6a5a; --accent2: #185447; --border: #dbe2ea; --ok: #166534; --err: #b91c1c;
      --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: var(--sans); color: var(--ink); background: linear-gradient(180deg,#eef3f1 0%,var(--bg) 140px); }}
    .wrap {{ max-width: 1400px; margin: 0 auto; padding: 24px 16px 40px; }}
    h1 {{ margin: 0 0 6px; font-size: 28px; }}
    p.lead {{ margin: 0 0 20px; color: var(--muted); }}
    .grid {{ display: grid; grid-template-columns: 1fr; gap: 16px; }}
    @media (min-width: 1100px) {{ .grid {{ grid-template-columns: 420px 1fr; align-items: start; }} }}
    .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 18px; box-shadow: 0 1px 2px rgba(0,0,0,.04); }}
    .card h2 {{ margin: 0 0 14px; font-size: 18px; }}
    .card h3 {{ margin: 0 0 10px; font-size: 15px; }}
    label {{ display: block; font-size: 13px; font-weight: 600; margin: 12px 0 6px; }}
    label:first-of-type {{ margin-top: 0; }}
    input[type=text], input[type=number], select {{
      width: 100%; padding: 9px 10px; border: 1px solid #cfd8e3; border-radius: 6px; font-size: 14px; background: #fff;
    }}
    input[type=file] {{ width: 100%; font-size: 13px; }}
    .row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
    .hint {{ font-size: 12px; color: var(--muted); margin-top: 4px; line-height: 1.35; }}
    .checks {{ margin-top: 12px; display: grid; gap: 8px; }}
    .check {{ display: flex; gap: 8px; align-items: flex-start; font-size: 13px; }}
    .check input {{ margin-top: 2px; }}
    .actions {{ margin-top: 16px; display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }}
    button {{
      background: var(--accent); color: #fff; border: 0; padding: 10px 16px; border-radius: 7px;
      font-size: 14px; font-weight: 600; cursor: pointer;
    }}
    button:hover {{ background: var(--accent2); }}
    button.secondary {{ background: #eef2f1; color: #234; border: 1px solid #cfdad7; }}
    button.secondary:hover {{ background: #e4ecea; }}
    .muted {{ color: var(--muted); font-size: 13px; }}
    .status {{ padding: 10px 12px; border-radius: 6px; margin-bottom: 12px; font-size: 14px; }}
    .status.ok {{ background: #ecfdf3; color: var(--ok); border: 1px solid #bfe7cb; }}
    .status.err {{ background: #fef2f2; color: var(--err); border: 1px solid #fecaca; }}
    .status.run {{ background: #eff6ff; color: #1d4ed8; border: 1px solid #bfdbfe; }}
    pre {{
      margin: 0; padding: 12px; background: #0f172a; color: #e5edf5; border-radius: 8px;
      overflow: auto; font-family: var(--mono); font-size: 12px; line-height: 1.45; white-space: pre-wrap; word-break: break-word;
      height: 280px;
    }}
    .cmd {{ font-family: var(--mono); font-size: 12px; background: #f3f4f6; border: 1px solid #e5e7eb; padding: 10px; border-radius: 6px; overflow-x: auto; white-space: pre-wrap; word-break: break-all; }}
    .small {{ font-size: 12px; color: var(--muted); }}
    code {{ font-family: var(--mono); font-size: 0.95em; }}
    .stack {{ display: grid; gap: 16px; }}
    .net-frame {{ width: 100%; height: 440px; border: 1px solid var(--border); border-radius: 8px; background: #fff; }}
    .chart-wrap {{ position: relative; width: 100%; min-height: 320px; }}
    table.data {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    table.data th, table.data td {{ padding: 8px 10px; border-bottom: 1px solid #e5e7eb; text-align: left; vertical-align: top; }}
    table.data th {{ background: #f7f8fa; font-size: 12px; color: #475569; position: sticky; top: 0; }}
    .table-wrap {{ overflow: auto; max-height: 360px; border: 1px solid var(--border); border-radius: 8px; }}
    .pill {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }}
    .pill.ko {{ background: #fdecec; color: #b91c1c; }}
    .pill.ki {{ background: #e8f1ff; color: #1d4ed8; }}
    .hidden {{ display: none; }}
    footer {{ margin-top: 18px; color: var(--muted); font-size: 12px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Boolean Shapley Analysis</h1>
    <p class="lead">Upload a Boolean network expression file and run Shapley analysis. The original network is shown before/while running; results (log, KO/KI chart, common input-state table) appear when the run completes. No timeout is enforced.</p>
    {body}
    <footer>Local stdlib server. Uploaded files are removed after the run. For very large models, keep this page open while the job runs.</footer>
  </div>
</body>
</html>"""
    return html_doc.encode("utf-8")


def render_index(form_state: dict | None = None) -> bytes:
    r = form_state or {}
    name = html.escape(r.get("name", ""))
    output = html.escape(r.get("output", ""))
    expr_path = html.escape(r.get("expression_path", ""))
    sampling = r.get("sampling", "all")
    scheme = r.get("scheme", "Shapley")
    mode = r.get("mode", "Propagation")
    sample_per = html.escape(str(r.get("samplePer", "60.0")))
    sim_per = html.escape(str(r.get("simPer", "0.0")))
    simprop = html.escape(str(r.get("simprop", "0.3")))
    verbose = bool(r.get("verbose", False))
    decimal = bool(r.get("decimal", False))
    test = bool(r.get("test", False))

    def sel(val: str, cur: str) -> str:
        return "selected" if val == cur else ""
    def chk(flag: bool) -> str:
        return "checked" if flag else ""

    error_html = ""
    if r.get("error"):
        error_html = f'<div class="status err"><strong>Error:</strong> {html.escape(str(r["error"]))}</div>'

    body = f"""
    <div class="grid">
      <div class="card">
        <h2>Run configuration</h2>
        {error_html}
        <form id="runForm">
          <label for="expression_file">Expression file (upload)</label>
          <input id="expression_file" name="expression_file" type="file" accept=".txt,.bnet,text/plain" />
          <div class="hint">Upload the model expression file (one boolean rule per line). This is passed as <code>-e</code>.</div>

          <label for="expression_path">Or local expression path (optional)</label>
          <input id="expression_path" name="expression_path" type="text" value="{expr_path}" placeholder="e.g. data/realbenchmark/1.txt" />
          <div class="hint">If provided and no file is uploaded, this local path is used.</div>

          <label for="name">Model name (-n)</label>
          <input id="name" name="name" type="text" value="{name}" placeholder="e.g. my_model" />

          <label for="output">Output node of interest (-o) *</label>
          <input id="output" name="output" type="text" value="{output}" placeholder="e.g. Apoptosis" required list="outputList" />
          <datalist id="outputList"></datalist>
          <div class="hint">Must match a species name in the model. After selecting/providing a file, internal nodes are detected and shown below.</div>
          <div id="nodePicker" class="hidden" style="margin-top:8px;">
            <label for="outputSelect" style="margin-top:0;">Detected internal nodes (select output)</label>
            <select id="outputSelect">
              <option value="">-- Select a node --</option>
            </select>
            <div class="hint" id="nodePickerHint"></div>
          </div>

          <div class="row">
            <div>
              <label for="mode">Mode (-m)</label>
              <select id="mode" name="mode">
                <option value="Propagation" {sel('Propagation', mode)}>Propagation</option>
                <option value="Simulation" {sel('Simulation', mode)}>Simulation</option>
              </select>
            </div>
            <div>
              <label for="scheme">Scheme (-k)</label>
              <select id="scheme" name="scheme">
                <option value="Shapley" {sel('Shapley', scheme)}>Shapley</option>
                <option value="Uniform" {sel('Uniform', scheme)}>Uniform</option>
              </select>
            </div>
          </div>

          <div class="row">
            <div>
              <label for="sampling">Sampling strategy (-r)</label>
              <select id="sampling" name="sampling">
                <option value="all" {sel('all', sampling)}>all</option>
                <option value="uniform" {sel('uniform', sampling)}>uniform</option>
                <option value="antithetic" {sel('antithetic', sampling)}>antithetic</option>
                <option value="stratified" {sel('stratified', sampling)}>stratified</option>
              </select>
            </div>
            <div>
              <label for="samplePer">Sample % (-p)</label>
              <input id="samplePer" name="samplePer" type="number" min="0" max="100" step="0.1" value="{sample_per}" />
            </div>
          </div>

          <div class="row">
            <div>
              <label for="simPer">Simulation % of nodes (-c)</label>
              <input id="simPer" name="simPer" type="number" min="0" max="100" step="0.1" value="{sim_per}" />
              <div class="hint">Used in propagation mode to simulate a percentage of nodes.</div>
            </div>
            <div>
              <label for="simprop">Sim-prop probability (-s)</label>
              <input id="simprop" name="simprop" type="number" min="0" max="1" step="0.01" value="{simprop}" />
            </div>
          </div>

          <div class="checks">
            <label class="check"><input type="checkbox" name="test" {chk(test)} /> <span><strong>Test mode (-t)</strong> &mdash; also run full perturbation simulation for comparison (slower).</span></label>
            <label class="check"><input type="checkbox" name="verbose" {chk(verbose)} /> <span><strong>Verbose (-v)</strong> &mdash; print detailed logs.</span></label>
            <label class="check"><input type="checkbox" name="decimal" {chk(decimal)} /> <span><strong>Decimal log (-d)</strong> &mdash; log decimal input/output mappings.</span></label>
          </div>

          <div class="actions">
            <button type="submit" id="runBtn">Run analysis</button>
            <button type="button" id="previewBtn" class="secondary">Preview network</button>
            <span class="muted" id="runHint">No timeout.</span>
          </div>
        </form>
        <div id="statusBox" class="status run hidden" style="margin-top:14px;"></div>
        <div id="cmdBox" class="hidden" style="margin-top:12px;">
          <h3 style="margin:0 0 8px;font-size:14px;">Command</h3>
          <div class="cmd" id="cmdText"></div>
        </div>
      </div>

      <div class="stack">
        <div class="card">
          <h2>Original network</h2>
          <div class="muted" id="netNote" style="margin-bottom:10px;">Upload/select a model and click <strong>Run analysis</strong> (or <strong>Preview network</strong>) to visualize it.</div>
          <iframe id="networkFrame" class="net-frame" title="Original network" srcdoc="<html><body style='font-family:Arial,sans-serif;color:#6b7280;padding:20px;'>Network preview will appear here.</body></html>"></iframe>
        </div>

        <div class="card">
          <h2>Run log</h2>
          <div class="muted" style="margin-bottom:8px;">Live output (scrollable). For very large logs, the displayed tail is truncated in the browser.</div>
          <pre id="logPre">No run yet.</pre>
        </div>
      </div>
    </div>

    <div class="card" style="margin-top:16px;">
      <h2>Results (non-zero KO/KI nodes)</h2>
      <div id="resultNote" class="muted" style="margin-bottom:10px;">Results will appear after the run completes.</div>
      <div class="chart-wrap">
        <canvas id="kokiChart"></canvas>
      </div>
    </div>

    <div class="card" style="margin-top:16px;">
      <h2>Common input states for non-zero KO/KI</h2>
      <div class="muted" style="margin-bottom:10px;">Per node/type: number of input configurations (rows) contributing, and which inputs are always ON/OFF across those rows.</div>
      <div class="table-wrap">
        <table class="data" id="rowsTable">
          <thead>
            <tr>
              <th>Output</th><th>Node</th><th>Type</th><th>Value</th><th>#Rows</th><th>Always ON inputs</th><th>Always OFF inputs</th>
            </tr>
          </thead>
          <tbody id="rowsBody">
            <tr><td colspan="7" class="muted">No results yet.</td></tr>
          </tbody>
        </table>
      </div>
    </div>

    <script>
      const form = document.getElementById('runForm');
      const runBtn = document.getElementById('runBtn');
      const previewBtn = document.getElementById('previewBtn');
      const statusBox = document.getElementById('statusBox');
      const cmdBox = document.getElementById('cmdBox');
      const cmdText = document.getElementById('cmdText');
      const logPre = document.getElementById('logPre');
      const netFrame = document.getElementById('networkFrame');
      const netNote = document.getElementById('netNote');
      const resultNote = document.getElementById('resultNote');
      const rowsBody = document.getElementById('rowsBody');
      const fileInput = document.getElementById('expression_file');
      const exprPathInput = document.getElementById('expression_path');
      const outputInput = document.getElementById('output');
      const outputSelect = document.getElementById('outputSelect');
      const outputList = document.getElementById('outputList');
      const nodePicker = document.getElementById('nodePicker');
      const nodePickerHint = document.getElementById('nodePickerHint');
      let pollTimer = null;
      let chart = null;
      let parseTimer = null;

      function showStatus(msg, kind) {{
        statusBox.className = 'status ' + (kind || 'run');
        statusBox.textContent = msg;
        statusBox.classList.remove('hidden');
      }}
      function hideStatus() {{ statusBox.classList.add('hidden'); }}

      function renderChart(chartData) {{
        const labels = (chartData && chartData.labels) || [];
        const ko = (chartData && chartData.ko) || [];
        const ki = (chartData && chartData.ki) || [];
        const ctx = document.getElementById('kokiChart').getContext('2d');
        if (chart) chart.destroy();
        if (!labels.length) {{
          resultNote.textContent = 'No non-zero KO/KI node values found in the output.';
          chart = new Chart(ctx, {{ type: 'bar', data: {{ labels: ['(none)'], datasets: [{{label:'KO', data:[0], backgroundColor:'#d97777'}}, {{label:'KI', data:[0], backgroundColor:'#6ea0e6'}}] }}, options: {{ responsive: true, maintainAspectRatio: false }} }});
          return;
        }}
        resultNote.textContent = 'Showing ' + labels.length + ' node(s) with non-zero KO or KI value.';
        chart = new Chart(ctx, {{
          type: 'bar',
          data: {{
            labels: labels,
            datasets: [
              {{ label: 'KO', data: ko, backgroundColor: '#d96c6c' }},
              {{ label: 'KI', data: ki, backgroundColor: '#5b93d6' }}
            ]
          }},
          options: {{
            responsive: true,
            maintainAspectRatio: false,
            interaction: {{ mode: 'index', intersect: false }},
            scales: {{
              x: {{ ticks: {{ autoSkip: false, maxRotation: 60, minRotation: 0 }} }},
              y: {{ title: {{ display: true, text: 'Shapley value' }} }}
            }},
            plugins: {{ legend: {{ position: 'top' }} }}
          }}
        }});
      }}

      function esc(s) {{
        return String(s ?? '').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
      }}

      function renderRows(rows) {{
        if (!rows || !rows.length) {{
          rowsBody.innerHTML = '<tr><td colspan="7" class="muted">No non-zero KO/KI rows found.</td></tr>';
          return;
        }}
        rowsBody.innerHTML = rows.map(r => {{
          const pill = r.type === 'KO' ? '<span class="pill ko">KO</span>' : '<span class="pill ki">KI</span>';
          return '<tr>' +
            '<td>' + esc(r.output) + '</td>' +
            '<td><code>' + esc(r.node) + '</code></td>' +
            '<td>' + pill + '</td>' +
            '<td>' + esc(r.value) + '</td>' +
            '<td>' + esc(r.n_rows) + '</td>' +
            '<td>' + esc(r.always_on) + '</td>' +
            '<td>' + esc(r.always_off) + '</td>' +
          '</tr>';
        }}).join('');
      }}

      function populateOutputChoices(nodes) {{
        outputList.innerHTML = '';
        outputSelect.innerHTML = '<option value="">-- Select a node --</option>';
        (nodes || []).forEach(n => {{
          const opt = document.createElement('option');
          opt.value = n;
          opt.textContent = n;
          outputSelect.appendChild(opt);

          const opt2 = document.createElement('option');
          opt2.value = n;
          outputList.appendChild(opt2);
        }});
        const current = (outputInput.value || '').trim();
        if (current && nodes.includes(current)) {{
          outputSelect.value = current;
        }}
        nodePicker.classList.toggle('hidden', !(nodes && nodes.length));
      }}

      async function loadNodesForCurrentForm() {{
        const hasFile = fileInput.files && fileInput.files.length > 0;
        const hasPath = (exprPathInput.value || '').trim().length > 0;
        if (!hasFile && !hasPath) {{
          nodePicker.classList.add('hidden');
          return;
        }}
        const fd = new FormData(form);
        try {{
          nodePickerHint.textContent = 'Detecting nodes...';
          const res = await fetch('/api/parse', {{ method: 'POST', body: fd }});
          const data = await res.json();
          if (!res.ok) throw new Error(data.error || 'Could not parse model');
          populateOutputChoices(data.internal_nodes || []);
          const nInt = (data.internal_nodes || []).length;
          const nIn = (data.inputs || []).length;
          nodePickerHint.textContent = nInt + ' internal node(s) detected' + (nIn ? ' (' + nIn + ' input node(s) excluded)' : '') + '.';
        }} catch (e) {{
          nodePicker.classList.remove('hidden');
          populateOutputChoices([]);
          nodePickerHint.textContent = 'Could not detect nodes: ' + e.message;
        }}
      }}

      async function loadNetworkForCurrentForm() {{
        const fd = new FormData(form);
        try {{
          const res = await fetch('/api/network', {{ method: 'POST', body: fd }});
          const data = await res.json();
          if (!res.ok) throw new Error(data.error || 'Could not build network preview');
          netFrame.srcdoc = data.html;
          netNote.textContent = 'Original network preview (inputs highlighted).';
        }} catch (e) {{
          netNote.textContent = 'Network preview error: ' + e.message;
        }}
      }}

      previewBtn.addEventListener('click', async () => {{
        previewBtn.disabled = true;
        previewBtn.textContent = 'Building preview...';
        await Promise.all([loadNetworkForCurrentForm(), loadNodesForCurrentForm()]);
        previewBtn.disabled = false;
        previewBtn.textContent = 'Preview network';
      }});

      outputSelect.addEventListener('change', () => {{
        if (outputSelect.value) outputInput.value = outputSelect.value;
      }});

      fileInput.addEventListener('change', () => {{
        loadNodesForCurrentForm();
      }});

      exprPathInput.addEventListener('change', () => {{
        loadNodesForCurrentForm();
      }});
      exprPathInput.addEventListener('input', () => {{
        clearTimeout(parseTimer);
        parseTimer = setTimeout(() => loadNodesForCurrentForm(), 500);
      }});

      async function pollJob(jobId) {{
        try {{
          const res = await fetch('/api/job/' + jobId);
          const data = await res.json();
          if (!res.ok) throw new Error(data.error || 'Polling failed');
          logPre.textContent = data.output || '(no output yet)';
          logPre.scrollTop = logPre.scrollHeight;
          if (data.command) {{
            cmdBox.classList.remove('hidden');
            cmdText.textContent = data.command;
          }}
          if (data.status === 'running' || data.status === 'queued') {{
            showStatus('Job ' + data.status + '... (no timeout).', 'run');
            return;
          }}
          clearInterval(pollTimer);
          pollTimer = null;
          runBtn.disabled = false;
          runBtn.textContent = 'Run analysis';
          if (data.status === 'done') {{
            showStatus('Run completed successfully.', 'ok');
          }} else {{
            showStatus('Run finished with error (exit code ' + (data.returncode ?? '?') + ').', 'err');
          }}
          if (data.result) {{
            renderChart(data.result.chart || {{labels:[],ko:[],ki:[]}});
            renderRows(data.result.rows || []);
          }}
        }} catch (e) {{
          clearInterval(pollTimer);
          pollTimer = null;
          runBtn.disabled = false;
          runBtn.textContent = 'Run analysis';
          showStatus('Error polling job: ' + e.message, 'err');
        }}
      }}

      form.addEventListener('submit', async (ev) => {{
        ev.preventDefault();
        if (pollTimer) {{ clearInterval(pollTimer); pollTimer = null; }}
        runBtn.disabled = true;
        runBtn.textContent = 'Running...';
        showStatus('Starting job...', 'run');
        logPre.textContent = '';
        rowsBody.innerHTML = '<tr><td colspan="7" class="muted">Waiting for result...</td></tr>';
        resultNote.textContent = 'Results will appear after the run completes.';

        // Show network preview immediately (from the uploaded file / path) before/during run.
        loadNetworkForCurrentForm();
        loadNodesForCurrentForm();

        const fd = new FormData(form);
        try {{
          const res = await fetch('/api/run', {{ method: 'POST', body: fd }});
          const data = await res.json();
          if (!res.ok) throw new Error(data.error || 'Failed to start run');
          cmdBox.classList.remove('hidden');
          cmdText.textContent = data.command || '';
          showStatus('Job started (no timeout).', 'run');
          pollTimer = setInterval(() => pollJob(data.job_id), 1500);
          pollJob(data.job_id);
        }} catch (e) {{
          runBtn.disabled = false;
          runBtn.textContent = 'Run analysis';
          showStatus('Error: ' + e.message, 'err');
        }}
      }});

      // Initial empty chart
      renderChart({{labels:[],ko:[],ki:[]}});
    </script>
    """
    return page("Boolean Shapley Analysis", body)

class ShapleyHandler(BaseHTTPRequestHandler):
    server_version = "ShapleyWeb/0.2"

    def _send(self, status: int, body: bytes, content_type: str = "text/html; charset=utf-8") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/" or parsed.path == "/index.html":
            self._send(HTTPStatus.OK, render_index())
            return
        if parsed.path == "/health":
            self._send(HTTPStatus.OK, b"ok", "text/plain; charset=utf-8")
            return
        if parsed.path.startswith("/api/job/"):
            job_id = parsed.path.rsplit("/", 1)[-1]
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                if not job:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Job not found"})
                    return
                payload = {
                    "status": job["status"],
                    "returncode": job["returncode"],
                    "command": job["command"],
                    "output": job["output"],
                    "output_truncated": job.get("output_truncated", False),
                    "result": job["result"],
                }
            self._send_json(HTTPStatus.OK, payload)
            return
        self._send(HTTPStatus.NOT_FOUND, page("Not found", "<div class='card'><p>Page not found.</p><p><a href='/'>Back</a></p></div>"))

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        try:
            fields, files = parse_multipart(self)
        except ValueError as e:
            if parsed.path.startswith("/api/"):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(e)})
            else:
                self._send(HTTPStatus.BAD_REQUEST, page("Error", f"<div class='card status err'>{html.escape(str(e))}</div>"))
            return
        except Exception as e:
            if parsed.path.startswith("/api/"):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid request: {e}"})
            else:
                self._send(HTTPStatus.BAD_REQUEST, page("Error", f"<div class='card status err'>{html.escape(str(e))}</div>"))
            return

        form_state: dict = {}
        for k in ("name", "output", "expression_path", "sampling", "scheme", "mode", "samplePer", "simPer", "simprop"):
            form_state[k] = _field_text(fields, k, "")
        form_state["verbose"] = _field_bool(fields, "verbose")
        form_state["decimal"] = _field_bool(fields, "decimal")
        form_state["test"] = _field_bool(fields, "test")

        if parsed.path == "/api/parse":
            upload_path = None
            try:
                expr_file = files.get("expression_file")
                expr_path_text = _field_text(fields, "expression_path")
                if expr_file and expr_file[0] and expr_file[1]:
                    filename, content = expr_file
                    safe = _safe_name(Path(filename).name)
                    upload_path = UPLOAD_DIR / f"parse_{uuid.uuid4().hex}_{safe}"
                    upload_path.write_bytes(content)
                    expr_path = str(upload_path)
                elif expr_path_text:
                    p = Path(expr_path_text).expanduser()
                    if not p.is_absolute():
                        p = (REPO_ROOT / p).resolve()
                    if not p.exists() or not p.is_file():
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Expression file not found: {expr_path_text}"})
                        return
                    expr_path = str(p)
                else:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Upload an expression file or provide a local path first."})
                    return

                from Shapley.speciesHandler import getSpeciesName, getInputNames
                from Shapley.utilities import readfile

                lines = readfile(expr_path, False)
                if not lines:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Could not read any lines from the expression file."})
                    return
                speciesnames = getSpeciesName(lines, False)
                inputnames = getInputNames(lines, speciesnames, False)
                internal_nodes = sorted(speciesnames.difference(inputnames))
                self._send_json(HTTPStatus.OK, {
                    "species": sorted(speciesnames),
                    "inputs": sorted(inputnames),
                    "internal_nodes": internal_nodes,
                })
            except Exception as e:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Failed to parse model: {e}"})
            finally:
                if upload_path and upload_path.exists():
                    try:
                        upload_path.unlink()
                    except OSError:
                        pass
            return

        if parsed.path == "/api/network":
            upload_path = None
            try:
                expr_file = files.get("expression_file")
                expr_path_text = _field_text(fields, "expression_path")
                if expr_file and expr_file[0] and expr_file[1]:
                    filename, content = expr_file
                    safe = _safe_name(Path(filename).name)
                    upload_path = UPLOAD_DIR / f"preview_{uuid.uuid4().hex}_{safe}"
                    upload_path.write_bytes(content)
                    expr_path = str(upload_path)
                elif expr_path_text:
                    p = Path(expr_path_text).expanduser()
                    if not p.is_absolute():
                        p = (REPO_ROOT / p).resolve()
                    if not p.exists() or not p.is_file():
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Expression file not found: {expr_path_text}"})
                        return
                    expr_path = str(p)
                else:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Upload an expression file or provide a local path to preview the network."})
                    return
                net_html = build_original_network_html(expr_path)
                self._send_json(HTTPStatus.OK, {"html": net_html})
            except Exception as e:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Failed to build network: {e}"})
            finally:
                if upload_path and upload_path.exists():
                    try:
                        upload_path.unlink()
                    except OSError:
                        pass
            return

        if parsed.path == "/api/run":
            upload_path = None
            try:
                cmd, upload_path, _name = build_command(fields, files)
                meta = {"name": form_state.get("name"), "output": form_state.get("output")}
                job_id = start_shapley_job(cmd, upload_path, meta)
                upload_path = None  # ownership transferred
                self._send_json(HTTPStatus.OK, {"job_id": job_id, "command": " ".join(cmd)})
            except ValueError as e:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(e)})
            except Exception as e:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Unexpected server error: {e}"})
            finally:
                if upload_path and upload_path.exists():
                    try:
                        upload_path.unlink()
                    except OSError:
                        pass
            return

        if parsed.path == "/run":
            self.send_response(HTTPStatus.SEE_OTHER)
            self.send_header("Location", "/")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        self._send(HTTPStatus.NOT_FOUND, page("Not found", "<div class='card'><p>Not found.</p></div>"))

    def log_message(self, fmt: str, *args: object) -> None:
        sys.stderr.write("[webapp] " + (fmt % args) + "\n")


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), ShapleyHandler)
    print(f"Shapley web UI running at http://{HOST}:{PORT}")
    print(f"Repo root: {REPO_ROOT}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
