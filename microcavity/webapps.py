"""The two web apps of option 3 (python main.py --mode sensitivity --serve).

Port 8000  interactive: change n and k of ETL, EML, HTL, HIL and see Archer Fig. 6b
           (Cartesian and Mischok-style polar) and Fig. 5e/5f update against the
           baseline; every state is logged in the workbook, "Save snapshot" stores
           the full curves and figures.
Port 8001  prompt: describe a figure; Claude writes a Python script that uses this
           code base, the script is saved under prompt_scripts/ (the code base grows
           on demand), run, and its figures and data are saved to the workbook.

Both listen on 127.0.0.1 only. Standard library HTTP server, no extra framework.
"""
import base64
import json
import os
import queue
import re
import subprocess
import sys
import threading
import traceback
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

from . import sensitivity as S                                    # noqa: E402
from . import workbook as W                                       # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SNAPSHOTS = W.FOLDER / "app_snapshots"
PROMPT_RUNS = W.FOLDER / "prompt_runs"
PROMPT_SCRIPTS = ROOT / "prompt_scripts"
MODEL = "claude-opus-5-5"

SLIDERS = {   # role: (n min, n max, k max or None)
    "ETL": (1.30, 2.20, 0.10), "EML": (1.50, 2.30, None),
    "HTL": (1.40, 2.00, 0.10), "HIL": (1.30, 1.80, 0.10),
}


# ===== shared HTTP plumbing ======================================================
class Handler(BaseHTTPRequestHandler):
    routes_get, routes_post = {}, {}

    def log_message(self, fmt, *args):          # keep the console quiet
        pass

    def _send(self, body, ctype="application/json", status=200):
        data = body if isinstance(body, bytes) else body.encode()
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        route = self.routes_get.get(self.path.split("?")[0])
        if route is None:
            return self._send("not found", "text/plain", 404)
        ctype, body = route(self)
        self._send(body, ctype)

    def do_POST(self):
        route = self.routes_post.get(self.path)
        if route is None:
            return self._send("not found", "text/plain", 404)
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length) or b"{}")
            self._send(json.dumps(route(payload)))
        except Exception as err:                   # report to the page, keep serving
            self._send(json.dumps({"error": f"{type(err).__name__}: {err}",
                                   "trace": traceback.format_exc()[-2000:]}), status=500)


def make_server(port, get, post):
    handler = type("H", (Handler,), {"routes_get": get, "routes_post": post})
    try:
        return ThreadingHTTPServer(("127.0.0.1", port), handler)
    except OSError as err:
        if err.errno not in (48, 98):            # 48: macOS, 98: Linux "address in use"
            raise
        raise SystemExit(
            f"error: port {port} is already in use, probably by apps that are already running.\n"
            f"  open http://127.0.0.1:{port} to use them, or stop them with Ctrl+C in their terminal;\n"
            f"  to find the process: lsof -nP -iTCP:{port} -sTCP:LISTEN\n"
            f"  or start on other ports: --port 8010 --prompt-port 8011") from None


def b64(png):
    return base64.b64encode(png).decode()


# ===== port 8000: interactive sensitivity app ======================================
class Interactive:
    def __init__(self, stack_path=None):
        self.base_stk = S.load_baseline(stack_path)
        self.lock = threading.Lock()
        self.cache = {}
        self.base = {}
        self.log_queue = queue.Queue()
        threading.Thread(target=self._logger, daemon=True).start()

    def _logger(self):
        """Write app states to the workbook in the background, newest only."""
        while True:
            item = self.log_queue.get()
            while not self.log_queue.empty():
                item = self.log_queue.get()
            try:
                W.log_app_state(item)
            except Exception:
                traceback.print_exc()

    def _result(self, indices, f_h, peak, fwhm):
        key = (tuple(sorted((r, tuple(v)) for r, v in indices.items())), round(f_h, 4), peak, fwhm)
        if key not in self.cache:
            stk = S.with_indices(self.base_stk, indices)
            self.cache[key] = S.compute(stk, f_h=f_h, peak_nm=peak, fwhm_nm=fwhm)
            if len(self.cache) > 200:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[key]

    def _baseline(self, f_h, peak, fwhm):
        return self._result(S.indices_of(self.base_stk), f_h, peak, fwhm)

    def _parse(self, payload):
        indices = {r: (float(v["n"]), float(v.get("k", 0.0))) for r, v in payload["indices"].items()}
        return (indices, float(payload.get("f_h", 2 / 3)), float(payload.get("peak", S.EMITTER["peak_nm"])),
                float(payload.get("fwhm", S.EMITTER["fwhm_nm"])))

    def figures(self, cur, base):
        states = [("baseline", base, "base"), ("current", cur, "#257de0")]
        return {
            "fig6b": S.fig_6b(states, "Fig. 6b: intensity vs. angle"),
            "polar": S.fig_polar(states, "Polar (Mischok Fig. 3e,f style)"),
            "fig5e": S.fig_spectra(cur, S.ANGLES_5E, "Fig. 5e: spectra at 0-80°", base),
            "fig5f": S.fig_spectra(cur, S.ANGLES_5F, "Fig. 5f: spectra at 0-60°", base),
        }

    def compute(self, payload):
        indices, f_h, peak, fwhm = self._parse(payload)
        with self.lock:
            cur = self._result(indices, f_h, peak, fwhm)
            base = self._baseline(f_h, peak, fwhm)
            images = {k: b64(S.png_bytes(f)) for k, f in self.figures(cur, base).items()}
        self.log_queue.put(cur)
        return {"images": images, "metrics": cur["metrics"], "baseline": base["metrics"],
                "distances": S.distance_tables(cur, base)}

    def snapshot(self, payload):
        indices, f_h, peak, fwhm = self._parse(payload)
        run_id = "APP-" + datetime.now().strftime("%Y%m%d-%H%M%S")
        with self.lock:
            cur = self._result(indices, f_h, peak, fwhm)
            base = self._baseline(f_h, peak, fwhm)
            folder = SNAPSHOTS / run_id
            folder.mkdir(parents=True, exist_ok=True)
            for name, fig in self.figures(cur, base).items():
                fig.savefig(folder / f"{run_id}_{name}.png", dpi=150, bbox_inches="tight")
        note = f"emitter {peak:g} nm / FWHM {fwhm:g} nm; {payload.get('note', '')}".strip("; ")
        W.save_run(cur, run_id, "app", note)
        rows = [[fig, r["metric"], r["unit"], col, v]
                for fig, tab in S.distance_tables(cur, base).items()
                for r in tab["rows"] for col, v in zip(tab["columns"], r["values"])]
        W.save_table("distances", ["figure", "metric", "unit", "column", "distance_from_baseline"],
                     rows, run_id=run_id)
        return {"run_id": run_id, "folder": str(folder.relative_to(ROOT)), "workbook": str(W.PATH.relative_to(ROOT))}

    def defaults(self):
        return {"distances": [[k, label] for k, label, _ in S.DISTANCES],
                "baseline": {r: {"n": v[0], "k": v[1]} for r, v in S.indices_of(self.base_stk).items()},
                "sliders": SLIDERS, "names": S.ROLE_NAMES, "emitter": S.EMITTER}

    def stack_png(self):
        return S.STACK_IMAGE.read_bytes() if S.STACK_IMAGE.exists() else b""


INTERACTIVE_HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Sensitivity: refractive indices</title>
<style>
:root{--ink:#191919;--muted:#666;--line:#e3e3e3;--blue:#257de0}
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:0;color:var(--ink);background:#f9f9f9}
header{padding:12px 20px;background:#fff;border-bottom:1px solid var(--line)}
h1{font-size:18px;margin:0} header p{margin:4px 0 0;color:var(--muted);font-size:13px}
main{display:grid;grid-template-columns:360px 1fr;gap:16px;padding:16px}
.card{background:#fff;border:1px solid var(--line);border-radius:8px;padding:12px}
.ctl{margin:10px 0} .ctl label{display:flex;justify-content:space-between;font-size:13px}
.ctl input[type=range]{width:100%} .num{width:64px}
table{border-collapse:collapse;width:100%;font-size:12px;font-variant-numeric:tabular-nums}
td,th{border-bottom:1px solid var(--line);padding:4px;text-align:right} td:first-child,th:first-child{text-align:left}
.plots{display:grid;grid-template-columns:1fr 1fr;gap:12px} .plots img{width:100%}
.dist{margin-top:6px} .dist td:first-child{white-space:nowrap} .note{font-size:11px;color:var(--muted);margin-top:4px}
.chk{display:block;font-size:13px;margin:3px 0}
button{padding:7px 12px;border-radius:6px;border:1px solid #c2c2c2;background:#fff;cursor:pointer;margin-right:6px}
button.primary{background:var(--blue);color:#fff;border-color:var(--blue)}
#status{font-size:12px;color:var(--muted);margin-top:8px;min-height:16px}
h2{font-size:14px;margin:4px 0 8px} .up{color:#0a7a1f} .down{color:#c0392b}
</style></head><body>
<header><h1>Angular emission vs. refractive indices (option 3)</h1>
<p>Calibrated thesis Fig. 1.14 stack, thicknesses fixed. Move a slider: Archer Fig. 6b, 5e, 5f and the Mischok-style polar plot update (blue: current, grey dashed: baseline). Every state is logged to the Excel workbook; <b>Save snapshot</b> also stores the full curves and figures.</p></header>
<main><div>
<div class="card"><h2>Device structure (calibrated)</h2><img src="/stack.png" style="width:100%" alt="device stack"></div>
<div class="card" style="margin-top:12px"><h2>Refractive indices</h2><div id="controls"></div>
<div class="ctl"><label><span>Horizontal-dipole fraction f<sub>h</sub></span><span><input class="num" id="fh_v" type="number" step="0.01"></span></label><input id="fh" type="range" min="0" max="1" step="any"></div>
<div class="ctl"><label><span>Emitter peak (nm) / FWHM (nm)</span><span><input class="num" id="peak" type="number" step="1"> <input class="num" id="fwhm" type="number" step="1"></span></label></div>
<button onclick="reset()">Reset to baseline</button><button class="primary" onclick="snap()">Save snapshot</button>
<div id="status"></div></div>
<div class="card" style="margin-top:12px"><h2>Distance from baseline</h2><div id="distsel"></div>
<div class="note">Tables appear below each plot. Tick several to compare.</div></div>
<div class="card" style="margin-top:12px"><h2>Metrics</h2><table id="metrics"></table></div>
</div>
<div class="plots">
<div class="card"><img id="fig6b"><div id="fig6b_d"></div></div><div class="card"><img id="polar"><div id="polar_d"></div></div>
<div class="card"><img id="fig5e"><div id="fig5e_d"></div></div><div class="card"><img id="fig5f"><div id="fig5f_d"></div></div>
</div></main>
<script>
let D, timer, busy=false, pending=false, LAST=null;
const LABELS={eta_out_air:["η_out into air",4],lambertian_factor:["EQE true / EQE Lambertian",3],I60_over_I0:["I(60°)/I(0°)",3],
 half_intensity_angle_deg:["half-intensity angle (°)",1],peak_nm_0deg:["peak at 0° (nm)",2],peak_nm_60deg:["peak at 60° (nm)",2],
 peak_shift_0_60_nm:["peak shift 0→60° (nm)",2],fwhm_nm_0deg:["FWHM at 0° (nm)",2]};
function el(h){const t=document.createElement('template');t.innerHTML=h.trim();return t.content.firstChild}
async function init(){D=await (await fetch('/api/defaults')).json();const c=document.getElementById('controls');
 for(const r of Object.keys(D.sliders)){const [lo,hi,kmax]=D.sliders[r];const b=D.baseline[r];
  c.appendChild(el(`<div class="ctl"><label><span>${D.names[r]}: n</span><input class="num" id="${r}_n_v" type="number" step="0.01"></label><input id="${r}_n" type="range" min="${lo}" max="${hi}" step="0.01"></div>`));
  if(kmax!==null) c.appendChild(el(`<div class="ctl"><label><span>${D.names[r]}: k</span><input class="num" id="${r}_k_v" type="number" step="0.001"></label><input id="${r}_k" type="range" min="0" max="${kmax}" step="0.001"></div>`));}
 document.getElementById('distsel').innerHTML=D.distances.map(([k,l])=>`<label class="chk"><input type="checkbox" value="${k}" ${k==='euclidean'?'checked':''} onchange="dists()"> ${l}</label>`).join('');
 document.querySelectorAll('input[type=range]').forEach(s=>s.addEventListener('input',()=>{document.getElementById(s.id+'_v').value=s.value;schedule()}));
 document.querySelectorAll('input.num').forEach(n=>n.addEventListener('change',()=>{const s=document.getElementById(n.id.replace('_v',''));if(s)s.value=n.value;schedule()}));
 reset()}
function set(id,v){const s=document.getElementById(id);if(s){s.value=v;const n=document.getElementById(id+'_v');if(n)n.value=v}}
function reset(){for(const r of Object.keys(D.sliders)){set(r+'_n',D.baseline[r].n);set(r+'_k',D.baseline[r].k)}
 set('fh',(2/3).toFixed(4));document.getElementById('peak').value=D.emitter.peak_nm;document.getElementById('fwhm').value=D.emitter.fwhm_nm;schedule(0)}
function state(){const ind={};for(const r of Object.keys(D.sliders)){const k=document.getElementById(r+'_k');ind[r]={n:+document.getElementById(r+'_n_v').value,k:k?+document.getElementById(r+'_k_v').value:0}}
 return {indices:ind,f_h:+document.getElementById('fh_v').value,peak:+document.getElementById('peak').value,fwhm:+document.getElementById('fwhm').value}}
function schedule(ms=250){clearTimeout(timer);timer=setTimeout(run,ms)}
async function run(){if(busy){pending=true;return}busy=true;st('computing…');const t0=performance.now();
 try{const r=await (await fetch('/api/compute',{method:'POST',body:JSON.stringify(state())})).json();
  if(r.error){st('error: '+r.error)}else{for(const k in r.images)document.getElementById(k).src='data:image/png;base64,'+r.images[k];table(r.metrics,r.baseline);LAST=r.distances;dists();st(`updated in ${((performance.now()-t0)/1000).toFixed(1)} s; logged to workbook (sheet app_log)`)}}
 catch(e){st('error: '+e)} busy=false; if(pending){pending=false;run()}}
function fmt(v){const a=Math.abs(v);return a===0?'0':(a>=1000||a<1e-3)?v.toExponential(2):v.toPrecision(3)}
function dists(){if(!LAST)return;const sel=[...document.querySelectorAll('#distsel input:checked')].map(c=>c.value);
 for(const fig in LAST){const t=LAST[fig];const box=document.getElementById(fig+'_d');
  if(!sel.length){box.innerHTML='';continue}
  let h='<table class="dist"><tr><th>distance from baseline</th><th>unit</th>'+t.columns.map(c=>`<th>${c}</th>`).join('')+'</tr>';
  for(const r of t.rows){if(!sel.includes(r.metric))continue;h+=`<tr><td>${r.label}</td><td>${r.unit}</td>`+r.values.map(v=>`<td>${fmt(v)}</td>`).join('')+'</tr>'}
  box.innerHTML=h+`</table><div class="note">${t.note}</div>`}}
function table(m,b){let h='<tr><th>metric</th><th>current</th><th>baseline</th><th>change</th></tr>';
 for(const k in LABELS){const [l,d]=LABELS[k];const c=m[k]-b[k];h+=`<tr><td>${l}</td><td>${m[k].toFixed(d)}</td><td>${b[k].toFixed(d)}</td><td class="${c>0?'up':c<0?'down':''}">${c>=0?'+':''}${c.toFixed(d)}</td></tr>`}
 document.getElementById('metrics').innerHTML=h}
async function snap(){st('saving…');const r=await (await fetch('/api/snapshot',{method:'POST',body:JSON.stringify(state())})).json();
 st(r.error?('error: '+r.error):`saved ${r.run_id}: figures in ${r.folder}, data in ${r.workbook}`)}
function st(t){document.getElementById('status').textContent=t}
init();
</script></body></html>"""


# ===== port 8001: prompt app ======================================================
SYSTEM_PROMPT = """You write Python scripts for a thin-film optics code base (Python 3.13, numpy, matplotlib,
openpyxl). The user describes a figure or analysis in plain language; you answer with ONE complete,
runnable Python script in a single ```python code block, followed by at most three sentences.

The script runs from the repository root with these environment variables:
  OUTDIR  folder for every file the script writes (figures as PNG, extra CSV if useful)
  RUN_ID  identifier of this run, e.g. PRM-20261207-142301-ETL-polar
  SHEET   Excel sheet name reserved for this run's tables (31 characters max)

Rules
- Write files only inside OUTDIR. Never modify, delete or rename existing files of the repository.
- Use matplotlib with the Agg backend (import matplotlib; matplotlib.use("Agg") before pyplot), or the
  Figure API. Save every figure as PNG in OUTDIR with a descriptive file name; label axes with units.
- Save the numbers behind every figure to the Excel workbook with
  microcavity.workbook.save_table(sheet=SHEET, header=[...], rows=[[...], ...], run_id=RUN_ID)
  using clear column names with units (e.g. angle_deg, wavelength_nm, n_ETL).
- Print a short summary of what was computed (key numbers) at the end.
- Keep run time under a few minutes: one sensitivity.compute call takes about 0.7 s.

Code base (import from the repository root)
  from microcavity import sensitivity as S, device as D, workbook as W
  S.load_baseline()  -> Stack: calibrated stack Al / ZnMgO 84 / QD 15 / TFB 36 / PEDOT:PSS 35 / ITO 100 nm / glass / air
  S.ROLES = {"ETL": "ZnMgO", "EML": "QD", "HTL": "TFB", "HIL": "PEDOT:PSS"}; baseline n: ETL 1.6, EML 1.8, HTL 1.7, HIL 1.5 (k = 0)
  S.with_indices(stack, {"ETL": 1.8, "HTL": (1.65, 0.01)}) -> new Stack with n (or (n, k)) changed; EML k must stay 0
  stack.with_thickness({"ZnMgO": 60, "TFB": 40}) -> new Stack with thicknesses (nm) changed (names as in ROLES values)
  S.compute(stack, f_h=2/3, wavelengths=S.WAVELENGTHS, theta=S.THETA, peak_nm=625, fwhm_nm=25) -> dict:
      "theta" (deg, 0..89), "angular" (intensity in air per sr per generated photon), "angular_norm" (/ value at 0 deg),
      "lambertian" (cos theta), "wavelengths" (nm, 560..700 step 2), "spectra" {angle_deg: array, normalized to the
      forward peak; angles 0,15,20,30,40,45,60,80}, "indices" {role: (n, k)}, "f_h",
      "metrics" {"eta_out_air", "lambertian_factor", "I60_over_I0", "half_intensity_angle_deg",
                 "peak_nm_0deg", "peak_nm_30deg", "peak_nm_60deg", "peak_shift_0_60_nm", "fwhm_nm_0deg"}
  Ready figures (return a matplotlib Figure; save with fig.savefig(path, dpi=150, bbox_inches="tight")):
      S.fig_6b([(label, result, colour_or_"base"), ...], title)       intensity vs angle, -90..90, with Lambertian
      S.fig_polar([(label, result, colour_or_"base"), ...], title)    polar plot, 0 deg at top (Mischok et al. Fig. 3e,f)
      S.fig_spectra(result, angles, title, base=None)                 spectra at fixed angles (Archer Fig. 5e/5f)
      S.fig_spectra_grid([(label, result, colour), ...], angles, title)
      S.COLOURS: list of 7 colours; S.ANGLES_5E = (0,20,40,60,80); S.ANGLES_5F = (0,15,30,45,60)
  Lower level (option 2): D.evaluate(stack, detail=False, theta=radians_array, convention="modes"|"kspace")
      and D.combine(results, f_h) -> {"eta_out", "F", "angular", ...}; see microcavity/device.py.
  W.save_table(sheet, header, rows, run_id=None) appends rows to output/Archer-AdvOptMat-2021/sensitivity analysis/sensitivity_analysis.xlsx

When the user asks to change a previous script, return the whole revised script, not a diff."""

AUTH_HELP = ("No Claude API credentials were found. In a terminal run `ant auth login` "
             "(the Anthropic CLI; a Claude Console account) or set ANTHROPIC_API_KEY, then restart "
             "`python main.py --mode sensitivity --serve`. The interactive app on port 8000 works without it.")


class PromptApp:
    def __init__(self):
        self.history = []          # Claude conversation (user / assistant turns)
        self.lock = threading.Lock()
        self.client = None

    def _client(self):
        if self.client is None:
            import anthropic
            self.client = anthropic.Anthropic()
        return self.client

    def status(self):
        has_key = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
                       or (Path.home() / ".config" / "anthropic").exists())
        scripts = sorted(PROMPT_SCRIPTS.glob("*.py"), reverse=True)[:30] if PROMPT_SCRIPTS.exists() else []
        return {"credentials": has_key, "help": AUTH_HELP, "model": MODEL,
                "scripts": [s.name for s in scripts]}

    def reset(self, payload):
        with self.lock:
            self.history = []
        return {"ok": True}

    def generate(self, payload):
        import anthropic
        prompt = payload["prompt"].strip()
        if not prompt:
            return {"error": "empty prompt"}
        with self.lock:
            messages = self.history + [{"role": "user", "content": prompt}]
            try:
                response = self._client().beta.messages.create(
                    model=MODEL, max_tokens=16000, system=SYSTEM_PROMPT, messages=messages,
                    output_config={"effort": "high"},
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default")
            except anthropic.AuthenticationError:
                return {"error": AUTH_HELP}
            except anthropic.RateLimitError:
                return {"error": "Rate limited by the API; try again in a minute."}
            except anthropic.APIStatusError as err:
                return {"error": f"API error {err.status_code}: {err.message}"}
            except anthropic.APIConnectionError:
                return {"error": "Could not reach the Claude API (network)."}
            except anthropic.AnthropicError as err:
                return {"error": f"{err}. {AUTH_HELP}"}
            except TypeError as err:                     # the SDK found no credentials at all
                if "authentication" not in str(err):
                    raise
                return {"error": AUTH_HELP}
            if response.stop_reason == "refusal":
                return {"error": "The model declined this request."}
            text = "".join(b.text for b in response.content if b.type == "text")
            match = re.search(r"```python\s*\n(.*?)```", text, re.S)
            if not match:
                return {"error": "No Python code block in the answer.", "answer": text}
            code = match.group(1)
            self.history = messages + [{"role": "assistant", "content": text}]
        slug = re.sub(r"[^a-z0-9]+", "-", prompt.lower())[:40].strip("-") or "figure"
        run_id = f"PRM-{datetime.now():%Y%m%d-%H%M%S}-{slug}"
        PROMPT_SCRIPTS.mkdir(exist_ok=True)
        path = PROMPT_SCRIPTS / f"{run_id}.py"
        header = f'"""Generated by the prompt app ({MODEL}) on {datetime.now():%Y-%m-%d %H:%M}.\n\nPrompt: {prompt}\n"""\n'
        path.write_text(header + code)
        explanation = text[match.end():].strip()
        return {"run_id": run_id, "script": str(path.relative_to(ROOT)), "code": header + code,
                "explanation": explanation, "prompt": prompt}

    def run(self, payload):
        run_id = payload["run_id"]
        if not re.fullmatch(r"PRM-[0-9]{8}-[0-9]{6}-[a-z0-9-]*", run_id):
            return {"error": "invalid run id"}
        path = PROMPT_SCRIPTS / f"{run_id}.py"
        if payload.get("code"):                      # the user may have edited the script
            path.write_text(payload["code"])
        outdir = PROMPT_RUNS / run_id
        outdir.mkdir(parents=True, exist_ok=True)
        sheet = W.safe_sheet_name("PRM-" + run_id[13:19] + "-" + run_id[20:])
        env = dict(os.environ, OUTDIR=str(outdir), RUN_ID=run_id, SHEET=sheet,
                   PYTHONPATH=str(ROOT), MPLBACKEND="Agg")
        try:
            proc = subprocess.run([sys.executable, str(path)], cwd=ROOT, env=env,
                                  capture_output=True, text=True, timeout=600)
            ok, stdout, stderr = proc.returncode == 0, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired:
            ok, stdout, stderr = False, "", "stopped after 600 s"
        figures = sorted(outdir.glob("*.png"))
        W.log_prompt(run_id, payload.get("prompt", ""), path.relative_to(ROOT),
                     "ok" if ok else "failed", [f.name for f in figures], outdir.relative_to(ROOT))
        return {"ok": ok, "stdout": stdout[-6000:], "stderr": stderr[-6000:],
                "figures": [{"name": f.name, "data": b64(f.read_bytes())} for f in figures],
                "outdir": str(outdir.relative_to(ROOT)), "sheet": sheet}


PROMPT_HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Figures from a prompt</title>
<style>
:root{--ink:#191919;--muted:#666;--line:#e3e3e3;--blue:#257de0}
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:0;color:var(--ink);background:#f9f9f9}
header{padding:12px 20px;background:#fff;border-bottom:1px solid var(--line)} h1{font-size:18px;margin:0}
header p{margin:4px 0 0;color:var(--muted);font-size:13px}
main{display:grid;grid-template-columns:minmax(380px,1fr) 1.3fr;gap:16px;padding:16px}
.card{background:#fff;border:1px solid var(--line);border-radius:8px;padding:12px;margin-bottom:12px}
textarea{width:100%;box-sizing:border-box;font-family:ui-monospace,Menlo,monospace;font-size:12px;border:1px solid #c2c2c2;border-radius:6px;padding:8px}
#prompt{font-family:inherit;font-size:14px;height:90px}
button{padding:7px 12px;border-radius:6px;border:1px solid #c2c2c2;background:#fff;cursor:pointer;margin:6px 6px 0 0}
button.primary{background:var(--blue);color:#fff;border-color:var(--blue)} button:disabled{opacity:.5}
pre{white-space:pre-wrap;font-size:12px;background:#f4f4f4;padding:8px;border-radius:6px;max-height:220px;overflow:auto}
#figs img{width:100%;border:1px solid var(--line);border-radius:6px;margin-bottom:8px}
.warn{background:#fdeee6;border:1px solid #f18a59;padding:8px;border-radius:6px;font-size:13px}
#status{font-size:12px;color:var(--muted)} label{font-size:13px}
</style></head><body>
<header><h1>Figures from a prompt (option 3, port 8001)</h1>
<p>Describe a figure. Claude writes a script that uses this code base; it is saved in <code>prompt_scripts/</code>, and when run its figures go to <code>sensitivity analysis/prompt_runs/</code> and its numbers to the Excel workbook. Follow-up prompts revise the last script.</p></header>
<main><div>
<div id="auth"></div>
<div class="card"><textarea id="prompt" placeholder="e.g. Polar plot (Mischok style) of the angular emission for ETL n = 1.5, 1.7, 1.9 and HTL n = 1.6, 1.8, with the baseline dashed"></textarea>
<button class="primary" id="gen" onclick="gen()">Generate script</button><button onclick="newConv()">New conversation</button>
<label><input type="checkbox" id="auto"> run automatically</label><div id="status"></div></div>
<div class="card"><b>Script</b> <span id="path" style="font-size:12px;color:var(--muted)"></span>
<textarea id="code" style="height:360px" placeholder="the generated script appears here; you can edit it before running"></textarea>
<button class="primary" id="runb" onclick="run()" disabled>Run script</button><button id="fixb" onclick="fix()" disabled>Ask Claude to fix the error</button>
<div id="expl" style="font-size:13px;margin-top:8px"></div></div>
</div><div>
<div class="card"><b>Output</b><pre id="out">–</pre></div>
<div class="card"><b>Figures</b><div id="figs"></div></div>
</div></main>
<script>
let cur=null, lastErr='';
async function post(u,b){return await (await fetch(u,{method:'POST',body:JSON.stringify(b)})).json()}
function st(t){document.getElementById('status').textContent=t}
async function init(){const s=await (await fetch('/api/status')).json();
 if(!s.credentials)document.getElementById('auth').innerHTML='<div class="warn">'+s.help+'</div>';
 st('model: '+s.model+(s.scripts.length?'; '+s.scripts.length+' earlier scripts in prompt_scripts/':''))}
async function gen(){const p=document.getElementById('prompt').value;if(!p.trim())return;
 document.getElementById('gen').disabled=true;st('Claude is writing the script… (this can take a minute)');
 const r=await post('/api/generate',{prompt:p});document.getElementById('gen').disabled=false;
 if(r.error){st('');document.getElementById('out').textContent=r.error+(r.answer?'\n\n'+r.answer:'');return}
 cur=r;document.getElementById('code').value=r.code;document.getElementById('path').textContent=r.script;
 document.getElementById('expl').textContent=r.explanation;document.getElementById('runb').disabled=false;st('script saved: '+r.script);
 if(document.getElementById('auto').checked)run()}
async function run(){if(!cur)return;document.getElementById('runb').disabled=true;st('running…');
 const r=await post('/api/run',{run_id:cur.run_id,code:document.getElementById('code').value,prompt:cur.prompt});
 document.getElementById('runb').disabled=false;
 if(r.error){st('');document.getElementById('out').textContent=r.error;return}
 document.getElementById('out').textContent=(r.ok?'OK':'FAILED')+'\n'+r.stdout+(r.stderr?'\n--- stderr ---\n'+r.stderr:'');
 lastErr=r.ok?'':r.stderr;document.getElementById('fixb').disabled=r.ok;
 document.getElementById('figs').innerHTML=r.figures.map(f=>`<div style="font-size:12px">${f.name}</div><img src="data:image/png;base64,${f.data}">`).join('');
 st((r.ok?'done':'failed')+': figures in '+r.outdir+', data in workbook sheet '+r.sheet)}
async function fix(){document.getElementById('prompt').value='The script failed with this error. Fix it and return the whole script.\n\n'+lastErr.slice(-3000);gen()}
async function newConv(){await post('/api/reset',{});cur=null;document.getElementById('code').value='';document.getElementById('figs').innerHTML='';
 document.getElementById('out').textContent='–';st('new conversation')}
init();
</script></body></html>"""


# ===== port 8002: TFB oxidation ======================================================
AMENDMENTS = """
<li><b>n and k cannot be changed separately.</b> They are linked (Kramers-Kronig), so "n within the claimed
range" is modelled as the oxidized fraction x of TFB, mixing the dielectric functions:
ε(x) = ε<sub>pristine</sub> + x·(ε<sub>TFB⁺</sub> − ε<sub>pristine</sub>). Case C of the spreadsheet (light oxidation)
is exactly x = 0.033 of case A (to 10<sup>−4</sup>), which supports this rule.</li>
<li><b>What "full TFB⁺" means, and the mixture behind each Δn.</b> Full TFB⁺ (x = 100 %) is the spreadsheet's
case A or B: every TFB repeat unit in the 36 nm layer is oxidized (carries a polaron). A real layer is a mixture of
TFB and TFB⁺, and Δn follows from the TFB⁺ share x. In the Δn view every plot now has lower panels giving x (%) for
each Δn. At 625 nm, Δn = −0.01 needs x ≈ 5 % (A) or 4 % (B), Δn = −0.05 needs ≈ 29 % or 21 %, and Δn = −0.10 needs
≈ 75 % or 43 %. Full oxidation gives only −0.11 (A) or −0.23 (B), so a claimed Δn beyond that is not reachable in
that scenario.</li>
<li><b>The polaron peak position is unknown</b>, so both spreadsheet scenarios are shown: A (≈650 nm, absorption on
the red emission) and B (≈775 nm, n falls by ≈0.24). x = 1 (the whole 36 nm layer oxidized) is an upper bound; in a
device mostly the interface degrades.</li>
<li><b>"Light oxidation is negligible" holds only for the optical path</b> (Δn·d &lt; 0.1 nm). The QDs' dipoles are
7.5 nm from the TFB, so absorbing TFB opens a near-field (quenching) channel: already at x = 0.033 the total power F
roughly doubles and η_out halves, while the light actually reaching air per dipole drops by only ≈3 %. Whether this
lowers the EQE depends on the QDs' radiative yield (η_out assumes unit yield). The effect falls steeply with distance
(continuum model; real QD cores sit behind shells and ligands), so treat its size as indicative.</li>
<li><b>Wavelengths.</b> Each curve is an emission band centred at the legend wavelength (FWHM 25 nm) with TFB's
dispersive n, k across the band; 625 nm is the device. The other layers keep their 630 nm values, and only TFB changes.
Distances are from the pristine result at the same wavelength.</li>
<li><b>Pristine k</b> is ≈0 in the spreadsheet; one published model uses 0.025 at 640 nm. That would lower the pristine
η_out but is not varied here.</li>
<li>The spreadsheet values are model estimates, not measurements; ellipsometry of oxidized TFB would replace them.</li>
"""

TFB_HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>TFB oxidation</title>
<style>
:root{--ink:#191919;--muted:#666;--line:#e3e3e3;--blue:#257de0}
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:0;color:var(--ink);background:#f9f9f9}
header{padding:12px 20px;background:#fff;border-bottom:1px solid var(--line)} h1{font-size:18px;margin:0}
header p{margin:4px 0 0;color:var(--muted);font-size:13px}
main{max-width:1250px;margin:0 auto;padding:16px}
.card{background:#fff;border:1px solid var(--line);border-radius:8px;padding:14px;margin-bottom:16px}
.card img{width:100%} h2{font-size:15px;margin:0 0 8px} .cap{font-size:13px;color:#333;line-height:1.45}
li{font-size:13px;line-height:1.5;margin-bottom:6px} .bar{height:8px;background:#e3f0fb;border-radius:4px;overflow:hidden}
.bar div{height:100%;background:var(--blue);width:0} button{padding:6px 12px;border-radius:6px;border:1px solid #c2c2c2;background:#fff;cursor:pointer}
button.on{background:var(--blue);color:#fff;border-color:var(--blue)} #toc a{font-size:12px;margin-right:10px;color:var(--blue)}
</style></head><body>
<header><h1>TFB oxidation: angular emission, distances and metrics (port 8002)</h1>
<p>Calibrated thesis stack; TFB's n and k change from pristine to oxidized TFB⁺ (spreadsheet examples/TFB_oxidation). Every plot below
shows one quantity against the change of TFB's index, for five emission wavelengths 20 nm apart.</p></header>
<main>
<div class="card"><h2>Amendments to the reasoning</h2><ul>__AMEND__</ul></div>
<div class="card" id="progress"><h2>Computing…</h2><div class="bar"><div id="pbar"></div></div><div class="cap" id="ptext"></div></div>
<div class="card" id="controls" style="display:none"><b>Horizontal axis:</b>
<button id="b_dn" class="on" onclick="show('dn')">Δn of TFB at the band centre</button>
<button id="b_x" onclick="show('x')">oxidized fraction x</button>
<span class="cap" id="saved"></span><div id="toc" style="margin-top:8px"></div></div>
<div id="figs"></div>
</main>
<script>
let DATA=null;
async function poll(){const r=await (await fetch('/api/status')).json();
 document.getElementById('pbar').style.width=(100*r.done/Math.max(r.total,1))+'%';
 document.getElementById('ptext').textContent=r.message;
 if(r.state==='ready'){DATA=await (await fetch('/api/figures')).json();document.getElementById('progress').style.display='none';
  document.getElementById('controls').style.display='block';document.getElementById('saved').textContent='  '+DATA.saved;show('dn')}
 else if(r.state==='error'){document.getElementById('ptext').textContent='error: '+r.message}
 else setTimeout(poll,1500)}
function show(ax){document.getElementById('b_dn').className=ax==='dn'?'on':'';document.getElementById('b_x').className=ax==='x'?'on':'';
 const F=DATA[ax];document.getElementById('toc').innerHTML=F.map((f,i)=>`<a href="#f${i}">${i}. ${f.title}</a>`).join('');
 document.getElementById('figs').innerHTML=F.map((f,i)=>`<div class="card" id="f${i}"><h2>Figure ${i}. ${f.title}</h2><img src="data:image/png;base64,${f.png}"><p class="cap">${f.caption}</p></div>`).join('')}
poll();
</script></body></html>"""


class TfbPage:
    def __init__(self, data_file=None):
        from . import tfb_oxidation as T
        self.T = T
        self.file = Path(data_file) if data_file else T.DATA
        self.status = {"state": "computing", "done": 0, "total": 1, "message": "starting"}
        self.figs = None
        threading.Thread(target=self._work, daemon=True).start()

    def _progress(self, done, total):
        self.status.update(done=done, total=total,
                           message=f"{done} of {total} calculations (about 0.5 s each; cached for next time)")

    def _work(self):
        try:
            T = self.T
            nk = T.load_nk(self.file)
            records = T.run_all(self.file, progress=self._progress)
            self.status.update(message="drawing the figures and saving them and the workbook")
            out = {}
            for axis in ("dn", "x"):
                out[axis] = [{"title": title, "caption": caption, "png": b64(S.png_bytes(fig, dpi=100))}
                             for _, title, caption, fig in T.figures(records, nk, axis)]
            folder = T.save_outputs(records, nk)
            out["saved"] = (f"Saved: figures in {folder.relative_to(ROOT)}, data in the workbook "
                            "(sheets tfb_nk_input, tfb_metrics, tfb_distances).")
            self.figs = json.dumps(out)
            self.status.update(state="ready", message="ready")
        except Exception as err:
            traceback.print_exc()
            self.status.update(state="error", message=f"{type(err).__name__}: {err}")


# ===== start all ======================================================================
def serve(args):
    app = Interactive(args.stack)
    get1 = {"/": lambda h: ("text/html; charset=utf-8", INTERACTIVE_HTML),
            "/stack.png": lambda h: ("image/png", app.stack_png()),
            "/api/defaults": lambda h: ("application/json", json.dumps(app.defaults()))}
    post1 = {"/api/compute": app.compute, "/api/snapshot": app.snapshot}
    servers = [make_server(args.port, get1, post1)]
    print(f"interactive app:  http://127.0.0.1:{args.port}")
    if not args.no_prompt_app:
        prompt = PromptApp()
        get2 = {"/": lambda h: ("text/html; charset=utf-8", PROMPT_HTML),
                "/api/status": lambda h: ("application/json", json.dumps(prompt.status()))}
        post2 = {"/api/generate": prompt.generate, "/api/run": prompt.run, "/api/reset": prompt.reset}
        servers.append(make_server(args.prompt_port, get2, post2))
        print(f"prompt app:       http://127.0.0.1:{args.prompt_port}")
    if not getattr(args, "no_tfb_app", False):
        tfb = TfbPage(getattr(args, "tfb_file", None))
        get3 = {"/": lambda h: ("text/html; charset=utf-8", TFB_HTML.replace("__AMEND__", AMENDMENTS)),
                "/api/status": lambda h: ("application/json", json.dumps(tfb.status)),
                "/api/figures": lambda h: ("application/json", tfb.figs or "{}")}
        servers.append(make_server(args.tfb_port, get3, {}))
        print(f"TFB oxidation:    http://127.0.0.1:{args.tfb_port}")
    print(f"workbook:         {W.PATH}")
    print("press Ctrl+C to stop")
    for s in servers[1:]:
        threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        servers[0].serve_forever()
    except KeyboardInterrupt:
        pass
