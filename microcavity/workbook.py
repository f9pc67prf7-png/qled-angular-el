"""The sensitivity-analysis Excel workbook: one file, tidy (long) tables.

Every calculation of option 3 (batch, interactive app, prompt app) is saved here,
keyed by a run_id, so the analysis can be continued in Excel (filters, pivots).

run_id naming:  <SOURCE>-<what>
    OAT-<ROLE>-n<value>             one-at-a-time batch sweep, e.g. OAT-ETL-n1.80
    BASE                            the calibrated baseline
    APP-<yyyymmdd-HHMMSS>           snapshot saved from the interactive app
    PRM-<yyyymmdd-HHMMSS>-<slug>    data saved by a prompt-generated script
Saving a run_id that already exists replaces its rows (re-running is safe).
"""
import fcntl
import os
import re
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / "output" / "Archer-AdvOptMat-2021" / "sensitivity analysis"
PATH = FOLDER / "sensitivity_analysis.xlsx"

HEADERS = {
    "runs": ["run_id", "source", "saved_at", "note", "f_h",
             "n_ETL", "k_ETL", "n_EML", "k_EML", "n_HTL", "k_HTL", "n_HIL", "k_HIL",
             "eta_out_air", "lambertian_factor", "I60_over_I0", "half_intensity_angle_deg",
             "peak_nm_0deg", "peak_nm_30deg", "peak_nm_60deg", "peak_shift_0_60_nm", "fwhm_nm_0deg"],
    "angular": ["run_id", "angle_deg", "intensity_per_sr", "intensity_norm", "lambertian_norm"],
    "spectra": ["run_id", "angle_deg", "wavelength_nm", "intensity_norm_to_forward_peak"],
    "app_log": ["logged_at", "f_h", "n_ETL", "k_ETL", "n_EML", "k_EML", "n_HTL", "k_HTL",
                "n_HIL", "k_HIL", "eta_out_air", "lambertian_factor", "I60_over_I0",
                "peak_shift_0_60_nm"],
    "prompt_log": ["run_id", "logged_at", "prompt", "script", "status", "figures", "output_folder"],
}
README = [
    ("Sensitivity analysis workbook (option 3: python main.py --mode sensitivity)", True),
    ("", False),
    ("Sheets", True),
    ("runs        one row per saved calculation: inputs (n, k of each layer, f_h) and summary metrics", False),
    ("angular     intensity in air against angle (Archer Fig. 6b) per run_id", False),
    ("spectra     spectra at fixed angles (Archer Fig. 5e/5f) per run_id", False),
    ("sensitivity change of each metric per +0.1 in n, per layer (from the OAT batch)", False),
    ("app_log     every state computed in the interactive app (metrics only; Save snapshot adds full curves)", False),
    ("prompt_log  every script run from the prompt app", False),
    ("PRM-* sheets  tables saved by prompt-generated scripts", False),
    ("", False),
    ("run_id", True),
    ("BASE = calibrated thesis Fig. 1.14 stack; OAT-<ROLE>-n<value> = one-at-a-time sweep;", False),
    ("APP-<date-time> = app snapshot; PRM-<date-time>-<slug> = prompt run.", False),
    ("", False),
    ("Layers (roles)", True),
    ("ETL = ZnMgO/ZnO, EML = QD (emitter, k = 0), HTL = TFB, HIL = PEDOT:PSS", False),
    ("", False),
    ("Units and definitions", True),
    ("intensity_per_sr: power in air per steradian per generated photon (spectrum-weighted)", False),
    ("intensity_norm: divided by the value at 0 deg; lambertian_norm = cos(angle)", False),
    ("eta_out_air: fraction of generated photons reaching air (glass-air interface included)", False),
    ("lambertian_factor = eta_out / (pi * I(0)): true EQE / EQE estimated assuming Lambertian emission", False),
    ("I60_over_I0: intensity at 60 deg relative to 0 deg (Lambertian: 0.5)", False),
    ("half_intensity_angle_deg: angle where the intensity falls to half of I(0) (Lambertian: 60)", False),
    ("Assumed emitter spectrum and other settings: see column note / the README.md in this folder", False),
]
HEADER_FILL = PatternFill("solid", fgColor="E3F0FB")


@contextmanager
def _locked():
    """Exclusive lock: the batch, the app and the prompt app may write at once."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    with open(FOLDER / ".workbook.lock", "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _style_header(ws):
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"
    for i, cell in enumerate(ws[1], 1):
        ws.column_dimensions[get_column_letter(i)].width = max(11, min(40, len(str(cell.value)) + 2))


def _open():
    if PATH.exists():
        return load_workbook(PATH)
    wb = Workbook()
    ws = wb.active
    ws.title = "README"
    for text, bold in README:
        ws.append([text])
        ws.cell(ws.max_row, 1).font = Font(bold=bold, size=12 if bold else 11)
    ws.column_dimensions["A"].width = 110
    for name, header in HEADERS.items():
        wb.create_sheet(name).append(header)
        _style_header(wb[name])
    return wb


def _sheet(wb, name, header):
    if name not in wb.sheetnames:
        wb.create_sheet(name).append(header)
        _style_header(wb[name])
    return wb[name]


def _drop(ws, run_id):
    """Remove the rows of run_id (column A) by rewriting the sheet body."""
    rows = [r for r in ws.iter_rows(min_row=2, values_only=True) if r and r[0] != run_id]
    if ws.max_row > 1:
        ws.delete_rows(2, ws.max_row - 1)
    for r in rows:
        ws.append(list(r))


def _save(wb):
    tmp = PATH.with_suffix(".tmp.xlsx")
    wb.save(tmp)
    os.replace(tmp, PATH)


def safe_sheet_name(name):
    name = re.sub(r"[\[\]:*?/\\]", "_", name)
    return name[:31]


def save_run(result, run_id, source, note=""):
    """A full calculation from sensitivity.compute: runs + angular + spectra rows."""
    m, idx = result["metrics"], result["indices"]
    with _locked():
        wb = _open()
        row = [run_id, source, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), note, result["f_h"]]
        for role in ("ETL", "EML", "HTL", "HIL"):
            row += [idx[role][0], idx[role][1]]
        row += [m[k] for k in HEADERS["runs"][13:]]
        for name in ("runs", "angular", "spectra"):
            _drop(wb[name], run_id)
        wb["runs"].append(row)
        ws = wb["angular"]
        for t, I, In, L in zip(result["theta"], result["angular"], result["angular_norm"],
                               result["lambertian"]):
            ws.append([run_id, float(t), float(I), float(In), float(L)])
        ws = wb["spectra"]
        for angle, curve in result["spectra"].items():
            for w, v in zip(result["wavelengths"], curve):
                ws.append([run_id, float(angle), float(w), float(v)])
        _save(wb)
    return PATH


def log_app_state(result):
    m, idx = result["metrics"], result["indices"]
    row = [datetime.now().strftime("%Y-%m-%d %H:%M:%S"), result["f_h"]]
    for role in ("ETL", "EML", "HTL", "HIL"):
        row += [idx[role][0], idx[role][1]]
    row += [m["eta_out_air"], m["lambertian_factor"], m["I60_over_I0"], m["peak_shift_0_60_nm"]]
    with _locked():
        wb = _open()
        wb["app_log"].append(row)
        _save(wb)


def log_prompt(run_id, prompt, script, status, figures, folder):
    with _locked():
        wb = _open()
        ws = _sheet(wb, "prompt_log", HEADERS["prompt_log"])
        _drop(ws, run_id)
        ws.append([run_id, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), prompt, str(script),
                   status, ", ".join(figures), str(folder)])
        _save(wb)


def save_table(sheet, header, rows, run_id=None):
    """Any table (used by prompt-generated scripts). With run_id, the first column
    is run_id and earlier rows of that run_id are replaced."""
    sheet = safe_sheet_name(sheet)
    if run_id is not None:
        header = ["run_id", *header]
        rows = [[run_id, *r] for r in rows]
    with _locked():
        wb = _open()
        ws = _sheet(wb, sheet, list(header))
        if run_id is not None:
            _drop(ws, run_id)
        for r in rows:
            ws.append([float(v) if hasattr(v, "dtype") else v for v in r])
        _save(wb)
    return PATH


def replace_sheet(sheet, header, rows):
    """Overwrite a whole sheet (used for the sensitivity summary)."""
    sheet = safe_sheet_name(sheet)
    with _locked():
        wb = _open()
        if sheet in wb.sheetnames:
            del wb[sheet]
        ws = wb.create_sheet(sheet)
        ws.append(list(header))
        _style_header(ws)
        for r in rows:
            ws.append(list(r))
        _save(wb)
