# -*- coding: utf-8 -*-
"""
reisource_scan2bim — Safe Batch Revit (.rvt) Ground-Truth Ingestion Runner
Safely extracts ground-truth architectural, structural, MEP, and linked point-cloud
metadata from Autodesk Revit (.rvt) files in ACCDocs / OneDrive without EVER modifying
or locking the original cloud files:
1. Hydrates & copies each `.rvt` to a local temporary staging directory
2. Immediately dehydrates the source cloud `.rvt` (`attrib +U -P`) so 0 MB stays cached
3. Packs models into size-aware chunks (<= chunk_size models and <= max_chunk_mb MB)
   and runs `pyrevit run scripts/extract_rvt_gt_pyrevit.py --models=... --revit=<year> --purge`
4. Deletes the temporary `.rvt` staging copies immediately after each chunk
5. Optionally merges newly extracted `*_rvt_gt.json` files incrementally into
   `data/learned_priors_corpus.json` after every chunk
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.process_scan_bundle import _ensure_file_hydrated, free_cloud_cache

EXTRACT_SCRIPT = os.path.join(REPO_ROOT, "scripts", "extract_rvt_gt_pyrevit.py")
DEFAULT_ACCDOCS_ROOT = r"C:\Users\ChristopherAllen\DC\ACCDocs\ReiSource"

SKIP_DIR_TOKENS = ("backup", "_archive", "archive", "temp", "old")
SKIP_FILE_TOKENS = ("(old)", "content library", "_sheets", "sheets_", "detached_backup", "recovery")
# Verified byte-exact sizes of unpopulated ReiSource blank Revit starter templates (0 elements, 1 level)
BLANK_TEMPLATE_SIZES = {37769216, 37785600, 37814272, 37826560}


def _safe_slug(name):
    out = []
    for ch in str(name).lower():
        out.append(ch if ch.isalnum() else "_")
    slug = "".join(out)
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug.strip("_") or "revit_model"


def discover_accdocs_rvts(acc_root=DEFAULT_ACCDOCS_ROOT, projects_filter=None, max_per_project=100, sort_by_size=True):
    """Discovers clean, non-backup `.rvt` models inside `02_OUTPUT VDC` / `03_OUTPUT VDC` of ACCDocs projects."""
    found = []
    if not os.path.isdir(acc_root):
        return found
    proj_dirs = sorted(
        d for d in os.listdir(acc_root)
        if os.path.isdir(os.path.join(acc_root, d))
    )
    for proj in proj_dirs:
        if projects_filter and not any(f.lower() in proj.lower() for f in projects_filter):
            continue
        p_full = os.path.join(acc_root, proj)
        pf = os.path.join(p_full, "Project Files")
        search_root = pf if os.path.isdir(pf) else p_full
        vdc_dirs = [
            os.path.join(search_root, d)
            for d in os.listdir(search_root)
            if os.path.isdir(os.path.join(search_root, d)) and "output" in d.lower() and "vdc" in d.lower()
        ]
        if not vdc_dirs:
            continue
        proj_rvts = []
        for vd in vdc_dirs:
            for curr, dirnames, filenames in os.walk(vd):
                dirnames[:] = [
                    d for d in dirnames
                    if not any(k in d.lower() for k in SKIP_DIR_TOKENS)
                ]
                for fn in filenames:
                    low = fn.lower()
                    if not low.endswith(".rvt"):
                        continue
                    if any(k in low for k in SKIP_FILE_TOKENS):
                        continue
                    # Skip Revit incremental backup files like model.0001.rvt
                    stem = os.path.splitext(fn)[0]
                    parts = stem.rsplit(".", 1)
                    if len(parts) == 2 and parts[1].isdigit() and len(parts[1]) == 4:
                        continue
                    proj_rvts.append(os.path.join(curr, fn))

        # Deduplicate `_detached.rvt` when the non-detached central exists in the same project
        base_stems = {os.path.splitext(os.path.basename(p))[0].lower() for p in proj_rvts}
        deduped = []
        for p in sorted(proj_rvts):
            stem = os.path.splitext(os.path.basename(p))[0].lower()
            if stem.endswith("_detached") and stem[:-9] in base_stems:
                continue
            deduped.append(p)

        for rvt in deduped[:max_per_project]:
            try:
                sz_bytes = os.path.getsize(rvt)
                if sz_bytes in BLANK_TEMPLATE_SIZES:
                    continue
                sz_mb = round(sz_bytes / (1024.0 * 1024.0), 2)
            except Exception:
                sz_mb = 0.0
            found.append({"project": proj, "rvt": rvt, "size_mb": sz_mb})

    # Assign unique slugs (disambiguate collisions with parent folder name)
    seen_slugs = {}
    for entry in found:
        src = entry["rvt"]
        proj = entry["project"]
        base_stem = os.path.splitext(os.path.basename(src))[0]
        slug = _safe_slug(f"{proj}_{base_stem}" if proj and proj.lower() not in base_stem.lower() else base_stem)
        if slug in seen_slugs:
            parent_slug = _safe_slug(os.path.basename(os.path.dirname(src)))
            slug = _safe_slug(f"{slug}_{parent_slug}")
        idx = 2
        orig_slug = slug
        while slug in seen_slugs:
            slug = f"{orig_slug}_{idx}"
            idx += 1
        seen_slugs[slug] = src
        entry["slug"] = slug

    if sort_by_size:
        found.sort(key=lambda e: (e.get("size_mb", 0.0), e["slug"]))
    return found


def discover_local_rvts(local_root, projects_filter=None, dedup_revisions=True, sort_by_size=True):
    """
    Discovers clean, non-template, non-backup `.rvt` models from a general local project archive
    (e.g. `D:\\PROJECTS` organized as `<Year>\\<Project>\\...`).
    - Skips `Project1.rvt` / `Project2.rvt` empty starter files, `.0001.rvt` incremental backups,
      `backup`/`archive`/`template`/`families`/`library` folders, and <1MB stubs.
    - When `dedup_revisions=True`, collapses dated revisions of the same project+discipline role
      (keeping FINAL / largest / newest) so statistical priors are not biased by revision copies.
    """
    found = []
    if not os.path.isdir(local_root):
        return found

    skip_dir_re = re.compile(
        r"(^|[\s_\-\.])(backups?|archives?|temp|old|templates?|families|family|library)($|[\s_\-\.])",
        re.I,
    )
    proj_num_re = re.compile(r"^project\s*\d*(\s*\(\d+\))?$", re.I)
    backup_re = re.compile(r"\.\d{4}$")
    skip_file_re = re.compile(
        r"(\(old\)|content\s*library|_sheets|sheets_|detached_backup|recovery|template|centralcache|copy of )",
        re.I,
    )

    by_proj = {}
    for curr, dirnames, filenames in os.walk(local_root):
        dirnames[:] = [d for d in dirnames if not skip_dir_re.search(d)]
        rel_parts = os.path.relpath(curr, local_root).split(os.sep)
        proj_key = os.sep.join(rel_parts[:2]) if len(rel_parts) >= 2 else rel_parts[0]
        if projects_filter and not any(f.lower() in proj_key.lower() for f in projects_filter):
            continue
        for fn in filenames:
            if not fn.lower().endswith(".rvt"):
                continue
            stem = os.path.splitext(fn)[0]
            if backup_re.search(stem) or proj_num_re.match(stem.strip()) or skip_file_re.search(fn):
                continue
            fp = os.path.join(curr, fn)
            try:
                sz_bytes = os.path.getsize(fp)
                mt = os.path.getmtime(fp)
            except Exception:
                continue
            if sz_bytes < 1_000_000 or sz_bytes in BLANK_TEMPLATE_SIZES:
                continue
            by_proj.setdefault(proj_key, []).append((mt, sz_bytes / (1024.0 * 1024.0), fp))

    seen_slugs = {}
    for pk, items in sorted(by_proj.items()):
        proj_leaf = pk.split(os.sep)[-1]
        if dedup_revisions:
            groups = {}
            for mt, sz_mb, fp in items:
                low = os.path.splitext(os.path.basename(fp))[0].lower()
                if any(k in low for k in ("mep", "mech", "mechenical", "plumb", "hvac")):
                    role = "mep"
                elif any(k in low for k in ("str", "struct", "framing")):
                    role = "str"
                elif "adu" in low:
                    role = "adu"
                else:
                    role = "arch"
                is_final = 1 if "final" in low else 0
                score = (is_final, round(sz_mb, 1), mt)
                if role not in groups or score > groups[role][0]:
                    groups[role] = (score, sz_mb, fp)
            chosen = [(sz_mb, fp) for _, sz_mb, fp in groups.values()]
        else:
            chosen = [(sz_mb, fp) for _, sz_mb, fp in items]

        for sz_mb, fp in chosen:
            base_stem = os.path.splitext(os.path.basename(fp))[0]
            slug = _safe_slug(f"dproj_{proj_leaf}_{base_stem}" if proj_leaf.lower() not in base_stem.lower() else f"dproj_{base_stem}")
            idx = 2
            orig_slug = slug
            while slug in seen_slugs:
                slug = f"{orig_slug}_{idx}"
                idx += 1
            seen_slugs[slug] = fp
            found.append({"project": proj_leaf, "rvt": fp, "size_mb": round(sz_mb, 2), "slug": slug})

    if sort_by_size:
        found.sort(key=lambda e: (e.get("size_mb", 0.0), e["slug"]))
    return found


def _pack_chunks(entries, max_count=6, max_chunk_mb=1600.0):
    """Packs pending entries into size-aware chunks so huge >1GB models run solo."""
    chunks = []
    cur, cur_mb = [], 0.0
    for e in entries:
        sz = float(e.get("size_mb", 0.0))
        if cur and (len(cur) >= max_count or (cur_mb + sz > max_chunk_mb)):
            chunks.append(cur)
            cur, cur_mb = [], 0.0
        cur.append(e)
        cur_mb += sz
    if cur:
        chunks.append(cur)
    return chunks


def _kill_proc_tree(pid=None):
    """Terminates ONLY this spawned pyrevit/Revit process tree (never kills user's interactive Revit)."""
    if pid is not None:
        try:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, timeout=15)
        except Exception:
            pass


def _latest_temp_journal_mtime():
    """Returns the most recent mtime of any pyRevit temp Revit journal file, or 0.0."""
    tmp_root = tempfile.gettempdir()
    best = 0.0
    try:
        for name in os.listdir(tmp_root):
            # pyrevit run creates UUID folders in %TEMP% containing journal.0001.txt
            if len(name) == 36 and name.count("-") == 4:
                jp = os.path.join(tmp_root, name, "journal.0001.txt")
                if os.path.isfile(jp):
                    mt = os.path.getmtime(jp)
                    if mt > best:
                        best = mt
    except Exception:
        pass
    return best


def _run_pyrevit_with_watchdog(cmd, env, active_staged, out_dir, log_file, overall_timeout=1800, stall_timeout=240, max_model_timeout=720):
    """
    Runs `pyrevit run` with stdout/stderr redirected to a file (preventing Windows grandchild
    pipe deadlocks) and actively watches BOTH per-model `*_status.txt` completion AND Revit
    temp journal activity (so slow Revit 2019->2027 model upgrades are NOT falsely killed!).
    Sleep-wake aware: wall-clock jumps (>60s per 3s tick) do not falsely trigger timeouts.
    Returns `(returncode, elapsed_sec, timed_out_reason, log_text)`.
    """
    t0 = time.time()
    prev_tick = t0
    last_model_t = t0
    last_activity_t = t0
    baseline_j_mt = _latest_temp_journal_mtime()
    done_slugs = {
        e["slug"] for e, _ in active_staged
        if os.path.isfile(os.path.join(out_dir, f"{e['slug']}_status.txt"))
    }
    timed_out_reason = None

    with open(log_file, "w", encoding="utf-8", errors="replace") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        try:
            while True:
                rc = proc.poll()
                now = time.time()
                # Ignore system sleep gaps (>60s elapsed in a single 3s poll tick)
                if (now - prev_tick) > 60.0:
                    gap = now - prev_tick
                    t0 += gap
                    last_model_t += gap
                    last_activity_t += gap
                prev_tick = now

                cur_done = {
                    e["slug"] for e, _ in active_staged
                    if os.path.isfile(os.path.join(out_dir, f"{e['slug']}_status.txt"))
                }
                if len(cur_done) > len(done_slugs):
                    done_slugs = cur_done
                    last_model_t = now
                    last_activity_t = now
                else:
                    # If Revit's temp journal is actively being written (e.g. ADocumentUpgrade), it is NOT hung!
                    j_mt = _latest_temp_journal_mtime()
                    if j_mt > baseline_j_mt and (now - j_mt) < 90.0:
                        last_activity_t = max(last_activity_t, j_mt)

                if rc is not None:
                    break
                if (now - last_activity_t) > stall_timeout:
                    timed_out_reason = f"STALL_{int(stall_timeout)}s"
                    _kill_proc_tree(proc.pid)
                    time.sleep(3.0)
                    rc = proc.poll()
                    break
                if (now - last_model_t) > max_model_timeout:
                    timed_out_reason = f"MODEL_CAP_{int(max_model_timeout)}s"
                    _kill_proc_tree(proc.pid)
                    time.sleep(3.0)
                    rc = proc.poll()
                    break
                if (now - t0) > overall_timeout:
                    timed_out_reason = f"TIMEOUT_{int(overall_timeout)}s"
                    _kill_proc_tree(proc.pid)
                    time.sleep(3.0)
                    rc = proc.poll()
                    break
                time.sleep(3.0)
        finally:
            if proc.poll() is None:
                _kill_proc_tree(proc.pid)

    log_text = ""
    try:
        with open(log_file, "r", encoding="utf-8", errors="replace") as rf:
            log_text = rf.read()
    except Exception:
        pass
    return (rc if rc is not None else -1), (time.time() - t0), timed_out_reason, log_text


OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
ZIP_MAGIC = b"PK\x03\x04"


def _unwrap_if_zip_rvt(staged_path, orig_basename):
    """
    Validates that `staged_path` is a real OLE2 Revit structured-storage file.
    If it is an Autodesk ACC Cloud-Published ZIP container (`PK\\x03\\x04` wrapping
    the host `.rvt` + linked `.rvt`s), automatically extracts the host `.rvt` in-place.
    Returns `(ok: bool, note: str)`.
    """
    with open(staged_path, "rb") as f:
        hdr = f.read(8)
    if hdr == OLE2_MAGIC:
        return True, "OLE2"
    if hdr[:4] == ZIP_MAGIC:
        tmp_unwrapped = staged_path + ".unwrapped.rvt"
        try:
            with zipfile.ZipFile(staged_path, "r") as zf:
                rvt_infos = [i for i in zf.infolist() if i.filename.lower().endswith(".rvt") and not i.is_dir()]
                if not rvt_infos:
                    return False, "ZIP_NO_INNER_RVT"
                # Prefer exact basename match, else largest inner .rvt
                exact = [i for i in rvt_infos if os.path.basename(i.filename).lower() == orig_basename.lower()]
                chosen = exact[0] if exact else max(rvt_infos, key=lambda i: i.file_size)
                with zf.open(chosen, "r") as zi, open(tmp_unwrapped, "wb") as fo:
                    shutil.copyfileobj(zi, fo, length=4 * 1024 * 1024)
            with open(tmp_unwrapped, "rb") as f2:
                if f2.read(8) != OLE2_MAGIC:
                    os.remove(tmp_unwrapped)
                    return False, "ZIP_INNER_NOT_OLE2"
            os.replace(tmp_unwrapped, staged_path)
            return True, f"UNWRAPPED_ZIP({os.path.basename(chosen.filename)}, {chosen.file_size / 1048576:.1f}MB)"
        except Exception as exc:
            if os.path.isfile(tmp_unwrapped):
                try:
                    os.remove(tmp_unwrapped)
                except Exception:
                    pass
            return False, f"ZIP_UNWRAP_ERR({exc})"
    return False, f"NOT_OLE2({hdr[:4]!r})"


def _stage_copy_with_timeout(src, dst, timeout_sec=240):
    """Single-pass buffered copy in an isolated child process with a hard, pipe-free timeout.
    Uses a temp error file (no pipes) + full process-tree kill so `uv` venv shims or stalled
    cloud downloads can NEVER deadlock. Also sleep-wake aware.
    """
    py_exe = getattr(sys, "_base_executable", None) or sys.executable
    err_file = dst + ".copyerr.txt"
    code = (
        "import sys\n"
        "src, dst = sys.argv[1], sys.argv[2]\n"
        "with open(src, 'rb') as fi, open(dst, 'wb') as fo:\n"
        "    while True:\n"
        "        buf = fi.read(4 * 1024 * 1024)\n"
        "        if not buf:\n"
        "            break\n"
        "        fo.write(buf)\n"
    )
    t0 = time.time()
    prev_tick = t0
    with open(err_file, "w", encoding="utf-8", errors="replace") as ef:
        proc = subprocess.Popen(
            [py_exe, "-c", code, src, dst],
            stdout=subprocess.DEVNULL,
            stderr=ef,
        )
        try:
            while True:
                rc = proc.poll()
                now = time.time()
                if (now - prev_tick) > 60.0:
                    t0 += (now - prev_tick)
                prev_tick = now
                if rc is not None:
                    if rc != 0:
                        ef.flush()
                        err_msg = ""
                        try:
                            with open(err_file, "r", encoding="utf-8", errors="replace") as rf:
                                lines = [l.strip() for l in rf.read().splitlines() if l.strip()]
                                err_msg = lines[-1] if lines else ""
                        except Exception:
                            pass
                        raise RuntimeError(f"copy exit={rc}" + (f" ({err_msg})" if err_msg else ""))
                    return
                if (now - t0) > timeout_sec:
                    try:
                        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=10)
                    except Exception:
                        pass
                    raise subprocess.TimeoutExpired(cmd="stage_copy", timeout=timeout_sec)
                time.sleep(2.0)
        finally:
            if proc.poll() is None:
                try:
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=10)
                except Exception:
                    pass
            try:
                if os.path.isfile(err_file):
                    os.remove(err_file)
            except Exception:
                pass


def run_rvt_batch(
    rvt_entries,
    out_dir,
    revit_year="2027",
    chunk_size=6,
    max_chunk_mb=1600.0,
    timeout_sec=900,
    free_source_space=True,
    merge_priors=False,
    priors_out=None,
    retry_errors=False,
):
    """
    Stages copies of `rvt_entries` in size-aware chunks in %TEMP%, runs pyRevit
    extraction per chunk, deletes temp copies, optionally merges into learned priors
    after each chunk, and returns list of extracted JSON paths.
    """
    os.makedirs(out_dir, exist_ok=True)
    extracted_jsons = []
    pending = []
    skipped_errors = []

    for entry in rvt_entries:
        src = entry["rvt"]
        proj = entry.get("project", "")
        slug = entry.get("slug") or _safe_slug(
            f"{proj}_{os.path.splitext(os.path.basename(src))[0]}"
            if proj and proj.lower() not in os.path.basename(src).lower()
            else os.path.splitext(os.path.basename(src))[0]
        )
        entry["slug"] = slug
        expected_json = os.path.join(out_dir, f"{slug}_rvt_gt.json")
        status_path = os.path.join(out_dir, f"{slug}_status.txt")
        if os.path.isfile(expected_json):
            extracted_jsons.append(expected_json)
            continue
        if (not retry_errors) and os.path.isfile(status_path):
            skipped_errors.append(slug)
            continue
        pending.append(entry)

    print(
        f"Queue: {len(pending)} pending | {len(extracted_jsons)} already extracted | {len(skipped_errors)} prior errors skipped",
        flush=True,
    )

    chunks = _pack_chunks(pending, max_count=chunk_size, max_chunk_mb=max_chunk_mb)
    t_all = time.time()
    summary = {
        "total_discovered": len(rvt_entries),
        "already_cached": len(extracted_jsons),
        "chunks_total": len(chunks),
        "chunks_done": 0,
        "ok_new": 0,
        "errors": 0,
        "timeouts": 0,
        "failed_models": [],
    }

    consec_stage_errs = 0
    for ci, chunk in enumerate(chunks, 1):
        if consec_stage_errs >= 4:
            print(
                f"\n[CIRCUIT_BREAKER] {consec_stage_errs} consecutive cloud staging failures "
                "(ACCDocs Desktop Connector offline/throttled). Stopping cleanly without marking remaining files failed.",
                flush=True,
            )
            break
        chunk_mb = sum(float(e.get("size_mb", 0.0)) for e in chunk)
        stage_dir = tempfile.mkdtemp(prefix="s2b_rvt_stage_")
        staged_entries = []
        chunk_new_jsons = []
        try:
            print(
                f"\n=== Chunk {ci}/{len(chunks)} ({len(chunk)} models, {chunk_mb:.1f} MB) ===",
                flush=True,
            )
            for entry in chunk:
                if consec_stage_errs >= 4:
                    break
                src = entry["rvt"]
                slug = entry["slug"]
                if not os.path.isfile(src):
                    print(f"  [Skip] Missing: {src}", flush=True)
                    continue
                dst = os.path.join(stage_dir, f"{slug}.rvt")
                sz_mb = float(entry.get("size_mb", 0.0))
                stage_to = max(240, int(sz_mb * 1.2) + 120)
                print(f"  Staging ({sz_mb:.1f} MB, timeout={stage_to}s): {os.path.basename(src)} -> {slug}.rvt", flush=True)
                try:
                    try:
                        _stage_copy_with_timeout(src, dst, timeout_sec=stage_to)
                    except RuntimeError:
                        # Retry once after 10s in case Desktop Connector had a transient blip
                        time.sleep(10.0)
                        _stage_copy_with_timeout(src, dst, timeout_sec=stage_to)
                    ok_rvt, rvt_note = _unwrap_if_zip_rvt(dst, os.path.basename(src))
                    if not ok_rvt:
                        print(f"  [Skip] Invalid/non-OLE2 RVT {os.path.basename(src)}: {rvt_note}", flush=True)
                        try:
                            os.remove(dst)
                        except Exception:
                            pass
                        summary["errors"] += 1
                        summary["failed_models"].append({"slug": slug, "error": rvt_note})
                        with open(os.path.join(out_dir, f"{slug}_status.txt"), "w", encoding="utf-8") as sf:
                            sf.write(f"{rvt_note}\n")
                        continue
                    if rvt_note != "OLE2":
                        print(f"    -> {rvt_note}", flush=True)
                    staged_entries.append((entry, dst))
                    consec_stage_errs = 0
                except subprocess.TimeoutExpired:
                    print(f"  [HYDRATE_TIMEOUT] Stalled downloading {os.path.basename(src)} after {stage_to}s; skipping.", flush=True)
                    if os.path.isfile(dst):
                        try:
                            os.remove(dst)
                        except Exception:
                            pass
                    summary["errors"] += 1
                    summary["timeouts"] += 1
                    consec_stage_errs += 1
                    summary["failed_models"].append({"slug": slug, "error": f"HYDRATE_TIMEOUT_{stage_to}s"})
                    with open(os.path.join(out_dir, f"{slug}_status.txt"), "w", encoding="utf-8") as sf:
                        sf.write(f"HYDRATE_TIMEOUT_{stage_to}s\n")
                except Exception as exc:
                    print(f"  [Warn] Could not stage {os.path.basename(src)}: {exc}", flush=True)
                    summary["errors"] += 1
                    consec_stage_errs += 1
                    summary["failed_models"].append({"slug": slug, "error": f"stage: {exc}"})
                    with open(os.path.join(out_dir, f"{slug}_status.txt"), "w", encoding="utf-8") as sf:
                        sf.write(f"STAGE_ERROR: {exc}\n")
                finally:
                    if free_source_space:
                        free_cloud_cache(src)

            if staged_entries:
                env = os.environ.copy()
                env["S2B_OUT_DIR"] = os.path.abspath(out_dir)
                active_staged = list(staged_entries)
                timed_out = False
                for _attempt in range(len(staged_entries) + 2):
                    # Drop any models that already completed in a prior attempt of this chunk
                    active_staged = [
                        (e, p) for (e, p) in active_staged
                        if not os.path.isfile(os.path.join(out_dir, f"{e['slug']}_status.txt"))
                    ]
                    if not active_staged:
                        break
                    list_file = os.path.join(stage_dir, "models.txt")
                    log_file = os.path.join(stage_dir, f"pyrevit_attempt_{_attempt}.log")
                    with open(list_file, "w", encoding="ascii", errors="ignore") as f:
                        for _e, sp in active_staged:
                            f.write(sp + "\n")
                    cmd = [
                        "pyrevit", "run",
                        EXTRACT_SCRIPT,
                        f"--models={list_file}",
                        f"--revit={revit_year}",
                        "--purge",
                    ]
                    max_m_mb = max(float(e.get("size_mb", 0.0)) for e, _ in active_staged)
                    stall_to = 210
                    model_cap = max(720, int(max_m_mb * 0.75) + 420)
                    overall_to = max(timeout_sec, len(active_staged) * 360)
                    print(
                        f"  Launching Revit {revit_year} ({len(active_staged)} staged models, idle_stall={stall_to}s, model_cap={model_cap}s, max={overall_to}s)...",
                        flush=True,
                    )
                    rc, dt, to_reason, combined = _run_pyrevit_with_watchdog(
                        cmd,
                        env=env,
                        active_staged=active_staged,
                        out_dir=out_dir,
                        log_file=log_file,
                        overall_timeout=overall_to,
                        stall_timeout=stall_to,
                        max_model_timeout=model_cap,
                    )
                    if to_reason:
                        timed_out = True
                        summary["timeouts"] += 1
                        # Identify the EXACT first model that did not finish and quarantine ONLY it
                        unfinished = [
                            (e, p) for (e, p) in active_staged
                            if not os.path.isfile(os.path.join(out_dir, f"{e['slug']}_status.txt"))
                        ]
                        if unfinished:
                            stalled_ent, _ = unfinished[0]
                            print(
                                f"  [REVIT_{to_reason}] Stalled on {stalled_ent['slug']} after {dt:.1f}s; quarantined, continuing chunk.",
                                flush=True,
                            )
                            with open(os.path.join(out_dir, f"{stalled_ent['slug']}_status.txt"), "w", encoding="utf-8") as sf:
                                sf.write(f"REVIT_{to_reason}\n")
                            time.sleep(5.0)
                            continue
                        break

                    print(f"  Revit finished in {dt:.1f}s (exit={rc})", flush=True)
                    if rc != 0:
                        err_tail = combined.strip().splitlines()[-4:]
                        if err_tail:
                            print("    [pyrevit msg] " + " | ".join(err_tail), flush=True)
                        # If pyrevit rejects a single corrupt/unreadable RVT header, quarantine ONLY that model and continue chunk
                        bad_match = None
                        for ent, sp in active_staged:
                            if os.path.basename(sp).lower() in combined.lower():
                                bad_match = (ent, sp)
                                break
                        if bad_match is not None and dt < 25.0:
                            bad_ent, _ = bad_match
                            print(f"    Quarantining unreadable RVT header: {bad_ent['slug']} (continuing chunk)", flush=True)
                            with open(os.path.join(out_dir, f"{bad_ent['slug']}_status.txt"), "w", encoding="utf-8") as sf:
                                sf.write("INVALID_RVT_HEADER\n")
                            continue
                        if dt < 15.0 and _attempt == 0:
                            print("    Transient quick exit detected; cooling down 12s and retrying once...", flush=True)
                            time.sleep(12.0)
                            continue
                    break

                # Give Revit a brief cooldown so pyrevit journal/temp locks clear cleanly before next chunk
                time.sleep(5.0)

                for entry, sp in staged_entries:
                    slug = entry["slug"]
                    jp = os.path.join(out_dir, f"{slug}_rvt_gt.json")
                    st_p = os.path.join(out_dir, f"{slug}_status.txt")
                    if os.path.isfile(jp):
                        extracted_jsons.append(jp)
                        chunk_new_jsons.append(jp)
                        summary["ok_new"] += 1
                        if os.path.isfile(st_p):
                            with open(st_p, "r", encoding="utf-8") as sf:
                                print(f"    [OK] {slug}: {sf.read().strip()}", flush=True)
                    elif os.path.isfile(st_p):
                        summary["errors"] += 1
                        with open(st_p, "r", encoding="utf-8") as sf:
                            first_line = (sf.read().splitlines() or ["ERROR"])[0]
                        print(f"    [ERR] {slug}: {first_line}", flush=True)
                        summary["failed_models"].append({"slug": slug, "error": first_line})
                    else:
                        tag = "TIMEOUT" if timed_out else "NO_OUTPUT"
                        summary["errors"] += 1
                        print(f"    [{tag}] {slug}: no output written", flush=True)
                        summary["failed_models"].append({"slug": slug, "error": tag})
                        with open(st_p, "w", encoding="utf-8") as sf:
                            sf.write(f"{tag}\n")
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)
            print(f"  Cleaned temporary staging folder: {stage_dir}", flush=True)

        summary["chunks_done"] = ci
        if merge_priors and chunk_new_jsons:
            try:
                from scripts.ingest_ifc_priors import DEFAULT_OUT, ingest_ifc_corpus
                ingest_ifc_corpus(
                    [],
                    out_json=priors_out or DEFAULT_OUT,
                    free_space=False,
                    rvt_json_paths=chunk_new_jsons,
                    merge_existing=True,
                )
            except Exception as exc:
                print(f"  [Warn] Incremental prior merge failed on chunk {ci}: {exc}", flush=True)

        summary["elapsed_min"] = round((time.time() - t_all) / 60.0, 2)
        summary["total_extracted_jsons"] = len(set(extracted_jsons))
        with open(os.path.join(out_dir, "batch_progress.json"), "w", encoding="utf-8") as pf:
            json.dump(summary, pf, indent=2)

    return sorted(set(extracted_jsons))


def main():
    parser = argparse.ArgumentParser(description="Safe batch Revit (.rvt) ground-truth extractor.")
    parser.add_argument("--acc-root", default=DEFAULT_ACCDOCS_ROOT, help="ACCDocs ReiSource root")
    parser.add_argument("--local-root", help="General local projects root (e.g. D:\\PROJECTS); overrides --acc-root")
    parser.add_argument("--no-dedup-revisions", action="store_true", help="Do not collapse dated revisions when using --local-root")
    parser.add_argument("--projects", nargs="*", help="Filter project folder names (substring match)")
    parser.add_argument("--out-dir", required=True, help="Directory for extracted *_rvt_gt.json files")
    parser.add_argument("--revit", default="2027", help="Revit version year (e.g. 2025, 2026, 2027)")
    parser.add_argument("--chunk-size", type=int, default=6, help="Max models per Revit session")
    parser.add_argument("--max-chunk-mb", type=float, default=1600.0, help="Max total MB per Revit session")
    parser.add_argument("--timeout-sec", type=int, default=900, help="Per-chunk Revit timeout in seconds")
    parser.add_argument("--max-per-project", type=int, default=100, help="Max RVT models per project")
    parser.add_argument("--merge-priors", action="store_true", help="Incrementally merge new RVT JSONs into learned_priors_corpus.json after each chunk")
    parser.add_argument("--priors-out", help="Optional custom output path for learned_priors_corpus.json")
    parser.add_argument("--retry-errors", action="store_true", help="Retry models that previously wrote an error status file")
    args = parser.parse_args()

    if args.local_root:
        entries = discover_local_rvts(
            local_root=args.local_root,
            projects_filter=args.projects,
            dedup_revisions=not args.no_dedup_revisions,
        )
    else:
        entries = discover_accdocs_rvts(
            acc_root=args.acc_root,
            projects_filter=args.projects,
            max_per_project=args.max_per_project,
        )
    print(f"Discovered {len(entries)} clean RVT model(s) across {len(set(e['project'] for e in entries))} project(s).")
    jsons = run_rvt_batch(
        entries,
        out_dir=args.out_dir,
        revit_year=args.revit,
        chunk_size=args.chunk_size,
        max_chunk_mb=args.max_chunk_mb,
        timeout_sec=args.timeout_sec,
        free_source_space=not bool(args.local_root),
        merge_priors=args.merge_priors,
        priors_out=args.priors_out,
        retry_errors=args.retry_errors,
    )
    print(f"\nCompleted RVT extraction: {len(jsons)} JSON(s) in {args.out_dir}")


if __name__ == "__main__":
    main()
