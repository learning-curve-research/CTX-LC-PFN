"""Pack the per-run LOC result files into one file per family.

Every LOC run -- one (seed, failure penalty) pair of one surrogate and decision rule -- writes

    <result_dir>/runs/<run>.csv [+ <run>.npz]     run = lcdb11_<set>_<base>_seed<S>_pen<P>[_<surrogate>]

where <set> is the curve set (raw); the bootstrap baselines, when split over curve shards,
first write <result_dir>/shards/<run>.shard{K:02d}of{N:02d}.csv. This script folds them into the
family files that analysis/loc_lcdb11.ipynb reads,

    <result_dir>/lcdb11_<set>_<family>.csv        family = <base>[_<surrogate>]
    <result_dir>/lcdb11_<set>_<family>.npz        (PFN families only)

e.g. every lcdb11_raw_real_lc_pfn_r_gd_seed{S}_pen{P}.csv/.npz becomes lcdb11_raw_real_lc_pfn_r_gd.csv/.npz.
  CSV  the runs' rows behind three key columns: run (the run name), run_seed (<S>) and run_penalty
       (<P>, verbatim); every other cell is copied unchanged, runs are ordered by name.
  NPZ  every array of every run, unchanged, under the key "seed<S>_pen<P>/<original key>".

A run file is deleted only after the newly written family files have been re-read and the run
rebuilt from them byte-identically (CSV) and array-identically (NPZ). `unpack` writes the per-run
files back out. A run already in its family is replaced (a re-run); the other runs are kept. A
complete shard group is first concatenated into runs/<run>.csv; incomplete groups are reported and
left alone.

    python experiments/pack_loc.py                          # pack everything pending
    python experiments/pack_loc.py --curve-set raw          # only lcdb11_raw_*
    python experiments/pack_loc.py --dry-run                # report only
    python experiments/pack_loc.py unpack --out-dir DIR [--family lcdb11_raw_real_lc_pfn_r_gd]

Exit status: 0 = everything found was packed, 1 = at least one family failed (its run files are
untouched), 2 = at least one shard group is incomplete.
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULT_DIR = PROJECT_ROOT / "save" / "evaluation" / "loc"
RUN_RE = re.compile(
    r"^(?P<prefix>lcdb11_[a-z0-9]+)_(?P<base>.+?)_seed(?P<seed>\d+)_pen(?P<pen>[0-9eE.+-]+?)"
    r"(?:_(?P<sur>[a-z0-9]+))?$"
)
SHARD_RE = re.compile(r"^(?P<stem>.+)\.shard(?P<k>\d+)of(?P<n>\d+)\.csv$")
KEY_COLUMNS = ["run", "run_seed", "run_penalty"]

csv.field_size_limit(sys.maxsize)


class PackError(Exception):
    pass


@dataclass
class Run:
    name: str
    family: str
    seed: str
    penalty: str
    csv_paths: list[Path]
    npz_paths: list[Path]

    @property
    def npz_prefix(self) -> str:
        return f"seed{self.seed}_pen{self.penalty}"


def parse_run(name: str) -> tuple[str, str, str] | None:
    """run name -> (family, seed, penalty), or None for a non-run name (e.g. a family file)."""
    m = RUN_RE.match(name)
    if m is None:
        return None
    family = f"{m['prefix']}_{m['base']}" + (f"_{m['sur']}" if m["sur"] else "")
    return family, m["seed"], m["pen"]


def csv_text(header: list[str], rows: list[list[str]]) -> str:
    # The eval scripts write with csv.DictWriter(..., lineterminator="\n") and default quoting.
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buf.getvalue()


def read_csv(path: Path) -> tuple[list[str], list[list[str]], str]:
    text = path.read_text()
    reader = csv.reader(io.StringIO(text, newline=""))
    header = next(reader, None)
    if header is None:
        raise PackError(f"{path}: empty file (no header)")
    return header, list(reader), text


def read_family_csv(path: Path, family: str | None = None) -> tuple[list[str], dict[str, list[list[str]]]]:
    """family CSV -> (run header without the key columns, {run name: rows without the key columns}).
    family defaults to the file's stem (pass it for a temporary file)."""
    family = path.stem if family is None else family
    header, rows, _text = read_csv(path)
    if header[: len(KEY_COLUMNS)] != KEY_COLUMNS:
        raise PackError(f"{path}: not a packed family file (header starts {header[:3]})")
    runs: dict[str, list[list[str]]] = {}
    for row in rows:
        name, seed, penalty = row[: len(KEY_COLUMNS)]
        if parse_run(name) != (family, seed, penalty):
            raise PackError(f"{path}: row keys ({name}, {seed}, {penalty}) do not belong to this family")
        runs.setdefault(name, []).append(row[len(KEY_COLUMNS):])
    return header[len(KEY_COLUMNS):], runs


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def same_array(a: np.ndarray, b: np.ndarray) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    # A file object keeps numpy from appending ".npz" to the temporary name.
    with path.open("wb") as f:
        np.savez_compressed(f, **arrays)


def tmp_path(path: Path) -> Path:
    # ".tmp" suffix: never matched by the *.csv / *.npz globs of the readers.
    return path.with_name(path.name + ".tmp")


def in_scope(name: str, prefix: str, families: set[str] | None) -> bool:
    parsed = parse_run(name)
    return parsed is not None and name.startswith(prefix) and (families is None or parsed[0] in families)


def merge_shards(result_dir: Path, prefix: str, families: set[str] | None, dry_run: bool, keep: bool) -> int:
    """Concatenate complete shard groups into runs/<stem>.csv; return the number of incomplete groups."""
    shard_dir = result_dir / "shards"
    if not shard_dir.is_dir():
        return 0
    groups: dict[str, dict[int, Path]] = defaultdict(dict)
    expected: dict[str, int] = {}
    for path in sorted(shard_dir.glob("*.csv")):
        m = SHARD_RE.match(path.name)
        if m is None or not in_scope(m["stem"], prefix, families):
            continue
        stem, k, n = m["stem"], int(m["k"]), int(m["n"])
        if expected.setdefault(stem, n) != n:
            raise PackError(f"{stem}: mixed shard counts {expected[stem]} vs {n}; clean {shard_dir} first")
        groups[stem][k] = path
    incomplete = 0
    for stem in sorted(groups):
        n, present = expected[stem], sorted(groups[stem])
        if present != list(range(n)):
            print(f"INCOMPLETE {stem}: {len(present)}/{n} shards, missing {sorted(set(range(n)) - set(present))}")
            incomplete += 1
            continue
        header, rows, per_shard = None, [], []
        for k in present:
            this_header, shard_rows, _text = read_csv(groups[stem][k])
            if header is None:
                header = this_header
            elif this_header != header:
                raise PackError(f"{stem}: shard {k} header differs from shard {present[0]}")
            per_shard.append(len(shard_rows))
            rows.extend(shard_rows)
        out_path = result_dir / "runs" / f"{stem}.csv"
        print(f"MERGED {out_path.name}: {len(rows)} rows from {n} shards {per_shard}")
        if dry_run:
            continue
        out_path.parent.mkdir(parents=True, exist_ok=True)
        text = csv_text(header, rows)
        out_path.write_text(text)
        if out_path.read_text() != text:
            raise PackError(f"{out_path}: read-back differs from the merged shards")
        if not keep:
            for k in present:
                groups[stem][k].unlink()
    return incomplete


def collect_runs(result_dir: Path, prefix: str, families: set[str] | None) -> dict[str, dict[str, Run]]:
    """{family: {run name: Run}} for every per-run file in <result_dir>/runs."""
    found: dict[str, Run] = {}
    for path in sorted((result_dir / "runs").glob(f"{prefix}*")):
        if path.suffix not in (".csv", ".npz") or not in_scope(path.stem, prefix, families):
            continue
        run = found.setdefault(path.stem, Run(path.stem, *parse_run(path.stem), csv_paths=[], npz_paths=[]))
        (run.csv_paths if path.suffix == ".csv" else run.npz_paths).append(path)
    by_family: dict[str, dict[str, Run]] = defaultdict(dict)
    for name, run in sorted(found.items()):
        by_family[run.family][name] = run
    return by_family


def pack_family(result_dir: Path, family: str, incoming: dict[str, Run], dry_run: bool, keep: bool) -> None:
    fam_csv, fam_npz = result_dir / f"{family}.csv", result_dir / f"{family}.npz"
    fam_header, runs = read_family_csv(fam_csv) if fam_csv.exists() else (None, {})
    headers = {name: tuple(fam_header) for name in runs}
    arrays = load_npz(fam_npz) if fam_npz.exists() else {}
    originals: dict[str, str] = {}
    for name, run in incoming.items():
        if not run.csv_paths:
            raise PackError(f"{name}: NPZ without CSV ({run.npz_paths[0]})")
        run_header, rows, text = read_csv(run.csv_paths[0])
        if not rows:
            raise PackError(f"{run.csv_paths[0]}: header only, no rows (a family file cannot hold an empty run)")
        if csv_text(run_header, rows) != text:
            raise PackError(f"{run.csv_paths[0]}: CSV does not round-trip byte-identically through the csv module")
        if name in runs:
            print(f"  REPLACED {name} (re-run)")
        headers[name] = tuple(run_header)
        runs[name] = rows
        originals[name] = text
        stale = run.npz_prefix + "/"
        arrays = {k: v for k, v in arrays.items() if not k.startswith(stale)}
        if run.npz_paths:
            for key, value in load_npz(run.npz_paths[0]).items():
                if "/" in key:
                    raise PackError(f"{run.npz_paths[0]}: key {key!r} contains '/'")
                arrays[f"{stale}{key}"] = value
        elif "baselines" not in family:
            print(f"  WARNING {name}: CSV without NPZ")
    # One header per family file: runs with different columns are refused rather than padded.
    if len(set(headers.values())) != 1:
        variants = defaultdict(list)
        for name, h in headers.items():
            variants[len(h)].append(name)
        raise PackError(f"runs have different headers: { {n: names[:3] for n, names in variants.items()} }")
    header = list(next(iter(headers.values())))
    n_rows = sum(len(r) for r in runs.values())
    print(f"PACK {family}: +{len(incoming)} runs -> {len(runs)} runs, {n_rows} rows"
          + (f", {len(arrays)} arrays" if arrays else ""))
    if dry_run:
        return

    packed_rows = [[name, *parse_run(name)[1:], *row] for name in sorted(runs) for row in runs[name]]
    csv_tmp, npz_tmp = tmp_path(fam_csv), tmp_path(fam_npz)
    try:
        csv_tmp.write_text(csv_text(KEY_COLUMNS + header, packed_rows))
        if arrays:
            write_npz(npz_tmp, arrays)
        verify_written(csv_tmp, npz_tmp, family, header, runs, arrays, originals, incoming)
        os.replace(csv_tmp, fam_csv)
        if arrays:
            os.replace(npz_tmp, fam_npz)
    finally:
        csv_tmp.unlink(missing_ok=True)
        npz_tmp.unlink(missing_ok=True)
    if not keep:
        for run in incoming.values():
            for path in run.csv_paths + run.npz_paths:
                path.unlink()


def verify_written(csv_tmp: Path, npz_tmp: Path, family: str, header: list[str],
                   runs: dict[str, list[list[str]]], arrays: dict[str, np.ndarray],
                   originals: dict[str, str], incoming: dict[str, Run]) -> None:
    """Re-read the written family files and rebuild every incoming run from them."""
    check_header, check_runs = read_family_csv(csv_tmp, family)
    if sorted(check_runs) != sorted(runs) or check_header != header:
        raise PackError(f"{csv_tmp}: run set or header changed on read-back")
    for name, text in originals.items():
        if csv_text(check_header, check_runs[name]) != text:
            raise PackError(f"{csv_tmp}: {name} does not rebuild byte-identically")
    if arrays:
        check_arrays = load_npz(npz_tmp)
        if check_arrays.keys() != arrays.keys():
            raise PackError(f"{npz_tmp}: key set changed on read-back")
        for name, run in incoming.items():
            if not run.npz_paths:
                continue
            original = load_npz(run.npz_paths[0])
            prefix = run.npz_prefix + "/"
            rebuilt = {k[len(prefix):]: v for k, v in check_arrays.items() if k.startswith(prefix)}
            if rebuilt.keys() != original.keys() or not all(same_array(rebuilt[k], original[k]) for k in original):
                raise PackError(f"{npz_tmp}: {name} does not rebuild array-identically")


def cmd_pack(args) -> int:
    result_dir = Path(args.result_dir)
    prefix = f"lcdb11_{args.curve_set}_" if args.curve_set else "lcdb11_"
    families = set(args.family) if args.family else None
    incomplete = merge_shards(result_dir, prefix, families, args.dry_run, args.keep_runs)
    failed = 0
    by_family = collect_runs(result_dir, prefix, families)
    for family, incoming in sorted(by_family.items()):
        try:
            pack_family(result_dir, family, incoming, args.dry_run, args.keep_runs)
        except PackError as exc:
            print(f"ERROR {family}: {exc} -- nothing deleted for this family")
            failed += 1
    if not by_family:
        print(f"no per-run files matching {prefix}* in {result_dir / 'runs'}")
    print(f"done: {len(by_family) - failed} families packed, {failed} failed, {incomplete} incomplete shard groups")
    return 1 if failed else (2 if incomplete else 0)


def cmd_unpack(args) -> int:
    result_dir, out_dir = Path(args.result_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    families = [result_dir / f"{f}.csv" for f in args.family] if args.family else sorted(
        p for p in result_dir.glob("lcdb11_*.csv") if parse_run(p.stem) is None)
    n_runs = 0
    for fam_csv in families:
        header, runs = read_family_csv(fam_csv)
        fam_npz = fam_csv.with_suffix(".npz")
        arrays = load_npz(fam_npz) if fam_npz.exists() else {}
        for name, rows in runs.items():
            (out_dir / f"{name}.csv").write_text(csv_text(header, rows))
            _family, seed, penalty = parse_run(name)
            prefix = f"seed{seed}_pen{penalty}/"
            run_arrays = {k[len(prefix):]: v for k, v in arrays.items() if k.startswith(prefix)}
            if run_arrays:
                write_npz(out_dir / f"{name}.npz", run_arrays)
            n_runs += 1
    print(f"unpacked {n_runs} runs from {len(families)} families into {out_dir}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", default="pack", choices=["pack", "unpack"])
    parser.add_argument("--result-dir", default=str(DEFAULT_RESULT_DIR))
    parser.add_argument("--curve-set", default=None, help="pack only lcdb11_<set>_* runs")
    parser.add_argument("--family", nargs="+", default=None,
                        help="family names, e.g. lcdb11_raw_real_lc_pfn_r_gd (pack: restrict; unpack: select)")
    parser.add_argument("--dry-run", action="store_true", help="report what would be packed, write nothing")
    parser.add_argument("--keep-runs", action="store_true",
                        help="delete nothing: keep the per-run files and the merged shard files after packing")
    parser.add_argument("--out-dir", default=None, help="unpack: where to write the per-run files")
    args = parser.parse_args()
    if args.command == "unpack":
        if not args.out_dir:
            parser.error("unpack needs --out-dir")
        return cmd_unpack(args)
    return cmd_pack(args)


if __name__ == "__main__":
    sys.exit(main())
