#!/usr/bin/env bash
# Permanent Volta sm_70 register-spill & local-memory gate for ninfer-alp.
# Modeled on 1CatRT hygiene practice: inspects `cuobjdump -res-usage` on
# built sm_70 binaries/libraries, prints an aligned table of hot Mistral 5 /
# sm_70 kernels (REG, STACK, LOCAL, SHARED), highlights any spills, and exits 1
# if any allowlisted-zero hot kernel spills (STACK > 0 or LOCAL > 0).
set -euo pipefail
export LC_ALL=C

usage() {
    cat <<'EOF'
Usage: check_sm70_spills.sh [OPTIONS] [BINARY_OR_LIB ...]

Inspect CUDA sm_70 kernel resource usage via cuobjdump -res-usage and
enforce zero register spills (STACK == 0, LOCAL == 0) on hot Mistral 5 kernels.

Options:
  --all                 Print every kernel in the binary (not just hot Mistral 5 set)
  --strict-all          Fail if ANY kernel in the binary spills (implies gating all kernels)
  --allow-local         Gate only STACK > 0 (do not fail on LOCAL > 0)
  --arch <sm_XX|any>    Target GPU architecture filter (default: sm_70)
  --raw                 Display raw mangled symbol names (skip c++filt shortening)
  --cuobjdump <path>    Path to cuobjdump binary
  -h, --help            Show this help message

Default target if no binary/library is passed:
  build-sm70/apps/ninfer-serve
EOF
}

SHOW_ALL=0
STRICT_ALL=0
ALLOW_LOCAL=0
TARGET_ARCH="sm_70"
RAW_NAMES=0
CUOBJDUMP_BIN="${CUOBJDUMP:-}"
TARGETS=()

while [ $# -gt 0 ]; do
    case "$1" in
        --all)
            SHOW_ALL=1
            ;;
        --strict-all)
            STRICT_ALL=1
            SHOW_ALL=1
            ;;
        --allow-local)
            ALLOW_LOCAL=1
            ;;
        --arch)
            shift
            [ $# -gt 0 ] || { echo "[sm70-spills] ERROR: --arch requires an argument" >&2; exit 2; }
            TARGET_ARCH="$1"
            ;;
        --raw)
            RAW_NAMES=1
            ;;
        --cuobjdump)
            shift
            [ $# -gt 0 ] || { echo "[sm70-spills] ERROR: --cuobjdump requires an argument" >&2; exit 2; }
            CUOBJDUMP_BIN="$1"
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            while [ $# -gt 0 ]; do
                TARGETS+=("$1")
                shift
            done
            break
            ;;
        -*)
            echo "[sm70-spills] ERROR: unknown option '$1'" >&2
            usage >&2
            exit 2
            ;;
        *)
            TARGETS+=("$1")
            ;;
    esac
    shift
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

if [ "${#TARGETS[@]}" -eq 0 ]; then
    if [ -e "build-sm70/apps/ninfer-serve" ]; then
        TARGETS=("build-sm70/apps/ninfer-serve")
    else
        TARGETS=("$REPO_ROOT/build-sm70/apps/ninfer-serve")
    fi
fi

if [ -z "$CUOBJDUMP_BIN" ]; then
    for cand in \
        "$(command -v cuobjdump 2>/dev/null || true)" \
        "/usr/local/cuda-12.8/bin/cuobjdump" \
        "/usr/local/cuda/bin/cuobjdump"; do
        if [ -n "$cand" ] && [ -x "$cand" ]; then
            CUOBJDUMP_BIN="$cand"
            break
        fi
    done
fi

if [ -z "$CUOBJDUMP_BIN" ] || [ ! -x "$CUOBJDUMP_BIN" ]; then
    echo "[sm70-spills] ERROR: cuobjdump not found (set CUOBJDUMP or --cuobjdump)" >&2
    exit 2
fi

for tgt in "${TARGETS[@]}"; do
    if [ ! -f "$tgt" ]; then
        echo "[sm70-spills] ERROR: binary/library not found: $tgt" >&2
        exit 2
    fi
done

PYTHON_BIN=""
for p in python3 python; do
    if command -v "$p" >/dev/null 2>&1; then
        PYTHON_BIN="$p"
        break
    fi
done
if [ -z "$PYTHON_BIN" ]; then
    echo "[sm70-spills] ERROR: python3 not found" >&2
    exit 2
fi

exec "$PYTHON_BIN" - \
    "$CUOBJDUMP_BIN" "$TARGET_ARCH" "$SHOW_ALL" "$STRICT_ALL" "$ALLOW_LOCAL" "$RAW_NAMES" \
    "${TARGETS[@]}" <<'PYEOF'
import os
import re
import shutil
import subprocess
import sys

cuobjdump_bin = sys.argv[1]
target_arch = sys.argv[2]
show_all = sys.argv[3] == "1"
strict_all = sys.argv[4] == "1"
allow_local = sys.argv[5] == "1"
raw_names = sys.argv[6] == "1"
targets = sys.argv[7:]

HOT_TOKENS = (
    "attention",
    "index_hmma",
    "select",
    "gdp_",
    "narrow_",
    "volta_",
    "project_tc_sm70",
    "route_",
    "compact_narrow",
)

OTHER_MODEL_NS = re.compile(r"models::(?!mistral5\b)[a-zA-Z0-9_]+::")
ARCH_RE = re.compile(r"^\s*arch\s*=\s*(\S+)")
FUNC_RE = re.compile(r"^\s*Function\s+(\S+?):\s*$")
METRIC_RE = re.compile(r"\b(REG|STACK|SHARED|LOCAL):(\d+)\b")

use_color = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
RED = "\033[1;31m" if use_color else ""
GREEN = "\033[32m" if use_color else ""
YELLOW = "\033[33m" if use_color else ""
BOLD = "\033[1m" if use_color else ""
RESET = "\033[0m" if use_color else ""


def demangle_batch(symbols):
    if raw_names or not symbols:
        return {s: s for s in symbols}
    cxxfilt = shutil.which("c++filt")
    if not cxxfilt:
        return {s: s for s in symbols}
    unique = list(dict.fromkeys(symbols))
    proc = subprocess.run(
        [cxxfilt],
        input="\n".join(unique) + "\n",
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return {s: s for s in symbols}
    lines = proc.stdout.splitlines()
    if len(lines) != len(unique):
        return {s: s for s in symbols}
    return dict(zip(unique, lines))


def shorten_signature(sig):
    if raw_names:
        return sig
    # Strip verbose namespace prefixes first so "(anonymous namespace)::" does
    # not get mistaken for the function parameter list's opening '('.
    for prefix in (
        "ninfer::models::mistral5::kernels::sm70::",
        "ninfer::models::mistral5::kernels::(anonymous namespace)::",
        "ninfer::models::mistral5::kernels::",
        "ninfer::models::mistral5::",
        "ninfer::ops::detail::sm70::(anonymous namespace)::",
        "ninfer::ops::detail::sm70::",
        "ninfer::ops::",
        "(anonymous namespace)::",
    ):
        sig = sig.replace(prefix, "")
    # Strip parameter list while preserving template arguments on the kernel name.
    # Find the '(' that starts function arguments (outside <...>).
    depth_angle = 0
    paren_idx = -1
    for i, ch in enumerate(sig):
        if ch == "<":
            depth_angle += 1
        elif ch == ">" and depth_angle > 0:
            depth_angle -= 1
        elif ch == "(" and depth_angle == 0:
            paren_idx = i
            break
    head = sig[:paren_idx] if paren_idx != -1 else sig
    # Remove return type prefix (e.g., "void ") outside <...>.
    head = re.sub(r"^\s*void\s+", "", head)
    return head.strip()


def is_hot_mistral5_kernel(raw_sym, demangled_sig):
    # Strictly scope the default hot set to Mistral 5 kernels (use --all for other models/ops).
    if "models::mistral5::" not in demangled_sig and "mistral5" not in raw_sym.lower():
        return False
    low_dem = demangled_sig.lower()
    low_raw = raw_sym.lower()
    return any(tok in low_dem or tok in low_raw for tok in HOT_TOKENS)


def parse_binary(path):
    proc = subprocess.run(
        [cuobjdump_bin, "-res-usage", path],
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        sys.stderr.write(
            f"[sm70-spills] ERROR: cuobjdump failed on {path} (rc={proc.returncode}):\n"
            f"{proc.stderr}\n"
        )
        sys.exit(2)

    records = []
    cur_arch = "unknown"
    cur_func = None
    cur_metrics = None

    def flush():
        nonlocal cur_func, cur_metrics
        if cur_func is not None and cur_metrics is not None:
            records.append(
                {
                    "binary": path,
                    "arch": cur_arch,
                    "raw": cur_func,
                    "reg": cur_metrics.get("REG", 0),
                    "stack": cur_metrics.get("STACK", 0),
                    "local": cur_metrics.get("LOCAL", 0),
                    "shared": cur_metrics.get("SHARED", 0),
                }
            )
        cur_func = None
        cur_metrics = None

    for line in proc.stdout.splitlines():
        m_arch = ARCH_RE.match(line)
        if m_arch:
            flush()
            cur_arch = m_arch.group(1)
            continue
        m_func = FUNC_RE.match(line)
        if m_func:
            flush()
            cur_func = m_func.group(1)
            cur_metrics = {}
            continue
        if cur_func is not None:
            if line.strip() == "" or line.lstrip().startswith(("Common:", "Fatbin", "====")):
                flush()
                continue
            for key, val in METRIC_RE.findall(line):
                cur_metrics[key] = int(val)
    flush()
    return records


all_records = []
for tgt in targets:
    all_records.extend(parse_binary(tgt))

if target_arch != "any":
    filtered = [r for r in all_records if r["arch"] == target_arch]
else:
    filtered = all_records

if not filtered:
    arches = sorted({r["arch"] for r in all_records})
    sys.stderr.write(
        f"[sm70-spills] ERROR: no kernels found for arch={target_arch} "
        f"(available arches: {', '.join(arches) if arches else 'none'})\n"
    )
    sys.exit(2)

demangled_map = demangle_batch([r["raw"] for r in filtered])

# Deduplicate identical (arch, raw) entries (e.g., if multiple fatbin sections repeat a symbol),
# keeping worst-case resource usage.
dedup = {}
for r in filtered:
    key = (r["binary"], r["arch"], r["raw"])
    if key not in dedup:
        dedup[key] = dict(r)
    else:
        prev = dedup[key]
        prev["reg"] = max(prev["reg"], r["reg"])
        prev["stack"] = max(prev["stack"], r["stack"])
        prev["local"] = max(prev["local"], r["local"])
        prev["shared"] = max(prev["shared"], r["shared"])

rows = []
for r in dedup.values():
    dem = demangled_map[r["raw"]]
    short = shorten_signature(dem)
    hot = is_hot_mistral5_kernel(r["raw"], dem)
    r["demangled"] = dem
    r["display"] = short
    r["hot"] = hot
    rows.append(r)

rows.sort(key=lambda r: (0 if r["hot"] else 1, -(r["stack"] + r["local"]), r["display"]))

display_rows = rows if show_all else [r for r in rows if r["hot"]]

if not display_rows:
    print(
        f"[sm70-spills] WARNING: 0 hot Mistral 5 kernels matched out of {len(rows)} "
        f"{target_arch} kernels. Re-run with --all to inspect all symbols."
    )
    sys.exit(0)

max_name = max(min(max(len(r["display"]) for r in display_rows), 92), 20)

header_targets = ", ".join(targets)
print(f"{BOLD}[sm70-spills]{RESET} Target: {header_targets} | Arch: {target_arch} | Kernels shown: {len(display_rows)}/{len(rows)}")
sep = "-" * (max_name + 48)
print(sep)
print(
    f"{'KERNEL':<{max_name}}  {'HOT':>3}  {'REG':>4}  {'STACK':>6}  {'LOCAL':>6}  {'SHARED':>7}  STATUS"
)
print(sep)

hot_count = 0
hot_spills = []
other_spills = []

for r in rows:
    spilled = (r["stack"] > 0) or ((not allow_local) and r["local"] > 0)
    if r["hot"]:
        hot_count += 1
        if spilled:
            hot_spills.append(r)
    elif spilled:
        other_spills.append(r)

for r in display_rows:
    name = r["display"]
    if len(name) > max_name:
        name = name[: max_name - 3] + "..."
    spilled = (r["stack"] > 0) or ((not allow_local) and r["local"] > 0)
    local_only = allow_local and r["stack"] == 0 and r["local"] > 0
    hot_tag = "yes" if r["hot"] else "no"

    if spilled:
        reasons = []
        if r["stack"] > 0:
            reasons.append(f"STACK={r['stack']}")
        if r["local"] > 0:
            reasons.append(f"LOCAL={r['local']}")
        reason_str = ",".join(reasons)
        status = f"{RED}SPILL ({reason_str}){RESET}"
        line_prefix = RED
        line_suffix = RESET
    elif local_only:
        status = f"{YELLOW}WARN (LOCAL={r['local']}){RESET}"
        line_prefix = ""
        line_suffix = ""
    else:
        status = f"{GREEN}OK{RESET}"
        line_prefix = ""
        line_suffix = ""

    print(
        f"{line_prefix}{name:<{max_name}}  {hot_tag:>3}  {r['reg']:>4d}  "
        f"{r['stack']:>6d}  {r['local']:>6d}  {r['shared']:>7d}{line_suffix}  {status}"
    )

print(sep)
gated_spills = (hot_spills + other_spills) if strict_all else hot_spills
gate_scope = "all kernels (--strict-all)" if strict_all else f"{hot_count} hot Mistral 5 / sm_70 kernels"

if gated_spills:
    print(
        f"{RED}[sm70-spills] FAIL:{RESET} {len(gated_spills)} spilling kernel(s) in {gate_scope}!"
    )
    for r in gated_spills:
        print(
            f"  - {r['display']}  (REG:{r['reg']} STACK:{r['stack']} LOCAL:{r['local']} SHARED:{r['shared']})"
        )
    sys.exit(1)

extra_note = ""
if not strict_all and other_spills:
    extra_note = f" ({len(other_spills)} non-hot kernel(s) had spills; pass --all to view)"
print(f"{GREEN}[sm70-spills] PASS:{RESET} 0 spills across {gate_scope}.{extra_note}")
sys.exit(0)
PYEOF
