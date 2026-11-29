"""Memory accounting for engines (CLAUDE.md: log resource consumption)."""
from __future__ import annotations

import os

import psutil


def process_tree_gb(pid: int | None) -> float | None:
    """Resident memory of a process and all its children, in GB (None if it is not running)."""
    if not pid:
        return None
    try:
        p = psutil.Process(pid)
        procs = [p, *p.children(recursive=True)]
        return round(sum(q.memory_info().rss for q in procs) / 2**30, 2)
    except psutil.Error:
        return None


def system_summary() -> dict:
    vm = psutil.virtual_memory()
    return {
        "backend_gb": round(psutil.Process(os.getpid()).memory_info().rss / 2**30, 2),
        "system_available_gb": round(vm.available / 2**30, 1),
        "system_total_gb": round(vm.total / 2**30, 1),
    }
