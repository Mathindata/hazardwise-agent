"""Where reports come from.

CachedBackend reads saved report.json files: fast, free, runs anywhere (tests, CI, Docker).
LiveBackend runs the real HazardWise pipeline: needs the hazardwise code and its data cache.

Both return the same thing, a dual report dict, or raise AddressNotFound.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Protocol


class AddressNotFound(LookupError):
    """The backend has no report for this address and cannot make one."""


def slugify(address: str) -> str:
    """Same idea as hazardwise.reporting.sat_report.slugify: lowercase, dashes."""
    s = re.sub(r"[^a-z0-9]+", "-", address.lower()).strip("-")
    return s or "address"


class Backend(Protocol):
    def get_report(self, address: str) -> dict: ...
    def known_addresses(self) -> list[str]: ...


class CachedBackend:
    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self._index: dict[str, Path] = {}
        for p in sorted(self.folder.glob("*.json")):
            try:
                addr = json.loads(p.read_text(encoding="utf-8")).get("address", p.stem)
            except json.JSONDecodeError:
                continue
            self._index[slugify(addr)] = p

    def known_addresses(self) -> list[str]:
        return [json.loads(p.read_text(encoding="utf-8"))["address"]
                for p in self._index.values()]

    def get_report(self, address: str) -> dict:
        p = self._index.get(slugify(address))
        if p is None:
            raise AddressNotFound(
                f"No saved report for {address!r}. In cached mode only these "
                f"addresses are available: {self.known_addresses()}")
        return json.loads(p.read_text(encoding="utf-8"))


class LiveBackend:
    """Calls hazardwise.dual_report.run_dual. Results are also saved to `save_to`,
    so a live run becomes a cached fixture for tests and evals."""

    def __init__(self, hazardwise_path: str | Path | None = None,
                 save_to: str | Path | None = None):
        if hazardwise_path:
            sys.path.insert(0, str(Path(hazardwise_path).resolve()))
        from hazardwise.dual_report import run_dual  # noqa: imported late on purpose
        self._run_dual = run_dual
        self.save_to = Path(save_to) if save_to else None

    def known_addresses(self) -> list[str]:
        return []  # live mode can try any Canadian address

    def get_report(self, address: str) -> dict:
        try:
            html_path, (frisk, _faep), _fire = self._run_dual(address)
        except Exception as exc:  # geocode failure, outside Canada, missing data
            raise AddressNotFound(f"HazardWise could not assess {address!r}: {exc}") from exc
        out = html_path.parent
        report = json.loads((out / "report.json").read_text(encoding="utf-8"))
        report["risk_class"] = frisk
        report["location_imprecise"] = bool((report.get("map") or {}).get("geocode_gated"))
        report.pop("map", None)
        report.get("fire", {}).pop("map", None)
        if self.save_to:
            self.save_to.mkdir(parents=True, exist_ok=True)
            (self.save_to / f"{slugify(address)}.json").write_text(
                json.dumps(report, indent=1, default=str), encoding="utf-8")
        return report
