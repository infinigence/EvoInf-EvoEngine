"""Acceptance gate for Muse Glimmer DFlash on the oMLX 0.8.8 serving path.

The reference arm is oMLX with DFlash off. The candidate arm is oMLX with the
settings ``dflash_variants`` returns. Quality is a frozen set of factual spans
scored on ``content`` and ``reasoning_content`` together, because this model's
text often lives only in the reasoning field. Free-running token identity is
not the bar: DFlash-on changes tokens at temperature 0.

Timing is server-reported TPOT, paired inside one process, arm order
alternating, one warmup request per arm thrown away. A client sleep is a
different clock and must not move server TPOT; the positive control checks
that split.

Verdict lines are exactly ``GATE PASS``/``GATE FAIL`` and ``CONTROL PASS``/
``CONTROL FAIL``.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import statistics
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Sequence

from . import dflash_workload as wl
from .contract import model_root
from .dflash_variants import VARIANTS, reference_settings

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_BOOT_TIMEOUT_S = 900
_REQUEST_TIMEOUT_S = 300
_DRAFTER_LOG_SETTLE_S = 60


def text_of(response: dict) -> str:
    choice = (response.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    return "\n".join(
        part for part in (message.get("content"), message.get("reasoning_content")) if part
    )


def span_hits(text: str, spans: Sequence[str]) -> int:
    folded = text.lower()
    return sum(span.lower() in folded for span in spans)


def paired_delta_pct(baseline: float, candidate: float) -> float:
    return (candidate - baseline) / baseline * 100.0


def spread_pct(ratios: Sequence[float]) -> float:
    mid = statistics.median(ratios)
    return (max(ratios) - min(ratios)) / mid * 100.0


def positive_control_holds(observed_extra_ms: float, expected_ms: float, band: float) -> bool:
    return abs(observed_extra_ms - expected_ms) <= band * expected_ms


def health_is_ready(status_code: int, payload: dict) -> bool:
    """True only after oMLX finishes its pinned preload.

    ``/health`` stays 503 with status ``loading`` while that preload runs.
    ``/v1/models`` lists the model before the drafter exists, so it is not readiness.
    """
    return status_code == 200 and payload.get("status") == "healthy"


def merge_settings(document: dict, model_id: str, draft_id: str, fields: dict) -> dict:
    """Apply one model's DFlash fields. Other models and keys stay.

    The served model is pinned. oMLX preloads only pinned models, and a
    DFlash-enabled arm never writes ``DFlash drafter loaded`` at boot unless
    that preload runs.
    """
    models = document.setdefault("models", {})
    entry = models.setdefault(model_id, {})
    entry.update(fields)
    entry["is_pinned"] = True
    if fields.get("dflash_enabled"):
        models.setdefault(draft_id, {})["is_hidden"] = True
    return document


def _percentile_ok(delta: float, *, aa: bool) -> bool:
    if aa:
        return abs(delta) <= wl.AA_FLOOR_PCT
    return delta <= wl.ENABLE_DELTA_PCT


class Server:
    """One lane-owned oMLX server. The gate starts it and kills it."""

    def __init__(self, name: str, port: int, base_path: Path, settings: dict) -> None:
        self.name = name
        self.port = port
        self.base_path = base_path
        self.settings = settings
        self.base_url = f"http://127.0.0.1:{port}"
        self._proc: subprocess.Popen | None = None

    def discover(self) -> None:
        """Boot once so oMLX writes a complete settings document, then stop."""
        self.base_path.mkdir(parents=True, exist_ok=True)
        if (self.base_path / "model_settings.json").exists():
            return
        self._boot()
        self._wait_until_listed()
        self.stop()

    def start(self) -> None:
        self._patch()
        log_path = self.base_path / "gate-server.log"
        if log_path.exists():
            log_path.unlink()
        self._boot()
        self._wait_until_listed()
        self._wait_until_ready()
        self._assert_dflash_log()

    def stop(self) -> None:
        # Only signal the process group created by this gate. A port lookup
        # alone cannot establish ownership when a server fails during boot.
        proc = self._proc
        if proc is None:
            return
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            except ProcessLookupError:
                proc.wait()
        self._proc = None

    def chat(self, user: str, max_tokens: int) -> dict:
        body = {
            "model": wl.MODEL_ID,
            "messages": [{"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "temperature": wl.TEMPERATURE,
            "top_p": wl.TOP_P,
            "seed": wl.SEED,
            "ignore_eos": True,
            "stream": False,
        }
        started = time.perf_counter()
        response = _post_json(self.base_url + "/v1/chat/completions", body)
        client_ms = (time.perf_counter() - started) * 1e3
        usage = response.get("usage") or {}
        completion = usage.get("completion_tokens")
        generation = usage.get("generation_duration")
        prompt = usage.get("prompt_tokens")
        ttft = usage.get("time_to_first_token")
        tpot_ms = None
        if generation and completion and completion > 1:
            tpot_ms = generation / (completion - 1) * 1e3
        prefill = (prompt / ttft) if prompt and ttft else None
        return {
            "text": text_of(response),
            "tpot_ms": tpot_ms,
            "prefill_tok_s": prefill,
            "client_ms": client_ms,
        }

    def _boot(self) -> None:
        if _listener_pid(self.port) is not None:
            raise RuntimeError(f"port {self.port} is already in use")
        python = os.environ.get(
            "ENGINETAILOR_OMLX_PYTHON",
            str(Path.home() / ".venvs/omlx-0.8.8/bin/python"),
        )
        model_dir = str(model_root())
        log_path = self.base_path / "gate-server.log"
        env = os.environ.copy()
        env["NO_PROXY"] = "*"
        env["no_proxy"] = "*"
        with log_path.open("a", encoding="utf-8") as log:
            self._proc = subprocess.Popen(
                [
                    python, "-m", "omlx.cli", "serve",
                    "--model-dir", model_dir,
                    "--host", "127.0.0.1",
                    "--port", str(self.port),
                    "--base-path", str(self.base_path),
                    "--headless", "--no-cache",
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )

    def _wait_until_listed(self) -> None:
        deadline = time.perf_counter() + _BOOT_TIMEOUT_S
        while time.perf_counter() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(f"{self.name} server exited during boot")
            try:
                payload = _get_json(self.base_url + "/v1/models")
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                time.sleep(2)
                continue
            ids = [item.get("id") for item in payload.get("data") or []]
            if wl.MODEL_ID in ids:
                return
            time.sleep(2)
        raise RuntimeError(f"{self.name} server did not list {wl.MODEL_ID}")

    def _read_health(self) -> tuple[int, dict]:
        try:
            return 200, _get_json(self.base_url + "/health")
        except urllib.error.HTTPError as exc:
            return exc.code, {}
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            return 0, {}

    def _wait_until_ready(self) -> None:
        """Wait until pinned preload finishes. Listing the model is earlier."""
        deadline = time.perf_counter() + _BOOT_TIMEOUT_S
        while time.perf_counter() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(f"{self.name} server exited during boot")
            if health_is_ready(*self._read_health()):
                return
            time.sleep(2)
        raise RuntimeError(f"{self.name} server did not become ready")

    def _patch(self) -> None:
        path = self.base_path / "model_settings.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        draft_id = Path(wl.DRAFT_MODEL).name
        merge_settings(document, wl.MODEL_ID, draft_id, self.settings)
        path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")

    def _drafter_loaded(self) -> bool:
        log = (self.base_path / "gate-server.log").read_text(encoding="utf-8", errors="replace")
        return "DFlash drafter loaded" in log

    def _assert_dflash_log(self) -> None:
        enabled = bool(self.settings.get("dflash_enabled"))
        # The drafter line is written during preload. Health can flip in the
        # same moment the log buffer flushes, so an enabled arm keeps looking
        # for a short settle window. A disabled arm must still show no line.
        deadline = time.perf_counter() + (_DRAFTER_LOG_SETTLE_S if enabled else 2)
        loaded = self._drafter_loaded()
        while not (enabled and loaded) and time.perf_counter() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(f"{self.name} server exited during boot")
            time.sleep(2)
            loaded = self._drafter_loaded()
        if enabled and not loaded:
            raise RuntimeError(f"{self.name} DFlash settings did not load a drafter")
        if not enabled and loaded:
            raise RuntimeError(f"{self.name} reference server loaded a DFlash drafter")
        print(
            f"stage=boot arm={self.name} port={self.port} dflash={str(enabled).lower()} PASS"
        )


def _post_json(url: str, body: dict) -> dict:
    request = urllib.request.Request(
        url, data=json.dumps(body).encode(), method="POST",
    )
    request.add_header("Content-Type", "application/json")
    with _OPENER.open(request, timeout=_REQUEST_TIMEOUT_S) as response:
        return json.loads(response.read().decode())


def _get_json(url: str) -> dict:
    request = urllib.request.Request(url, method="GET")
    with _OPENER.open(request, timeout=10) as response:
        return json.loads(response.read().decode())


def _listener_pid(port: int) -> int | None:
    found = subprocess.run(
        ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
        check=False, capture_output=True, text=True,
    )
    lines = [line for line in found.stdout.split() if line]
    if not lines:
        return None
    return int(lines[0])


def _median(values: Sequence[float]) -> float:
    return float(statistics.median(values))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Muse Glimmer DFlash opt-in gate")
    parser.add_argument("--candidate-variant", choices=sorted(VARIANTS), default="candidate")
    parser.add_argument("--repeats", type=int, choices=(6, 12, 24), default=12)
    parser.add_argument("--negative-control", action="store_true")
    parser.add_argument("--positive-control", action="store_true")
    return parser


def _quality(reference: Server, candidate: Server, *, sabotage: bool) -> tuple[int, int, bool]:
    spans = [probe.span for probe in wl.PROBES]
    reference_hits = 0
    candidate_hits = 0
    for probe in wl.PROBES:
        reference_text = reference.chat(probe.user, wl.MAX_TOKENS)["text"]
        if sabotage:
            candidate_text = candidate.chat(wl.NEGATIVE_USER, wl.NEGATIVE_MAX_TOKENS)["text"]
        else:
            candidate_text = candidate.chat(probe.user, wl.MAX_TOKENS)["text"]
        reference_hits += span_hits(reference_text, [probe.span])
        candidate_hits += span_hits(candidate_text, [probe.span])
    needed = len(spans)
    reference_ok = reference_hits == needed
    print(
        f"stage=reference_spans hits={reference_hits}/{needed} "
        f"{'PASS' if reference_ok else 'FAIL'}"
    )
    return reference_hits, candidate_hits, reference_ok


def _timing(reference: Server, candidate: Server, repeats: int, *, inject_ms: float) -> dict:
    probe = wl.PROBES[0]
    reference.chat(probe.user, wl.MAX_TOKENS)
    candidate.chat(probe.user, wl.MAX_TOKENS)
    ref_tpot: list[float] = []
    cand_tpot: list[float] = []
    ref_prefill: list[float] = []
    cand_prefill: list[float] = []
    ref_client: list[float] = []
    cand_client: list[float] = []
    ratios: list[float] = []
    for index in range(repeats):
        order = (reference, candidate) if index % 2 == 0 else (candidate, reference)
        round_tpot = {}
        for server in order:
            sample = server.chat(probe.user, wl.MAX_TOKENS)
            client_ms = sample["client_ms"]
            if server is candidate and inject_ms:
                time.sleep(inject_ms / 1e3)
                client_ms += inject_ms
            if server is reference:
                ref_client.append(client_ms)
                if sample["tpot_ms"] is not None:
                    ref_tpot.append(sample["tpot_ms"])
                    round_tpot["reference"] = sample["tpot_ms"]
                if sample["prefill_tok_s"] is not None:
                    ref_prefill.append(sample["prefill_tok_s"])
            else:
                cand_client.append(client_ms)
                if sample["tpot_ms"] is not None:
                    cand_tpot.append(sample["tpot_ms"])
                    round_tpot["candidate"] = sample["tpot_ms"]
                if sample["prefill_tok_s"] is not None:
                    cand_prefill.append(sample["prefill_tok_s"])
        if "reference" in round_tpot and "candidate" in round_tpot:
            ratios.append(round_tpot["candidate"] / round_tpot["reference"])
    if len(ratios) < repeats:
        raise RuntimeError(f"timing collected {len(ratios)} paired rounds, need {repeats}")
    return {
        "baseline_ms": _median(ref_tpot),
        "candidate_ms": _median(cand_tpot),
        "delta_pct": paired_delta_pct(_median(ref_tpot), _median(cand_tpot)),
        "spread_pct": spread_pct(ratios),
        "baseline_prefill": _median(ref_prefill) if ref_prefill else None,
        "candidate_prefill": _median(cand_prefill) if cand_prefill else None,
        "client_extra_ms": _median(cand_client) - _median(ref_client),
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.negative_control and args.positive_control:
        print("GATE FAIL negative and positive control are different invocations")
        return 1
    aa = args.candidate_variant == "stock" or args.positive_control
    settings = reference_settings() if aa else VARIANTS["candidate"]()
    root = Path(os.environ.get("ENGINETAILOR_DFLASH_BASE", str(Path.home() / ".omlx-muse-dflash-gate")))
    reference = Server("reference", wl.REFERENCE_PORT, root / "reference", reference_settings())
    candidate = Server("candidate", wl.CANDIDATE_PORT, root / "candidate", settings)
    try:
        reference.discover()
        candidate_settings_path = candidate.base_path / "model_settings.json"
        candidate.base_path.mkdir(parents=True, exist_ok=True)
        if not candidate_settings_path.exists():
            candidate_settings_path.write_text(
                (reference.base_path / "model_settings.json").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
        reference.start()
        candidate.start()
        if args.negative_control:
            reference_hits, candidate_hits, reference_ok = _quality(
                reference, candidate, sabotage=True,
            )
            convicted = reference_ok and candidate_hits < reference_hits
            print(
                f"stage=control_negative reference_hits={reference_hits} "
                f"candidate_hits={candidate_hits} "
                f"{'PASS' if convicted else 'FAIL'}"
            )
            if convicted:
                print("CONTROL PASS: the sabotaged candidate missed a span the reference hit")
                return 0
            print("CONTROL FAIL: the sabotaged candidate was not convicted")
            return 1
        if args.positive_control:
            timing = _timing(
                reference, candidate, args.repeats, inject_ms=wl.POSITIVE_CONTROL_MS,
            )
            clock_ok = positive_control_holds(
                timing["client_extra_ms"], wl.POSITIVE_CONTROL_MS, wl.POSITIVE_CONTROL_BAND,
            )
            server_untouched = abs(timing["delta_pct"]) <= wl.AA_FLOOR_PCT
            print(
                f"stage=control_positive client_extra_ms={timing['client_extra_ms']:.1f} "
                f"expected_ms={wl.POSITIVE_CONTROL_MS:.1f} "
                f"server_tpot_delta_pct={timing['delta_pct']:.3f} "
                f"{'PASS' if clock_ok and server_untouched else 'FAIL'}"
            )
            if clock_ok and server_untouched:
                print("CONTROL PASS: client delay was reported and server TPOT did not absorb it")
                return 0
            print("CONTROL FAIL: the injected client delay was not isolated from server TPOT")
            return 1
        reference_hits, candidate_hits, reference_ok = _quality(
            reference, candidate, sabotage=False,
        )
        needed = len(wl.PROBES)
        quality_ok = reference_ok and candidate_hits == needed
        print(
            f"stage=candidate_spans hits={candidate_hits}/{needed} "
            f"{'PASS' if quality_ok else 'FAIL'}"
        )
        timing = _timing(reference, candidate, args.repeats, inject_ms=0.0)
        timing_ok = _percentile_ok(timing["delta_pct"], aa=aa) and (
            timing["spread_pct"] <= wl.SPREAD_FLOOR_PCT
        )
        prefill_ok = True
        if timing["baseline_prefill"] and timing["candidate_prefill"]:
            prefill_delta = paired_delta_pct(
                timing["baseline_prefill"], timing["candidate_prefill"],
            )
            # Prefill is higher-is-better, so a regression is a negative delta.
            prefill_ok = prefill_delta >= -wl.PREFILL_REGRESSION_PCT
            print(
                f"stage=prefill paired_delta_pct={prefill_delta:.3f} "
                f"{'PASS' if prefill_ok else 'FAIL'}"
            )
        print(
            f"stage=timing baseline_ms={timing['baseline_ms']:.3f} "
            f"candidate_ms={timing['candidate_ms']:.3f} "
            f"paired_delta_pct={timing['delta_pct']:.3f} "
            f"spread_pct={timing['spread_pct']:.3f} a_a={str(aa).lower()} "
            f"{'PASS' if timing_ok else 'FAIL'}"
        )
        if quality_ok and timing_ok and prefill_ok:
            print(
                f"GATE PASS variant={args.candidate_variant} "
                f"paired_delta_pct={timing['delta_pct']:.3f}"
            )
            return 0
        print(f"GATE FAIL variant={args.candidate_variant}")
        return 1
    finally:
        reference.stop()
        candidate.stop()


if __name__ == "__main__":
    raise SystemExit(main())
