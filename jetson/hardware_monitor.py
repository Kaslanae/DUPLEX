from contextlib import contextmanager
import math
import re
import shutil
import subprocess
import threading
import time


def parse_tegrastats(line, power_rail=None):
    """NVIDIA RAM MB, current/average rail mW (explicit W also supported).

    Select *one* board-input rail; do not sum overlapping rails or assume SYS5V
    is total board power. An override requires operator-confirmed rail semantics.
    """
    result = {"ram_used_mib": None, "ram_total_mib": None,
              "swap_used_mib": None, "board_power_w": None, "power_rail": None}
    for label, fields in (("RAM", ("ram_used_mib", "ram_total_mib")),
                          ("SWAP", ("swap_used_mib", "swap_total_mib"))):
        found = re.search(r"\b" + label + r"\s+(\d+(?:\.\d+)?)/(\d+(?:\.\d+)?)MB", line)
        if found:
            result.update(zip(fields, map(float, found.groups())))
    rails = {}
    pattern = r"\b([A-Za-z][\w]*)\s+(\d+(?:\.\d+)?)(mW|W)?/(\d+(?:\.\d+)?)(mW|W)?\b"
    for name, current, unit, average, avg_unit in re.findall(pattern, line):
        if name in ("RAM", "SWAP") or (not unit and avg_unit not in ("", "mW", "W")):
            continue
        # Unitless tegrastats rail values are mW, not W.
        rails[name] = float(current) * (1. if unit == "W" else .001)
    chosen = power_rail if power_rail else next((x for x in ("VDD_IN", "POM_5V_IN") if x in rails), None)
    if chosen in rails:
        result.update(board_power_w=rails[chosen], power_rail=chosen)
    result["power_rails_w"] = rails
    found = re.search(r"GR3D_FREQ\s+(\d+)%", line)
    result["gpu_util_percent"] = float(found[1]) if found else None
    found = re.search(r"EMC_FREQ\s+(\d+)%", line)
    result["emc_util_percent"] = float(found[1]) if found else None
    result["temperatures_c"] = {n: float(v) for n, v in re.findall(r"([\w-]+)@(-?\d+(?:\.\d+)?)C", line)}
    return result


class HardwareMonitor:
    """Capture only numeric readings and timed, non-overlapping windows in memory."""

    def __init__(self, interval_s=1.0, power_rail=None, sync=None):
        if not math.isfinite(interval_s) or interval_s < 0.001:
            raise ValueError("Use a positive interval of at least one millisecond.")
        self.interval_s = round(interval_s * 1000) / 1000
        self.power_rail = power_rail
        self.sync = sync
        self.samples = []
        self.spans = []
        self._process = None
        self._active = False
        self._error = None

    def _now(self):
        return time.monotonic() - self._origin

    def _sample(self):
        try:
            for line in self._process.stdout:
                self.samples.append({"t_s": self._now(), **parse_tegrastats(line, self.power_rail)})
        except Exception as exc:
            self._error = exc

    def __enter__(self):
        if self._process is not None:
            raise RuntimeError("Create a new monitor for each run.")
        binary = shutil.which("tegrastats")
        if not binary:
            raise RuntimeError("Live monitoring requires tegrastats on a Jetson.")
        self._origin = time.monotonic()
        self._process = subprocess.Popen(
            [binary, "--interval", str(round(self.interval_s * 1000))],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
        )
        self._thread = threading.Thread(target=self._sample, daemon=True)
        try:
            self._thread.start()
        except BaseException:
            self._stop()
            self._process.stdout.close()
            raise
        return self

    @contextmanager
    def stage(self, name):
        """Use 'proxy_controller' for the throughput denominator."""
        if self._process is None or self._process.poll() is not None or self._active:
            raise RuntimeError("Use one stage at a time inside a live monitor.")
        if self.sync is not None:
            self.sync()
        self._active = True
        start = self._now()
        try:
            yield
        finally:
            self._active = False
            if self.sync is not None:
                self.sync()
            self.spans.append({"phase": name, "start_s": start, "end_s": self._now()})

    def _stop(self):
        # This handle belongs exclusively to our tegrastats child.
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()

    def __exit__(self, exc_type, exc, traceback):
        stopped_early = self._process.poll() is not None
        self._stop()
        self._thread.join(timeout=3)
        self._process.stdout.close()
        if exc_type is None and (stopped_early or self._error or self._thread.is_alive()):
            raise RuntimeError("Incomplete tegrastats capture.") from self._error
