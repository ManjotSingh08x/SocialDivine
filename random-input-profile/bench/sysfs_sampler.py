"""Background sampler of Jetson GPU load, clocks, CPU, RAM, power and temperature.

Reads /sys and /proc directly, so it works inside a container without
tegrastats. Every source is discovered by glob; a missing source gives blank
columns instead of an error (e.g. on an x86 laptop). `root` exists for tests.
"""
import glob
import os
import statistics
import threading
import time

GPU_LOAD = ["sys/devices/platform/bus@0/17000000.gpu/load",
            "sys/devices/platform/17000000.g*/load",
            "sys/devices/gpu.0/load"]
GPU_DEVFREQ = ["sys/class/devfreq/17000000.g*"]
INA_LABELS = ["sys/bus/i2c/drivers/ina3221/*/hwmon/hwmon*/in*_label"]
THERMAL = "sys/class/thermal/thermal_zone*"
RAILS = {"VDD_IN": "power_in", "VDD_CPU_GPU_CV": "power_cpu_gpu_cv"}

COLUMNS = [
    "gpu_util_mean", "gpu_util_max", "gpu_freq_mean_mhz", "gpu_freq_min_mhz",
    "cpu_util_mean", "cpu_util_max", "sys_ram_used_max_MB",
    "power_in_mean_mW", "power_in_max_mW", "power_cpu_gpu_cv_mean_mW",
    "gpu_temp_max_C", "samples",
]


def _first(root, patterns):
    for pattern in patterns:
        hits = sorted(glob.glob(os.path.join(root, pattern)))
        if hits:
            return hits[0]
    return None


def _read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def _num(path):
    text = _read(path) if path else None
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def gpu_devfreq_dir(root="/"):
    return _first(root, GPU_DEVFREQ)


def gpu_temp_path(root="/"):
    for zone in sorted(glob.glob(os.path.join(root, THERMAL))):
        if _read(os.path.join(zone, "type")) == "gpu-thermal":
            return os.path.join(zone, "temp")
    return None


def gpu_temp_c(root="/"):
    milli = _num(gpu_temp_path(root))
    return None if milli is None else milli / 1000


def power_rails(root="/"):
    """Map 'power_in' / 'power_cpu_gpu_cv' -> (voltage mV path, current mA path)."""
    rails = {}
    for pattern in INA_LABELS:
        for label_path in glob.glob(os.path.join(root, pattern)):
            name = RAILS.get(_read(label_path))
            if name:
                channel = os.path.basename(label_path)[2:-len("_label")]
                hwmon = os.path.dirname(label_path)
                rails[name] = (os.path.join(hwmon, f"in{channel}_input"),
                               os.path.join(hwmon, f"curr{channel}_input"))
    return rails


def ram_used_mb(root="/"):
    info = {}
    for line in (_read(os.path.join(root, "proc/meminfo")) or "").splitlines():
        key, _, rest = line.partition(":")
        info[key] = rest.split()[0] if rest.split() else None
    try:
        return (int(info["MemTotal"]) - int(info["MemAvailable"])) / 1024
    except (KeyError, TypeError, ValueError):
        return None


def cpu_times(root="/"):
    """(busy, total) jiffies from the aggregate line of /proc/stat."""
    for line in (_read(os.path.join(root, "proc/stat")) or "").splitlines():
        if line.startswith("cpu "):
            values = [int(v) for v in line.split()[1:]]
            idle = values[3] + (values[4] if len(values) > 4 else 0)
            return sum(values) - idle, sum(values)
    return None


class SysfsSampler:
    def __init__(self, interval_s=0.05, root="/"):
        self.interval_s = interval_s
        self.root = root
        self.gpu_load = _first(root, GPU_LOAD)
        devfreq = gpu_devfreq_dir(root)
        self.gpu_freq = os.path.join(devfreq, "cur_freq") if devfreq else None
        self.gpu_temp = gpu_temp_path(root)
        self.rails = power_rails(root)
        self.series = {k: [] for k in ("gpu_util", "gpu_freq", "cpu_util", "ram", "temp", *RAILS.values())}
        self._stop = threading.Event()
        self._thread = None

    def sample(self, last_cpu):
        load = _num(self.gpu_load)
        if load is not None:
            self.series["gpu_util"].append(load / 10)  # 0..1000 -> percent
        freq = _num(self.gpu_freq)
        if freq is not None:
            self.series["gpu_freq"].append(freq / 1e6)
        cpu = cpu_times(self.root)
        if cpu and last_cpu and cpu[1] > last_cpu[1]:
            self.series["cpu_util"].append(100 * (cpu[0] - last_cpu[0]) / (cpu[1] - last_cpu[1]))
        ram = ram_used_mb(self.root)
        if ram is not None:
            self.series["ram"].append(ram)
        temp = _num(self.gpu_temp)
        if temp is not None:
            self.series["temp"].append(temp / 1000)
        for name, (volt, curr) in self.rails.items():
            mv, ma = _num(volt), _num(curr)
            if mv is not None and ma is not None:
                self.series[name].append(mv * ma / 1000)
        return cpu

    def _loop(self):
        last_cpu = cpu_times(self.root)
        while not self._stop.wait(self.interval_s):
            last_cpu = self.sample(last_cpu)

    def __enter__(self):
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()

    def stats(self):
        s = self.series

        def agg(key, fn):
            return round(fn(s[key]), 1) if s[key] else ""

        return {
            "gpu_util_mean": agg("gpu_util", statistics.mean),
            "gpu_util_max": agg("gpu_util", max),
            "gpu_freq_mean_mhz": agg("gpu_freq", statistics.mean),
            "gpu_freq_min_mhz": agg("gpu_freq", min),
            "cpu_util_mean": agg("cpu_util", statistics.mean),
            "cpu_util_max": agg("cpu_util", max),
            "sys_ram_used_max_MB": agg("ram", max),
            "power_in_mean_mW": agg("power_in", statistics.mean),
            "power_in_max_mW": agg("power_in", max),
            "power_cpu_gpu_cv_mean_mW": agg("power_cpu_gpu_cv", statistics.mean),
            "gpu_temp_max_C": agg("temp", max),
            "samples": max((len(v) for v in s.values()), default=0),
        }


if __name__ == "__main__":
    # Used by run_models.sh to wait for the GPU to cool down.
    temp = gpu_temp_c()
    print("" if temp is None else round(temp, 1))
