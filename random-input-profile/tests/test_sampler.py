"""sysfs_sampler against a fake Jetson /sys + /proc tree. Run: pytest random-input-profile/tests"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bench"))
from sysfs_sampler import COLUMNS, SysfsSampler, gpu_temp_c, power_rails, ram_used_mb  # noqa: E402


def put(root, rel, text):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def fake_jetson(root, load="500", stat_busy=100):
    put(root, "sys/devices/platform/bus@0/17000000.gpu/load", load)
    put(root, "sys/class/devfreq/17000000.gpu/cur_freq", "612000000")
    hw = "sys/bus/i2c/drivers/ina3221/1-0040/hwmon/hwmon3"
    for ch, label, mv, ma in [(1, "VDD_IN", 5000, 1600), (2, "VDD_CPU_GPU_CV", 5000, 400), (3, "VDD_SOC", 5000, 300)]:
        put(root, f"{hw}/in{ch}_label", label)
        put(root, f"{hw}/in{ch}_input", str(mv))
        put(root, f"{hw}/curr{ch}_input", str(ma))
    put(root, "sys/class/thermal/thermal_zone0/type", "cpu-thermal")
    put(root, "sys/class/thermal/thermal_zone0/temp", "60000")
    put(root, "sys/class/thermal/thermal_zone1/type", "gpu-thermal")
    put(root, "sys/class/thermal/thermal_zone1/temp", "48500")
    put(root, "proc/meminfo", "MemTotal:       16000000 kB\nMemFree: 1 kB\nMemAvailable:   12000000 kB\n")
    put(root, "proc/stat", f"cpu  {stat_busy} 0 0 {1000 - stat_busy} 0 0 0 0 0 0\ncpu0 1 0 0 1 0 0 0 0 0 0\n")


def test_one_shot_readers(tmp_path):
    fake_jetson(tmp_path)
    assert gpu_temp_c(str(tmp_path)) == 48.5
    assert ram_used_mb(str(tmp_path)) == 4000000 / 1024
    rails = power_rails(str(tmp_path))
    assert set(rails) == {"power_in", "power_cpu_gpu_cv"}
    assert rails["power_in"][1].endswith("curr1_input")


def test_sample_and_stats(tmp_path):
    fake_jetson(tmp_path, stat_busy=100)
    s = SysfsSampler(root=str(tmp_path))
    last = s.sample(None)
    put(tmp_path, "proc/stat", "cpu  600 0 0 1400 0 0 0 0 0 0\n")  # +500 busy of +1000 total
    put(tmp_path, "sys/devices/platform/bus@0/17000000.gpu/load", "1000")
    s.sample(last)
    st = s.stats()
    assert set(st) == set(COLUMNS)
    assert st["gpu_util_mean"] == 75.0 and st["gpu_util_max"] == 100.0
    assert st["gpu_freq_mean_mhz"] == 612.0
    assert st["cpu_util_mean"] == 50.0
    assert st["power_in_mean_mW"] == 8000.0 and st["power_cpu_gpu_cv_mean_mW"] == 2000.0
    assert st["gpu_temp_max_C"] == 48.5
    assert st["samples"] == 2


def test_missing_sources_give_blanks(tmp_path):
    s = SysfsSampler(root=str(tmp_path))
    with s:
        pass
    st = s.stats()
    assert all(v == "" for k, v in st.items() if k != "samples")
    assert gpu_temp_c(str(tmp_path)) is None
