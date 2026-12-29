#include "zl_telemetry.h"

#include <nvml.h>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace zl {
namespace {

constexpr uint64_t kNvmlThermalBits =
    0x0000000000000020ULL | // SwThermalSlowdown
    0x0000000000000040ULL | // HwThermalSlowdown
    0x0000000000000080ULL;  // HwPowerBrakeSlowdown

double now_sec() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

} // namespace

HostMemoryInfo read_linux_host_memory() {
    HostMemoryInfo info;
    double mem_total_kib = 0.0, mem_avail_kib = 0.0, mem_free_kib = 0.0;
    bool has_avail = false;
    double swap_total_kib = 0.0, swap_free_kib = 0.0;

    std::ifstream meminfo("/proc/meminfo");
    std::string line;
    while (std::getline(meminfo, line)) {
        std::istringstream iss(line);
        std::string key;
        double val = 0.0;
        if (!(iss >> key >> val)) continue;
        if (key == "MemTotal:") mem_total_kib = val;
        else if (key == "MemAvailable:") { mem_avail_kib = val; has_avail = true; }
        else if (key == "MemFree:") mem_free_kib = val;
        else if (key == "SwapTotal:") swap_total_kib = val;
        else if (key == "SwapFree:") swap_free_kib = val;
    }

    double rss_kib = 0.0;
    std::ifstream status("/proc/self/status");
    while (std::getline(status, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            iss >> rss_kib;
            break;
        }
    }

    constexpr double kKiBToGiB = 1.0 / (1024.0 * 1024.0);
    info.phys_total_gib = mem_total_kib * kKiBToGiB;
    info.phys_avail_gib = (has_avail ? mem_avail_kib : mem_free_kib) * kKiBToGiB;
    info.swap_total_gib = swap_total_kib * kKiBToGiB;
    info.swap_free_gib = swap_free_kib * kKiBToGiB;
    info.commit_total_gib = info.phys_total_gib + info.swap_total_gib;
    info.commit_avail_gib = info.phys_avail_gib + info.swap_free_gib;
    info.process_rss_mib = rss_kib / 1024.0;
    return info;
}

ThermalPowerGuard::ThermalPowerGuard(
    int device_index,
    double max_power_limit_w,
    double max_core_temp_c,
    double max_mem_temp_c)
    : device_index_(device_index),
      max_power_limit_w_(max_power_limit_w),
      max_core_temp_c_(max_core_temp_c),
      max_mem_temp_c_(max_mem_temp_c) {
    nvmlReturn_t rc = nvmlInit_v2();
    if (rc != NVML_SUCCESS) {
        throw std::runtime_error("nvmlInit_v2 failed: " + std::string(nvmlErrorString(rc)));
    }
    nvml_initialized_ = true;
    nvmlDevice_t dev = nullptr;
    rc = nvmlDeviceGetHandleByIndex_v2(static_cast<unsigned int>(device_index_), &dev);
    if (rc != NVML_SUCCESS) {
        nvmlShutdown();
        nvml_initialized_ = false;
        throw std::runtime_error("nvmlDeviceGetHandleByIndex_v2 failed: " + std::string(nvmlErrorString(rc)));
    }
    nvml_handle_ = static_cast<void*>(dev);
}

ThermalPowerGuard::~ThermalPowerGuard() {
    if (nvml_initialized_) {
        nvmlShutdown();
        nvml_initialized_ = false;
        nvml_handle_ = nullptr;
    }
}

GPUSample ThermalPowerGuard::sample() const {
    GPUSample s;
    s.timestamp_s = now_sec();
    auto dev = static_cast<nvmlDevice_t>(nvml_handle_);

    nvmlTemperature_t core_req{};
    core_req.version = nvmlTemperature_v1;
    core_req.sensorType = NVML_TEMPERATURE_GPU;
    if (nvmlDeviceGetTemperatureV(dev, &core_req) == NVML_SUCCESS) {
        s.core_temp_ok = true;
        s.core_temp_c = static_cast<double>(core_req.temperature);
    }

    // nvidia-open 620.70.10 returns NVML_ERROR_NOT_SUPPORTED (rc=2) for memory temperature (Trap #34)
    nvmlTemperature_t mem_req{};
    mem_req.version = nvmlTemperature_v1;
    mem_req.sensorType = static_cast<nvmlTemperatureSensors_t>(1); // NVML_TEMPERATURE_MEMORY if supported
    nvmlReturn_t mem_rc = nvmlDeviceGetTemperatureV(dev, &mem_req);
    if (mem_rc == NVML_SUCCESS) {
        s.mem_temp_supported = true;
        s.mem_temp_c = static_cast<double>(mem_req.temperature);
        s.mem_temp_status = "ok";
    } else if (mem_rc == NVML_ERROR_NOT_SUPPORTED) {
        s.mem_temp_supported = false;
        s.mem_temp_status = "unavailable_rc2";
    } else {
        s.mem_temp_supported = false;
        s.mem_temp_status = "unavailable_rc" + std::to_string(static_cast<int>(mem_rc));
    }

    unsigned int p_mw = 0;
    if (nvmlDeviceGetPowerUsage(dev, &p_mw) == NVML_SUCCESS) {
        s.power_w = static_cast<double>(p_mw) / 1000.0;
    }
    unsigned int pl_mw = 0;
    if (nvmlDeviceGetPowerManagementLimit(dev, &pl_mw) == NVML_SUCCESS) {
        s.power_limit_ok = true;
        s.power_limit_w = static_cast<double>(pl_mw) / 1000.0;
    }

    nvmlMemory_t mem{};
    if (nvmlDeviceGetMemoryInfo(dev, &mem) == NVML_SUCCESS) {
        s.vram_used_mib = static_cast<double>(mem.used) / (1024.0 * 1024.0);
        s.vram_total_mib = static_cast<double>(mem.total) / (1024.0 * 1024.0);
    }

    unsigned long long reasons = 0;
    if (nvmlDeviceGetCurrentClocksEventReasons(dev, &reasons) == NVML_SUCCESS) {
        s.clock_event_flags = static_cast<uint64_t>(reasons);
        s.thermal_throttle_active = (s.clock_event_flags & kNvmlThermalBits) != 0;
    }
    return s;
}

void ThermalPowerGuard::validate_sample(const GPUSample& s) const {
    if (!s.power_limit_ok || s.power_limit_w <= 0.0) {
        throw ThermalPowerAbortError("Power limit read failed or returned <= 0 W (fail-closed)");
    }
    if (!s.core_temp_ok || s.core_temp_c <= 0.0) {
        throw ThermalPowerAbortError("Core temperature read failed or returned <= 0 C (fail-closed)");
    }
    if (s.power_limit_w > max_power_limit_w_) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
            "Power limit violation: %.2f W > %.2f W locked ceiling",
            s.power_limit_w, max_power_limit_w_);
        throw ThermalPowerAbortError(buf);
    }
    if (s.core_temp_c > max_core_temp_c_) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
            "Core thermal abort: %.1f C > %.1f C limit",
            s.core_temp_c, max_core_temp_c_);
        throw ThermalPowerAbortError(buf);
    }
    if (s.mem_temp_supported && s.mem_temp_c > max_mem_temp_c_) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
            "Memory thermal abort: %.1f C > %.1f C limit",
            s.mem_temp_c, max_mem_temp_c_);
        throw ThermalPowerAbortError(buf);
    }
}

GPUSample ThermalPowerGuard::assert_safe() const {
    GPUSample s = sample();
    validate_sample(s);
    return s;
}

} // namespace zl
