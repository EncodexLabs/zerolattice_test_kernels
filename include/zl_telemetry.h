#pragma once

#include "zl_config.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace zl {

class ThermalPowerAbortError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct HostMemoryInfo {
    double phys_total_gib = 0.0;
    double phys_avail_gib = 0.0;
    double swap_total_gib = 0.0;
    double swap_free_gib = 0.0;
    double commit_total_gib = 0.0;
    double commit_avail_gib = 0.0;
    double process_rss_mib = 0.0;
};

struct GPUSample {
    double timestamp_s = 0.0;
    bool core_temp_ok = false;
    double core_temp_c = 0.0;
    bool mem_temp_supported = false;
    double mem_temp_c = 0.0;
    std::string mem_temp_status = "unavailable_rc2";
    double power_w = 0.0;
    bool power_limit_ok = false;
    double power_limit_w = 0.0;
    double vram_used_mib = 0.0;
    double vram_total_mib = 0.0;
    bool thermal_throttle_active = false;
    uint64_t clock_event_flags = 0;
};

HostMemoryInfo read_linux_host_memory();

class ThermalPowerGuard {
public:
    explicit ThermalPowerGuard(
        int device_index = 0,
        double max_power_limit_w = MAX_POWER_LIMIT_W,
        double max_core_temp_c = MAX_CORE_TEMP_C,
        double max_mem_temp_c = MAX_MEM_TEMP_C);
    ~ThermalPowerGuard();

    ThermalPowerGuard(const ThermalPowerGuard&) = delete;
    ThermalPowerGuard& operator=(const ThermalPowerGuard&) = delete;

    GPUSample sample() const;
    GPUSample assert_safe() const;
    void validate_sample(const GPUSample& s) const;

private:
    int device_index_ = 0;
    double max_power_limit_w_ = MAX_POWER_LIMIT_W;
    double max_core_temp_c_ = MAX_CORE_TEMP_C;
    double max_mem_temp_c_ = MAX_MEM_TEMP_C;
    void* nvml_handle_ = nullptr;
    bool nvml_initialized_ = false;
};

} // namespace zl
