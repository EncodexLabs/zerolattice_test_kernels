#include "zl_kernels.h"

#include <atomic>
#include <cuda_runtime.h>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace zl {

namespace {
std::mutex g_scratch_mu;
std::vector<void**> g_scratch_slots;
std::atomic<bool> g_pdl_enabled{false};
std::atomic<int> g_gdp_1tok_vsplits{1};
} // namespace

void register_scratch_ptr(void** ptr_slot) {
    std::lock_guard<std::mutex> lk(g_scratch_mu);
    for (void** p : g_scratch_slots) {
        if (p == ptr_slot) return;
    }
    g_scratch_slots.push_back(ptr_slot);
}

void release_kernel_scratches() {
    std::lock_guard<std::mutex> lk(g_scratch_mu);
    for (void** slot : g_scratch_slots) {
        if (slot && *slot) {
            cudaFree(*slot);
            *slot = nullptr;
        }
    }
    g_scratch_slots.clear();
}

bool pdl_enabled_flag() {
    return g_pdl_enabled.load(std::memory_order_relaxed);
}

namespace k {

void set_pdl_enabled(bool enabled) {
    g_pdl_enabled.store(enabled, std::memory_order_relaxed);
}

bool is_pdl_enabled() {
    return g_pdl_enabled.load(std::memory_order_relaxed);
}

void set_gdp_1tok_vsplits(int vsplits) {
    if (vsplits != 0 && vsplits != 1 && vsplits != 4 && vsplits != 8) {
        throw std::invalid_argument("set_gdp_1tok_vsplits requires 0, 1, 4, or 8");
    }
    g_gdp_1tok_vsplits.store(vsplits, std::memory_order_relaxed);
}

int get_gdp_1tok_vsplits() {
    return g_gdp_1tok_vsplits.load(std::memory_order_relaxed);
}

} // namespace k

} // namespace zl
