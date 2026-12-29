cmake_minimum_required(VERSION 3.24)
project(zerolattice_test_kernels LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 120a)
endif()

find_package(CUDAToolkit REQUIRED)

# Strictly sm_120a (NO datacenter tcgen05/TMEM) and IEEE-exact FP32 GDP recurrence (fast-math flag forbidden!)
set(ZL_CUDA_FLAGS
    -O3
    --expt-relaxed-constexpr
    -diag-suppress=177
    -arch=sm_120a
)

set(ZL_CXX_FLAGS
    -O3
    -Wall
    -Wextra
    -Wno-unused-parameter
)

add_library(zerolattice_kernels_core STATIC
    src/telemetry.cpp
    src/zlbin_loader.cpp
    src/zl_runtime_helpers.cpp
    src/prefill_workspace.cpp
    kernels/zl_decode_dense.cu
    kernels/zl_lm_shortlist.cu
    kernels/zl_decode_moe.cu
    kernels/zl_gdp_dsa_zl2.cu
    kernels/zl_spec_verify.cu
    kernels/zl_mtp_1bit.cu
    kernels/zl_prefill.cu
)
target_include_directories(zerolattice_kernels_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels
    ${CUDAToolkit_INCLUDE_DIRS}
)
target_compile_options(zerolattice_kernels_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${ZL_CXX_FLAGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${ZL_CUDA_FLAGS}>
)
target_link_libraries(zerolattice_kernels_core PUBLIC
    CUDA::cudart
    CUDA::cuda_driver
    CUDA::cublasLt
    CUDA::nvml
    pthread
)

add_executable(test_kernels
    tests/test_kernels.cpp
    tests/test_kernels_refs.cpp
)
target_compile_options(test_kernels PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${ZL_CXX_FLAGS}>)
target_link_libraries(test_kernels PRIVATE zerolattice_kernels_core)
# Rename main() in synced canonical test_kernels_refs.cpp so test_kernels dispatches --synthetic or --refs
set_source_files_properties(tests/test_kernels_refs.cpp PROPERTIES
    COMPILE_DEFINITIONS "main=zl_refs_main"
)

add_executable(negative_controls
    tests/negative_controls.cpp
)
target_compile_options(negative_controls PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${ZL_CXX_FLAGS}>)
target_link_libraries(negative_controls PRIVATE zerolattice_kernels_core)

add_executable(kernel_profile_driver
    bench/kernel_profile_driver.cpp
)
target_compile_options(kernel_profile_driver PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${ZL_CXX_FLAGS}>)
target_link_libraries(kernel_profile_driver PRIVATE zerolattice_kernels_core)
