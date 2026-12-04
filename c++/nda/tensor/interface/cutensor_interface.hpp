// Copyright (c) 2024--present, The Simons Foundation
// This file is part of TRIQS/nda and is licensed under the Apache License, Version 2.0.
// SPDX-License-Identifier: Apache-2.0
// See LICENSE in the root of this distribution for details.

/**
 * @file
 * @brief Provides a C++ interface for various cuTENSOR routines.
 */

#pragma once

#include "../tools.hpp"

#include <complex>
#include <cstddef>
#include <cstdint>
#include <string_view>

// Forward declaration of the CUDA stream type (`cudaStream_t` is a `CUstream_st *`). This keeps the header independent
// of the CUDA headers.
struct CUstream_st;

namespace nda::tensor::device {

  void set_synchronization(bool do_sync) noexcept;
  bool get_synchronization() noexcept;

  /**
   * @addtogroup tensor_utils
   * @{
   */

  /**
   * @brief Autotuning modes for cuTENSOR plans.
   *
   * @details The modes map to `cutensorAutotuneMode_t` as follows:
   * - `autotune_mode::NONE` -> `CUTENSOR_AUTOTUNE_MODE_NONE` (use cuTENSOR's performance model)
   * - `autotune_mode::INCREMENTAL` -> `CUTENSOR_AUTOTUNE_MODE_INCREMENTAL` (the first `properties::incremental_count`
   *   calls of an operation try different kernels, later calls use the fastest one)
   *
   * Incremental autotuning does not guarantee bit-wise identical results between calls.
   */
  enum class autotune_mode : std::uint8_t { NONE, INCREMENTAL };

  /**
   * @brief Just-in-time compilation modes for cuTENSOR plans.
   *
   * @details The modes map to `cutensorJitMode_t` as follows:
   * - `jit_mode::NONE` -> `CUTENSOR_JIT_MODE_NONE`
   * - `jit_mode::DEFAULT` -> `CUTENSOR_JIT_MODE_DEFAULT` (compile a dedicated kernel when the plan is created, requires
   *   compute capability 8.0 or newer)
   */
  enum class jit_mode : std::uint8_t { NONE, DEFAULT };

  /**
   * @brief Workspace preferences for cuTENSOR plans.
   *
   * @details The preferences map to `cutensorWorksizePreference_t` as follows:
   * - `workspace_pref::MIN` -> `CUTENSOR_WORKSPACE_MIN`
   * - `workspace_pref::DEFAULT` -> `CUTENSOR_WORKSPACE_DEFAULT`
   * - `workspace_pref::MAX` -> `CUTENSOR_WORKSPACE_MAX`
   */
  enum class workspace_pref : std::uint8_t { MIN, DEFAULT, MAX };

  /**
   * @brief Compute descriptors for cuTENSOR operations.
   *
   * @details The descriptors map to `cutensorComputeDescriptor_t` as follows:
   * - `compute_desc::DEFAULT` -> `CUTENSOR_COMPUTE_DESC_32F` for `float` and `std::complex<float>` and
   *   `CUTENSOR_COMPUTE_DESC_64F` for `double` and `std::complex<double>`
   * - `compute_desc::F16` -> `CUTENSOR_COMPUTE_DESC_16F`
   * - `compute_desc::BF16` -> `CUTENSOR_COMPUTE_DESC_16BF`
   * - `compute_desc::TF32` -> `CUTENSOR_COMPUTE_DESC_TF32`
   * - `compute_desc::TF32X3` -> `CUTENSOR_COMPUTE_DESC_3XTF32`
   * - `compute_desc::F32` -> `CUTENSOR_COMPUTE_DESC_32F`
   * - `compute_desc::F64` -> `CUTENSOR_COMPUTE_DESC_64F`
   *
   * Which combinations of value type, operation and compute descriptor are supported is decided by cuTENSOR.
   */
  enum class compute_desc : std::uint8_t { DEFAULT, F16, BF16, TF32, TF32X3, F32, F64 };

  /**
   * @brief Optional properties of a cuTENSOR operation.
   *
   * @details All members except the stream determine the cuTENSOR plan and are part of the plan cache key.
   */
  struct properties {
    /// Autotuning mode.
    autotune_mode autotune = autotune_mode::NONE;

    /// Number of kernel candidates to try when `autotune == autotune_mode::INCREMENTAL`.
    std::int32_t incremental_count = 4;

    /// Just-in-time compilation mode.
    jit_mode jit = jit_mode::NONE;

    /// Workspace preference used to estimate the workspace size limit (ignored if `workspace_limit > 0`).
    workspace_pref workspace = workspace_pref::DEFAULT;

    /// Maximum workspace size in bytes that the plan may use (0: use the estimate for the workspace preference).
    std::uint64_t workspace_limit = 0;

    /// Compute descriptor.
    compute_desc compute = compute_desc::DEFAULT;

    /// CUDA stream (`cudaStream_t`) on which the operation is executed (`nullptr`: legacy default stream).
    CUstream_st *stream = nullptr;
  };

  /// Default capacity of the per-thread cuTENSOR plan cache.
  inline constexpr std::size_t default_plan_cache_capacity = 64;

  /// Statistics of the per-thread cuTENSOR plan cache.
  struct plan_cache_stats {
    /// Number of cached plans.
    std::size_t size = 0;

    /// Number of cache hits.
    std::size_t hits = 0;

    /// Number of cache misses.
    std::size_t misses = 0;
  };

  /**
   * @brief Set the capacity of the cuTENSOR plan cache of the calling thread.
   *
   * @details If the cache holds more plans than the new capacity, the least recently used ones are evicted. A capacity
   * of 0 disables the cache, i.e. every operation creates and destroys its own plan.
   *
   * @param n New capacity.
   */
  void set_plan_cache_capacity(std::size_t n);

  /// Get the capacity of the cuTENSOR plan cache of the calling thread.
  std::size_t get_plan_cache_capacity() noexcept;

  /// Destroy all plans in the cuTENSOR plan cache of the calling thread and reset its statistics.
  void clear_plan_cache();

  /// Get the statistics of the cuTENSOR plan cache of the calling thread.
  plan_cache_stats get_plan_cache_stats() noexcept;

  /** @} */

  void permute(float alpha, const_tensor_view<float> A, std::string_view idx_A, tensor_view<float> B, std::string_view idx_B,
               properties const &props = {});
  void permute(double alpha, const_tensor_view<double> A, std::string_view idx_A, tensor_view<double> B, std::string_view idx_B,
               properties const &props = {});
  void permute(std::complex<float> alpha, const_tensor_view<std::complex<float>> A, std::string_view idx_A, tensor_view<std::complex<float>> B,
               std::string_view idx_B, properties const &props = {});
  void permute(std::complex<double> alpha, const_tensor_view<std::complex<double>> A, std::string_view idx_A, tensor_view<std::complex<double>> B,
               std::string_view idx_B, properties const &props = {});

  void elementwise_binary(float alpha, const_tensor_view<float> A, std::string_view idx_A, float gamma, const_tensor_view<float> C,
                          std::string_view idx_C, tensor_view<float> D, binary_op op_AC = binary_op::SUM, properties const &props = {});
  void elementwise_binary(double alpha, const_tensor_view<double> A, std::string_view idx_A, double gamma, const_tensor_view<double> C,
                          std::string_view idx_C, tensor_view<double> D, binary_op op_AC = binary_op::SUM, properties const &props = {});
  void elementwise_binary(std::complex<float> alpha, const_tensor_view<std::complex<float>> A, std::string_view idx_A, std::complex<float> gamma,
                          const_tensor_view<std::complex<float>> C, std::string_view idx_C, tensor_view<std::complex<float>> D,
                          binary_op op_AC = binary_op::SUM, properties const &props = {});
  void elementwise_binary(std::complex<double> alpha, const_tensor_view<std::complex<double>> A, std::string_view idx_A, std::complex<double> gamma,
                          const_tensor_view<std::complex<double>> C, std::string_view idx_C, tensor_view<std::complex<double>> D,
                          binary_op op_AC = binary_op::SUM, properties const &props = {});

  void elementwise_trinary(float alpha, const_tensor_view<float> A, std::string_view idx_A, float beta, const_tensor_view<float> B,
                           std::string_view idx_B, float gamma, const_tensor_view<float> C, std::string_view idx_C, tensor_view<float> D,
                           binary_op op_AB = binary_op::SUM, binary_op op_ABC = binary_op::SUM, properties const &props = {});
  void elementwise_trinary(double alpha, const_tensor_view<double> A, std::string_view idx_A, double beta, const_tensor_view<double> B,
                           std::string_view idx_B, double gamma, const_tensor_view<double> C, std::string_view idx_C, tensor_view<double> D,
                           binary_op op_AB = binary_op::SUM, binary_op op_ABC = binary_op::SUM, properties const &props = {});
  void elementwise_trinary(std::complex<float> alpha, const_tensor_view<std::complex<float>> A, std::string_view idx_A, std::complex<float> beta,
                           const_tensor_view<std::complex<float>> B, std::string_view idx_B, std::complex<float> gamma,
                           const_tensor_view<std::complex<float>> C, std::string_view idx_C, tensor_view<std::complex<float>> D,
                           binary_op op_AB = binary_op::SUM, binary_op op_ABC = binary_op::SUM, properties const &props = {});
  void elementwise_trinary(std::complex<double> alpha, const_tensor_view<std::complex<double>> A, std::string_view idx_A, std::complex<double> beta,
                           const_tensor_view<std::complex<double>> B, std::string_view idx_B, std::complex<double> gamma,
                           const_tensor_view<std::complex<double>> C, std::string_view idx_C, tensor_view<std::complex<double>> D,
                           binary_op op_AB = binary_op::SUM, binary_op op_ABC = binary_op::SUM, properties const &props = {});

  void reduce(float alpha, const_tensor_view<float> A, std::string_view idx_A, float beta, const_tensor_view<float> C, std::string_view idx_C,
              tensor_view<float> D, binary_op op_reduce = binary_op::SUM, properties const &props = {});
  void reduce(double alpha, const_tensor_view<double> A, std::string_view idx_A, double beta, const_tensor_view<double> C, std::string_view idx_C,
              tensor_view<double> D, binary_op op_reduce = binary_op::SUM, properties const &props = {});
  void reduce(std::complex<float> alpha, const_tensor_view<std::complex<float>> A, std::string_view idx_A, std::complex<float> beta,
              const_tensor_view<std::complex<float>> C, std::string_view idx_C, tensor_view<std::complex<float>> D,
              binary_op op_reduce = binary_op::SUM, properties const &props = {});
  void reduce(std::complex<double> alpha, const_tensor_view<std::complex<double>> A, std::string_view idx_A, std::complex<double> beta,
              const_tensor_view<std::complex<double>> C, std::string_view idx_C, tensor_view<std::complex<double>> D,
              binary_op op_reduce = binary_op::SUM, properties const &props = {});

  void contract(float alpha, const_tensor_view<float> A, std::string_view idx_A, const_tensor_view<float> B, std::string_view idx_B, float beta,
                const_tensor_view<float> C, std::string_view idx_C, tensor_view<float> D, properties const &props = {});
  void contract(double alpha, const_tensor_view<double> A, std::string_view idx_A, const_tensor_view<double> B, std::string_view idx_B, double beta,
                const_tensor_view<double> C, std::string_view idx_C, tensor_view<double> D, properties const &props = {});
  void contract(std::complex<float> alpha, const_tensor_view<std::complex<float>> A, std::string_view idx_A, const_tensor_view<std::complex<float>> B,
                std::string_view idx_B, std::complex<float> beta, const_tensor_view<std::complex<float>> C, std::string_view idx_C,
                tensor_view<std::complex<float>> D, properties const &props = {});
  void contract(std::complex<double> alpha, const_tensor_view<std::complex<double>> A, std::string_view idx_A,
                const_tensor_view<std::complex<double>> B, std::string_view idx_B, std::complex<double> beta,
                const_tensor_view<std::complex<double>> C, std::string_view idx_C, tensor_view<std::complex<double>> D, properties const &props = {});

} // namespace nda::tensor::device
