// Copyright (c) 2024--present, The Simons Foundation
// This file is part of TRIQS/nda and is licensed under the Apache License, Version 2.0.
// SPDX-License-Identifier: Apache-2.0
// See LICENSE in the root of this distribution for details.

/**
 * @file
 * @brief Implementation details for tensor/interface/cutensor_interface.hpp.
 */

#include "./cutensor_interface.hpp"
#include "../tools.hpp"
#include "../../concepts.hpp"
#include "../../device.hpp"
#include "../../exceptions.hpp"

#include <cuda_runtime.h>
#include <cutensor.h>

#include <algorithm>
#include <array>
#include <bit>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nda::tensor::device {

  // File-local synchronization flag, exposed via the get/set functions below (matches the BLAS interface pattern).
  thread_local bool synchronize = true; // NOLINT (per-thread option is on purpose)
  void set_synchronization(bool do_sync) noexcept { synchronize = do_sync; }
  bool get_synchronization() noexcept { return synchronize; }

  // Get the cutensor handle.
  cutensorHandle_t &get_handle() {
    struct handle_storage_t { // RAII for handle
      handle_storage_t() { cutensorCreate(&handle); }
      ~handle_storage_t() { cutensorDestroy(handle); }
      cutensorHandle_t handle = {};
    };
    static auto sto = handle_storage_t{};
    return sto.handle;
  }

  // Anonymous namespace for local functions.
  namespace {

    // Check the success of a cutensor operation.
    void cutensor_error_check(cutensorStatus_t status, std::string_view func) {
      if (status != CUTENSOR_STATUS_SUCCESS) {
        NDA_RUNTIME_ERROR << "cuTENSOR runtime error in function " << func << "\n"
                          << " cutensorStatus_t: " << status << "\n"
                          << " cutensorGetErrorString: " << cutensorGetErrorString(status) << "\n";
      }
    }

    // Cuda data type conversion.
    template <typename T, typename U = std::remove_const_t<T>>
    constexpr auto cuda_data_type() {
      if constexpr (std::is_same_v<U, float>) {
        return CUTENSOR_R_32F;
      } else if constexpr (std::is_same_v<U, double>) {
        return CUTENSOR_R_64F;
      } else if constexpr (std::is_same_v<U, std::complex<float>>) {
        return CUTENSOR_C_32F;
      } else if constexpr (std::is_same_v<U, std::complex<double>>) {
        return CUTENSOR_C_64F;
      }
    }

    // Map compute_desc enum to cuTENSOR compute descriptor (the descriptors are runtime constants).
    template <typename T, typename U = std::remove_const_t<T>>
    cutensorComputeDescriptor_t to_cutensor_compute(compute_desc c) {
      switch (c) {
        case compute_desc::F16: return CUTENSOR_COMPUTE_DESC_16F;
        case compute_desc::BF16: return CUTENSOR_COMPUTE_DESC_16BF;
        case compute_desc::TF32: return CUTENSOR_COMPUTE_DESC_TF32;
        case compute_desc::TF32X3: return CUTENSOR_COMPUTE_DESC_3XTF32;
        case compute_desc::F32: return CUTENSOR_COMPUTE_DESC_32F;
        case compute_desc::F64: return CUTENSOR_COMPUTE_DESC_64F;
        default: return AnyOf<U, float, std::complex<float>> ? CUTENSOR_COMPUTE_DESC_32F : CUTENSOR_COMPUTE_DESC_64F; // compute_desc::DEFAULT
      }
    }

    // Map autotune_mode enum to cuTENSOR autotune mode.
    cutensorAutotuneMode_t to_cutensor(autotune_mode m) {
      return m == autotune_mode::INCREMENTAL ? CUTENSOR_AUTOTUNE_MODE_INCREMENTAL : CUTENSOR_AUTOTUNE_MODE_NONE;
    }

    // Map jit_mode enum to cuTENSOR JIT mode.
    cutensorJitMode_t to_cutensor(jit_mode m) { return m == jit_mode::DEFAULT ? CUTENSOR_JIT_MODE_DEFAULT : CUTENSOR_JIT_MODE_NONE; }

    // Map workspace_pref enum to cuTENSOR workspace preference.
    cutensorWorksizePreference_t to_cutensor(workspace_pref p) {
      switch (p) {
        case workspace_pref::MIN: return CUTENSOR_WORKSPACE_MIN;
        case workspace_pref::MAX: return CUTENSOR_WORKSPACE_MAX;
        default: return CUTENSOR_WORKSPACE_DEFAULT;
      }
    }

    // Largest power-of-two divisor of the pointer address, capped at 256 (cudaMalloc default alignment).
    // Capping the shift count also covers p == nullptr, where countr_zero returns the full width.
    template <typename T>
    std::uint32_t find_alignment(T *p) {
      auto const x = reinterpret_cast<std::uintptr_t>(p); // NOLINT (reinterpret_cast is necessary here)
      return std::uint32_t{1} << std::min(std::countr_zero(x), 8);
    }

    // Convert an index string to a vector of int32_t mode labels for cuTENSOR.
    auto to_modes(std::string_view idx) { return std::vector<std::int32_t>(idx.begin(), idx.end()); }

    // Map unary_op enum to cuTENSOR unary operator.
    // clang-format off
    cutensorOperator_t to_cutensor_unary_op(unary_op op) {
      switch (op) {
        case unary_op::IDENTITY:  return CUTENSOR_OP_IDENTITY;
        case unary_op::SQRT:      return CUTENSOR_OP_SQRT;
        case unary_op::RELU:      return CUTENSOR_OP_RELU;
        case unary_op::CONJ:      return CUTENSOR_OP_CONJ;
        case unary_op::RCP:       return CUTENSOR_OP_RCP;
        case unary_op::SIGMOID:   return CUTENSOR_OP_SIGMOID;
        case unary_op::TANH:      return CUTENSOR_OP_TANH;
        case unary_op::EXP:       return CUTENSOR_OP_EXP;
        case unary_op::LOG:       return CUTENSOR_OP_LOG;
        case unary_op::ABS:       return CUTENSOR_OP_ABS;
        case unary_op::NEG:       return CUTENSOR_OP_NEG;
        case unary_op::SIN:       return CUTENSOR_OP_SIN;
        case unary_op::COS:       return CUTENSOR_OP_COS;
        case unary_op::TAN:       return CUTENSOR_OP_TAN;
        case unary_op::SINH:      return CUTENSOR_OP_SINH;
        case unary_op::COSH:      return CUTENSOR_OP_COSH;
        case unary_op::ASIN:      return CUTENSOR_OP_ASIN;
        case unary_op::ACOS:      return CUTENSOR_OP_ACOS;
        case unary_op::ATAN:      return CUTENSOR_OP_ATAN;
        case unary_op::ASINH:     return CUTENSOR_OP_ASINH;
        case unary_op::ACOSH:     return CUTENSOR_OP_ACOSH;
        case unary_op::ATANH:     return CUTENSOR_OP_ATANH;
        case unary_op::CEIL:      return CUTENSOR_OP_CEIL;
        case unary_op::FLOOR:     return CUTENSOR_OP_FLOOR;
        case unary_op::MISH:      return CUTENSOR_OP_MISH;
        case unary_op::SWISH:     return CUTENSOR_OP_SWISH;
        case unary_op::SOFT_PLUS: return CUTENSOR_OP_SOFT_PLUS;
        case unary_op::SOFT_SIGN: return CUTENSOR_OP_SOFT_SIGN;
        default: NDA_RUNTIME_ERROR << "nda::tensor::cutensor: unary_op has no cuTENSOR equivalent";
      }
    }
    // clang-format on

    // Map binary_op enum to cuTENSOR binary operator.
    cutensorOperator_t to_cutensor_binary_op(binary_op op) {
      switch (op) {
        case binary_op::SUM: return CUTENSOR_OP_ADD;
        case binary_op::PROD: return CUTENSOR_OP_MUL;
        case binary_op::MAX: return CUTENSOR_OP_MAX;
        case binary_op::MIN: return CUTENSOR_OP_MIN;
        default: NDA_RUNTIME_ERROR << "nda::tensor::cutensor: binary_op has no cuTENSOR equivalent";
      }
    }

    // Create a tensor descriptor from a tensor view.
    template <typename T>
    auto create_tensor_desc(tensor_view<T> tv) {
      cutensorTensorDescriptor_t desc{};
      auto status = cutensorCreateTensorDescriptor(get_handle(), &desc, static_cast<std::uint32_t>(tv.ndim), tv.extents, tv.strides,
                                                   cuda_data_type<T>(), find_alignment(tv.data));
      cutensor_error_check(status, "cutensorCreateTensorDescriptor");
      return desc;
    }

    // Owner of all cuTENSOR objects that belong to one execution plan.
    struct plan_entry {
      // Tensor descriptors of the operands (unused slots are nullptr).
      std::array<cutensorTensorDescriptor_t, 4> descs{};

      // Operation descriptor.
      cutensorOperationDescriptor_t op_desc{};

      // Plan preference.
      cutensorPlanPreference_t pref{};

      // Execution plan.
      cutensorPlan_t plan{};

      // Workspace size limit passed to cutensorCreatePlan.
      std::uint64_t ws_limit = 0;

      // Workspace size required by the current plan.
      std::uint64_t ws_size = 0;

      // Number of plan re-creations left for incremental autotuning.
      std::int32_t tune_remaining = 0;

      plan_entry()                              = default;
      plan_entry(plan_entry const &)            = delete;
      plan_entry &operator=(plan_entry const &) = delete;

      // The status codes are ignored since the destructor may run at thread or program exit.
      ~plan_entry() {
        if (plan != nullptr) cutensorDestroyPlan(plan);
        if (pref != nullptr) cutensorDestroyPlanPreference(pref);
        if (op_desc != nullptr) cutensorDestroyOperationDescriptor(op_desc);
        for (auto desc : descs) {
          if (desc != nullptr) cutensorDestroyTensorDescriptor(desc);
        }
      }
    };

    // Create a new execution plan for a plan entry, replace the old plan and query its required workspace.
    void create_plan(plan_entry &e) {
      auto &handle        = get_handle();
      cutensorPlan_t plan = {};
      cutensor_error_check(cutensorCreatePlan(handle, &plan, e.op_desc, e.pref, e.ws_limit), "cutensorCreatePlan");

      std::uint64_t ws_size = 0;
      auto status           = cutensorPlanGetAttribute(handle, plan, CUTENSOR_PLAN_REQUIRED_WORKSPACE, &ws_size, sizeof(ws_size));
      if (status != CUTENSOR_STATUS_SUCCESS) {
        cutensorDestroyPlan(plan);
        cutensor_error_check(status, "cutensorPlanGetAttribute");
      }

      if (e.plan != nullptr) cutensorDestroyPlan(e.plan);
      e.plan    = plan;
      e.ws_size = ws_size;
    }

    // Create the plan preference, determine the workspace size limit and create the first plan of a plan entry whose
    // operation descriptor has already been created.
    void init_plan(plan_entry &e, properties const &props) {
      auto &handle = get_handle();

      // plan preference
      cutensor_error_check(cutensorCreatePlanPreference(handle, &e.pref, CUTENSOR_ALGO_DEFAULT, to_cutensor(props.jit)),
                           "cutensorCreatePlanPreference");
      if (props.autotune != autotune_mode::NONE) {
        auto const mode = to_cutensor(props.autotune);
        cutensor_error_check(cutensorPlanPreferenceSetAttribute(handle, e.pref, CUTENSOR_PLAN_PREFERENCE_AUTOTUNE_MODE, &mode, sizeof(mode)),
                             "cutensorPlanPreferenceSetAttribute");
        auto const count = props.incremental_count;
        cutensor_error_check(cutensorPlanPreferenceSetAttribute(handle, e.pref, CUTENSOR_PLAN_PREFERENCE_INCREMENTAL_COUNT, &count, sizeof(count)),
                             "cutensorPlanPreferenceSetAttribute");
        e.tune_remaining = std::max(count, std::int32_t{0});
      }

      // workspace size limit
      if (props.workspace_limit > 0) {
        e.ws_limit = props.workspace_limit;
      } else {
        cutensor_error_check(cutensorEstimateWorkspaceSize(handle, e.op_desc, e.pref, to_cutensor(props.workspace), &e.ws_limit),
                             "cutensorEstimateWorkspaceSize");
      }

      create_plan(e);
    }

    // Least recently used cache of cuTENSOR execution plans.
    class plan_cache {
      public:
      // Get the plan entry for the given key and move it to the front. On a miss, a new entry is initialized by calling
      // `build` and inserted. If the cache is disabled, the new entry is stored in `tmp` instead and the caller owns it.
      template <typename F>
      plan_entry &acquire(std::string_view key, std::unique_ptr<plan_entry> &tmp, F &&build) {
        if (auto it = map_.find(key); it != map_.end()) {
          ++hits_;
          lru_.splice(lru_.begin(), lru_, it->second);
          auto &e = *it->second->second;
          // incremental autotuning: every cutensorCreatePlan call tries the next kernel candidate, the last one uses the fastest
          if (e.tune_remaining > 0) {
            create_plan(e);
            --e.tune_remaining;
          }
          return e;
        }

        ++misses_;
        auto e = std::make_unique<plan_entry>();
        build(*e);
        if (capacity_ == 0) {
          tmp = std::move(e);
          return *tmp;
        }
        lru_.emplace_front(std::string{key}, std::move(e));
        map_.emplace(lru_.front().first, lru_.begin());
        evict(capacity_);
        return *lru_.front().second;
      }

      // Set the capacity and evict the least recently used entries if necessary.
      void set_capacity(std::size_t n) {
        capacity_ = n;
        evict(n);
      }

      // Get the capacity.
      [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }

      // Remove all entries and reset the statistics.
      void clear() {
        map_.clear();
        lru_.clear();
        hits_   = 0;
        misses_ = 0;
      }

      // Get the statistics.
      [[nodiscard]] plan_cache_stats stats() const noexcept { return {.size = lru_.size(), .hits = hits_, .misses = misses_}; }

      private:
      // Evict the least recently used entries until at most n entries are left.
      void evict(std::size_t n) {
        while (lru_.size() > n) {
          map_.erase(std::string_view{lru_.back().first});
          lru_.pop_back();
        }
      }

      // Entries ordered from most to least recently used.
      std::list<std::pair<std::string, std::unique_ptr<plan_entry>>> lru_;

      // Map from keys (views into the strings stored in the list nodes) to list entries.
      std::unordered_map<std::string_view, decltype(lru_)::iterator> map_;

      std::size_t capacity_ = default_plan_cache_capacity;
      std::size_t hits_     = 0;
      std::size_t misses_   = 0;
    };

    // Get the plan cache of the calling thread.
    plan_cache &get_cache() {
      thread_local plan_cache cache; // NOLINT (per-thread cache is on purpose)
      return cache;
    }

    // Kinds of cuTENSOR operations.
    enum class op_kind : std::uint8_t { PERMUTE, ELEMENTWISE_BINARY, ELEMENTWISE_TRINARY, REDUCE, CONTRACT };

    // Append the object representation of n trivially copyable values to a plan cache key.
    template <typename T>
      requires std::is_trivially_copyable_v<T>
    void append_to_key(std::string &key, T const *p, std::size_t n) {
      key.append(reinterpret_cast<char const *>(p), n * sizeof(T)); // NOLINT (reinterpret_cast is necessary here)
    }

    // Append the object representation of a trivially copyable value to a plan cache key.
    template <typename T>
      requires std::is_trivially_copyable_v<T>
    void append_to_key(std::string &key, T const &x) {
      append_to_key(key, &x, 1);
    }

    // Start a new plan cache key with the parameters that are common to all operations (reuses a thread-local buffer).
    std::string &start_key(op_kind kind, cutensorDataType_t data_type, properties const &props) {
      thread_local std::string key; // NOLINT (per-thread buffer is on purpose)
      key.clear();
      append_to_key(key, kind);
      append_to_key(key, data_type);
      append_to_key(key, props.compute);
      append_to_key(key, props.autotune);
      append_to_key(key, props.autotune == autotune_mode::NONE ? std::int32_t{0} : props.incremental_count);
      append_to_key(key, props.jit);
      append_to_key(key, props.workspace_limit > 0 ? workspace_pref::DEFAULT : props.workspace);
      append_to_key(key, props.workspace_limit);
      return key;
    }

    // Append everything that determines the tensor descriptor and the modes of an operand to a plan cache key.
    template <typename T>
    void append_to_key(std::string &key, tensor_view<T> tv, std::string_view idx) {
      append_to_key(key, tv.ndim);
      if (tv.ndim > 0) {
        append_to_key(key, tv.extents, static_cast<std::size_t>(tv.ndim));
        append_to_key(key, tv.strides, static_cast<std::size_t>(tv.ndim));
      }
      append_to_key(key, find_alignment(tv.data));
      append_to_key(key, tv.op);
      append_to_key(key, idx.size());
      key.append(idx);
    }

    // Device workspace that is allocated and freed in stream order.
    class workspace_guard {
      public:
      workspace_guard(std::uint64_t size, cudaStream_t stream) : stream_(stream) {
        if (size > 0) device_error_check(cudaMallocAsync(&ptr_, size, stream_), "cudaMallocAsync");
      }

      workspace_guard(workspace_guard const &)            = delete;
      workspace_guard &operator=(workspace_guard const &) = delete;

      // The status code is ignored since the destructor only runs if the workspace has not been released.
      ~workspace_guard() {
        if (ptr_ != nullptr) cudaFreeAsync(ptr_, stream_);
      }

      // Get the pointer to the workspace.
      [[nodiscard]] void *get() const noexcept { return ptr_; }

      // Free the workspace in stream order.
      void release() {
        if (ptr_ != nullptr) device_error_check(cudaFreeAsync(std::exchange(ptr_, nullptr), stream_), "cudaFreeAsync");
      }

      private:
      cudaStream_t stream_ = nullptr;
      void *ptr_           = nullptr;
    };

    // Synchronize the given stream (or the device if the stream is the legacy default stream).
    void stream_sync(bool do_sync, cudaStream_t stream, std::string_view func) {
      if (stream == nullptr) {
        cuda_device_sync(do_sync, func);
        return;
      }
      if (!do_sync) return;
      std::string msg = "cudaStreamSynchronize failed after call to ";
      msg.append(func);
      device_error_check(cudaStreamSynchronize(stream), std::move(msg));
    }

    // Helper function to call the cuTENSOR permutation routine: B = alpha * opA(A).
    template <typename T>
    void permute_impl(T alpha, const_tensor_view<T> A, std::string_view idx_A, tensor_view<T> B, std::string_view idx_B, properties const &props) {
      auto &handle = get_handle();

      // build the plan cache key
      auto &key = start_key(op_kind::PERMUTE, cuda_data_type<T>(), props);
      append_to_key(key, A, idx_A);
      append_to_key(key, B, idx_B);

      // get the plan from the cache or create a new one
      std::unique_ptr<plan_entry> tmp;
      auto &e = get_cache().acquire(key, tmp, [&](plan_entry &entry) {
        entry.descs[0] = create_tensor_desc(A);
        entry.descs[1] = create_tensor_desc(B);
        auto modes_A   = to_modes(idx_A);
        auto modes_B   = to_modes(idx_B);
        cutensor_error_check(cutensorCreatePermutation(handle, &entry.op_desc, entry.descs[0], modes_A.data(), to_cutensor_unary_op(A.op),
                                                       entry.descs[1], modes_B.data(), to_cutensor_compute<T>(props.compute)),
                             "cutensorCreatePermutation");
        init_plan(entry, props);
      });

      // execute permutation
      cutensor_error_check(cutensorPermute(handle, e.plan, cuscalar(alpha), A.data, B.data, props.stream), "cutensorPermute");

      // synchronize
      stream_sync(synchronize, props.stream, "cutensorPermute");
    }

    // Helper function to call the cuTENSOR elementwise binary routine: D = op_AC(alpha * op_A(A), gamma * op_C(C)).
    // D must have the same descriptor (shape/strides) as C but may point to different memory.
    template <typename T>
    void elementwise_binary_impl(T alpha, const_tensor_view<T> A, std::string_view idx_A, T gamma, const_tensor_view<T> C, std::string_view idx_C,
                                 tensor_view<T> D, binary_op op_AC, properties const &props) {
      auto &handle = get_handle();

      // build the plan cache key (D has same modes as C)
      auto &key = start_key(op_kind::ELEMENTWISE_BINARY, cuda_data_type<T>(), props);
      append_to_key(key, op_AC);
      append_to_key(key, A, idx_A);
      append_to_key(key, C, idx_C);
      append_to_key(key, D, idx_C);

      // get the plan from the cache or create a new one
      std::unique_ptr<plan_entry> tmp;
      auto &e = get_cache().acquire(key, tmp, [&](plan_entry &entry) {
        entry.descs[0] = create_tensor_desc(A);
        entry.descs[1] = create_tensor_desc(C);
        entry.descs[2] = create_tensor_desc(D);
        auto modes_A   = to_modes(idx_A);
        auto modes_C   = to_modes(idx_C);
        cutensor_error_check(cutensorCreateElementwiseBinary(handle, &entry.op_desc, entry.descs[0], modes_A.data(), to_cutensor_unary_op(A.op),
                                                             entry.descs[1], modes_C.data(), to_cutensor_unary_op(C.op), entry.descs[2],
                                                             modes_C.data(), to_cutensor_binary_op(op_AC), to_cutensor_compute<T>(props.compute)),
                             "cutensorCreateElementwiseBinary");
        init_plan(entry, props);
      });

      // execute elementwise binary
      cutensor_error_check(cutensorElementwiseBinaryExecute(handle, e.plan, cuscalar(alpha), A.data, cuscalar(gamma), C.data, D.data, props.stream),
                           "cutensorElementwiseBinaryExecute");

      // synchronize
      stream_sync(synchronize, props.stream, "cutensorElementwiseBinaryExecute");
    }

    // Helper function to call the cuTENSOR elementwise trinary routine: D = op_ABC(op_AB(alpha * op_A(A), beta * op_B(B)), gamma * op_C(C)).
    // D must have the same descriptor (shape/strides) as C but may point to different memory.
    template <typename T>
    void elementwise_trinary_impl(T alpha, const_tensor_view<T> A, std::string_view idx_A, T beta, const_tensor_view<T> B, std::string_view idx_B,
                                  T gamma, const_tensor_view<T> C, std::string_view idx_C, tensor_view<T> D, binary_op op_AB, binary_op op_ABC,
                                  properties const &props) {
      auto &handle = get_handle();

      // build the plan cache key (D has same modes as C)
      auto &key = start_key(op_kind::ELEMENTWISE_TRINARY, cuda_data_type<T>(), props);
      append_to_key(key, op_AB);
      append_to_key(key, op_ABC);
      append_to_key(key, A, idx_A);
      append_to_key(key, B, idx_B);
      append_to_key(key, C, idx_C);
      append_to_key(key, D, idx_C);

      // get the plan from the cache or create a new one
      std::unique_ptr<plan_entry> tmp;
      auto &e = get_cache().acquire(key, tmp, [&](plan_entry &entry) {
        entry.descs[0] = create_tensor_desc(A);
        entry.descs[1] = create_tensor_desc(B);
        entry.descs[2] = create_tensor_desc(C);
        entry.descs[3] = create_tensor_desc(D);
        auto modes_A   = to_modes(idx_A);
        auto modes_B   = to_modes(idx_B);
        auto modes_C   = to_modes(idx_C);
        cutensor_error_check(cutensorCreateElementwiseTrinary(
                                handle, &entry.op_desc, entry.descs[0], modes_A.data(), to_cutensor_unary_op(A.op), entry.descs[1], modes_B.data(),
                                to_cutensor_unary_op(B.op), entry.descs[2], modes_C.data(), to_cutensor_unary_op(C.op), entry.descs[3],
                                modes_C.data(), to_cutensor_binary_op(op_AB), to_cutensor_binary_op(op_ABC), to_cutensor_compute<T>(props.compute)),
                             "cutensorCreateElementwiseTrinary");
        init_plan(entry, props);
      });

      // execute elementwise trinary
      cutensor_error_check(cutensorElementwiseTrinaryExecute(handle, e.plan, cuscalar(alpha), A.data, cuscalar(beta), B.data, cuscalar(gamma), C.data,
                                                             D.data, props.stream),
                           "cutensorElementwiseTrinaryExecute");

      // synchronize
      stream_sync(synchronize, props.stream, "cutensorElementwiseTrinaryExecute");
    }

    // Helper function to call the cuTENSOR reduction routine: D = alpha * opReduce(op_A(A)) + beta * op_C(C).
    // D must have the same descriptor (shape/strides) as C but may point to different memory.
    // The modes of C/D must be a subset of the modes of A. The modes in A but not in C are reduced.
    template <typename T>
    void reduce_impl(T alpha, const_tensor_view<T> A, std::string_view idx_A, T beta, const_tensor_view<T> C, std::string_view idx_C,
                     tensor_view<T> D, binary_op op_reduce, properties const &props) {
      auto &handle = get_handle();

      // build the plan cache key (D has same modes as C)
      auto &key = start_key(op_kind::REDUCE, cuda_data_type<T>(), props);
      append_to_key(key, op_reduce);
      append_to_key(key, A, idx_A);
      append_to_key(key, C, idx_C);
      append_to_key(key, D, idx_C);

      // get the plan from the cache or create a new one
      std::unique_ptr<plan_entry> tmp;
      auto &e = get_cache().acquire(key, tmp, [&](plan_entry &entry) {
        entry.descs[0] = create_tensor_desc(A);
        entry.descs[1] = create_tensor_desc(C);
        entry.descs[2] = create_tensor_desc(D);
        auto modes_A   = to_modes(idx_A);
        auto modes_C   = to_modes(idx_C);
        cutensor_error_check(cutensorCreateReduction(handle, &entry.op_desc, entry.descs[0], modes_A.data(), to_cutensor_unary_op(A.op),
                                                     entry.descs[1], modes_C.data(), to_cutensor_unary_op(C.op), entry.descs[2], modes_C.data(),
                                                     to_cutensor_binary_op(op_reduce), to_cutensor_compute<T>(props.compute)),
                             "cutensorCreateReduction");
        init_plan(entry, props);
      });

      // execute reduction
      auto ws = workspace_guard{e.ws_size, props.stream};
      cutensor_error_check(cutensorReduce(handle, e.plan, cuscalar(alpha), A.data, cuscalar(beta), C.data, D.data, ws.get(), e.ws_size, props.stream),
                           "cutensorReduce");
      ws.release();

      // synchronize
      stream_sync(synchronize, props.stream, "cutensorReduce");
    }

    // Helper function to call the cuTENSOR contraction routine: D = alpha * op_A(A) * op_B(B) + beta * op_C(C).
    // D must have the same descriptor (shape/strides) as C but may point to different memory.
    template <typename T>
    void contract_impl(T alpha, const_tensor_view<T> A, std::string_view idx_A, const_tensor_view<T> B, std::string_view idx_B, T beta,
                       const_tensor_view<T> C, std::string_view idx_C, tensor_view<T> D, properties const &props) {
      auto &handle = get_handle();

      // build the plan cache key (D has same modes as C)
      auto &key = start_key(op_kind::CONTRACT, cuda_data_type<T>(), props);
      append_to_key(key, A, idx_A);
      append_to_key(key, B, idx_B);
      append_to_key(key, C, idx_C);
      append_to_key(key, D, idx_C);

      // get the plan from the cache or create a new one
      std::unique_ptr<plan_entry> tmp;
      auto &e = get_cache().acquire(key, tmp, [&](plan_entry &entry) {
        entry.descs[0] = create_tensor_desc(A);
        entry.descs[1] = create_tensor_desc(B);
        entry.descs[2] = create_tensor_desc(C);
        entry.descs[3] = create_tensor_desc(D);
        auto modes_A   = to_modes(idx_A);
        auto modes_B   = to_modes(idx_B);
        auto modes_C   = to_modes(idx_C);
        cutensor_error_check(cutensorCreateContraction(handle, &entry.op_desc, entry.descs[0], modes_A.data(), to_cutensor_unary_op(A.op),
                                                       entry.descs[1], modes_B.data(), to_cutensor_unary_op(B.op), entry.descs[2], modes_C.data(),
                                                       to_cutensor_unary_op(C.op), entry.descs[3], modes_C.data(),
                                                       to_cutensor_compute<T>(props.compute)),
                             "cutensorCreateContraction");
        init_plan(entry, props);
      });

      // execute contraction
      auto ws = workspace_guard{e.ws_size, props.stream};
      cutensor_error_check(
         cutensorContract(handle, e.plan, cuscalar(alpha), A.data, B.data, cuscalar(beta), C.data, D.data, ws.get(), e.ws_size, props.stream),
         "cutensorContract");
      ws.release();

      // synchronize
      stream_sync(synchronize, props.stream, "cutensorContract");
    }

  } // namespace

  // plan cache
  void set_plan_cache_capacity(std::size_t n) { get_cache().set_capacity(n); }
  std::size_t get_plan_cache_capacity() noexcept { return get_cache().capacity(); }
  void clear_plan_cache() { get_cache().clear(); }
  plan_cache_stats get_plan_cache_stats() noexcept { return get_cache().stats(); }

  // permute
  void permute(float alpha, const_tensor_view<float> A, std::string_view idx_A, tensor_view<float> B, std::string_view idx_B,
               properties const &props) {
    permute_impl(alpha, A, idx_A, B, idx_B, props);
  }
  void permute(double alpha, const_tensor_view<double> A, std::string_view idx_A, tensor_view<double> B, std::string_view idx_B,
               properties const &props) {
    permute_impl(alpha, A, idx_A, B, idx_B, props);
  }
  void permute(std::complex<float> alpha, const_tensor_view<std::complex<float>> A, std::string_view idx_A, tensor_view<std::complex<float>> B,
               std::string_view idx_B, properties const &props) {
    permute_impl(alpha, A, idx_A, B, idx_B, props);
  }
  void permute(std::complex<double> alpha, const_tensor_view<std::complex<double>> A, std::string_view idx_A, tensor_view<std::complex<double>> B,
               std::string_view idx_B, properties const &props) {
    permute_impl(alpha, A, idx_A, B, idx_B, props);
  }

  // elementwise_binary
  void elementwise_binary(float alpha, const_tensor_view<float> A, std::string_view idx_A, float gamma, const_tensor_view<float> C,
                          std::string_view idx_C, tensor_view<float> D, binary_op op_AC, properties const &props) {
    elementwise_binary_impl(alpha, A, idx_A, gamma, C, idx_C, D, op_AC, props);
  }
  void elementwise_binary(double alpha, const_tensor_view<double> A, std::string_view idx_A, double gamma, const_tensor_view<double> C,
                          std::string_view idx_C, tensor_view<double> D, binary_op op_AC, properties const &props) {
    elementwise_binary_impl(alpha, A, idx_A, gamma, C, idx_C, D, op_AC, props);
  }
  void elementwise_binary(std::complex<float> alpha, const_tensor_view<std::complex<float>> A, std::string_view idx_A, std::complex<float> gamma,
                          const_tensor_view<std::complex<float>> C, std::string_view idx_C, tensor_view<std::complex<float>> D, binary_op op_AC,
                          properties const &props) {
    elementwise_binary_impl(alpha, A, idx_A, gamma, C, idx_C, D, op_AC, props);
  }
  void elementwise_binary(std::complex<double> alpha, const_tensor_view<std::complex<double>> A, std::string_view idx_A, std::complex<double> gamma,
                          const_tensor_view<std::complex<double>> C, std::string_view idx_C, tensor_view<std::complex<double>> D, binary_op op_AC,
                          properties const &props) {
    elementwise_binary_impl(alpha, A, idx_A, gamma, C, idx_C, D, op_AC, props);
  }

  // elementwise_trinary
  void elementwise_trinary(float alpha, const_tensor_view<float> A, std::string_view idx_A, float beta, const_tensor_view<float> B,
                           std::string_view idx_B, float gamma, const_tensor_view<float> C, std::string_view idx_C, tensor_view<float> D,
                           binary_op op_AB, binary_op op_ABC, properties const &props) {
    elementwise_trinary_impl(alpha, A, idx_A, beta, B, idx_B, gamma, C, idx_C, D, op_AB, op_ABC, props);
  }
  void elementwise_trinary(double alpha, const_tensor_view<double> A, std::string_view idx_A, double beta, const_tensor_view<double> B,
                           std::string_view idx_B, double gamma, const_tensor_view<double> C, std::string_view idx_C, tensor_view<double> D,
                           binary_op op_AB, binary_op op_ABC, properties const &props) {
    elementwise_trinary_impl(alpha, A, idx_A, beta, B, idx_B, gamma, C, idx_C, D, op_AB, op_ABC, props);
  }
  void elementwise_trinary(std::complex<float> alpha, const_tensor_view<std::complex<float>> A, std::string_view idx_A, std::complex<float> beta,
                           const_tensor_view<std::complex<float>> B, std::string_view idx_B, std::complex<float> gamma,
                           const_tensor_view<std::complex<float>> C, std::string_view idx_C, tensor_view<std::complex<float>> D, binary_op op_AB,
                           binary_op op_ABC, properties const &props) {
    elementwise_trinary_impl(alpha, A, idx_A, beta, B, idx_B, gamma, C, idx_C, D, op_AB, op_ABC, props);
  }
  void elementwise_trinary(std::complex<double> alpha, const_tensor_view<std::complex<double>> A, std::string_view idx_A, std::complex<double> beta,
                           const_tensor_view<std::complex<double>> B, std::string_view idx_B, std::complex<double> gamma,
                           const_tensor_view<std::complex<double>> C, std::string_view idx_C, tensor_view<std::complex<double>> D, binary_op op_AB,
                           binary_op op_ABC, properties const &props) {
    elementwise_trinary_impl(alpha, A, idx_A, beta, B, idx_B, gamma, C, idx_C, D, op_AB, op_ABC, props);
  }

  // reduce
  void reduce(float alpha, const_tensor_view<float> A, std::string_view idx_A, float beta, const_tensor_view<float> C, std::string_view idx_C,
              tensor_view<float> D, binary_op op_reduce, properties const &props) {
    reduce_impl(alpha, A, idx_A, beta, C, idx_C, D, op_reduce, props);
  }
  void reduce(double alpha, const_tensor_view<double> A, std::string_view idx_A, double beta, const_tensor_view<double> C, std::string_view idx_C,
              tensor_view<double> D, binary_op op_reduce, properties const &props) {
    reduce_impl(alpha, A, idx_A, beta, C, idx_C, D, op_reduce, props);
  }
  void reduce(std::complex<float> alpha, const_tensor_view<std::complex<float>> A, std::string_view idx_A, std::complex<float> beta,
              const_tensor_view<std::complex<float>> C, std::string_view idx_C, tensor_view<std::complex<float>> D, binary_op op_reduce,
              properties const &props) {
    reduce_impl(alpha, A, idx_A, beta, C, idx_C, D, op_reduce, props);
  }
  void reduce(std::complex<double> alpha, const_tensor_view<std::complex<double>> A, std::string_view idx_A, std::complex<double> beta,
              const_tensor_view<std::complex<double>> C, std::string_view idx_C, tensor_view<std::complex<double>> D, binary_op op_reduce,
              properties const &props) {
    reduce_impl(alpha, A, idx_A, beta, C, idx_C, D, op_reduce, props);
  }

  // contract
  void contract(float alpha, const_tensor_view<float> A, std::string_view idx_A, const_tensor_view<float> B, std::string_view idx_B, float beta,
                const_tensor_view<float> C, std::string_view idx_C, tensor_view<float> D, properties const &props) {
    contract_impl(alpha, A, idx_A, B, idx_B, beta, C, idx_C, D, props);
  }
  void contract(double alpha, const_tensor_view<double> A, std::string_view idx_A, const_tensor_view<double> B, std::string_view idx_B, double beta,
                const_tensor_view<double> C, std::string_view idx_C, tensor_view<double> D, properties const &props) {
    contract_impl(alpha, A, idx_A, B, idx_B, beta, C, idx_C, D, props);
  }
  void contract(std::complex<float> alpha, const_tensor_view<std::complex<float>> A, std::string_view idx_A, const_tensor_view<std::complex<float>> B,
                std::string_view idx_B, std::complex<float> beta, const_tensor_view<std::complex<float>> C, std::string_view idx_C,
                tensor_view<std::complex<float>> D, properties const &props) {
    contract_impl(alpha, A, idx_A, B, idx_B, beta, C, idx_C, D, props);
  }
  void contract(std::complex<double> alpha, const_tensor_view<std::complex<double>> A, std::string_view idx_A,
                const_tensor_view<std::complex<double>> B, std::string_view idx_B, std::complex<double> beta,
                const_tensor_view<std::complex<double>> C, std::string_view idx_C, tensor_view<std::complex<double>> D, properties const &props) {
    contract_impl(alpha, A, idx_A, B, idx_B, beta, C, idx_C, D, props);
  }

} // namespace nda::tensor::device
