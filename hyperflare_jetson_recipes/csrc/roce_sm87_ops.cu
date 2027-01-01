/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Native SM87 (Jetson Orin) CUDA C++ ABI-15 collective kernels for Flare RoceProxy
 * (works identically over TcpVerbs Ethernet and LiveVerbs RDMA).
 *
 * Supports:
 *   - Point-to-point unicast / masked multicast via KIND_UNICAST_FLAG (0x80000000 | dst_mask)
 *     so non-destination peers receive ONLY an 8-byte readiness flag with ZERO payload bytes!
 *   - Simultaneous multi-rank pipeline shift (each rank sends to dst_mask and receives from peer_rank
 *     in a single ABI-15 barrier, with independent dynamic token counts d_send_m and d_recv_m).
 *   - Split pp_post_send / pp_wait_recv for Continuous PipeSpec so Rank 0 overlaps blk.40 MTP
 *     drafting in its free slack while peer ranks finish later pipeline stages.
 *   - Zero-temp conditional state-row copy for O(1) PipeSpec state ring management.
 */

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int64_t CTRL15_SEQ          = 0x0000;
constexpr int64_t CTRL15_ERROR        = 0x0008;
constexpr int64_t CTRL15_SLOT_NBYTES  = 0x0010;
constexpr int64_t CTRL15_SLOT_KIND    = 0x0018;
constexpr uint32_t KIND_ONESHOT       = 0u;
constexpr uint32_t KIND_UNICAST_FLAG  = 0x80000000u;
constexpr int64_t ROCE_SLOTS          = 2;
constexpr int64_t ROCE_FLAG_STRIDE    = 128;

__device__ __forceinline__ uint64_t ld_acquire_sys_u64(const uint64_t * ptr) {
    uint64_t val;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void st_release_sys_u64(uint64_t * ptr, uint64_t val) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ void st_release_sys_u32(uint32_t * ptr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__global__ void roce_sm87_pp_exchange_kernel(
    const uint8_t * __restrict__ send_ptr,
    uint8_t * __restrict__ recv_ptr,
    uint8_t * __restrict__ region,
    uint64_t * __restrict__ d_seq,
    const int32_t * __restrict__ d_send_m,
    const int32_t * __restrict__ d_recv_m,
    int64_t send_off,
    int64_t recv_off,
    int64_t flag_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int32_t self_rank,
    int32_t world_size,
    int32_t peer_rank,
    int32_t n_rails,
    int32_t static_send_bytes,
    int32_t static_recv_bytes,
    int32_t row_bytes,
    int32_t recv_row_bytes,
    int32_t do_send,
    int32_t do_recv,
    int32_t dst_mask,
    uint64_t spin_limit
) {
    __shared__ uint64_t s_seq;
    __shared__ uint32_t s_send_bytes;
    __shared__ uint32_t s_recv_bytes;
    __shared__ uint32_t s_kind;
    __shared__ uint32_t s_timed_out;

    if (threadIdx.x == 0) {
        uint64_t seq = (*d_seq) + 1;
        *d_seq = seq;
        s_seq = seq;

        int32_t sb = static_send_bytes;
        int32_t rb = static_recv_bytes;
        uint32_t kind = (dst_mask < 0) ? KIND_ONESHOT : (KIND_UNICAST_FLAG | ((uint32_t)dst_mask & 0xFFFFu));

        if (do_send && d_send_m != nullptr && row_bytes > 0) {
            int32_t m = *d_send_m;
            if (m <= 0) {
                sb = 16;
                kind = KIND_UNICAST_FLAG; // mask=0 -> send ZERO payload bytes!
            } else {
                sb = ((m * row_bytes) + 15) & ~15;
            }
        }
        int32_t eff_recv_rb = (recv_row_bytes > 0) ? recv_row_bytes : row_bytes;
        if (do_recv && d_recv_m != nullptr && eff_recv_rb > 0) {
            int32_t m = *d_recv_m;
            rb = (m <= 0) ? 0 : (((m * eff_recv_rb) + 15) & ~15);
        }

        if (!do_send || sb < 16) sb = 16;
        if (sb > (int32_t)slot_bytes) sb = (int32_t)slot_bytes;
        if (!do_recv) rb = 0;
        if (rb > (int32_t)slot_bytes) rb = (int32_t)slot_bytes;

        s_send_bytes = (uint32_t)sb;
        s_recv_bytes = (uint32_t)rb;
        s_kind = kind;
        s_timed_out = 0;
    }
    __syncthreads();

    const uint64_t seq = s_seq;
    const int64_t slot = (int64_t)(seq & 1ULL);
    const uint32_t send_nbytes = s_send_bytes;
    const uint32_t recv_nbytes = s_recv_bytes;

    // 1. Stage payload into pinned host send[slot]
    uint8_t * stage_dst = region + send_off + slot * slot_bytes;
    if (do_send && send_ptr != nullptr && (s_kind != KIND_UNICAST_FLAG)) {
        int n_vec = (int)(send_nbytes >> 4);
        const uint4 * src_v = reinterpret_cast<const uint4 *>(send_ptr);
        uint4 * dst_v = reinterpret_cast<uint4 *>(stage_dst);
        for (int i = threadIdx.x; i < n_vec; i += blockDim.x) {
            dst_v[i] = src_v[i];
        }
    } else if (threadIdx.x == 0) {
        reinterpret_cast<uint4 *>(stage_dst)[0] = make_uint4(0, 0, 0, 0);
    }

    __syncthreads();

    // 2. Fence + ring ABI-15 doorbell for CPU proxy thread
    if (threadIdx.x == 0) {
        __threadfence_system();
        uint8_t * ctrl = region + ctrl_off;
        st_release_sys_u32(reinterpret_cast<uint32_t *>(ctrl + CTRL15_SLOT_NBYTES + slot * 4), send_nbytes);
        st_release_sys_u32(reinterpret_cast<uint32_t *>(ctrl + CTRL15_SLOT_KIND + slot * 4), s_kind);
        __threadfence_system();
        st_release_sys_u64(reinterpret_cast<uint64_t *>(ctrl + CTRL15_SEQ), seq);

        // 3. Spin on ALL peers readiness flags so ping-pong slots never race
        for (int p = 0; p < world_size; ++p) {
            if (p == self_rank) continue;
            for (int r = 0; r < n_rails; ++r) {
                const uint64_t * flag_ptr = reinterpret_cast<const uint64_t *>(
                    region + flag_off + ((int64_t)p * ROCE_SLOTS + slot) * (int64_t)n_rails * ROCE_FLAG_STRIDE
                    + (int64_t)r * ROCE_FLAG_STRIDE
                );
                uint64_t spins = 0;
                while (ld_acquire_sys_u64(flag_ptr) < seq) {
                    if (++spins >= spin_limit) {
                        st_release_sys_u64(reinterpret_cast<uint64_t *>(ctrl + CTRL15_ERROR), seq);
                        s_timed_out = 1;
                        break;
                    }
                }
                if (s_timed_out) break;
            }
            if (s_timed_out) break;
        }
    }
    __syncthreads();

    // 4. Copy peer payload from pinned host recv[peer][slot] into GPU output tensor
    if (!s_timed_out && do_recv && recv_ptr != nullptr && recv_nbytes > 0) {
        const uint8_t * peer_src = region + recv_off + ((int64_t)peer_rank * ROCE_SLOTS + slot) * slot_bytes;
        int n_vec = (int)(recv_nbytes >> 4);
        const uint4 * src_v = reinterpret_cast<const uint4 *>(peer_src);
        uint4 * dst_v = reinterpret_cast<uint4 *>(recv_ptr);
        for (int i = threadIdx.x; i < n_vec; i += blockDim.x) {
            dst_v[i] = src_v[i];
        }
    }
}

__global__ void roce_sm87_pp_post_send_kernel(
    const uint8_t * __restrict__ send_ptr,
    uint8_t * __restrict__ region,
    uint64_t * __restrict__ d_seq,
    const int32_t * __restrict__ d_send_m,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int32_t static_send_bytes,
    int32_t row_bytes,
    int32_t do_send,
    int32_t dst_mask
) {
    __shared__ uint64_t s_seq;
    __shared__ uint32_t s_send_bytes;
    __shared__ uint32_t s_kind;

    if (threadIdx.x == 0) {
        uint64_t seq = (*d_seq) + 1;
        *d_seq = seq;
        s_seq = seq;

        int32_t sb = static_send_bytes;
        uint32_t kind = (dst_mask < 0) ? KIND_ONESHOT : (KIND_UNICAST_FLAG | ((uint32_t)dst_mask & 0xFFFFu));
        if (do_send && d_send_m != nullptr && row_bytes > 0) {
            int32_t m = *d_send_m;
            if (m <= 0) {
                sb = 16;
                kind = KIND_UNICAST_FLAG;
            } else {
                sb = ((m * row_bytes) + 15) & ~15;
            }
        }
        if (!do_send || sb < 16) sb = 16;
        if (sb > (int32_t)slot_bytes) sb = (int32_t)slot_bytes;
        s_send_bytes = (uint32_t)sb;
        s_kind = kind;
    }
    __syncthreads();

    const uint64_t seq = s_seq;
    const int64_t slot = (int64_t)(seq & 1ULL);
    const uint32_t send_nbytes = s_send_bytes;

    uint8_t * stage_dst = region + send_off + slot * slot_bytes;
    if (do_send && send_ptr != nullptr && (s_kind != KIND_UNICAST_FLAG)) {
        int n_vec = (int)(send_nbytes >> 4);
        const uint4 * src_v = reinterpret_cast<const uint4 *>(send_ptr);
        uint4 * dst_v = reinterpret_cast<uint4 *>(stage_dst);
        for (int i = threadIdx.x; i < n_vec; i += blockDim.x) {
            dst_v[i] = src_v[i];
        }
    } else if (threadIdx.x == 0) {
        reinterpret_cast<uint4 *>(stage_dst)[0] = make_uint4(0, 0, 0, 0);
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        __threadfence_system();
        uint8_t * ctrl = region + ctrl_off;
        st_release_sys_u32(reinterpret_cast<uint32_t *>(ctrl + CTRL15_SLOT_NBYTES + slot * 4), send_nbytes);
        st_release_sys_u32(reinterpret_cast<uint32_t *>(ctrl + CTRL15_SLOT_KIND + slot * 4), s_kind);
        __threadfence_system();
        st_release_sys_u64(reinterpret_cast<uint64_t *>(ctrl + CTRL15_SEQ), seq);
    }
}

__global__ void roce_sm87_pp_wait_recv_kernel(
    uint8_t * __restrict__ recv_ptr,
    uint8_t * __restrict__ region,
    const uint64_t * __restrict__ d_seq,
    const int32_t * __restrict__ d_recv_m,
    int64_t recv_off,
    int64_t flag_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int32_t self_rank,
    int32_t world_size,
    int32_t peer_rank,
    int32_t n_rails,
    int32_t static_recv_bytes,
    int32_t row_bytes,
    int32_t do_recv,
    uint64_t spin_limit
) {
    __shared__ uint64_t s_seq;
    __shared__ uint32_t s_recv_bytes;
    __shared__ uint32_t s_timed_out;

    if (threadIdx.x == 0) {
        uint64_t seq = *d_seq;
        s_seq = seq;

        int32_t rb = static_recv_bytes;
        if (do_recv && d_recv_m != nullptr && row_bytes > 0) {
            int32_t m = *d_recv_m;
            rb = (m <= 0) ? 0 : (((m * row_bytes) + 15) & ~15);
        }
        if (!do_recv) rb = 0;
        if (rb > (int32_t)slot_bytes) rb = (int32_t)slot_bytes;
        s_recv_bytes = (uint32_t)rb;
        s_timed_out = 0;

        const int64_t slot = (int64_t)(seq & 1ULL);
        uint8_t * ctrl = region + ctrl_off;
        for (int p = 0; p < world_size; ++p) {
            if (p == self_rank) continue;
            for (int r = 0; r < n_rails; ++r) {
                const uint64_t * flag_ptr = reinterpret_cast<const uint64_t *>(
                    region + flag_off + ((int64_t)p * ROCE_SLOTS + slot) * (int64_t)n_rails * ROCE_FLAG_STRIDE
                    + (int64_t)r * ROCE_FLAG_STRIDE
                );
                uint64_t spins = 0;
                while (ld_acquire_sys_u64(flag_ptr) < seq) {
                    if (++spins >= spin_limit) {
                        st_release_sys_u64(reinterpret_cast<uint64_t *>(ctrl + CTRL15_ERROR), seq);
                        s_timed_out = 1;
                        break;
                    }
                }
                if (s_timed_out) break;
            }
            if (s_timed_out) break;
        }
    }
    __syncthreads();

    if (!s_timed_out && do_recv && recv_ptr != nullptr && s_recv_bytes > 0) {
        const int64_t slot = (int64_t)(s_seq & 1ULL);
        const uint8_t * peer_src = region + recv_off + ((int64_t)peer_rank * ROCE_SLOTS + slot) * slot_bytes;
        int n_vec = (int)(s_recv_bytes >> 4);
        const uint4 * src_v = reinterpret_cast<const uint4 *>(peer_src);
        uint4 * dst_v = reinterpret_cast<uint4 *>(recv_ptr);
        for (int i = threadIdx.x; i < n_vec; i += blockDim.x) {
            dst_v[i] = src_v[i];
        }
    }
}

__global__ void roce_sm87_copy_row_cond_2buf_kernel(
    const uint8_t * __restrict__ src_backing,
    int64_t src_num_rows,
    uint8_t * __restrict__ dst_backing,
    int64_t dst_num_rows,
    int64_t row_bytes,
    const int64_t * __restrict__ src_row_ptr,
    const int64_t * __restrict__ dst_row_ptr
) {
    int64_t src = *src_row_ptr;
    int64_t dst = *dst_row_ptr;
    if (src < 0 || dst < 0 || src >= src_num_rows || dst >= dst_num_rows) {
        return;
    }
    if (src_backing == dst_backing && src == dst) {
        return;
    }
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t n_vec = row_bytes >> 4;
    const uint4 * src_v = reinterpret_cast<const uint4 *>(src_backing + src * row_bytes);
    uint4 * dst_v = reinterpret_cast<uint4 *>(dst_backing + dst * row_bytes);
    for (int64_t i = tid; i < n_vec; i += stride) {
        dst_v[i] = src_v[i];
    }
    if (tid == 0) {
        int64_t rem_start = n_vec << 4;
        for (int64_t j = rem_start; j < row_bytes; ++j) {
            dst_backing[dst * row_bytes + j] = src_backing[src * row_bytes + j];
        }
    }
}

static inline uint8_t * resolve_region_dev_ptr(int64_t region_ptr) {
    void * dev_region = nullptr;
    cudaError_t err = cudaHostGetDevicePointer(&dev_region, reinterpret_cast<void *>(region_ptr), 0);
    uint8_t * region_dev_ptr = (err == cudaSuccess && dev_region != nullptr)
        ? reinterpret_cast<uint8_t *>(dev_region)
        : reinterpret_cast<uint8_t *>(region_ptr);
    if (err != cudaSuccess) {
        cudaGetLastError();
    }
    return region_dev_ptr;
}

void roce_sm87_pp_exchange(
    c10::optional<torch::Tensor> send_tensor,
    c10::optional<torch::Tensor> recv_tensor,
    int64_t region_ptr,
    torch::Tensor d_seq,
    c10::optional<torch::Tensor> d_send_m,
    c10::optional<torch::Tensor> d_recv_m,
    int64_t send_off,
    int64_t recv_off,
    int64_t flag_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int64_t self_rank,
    int64_t world_size,
    int64_t peer_rank,
    int64_t n_rails,
    int64_t static_send_bytes,
    int64_t static_recv_bytes,
    int64_t row_bytes,
    int64_t dst_mask,
    int64_t spin_limit,
    int64_t recv_row_bytes = 0
) {
    const uint8_t * s_ptr = send_tensor.has_value()
        ? reinterpret_cast<const uint8_t *>(send_tensor->data_ptr())
        : nullptr;
    uint8_t * r_ptr = recv_tensor.has_value()
        ? reinterpret_cast<uint8_t *>(recv_tensor->data_ptr())
        : nullptr;
    const int32_t * sm_ptr = d_send_m.has_value() ? d_send_m->data_ptr<int32_t>() : nullptr;
    const int32_t * rm_ptr = d_recv_m.has_value() ? d_recv_m->data_ptr<int32_t>() : nullptr;

    uint8_t * region_dev_ptr = resolve_region_dev_ptr(region_ptr);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    roce_sm87_pp_exchange_kernel<<<1, 256, 0, stream>>>(
        s_ptr, r_ptr, region_dev_ptr,
        reinterpret_cast<uint64_t *>(d_seq.data_ptr()),
        sm_ptr, rm_ptr,
        send_off, recv_off, flag_off, ctrl_off, slot_bytes,
        (int32_t)self_rank, (int32_t)world_size, (int32_t)peer_rank, (int32_t)n_rails,
        (int32_t)static_send_bytes, (int32_t)static_recv_bytes, (int32_t)row_bytes, (int32_t)recv_row_bytes,
        send_tensor.has_value() ? 1 : 0,
        recv_tensor.has_value() ? 1 : 0,
        (int32_t)dst_mask,
        (uint64_t)spin_limit
    );
}

void roce_sm87_pp_post_send(
    c10::optional<torch::Tensor> send_tensor,
    int64_t region_ptr,
    torch::Tensor d_seq,
    c10::optional<torch::Tensor> d_send_m,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int64_t static_send_bytes,
    int64_t row_bytes,
    int64_t dst_mask
) {
    const uint8_t * s_ptr = send_tensor.has_value()
        ? reinterpret_cast<const uint8_t *>(send_tensor->data_ptr())
        : nullptr;
    const int32_t * sm_ptr = d_send_m.has_value() ? d_send_m->data_ptr<int32_t>() : nullptr;
    uint8_t * region_dev_ptr = resolve_region_dev_ptr(region_ptr);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    roce_sm87_pp_post_send_kernel<<<1, 256, 0, stream>>>(
        s_ptr, region_dev_ptr,
        reinterpret_cast<uint64_t *>(d_seq.data_ptr()),
        sm_ptr, send_off, ctrl_off, slot_bytes,
        (int32_t)static_send_bytes, (int32_t)row_bytes,
        send_tensor.has_value() ? 1 : 0,
        (int32_t)dst_mask
    );
}

void roce_sm87_pp_wait_recv(
    c10::optional<torch::Tensor> recv_tensor,
    int64_t region_ptr,
    torch::Tensor d_seq,
    c10::optional<torch::Tensor> d_recv_m,
    int64_t recv_off,
    int64_t flag_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int64_t self_rank,
    int64_t world_size,
    int64_t peer_rank,
    int64_t n_rails,
    int64_t static_recv_bytes,
    int64_t row_bytes,
    int64_t spin_limit
) {
    uint8_t * r_ptr = recv_tensor.has_value()
        ? reinterpret_cast<uint8_t *>(recv_tensor->data_ptr())
        : nullptr;
    const int32_t * rm_ptr = d_recv_m.has_value() ? d_recv_m->data_ptr<int32_t>() : nullptr;
    uint8_t * region_dev_ptr = resolve_region_dev_ptr(region_ptr);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    roce_sm87_pp_wait_recv_kernel<<<1, 256, 0, stream>>>(
        r_ptr, region_dev_ptr,
        reinterpret_cast<const uint64_t *>(d_seq.data_ptr()),
        rm_ptr, recv_off, flag_off, ctrl_off, slot_bytes,
        (int32_t)self_rank, (int32_t)world_size, (int32_t)peer_rank, (int32_t)n_rails,
        (int32_t)static_recv_bytes, (int32_t)row_bytes,
        recv_tensor.has_value() ? 1 : 0,
        (uint64_t)spin_limit
    );
}


__global__ void roce_sm87_pp_snapshot_seq_kernel(
    const uint64_t * __restrict__ d_seq,
    uint64_t * __restrict__ d_seq_base
) {
    if (threadIdx.x == 0) {
        *d_seq_base = *d_seq;
    }
}

__global__ void roce_sm87_pp_post_send_credit_kernel(
    const uint8_t * __restrict__ send_ptr,
    uint8_t * __restrict__ region,
    uint64_t * __restrict__ d_seq,
    const int32_t * __restrict__ d_send_m,
    int64_t send_off,
    int64_t flag_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int32_t n_rails,
    int32_t static_send_bytes,
    int32_t row_bytes,
    int32_t do_send,
    int32_t dst_mask,
    int32_t credit_peer,
    int32_t credit_delta,
    uint64_t spin_limit
) {
    __shared__ uint64_t s_seq;
    __shared__ uint32_t s_send_bytes;
    __shared__ uint32_t s_kind;

    if (threadIdx.x == 0) {
        uint64_t seq = (*d_seq) + 1;
        *d_seq = seq;
        s_seq = seq;

        const int64_t slot = (int64_t)(seq & 1ULL);
        // Optional credit gate: ensure dst peer has moved past (seq - credit_delta) on this slot
        // before overwriting send_off[slot] / dst's recv_off[self][slot].
        if (credit_peer >= 0 && (int64_t)seq > (int64_t)credit_delta) {
            const uint64_t want = (uint64_t)((int64_t)seq - (int64_t)credit_delta);
            const int64_t w_slot = (int64_t)(want & 1ULL);
            uint8_t * ctrl = region + ctrl_off;
            for (int r = 0; r < n_rails; ++r) {
                const uint64_t * flag_ptr = reinterpret_cast<const uint64_t *>(
                    region + flag_off + ((int64_t)credit_peer * ROCE_SLOTS + w_slot) * (int64_t)n_rails * ROCE_FLAG_STRIDE
                    + (int64_t)r * ROCE_FLAG_STRIDE
                );
                uint64_t spins = 0;
                while (ld_acquire_sys_u64(flag_ptr) < want) {
                    if (++spins >= spin_limit) {
                        st_release_sys_u64(reinterpret_cast<uint64_t *>(ctrl + CTRL15_ERROR), seq);
                        break;
                    }
                }
            }
        }

        int32_t sb = static_send_bytes;
        uint32_t kind = (dst_mask < 0) ? KIND_ONESHOT : (KIND_UNICAST_FLAG | ((uint32_t)dst_mask & 0xFFFFu));
        if (do_send && d_send_m != nullptr && row_bytes > 0) {
            int32_t m = *d_send_m;
            if (m <= 0) {
                sb = 16;
                kind = KIND_UNICAST_FLAG;
            } else {
                sb = ((m * row_bytes) + 15) & ~15;
            }
        }
        if (!do_send || sb < 16) sb = 16;
        if (sb > (int32_t)slot_bytes) sb = (int32_t)slot_bytes;
        s_send_bytes = (uint32_t)sb;
        s_kind = kind;
    }
    __syncthreads();

    const uint64_t seq = s_seq;
    const int64_t slot = (int64_t)(seq & 1ULL);
    const uint32_t send_nbytes = s_send_bytes;

    uint8_t * stage_dst = region + send_off + slot * slot_bytes;
    if (do_send && send_ptr != nullptr && (s_kind != KIND_UNICAST_FLAG)) {
        int n_vec = (int)(send_nbytes >> 4);
        const uint4 * src_v = reinterpret_cast<const uint4 *>(send_ptr);
        uint4 * dst_v = reinterpret_cast<uint4 *>(stage_dst);
        for (int i = threadIdx.x; i < n_vec; i += blockDim.x) {
            dst_v[i] = src_v[i];
        }
    } else if (threadIdx.x == 0) {
        reinterpret_cast<uint4 *>(stage_dst)[0] = make_uint4(0, 0, 0, 0);
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        __threadfence_system();
        uint8_t * ctrl = region + ctrl_off;
        st_release_sys_u32(reinterpret_cast<uint32_t *>(ctrl + CTRL15_SLOT_NBYTES + slot * 4), send_nbytes);
        st_release_sys_u32(reinterpret_cast<uint32_t *>(ctrl + CTRL15_SLOT_KIND + slot * 4), s_kind);
        __threadfence_system();
        st_release_sys_u64(reinterpret_cast<uint64_t *>(ctrl + CTRL15_SEQ), seq);
    }
}

__global__ void roce_sm87_pp_wait_recv_peer_kernel(
    uint8_t * __restrict__ recv_ptr,
    uint8_t * __restrict__ region,
    const uint64_t * __restrict__ d_seq_base,
    int64_t seq_offset,
    const int32_t * __restrict__ d_recv_m,
    int64_t recv_off,
    int64_t flag_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int32_t peer_rank,
    int32_t n_rails,
    int32_t static_recv_bytes,
    int32_t row_bytes,
    int32_t do_recv,
    uint64_t spin_limit
) {
    __shared__ uint64_t s_target_seq;
    __shared__ uint32_t s_recv_bytes;
    __shared__ uint32_t s_timed_out;

    if (threadIdx.x == 0) {
        uint64_t target_seq = (*d_seq_base) + (uint64_t)seq_offset;
        s_target_seq = target_seq;
        int32_t rb = static_recv_bytes;
        if (do_recv && d_recv_m != nullptr && row_bytes > 0) {
            int32_t m = *d_recv_m;
            rb = (m <= 0) ? 0 : (((m * row_bytes) + 15) & ~15);
        }
        if (!do_recv) rb = 0;
        if (rb > (int32_t)slot_bytes) rb = (int32_t)slot_bytes;
        s_recv_bytes = (uint32_t)rb;
        s_timed_out = 0;

        const int64_t slot = (int64_t)(target_seq & 1ULL);
        uint8_t * ctrl = region + ctrl_off;
        for (int r = 0; r < n_rails; ++r) {
            const uint64_t * flag_ptr = reinterpret_cast<const uint64_t *>(
                region + flag_off + ((int64_t)peer_rank * ROCE_SLOTS + slot) * (int64_t)n_rails * ROCE_FLAG_STRIDE
                + (int64_t)r * ROCE_FLAG_STRIDE
            );
            uint64_t spins = 0;
            while (ld_acquire_sys_u64(flag_ptr) < target_seq) {
                if (++spins >= spin_limit) {
                    st_release_sys_u64(reinterpret_cast<uint64_t *>(ctrl + CTRL15_ERROR), target_seq);
                    s_timed_out = 1;
                    break;
                }
            }
        }
        __threadfence_system();
    }
    __syncthreads();

    if (s_timed_out) return;
    if (do_recv && recv_ptr != nullptr && s_recv_bytes > 0) {
        const int64_t slot = (int64_t)(s_target_seq & 1ULL);
        const uint8_t * src = region + recv_off + ((int64_t)peer_rank * ROCE_SLOTS + slot) * slot_bytes;
        int n_vec = (int)(s_recv_bytes >> 4);
        const uint4 * src_v = reinterpret_cast<const uint4 *>(src);
        uint4 * dst_v = reinterpret_cast<uint4 *>(recv_ptr);
        for (int i = threadIdx.x; i < n_vec; i += blockDim.x) {
            dst_v[i] = src_v[i];
        }
    }
}

void roce_sm87_pp_snapshot_seq(torch::Tensor d_seq, torch::Tensor d_seq_base) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    roce_sm87_pp_snapshot_seq_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<const uint64_t *>(d_seq.data_ptr()),
        reinterpret_cast<uint64_t *>(d_seq_base.data_ptr())
    );
}

void roce_sm87_pp_post_send_credit(
    c10::optional<torch::Tensor> send_tensor,
    int64_t region_ptr,
    torch::Tensor d_seq,
    c10::optional<torch::Tensor> d_send_m,
    int64_t send_off,
    int64_t flag_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int64_t n_rails,
    int64_t static_send_bytes,
    int64_t row_bytes,
    int64_t dst_mask,
    int64_t credit_peer,
    int64_t credit_delta,
    int64_t spin_limit
) {
    const uint8_t * s_ptr = send_tensor.has_value()
        ? reinterpret_cast<const uint8_t *>(send_tensor->data_ptr())
        : nullptr;
    const int32_t * sm_ptr = d_send_m.has_value() ? d_send_m->data_ptr<int32_t>() : nullptr;
    uint8_t * region_dev_ptr = resolve_region_dev_ptr(region_ptr);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    roce_sm87_pp_post_send_credit_kernel<<<1, 256, 0, stream>>>(
        s_ptr, region_dev_ptr,
        reinterpret_cast<uint64_t *>(d_seq.data_ptr()),
        sm_ptr, send_off, flag_off, ctrl_off, slot_bytes, (int32_t)n_rails,
        (int32_t)static_send_bytes, (int32_t)row_bytes,
        send_tensor.has_value() ? 1 : 0,
        (int32_t)dst_mask, (int32_t)credit_peer, (int32_t)credit_delta,
        (uint64_t)spin_limit
    );
}

void roce_sm87_pp_wait_recv_peer(
    c10::optional<torch::Tensor> recv_tensor,
    int64_t region_ptr,
    torch::Tensor d_seq_base,
    int64_t seq_offset,
    c10::optional<torch::Tensor> d_recv_m,
    int64_t recv_off,
    int64_t flag_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int64_t peer_rank,
    int64_t n_rails,
    int64_t static_recv_bytes,
    int64_t row_bytes,
    int64_t spin_limit
) {
    uint8_t * r_ptr = recv_tensor.has_value()
        ? reinterpret_cast<uint8_t *>(recv_tensor->data_ptr())
        : nullptr;
    const int32_t * rm_ptr = d_recv_m.has_value() ? d_recv_m->data_ptr<int32_t>() : nullptr;
    uint8_t * region_dev_ptr = resolve_region_dev_ptr(region_ptr);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    roce_sm87_pp_wait_recv_peer_kernel<<<1, 256, 0, stream>>>(
        r_ptr, region_dev_ptr,
        reinterpret_cast<const uint64_t *>(d_seq_base.data_ptr()),
        seq_offset, rm_ptr, recv_off, flag_off, ctrl_off, slot_bytes,
        (int32_t)peer_rank, (int32_t)n_rails,
        (int32_t)static_recv_bytes, (int32_t)row_bytes,
        recv_tensor.has_value() ? 1 : 0,
        (uint64_t)spin_limit
    );
}

void roce_sm87_copy_row_cond(
    torch::Tensor src_backing,
    torch::Tensor src_row,
    torch::Tensor dst_backing,
    torch::Tensor dst_row
) {
    TORCH_CHECK(src_backing.is_cuda() && src_backing.is_contiguous() && src_backing.dim() == 2);
    TORCH_CHECK(dst_backing.is_cuda() && dst_backing.is_contiguous() && dst_backing.dim() == 2);
    int64_t src_row_bytes = src_backing.size(1) * src_backing.element_size();
    int64_t dst_row_bytes = dst_backing.size(1) * dst_backing.element_size();
    TORCH_CHECK(src_row_bytes == dst_row_bytes);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    roce_sm87_copy_row_cond_2buf_kernel<<<64, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t *>(src_backing.data_ptr()),
        src_backing.size(0),
        reinterpret_cast<uint8_t *>(dst_backing.data_ptr()),
        dst_backing.size(0),
        src_row_bytes,
        src_row.data_ptr<int64_t>(),
        dst_row.data_ptr<int64_t>()
    );
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pp_exchange", &roce_sm87_pp_exchange,
          "SM87 ABI-15 CUDA-graph-capturable unicast/pipeline exchange",
          py::arg("send_tensor"), py::arg("recv_tensor"), py::arg("region_ptr"), py::arg("d_seq"),
          py::arg("d_send_m"), py::arg("d_recv_m"),
          py::arg("send_off"), py::arg("recv_off"), py::arg("flag_off"), py::arg("ctrl_off"),
          py::arg("slot_bytes"), py::arg("self_rank"), py::arg("world_size"), py::arg("peer_rank"),
          py::arg("n_rails"), py::arg("static_send_bytes"), py::arg("static_recv_bytes"),
          py::arg("row_bytes"), py::arg("dst_mask"), py::arg("spin_limit"),
          py::arg("recv_row_bytes") = 0);
    m.def("pp_post_send", &roce_sm87_pp_post_send,
          "SM87 ABI-15 non-blocking send post (rings doorbell; pair with pp_wait_recv)");
    m.def("pp_wait_recv", &roce_sm87_pp_wait_recv,
          "SM87 ABI-15 wait for peer flags & copy recv payload (paired with pp_post_send)");
    m.def("pp_snapshot_seq", &roce_sm87_pp_snapshot_seq, "Snapshot d_seq into d_seq_base");
    m.def("pp_post_send_credit", &roce_sm87_pp_post_send_credit, "Credit-gated async send post");
    m.def("pp_wait_recv_peer", &roce_sm87_pp_wait_recv_peer, "Single-peer seq-offset wait & recv copy");
    m.def("copy_row_cond", &roce_sm87_copy_row_cond,
          "Zero-temp conditional 2D state-pool row copy for O(1) PipeSpec ring");
}
