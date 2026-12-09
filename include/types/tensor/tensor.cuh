/**
 * @file
 * @brief An aggregate header file for all the tensor types defined by ThunderKittens.
 */

#pragma once

#include "tt.cuh"

// A thin wrapper that allows for certain compile-time checks to be performed when allocating tensor memory.
namespace kittens {
namespace ducks {
/**
 * @namespace tensor_allocator
 * 
 * @brief The namespace where concepts and abstract types for tensor memory allocation live.
 */
namespace tensor_allocator {
/**
 * @brief A dummy type used to identify tensor memory.
 */
struct identifier {};
/**
* @brief Concept for all tensor_allocator types.
* @tparam T The type to check against the concept requirements.
*
* Requires:
* - T has a nested type identifier that is the same as tensor_allocator::identifier.
*/
template<typename T> concept all = requires {
    typename T::identifier; // Checks if T::identifier exists
} && std::is_same_v<typename T::identifier, identifier>; // Checks if T::identifier is ducks::tensor_allocator::identifier
} // namespace tensor_allocator
} // namespace ducks

template<int _nblocks_per_sm, int _ncta, bool _managed = true, bool _exclusive = false> struct tensor_allocator {
    static_assert(_nblocks_per_sm == 1 || _nblocks_per_sm == 2, "nblocks_per_sm must be 1 or 2");
    static_assert(_ncta == 1 || _ncta == 2, "ncta must be 1 or 2");
    static_assert(!_exclusive || _nblocks_per_sm == 1, "exclusive allocation requires nblocks_per_sm == 1");
#if !defined(KITTENS_SM107)
    static_assert(!_exclusive, "exclusive tensor memory allocation is only supported on SM107");
#endif

    using identifier = ducks::tensor_allocator::identifier;

    static constexpr int nblocks_per_sm = _nblocks_per_sm;
    static constexpr bool exclusive = _exclusive;
    static constexpr int alloc_cols = exclusive ? MAX_TENSOR_COLS_EXCLUSIVE : MAX_TENSOR_COLS;
    static constexpr int cols =((alloc_cols/nblocks_per_sm) / 32) * 32;
    static_assert(cols>0 && cols%32==0, "cols must be a multiple of 32");
    static constexpr int ncta = _ncta;
    static constexpr bool managed = _managed;

    uint32_t addr;

    template<ducks::tt::all TT>
    static constexpr int tmem_cols = TT::cols / (4 / sizeof(typename TT::dtype));

    template<ducks::tt::all TT, int col_offset> __device__ inline void check_bounds() {
        static_assert(col_offset >= 0 && col_offset + tmem_cols<TT> <= cols, "Tile allocation extends out of bounds of the tensor allocator!");
    }

    __device__ inline void set_addr(uint32_t _addr) {
        addr = _addr;
    }

    __device__ inline uint32_t get_addr(int superlane, int col_offset) const { 
        return addr + ((superlane*16) << 16) + col_offset; 
    }

    __device__ inline uint32_t get_addr(int col_offset) const { 
        return addr + col_offset; 
    }

    __device__ inline void provision(uint32_t &shared_addr) {
        // Three requirements that are not explictly checked for versatility:
        //   1. This function must be called by one entire warp in a CTA
        //   2. `shared_addr` must be on shared memory
        //   3. The caller of this function is responsible for distributing the tensor memory address
        if constexpr (exclusive) {
            asm volatile(
                "tcgen05.alloc.exclusive.cta_group::%2.sync.aligned.shared::cta.b32 [%0], %1;\n"
                :: "l"(reinterpret_cast<uint64_t>(&shared_addr)), "n"(cols), "n"(ncta)
            );
        } else {
            asm volatile(
                "tcgen05.alloc.cta_group::%2.sync.aligned.shared::cta.b32 [%0], %1;\n"
                :: "l"(reinterpret_cast<uint64_t>(&shared_addr)), "n"(cols), "n"(ncta)
            );
            asm volatile("tcgen05.relinquish_alloc_permit.cta_group::%0.sync.aligned;\n" :: "n"(ncta));
        }
    }

    __device__ inline tensor_allocator() {
        if constexpr (managed) {
            __shared__ uint32_t shared_addr;
            if (warpid() == 0) provision(shared_addr);
            asm volatile("tcgen05.fence::before_thread_sync;\n");
            asm volatile("bar.sync 0;\n");
            asm volatile("tcgen05.fence::after_thread_sync;\n");
            set_addr(shared_addr);
        }
    }

    template<ducks::tt::half TT> __device__ inline auto allocate(int superlane, int col_offset) {
        static_assert(tmem_cols<TT> <= cols, "Tile allocation extends out of bounds of the tensor allocator!");
#ifndef NDEBUG
        constexpr int allocate_cols = tmem_cols<TT>; // sub-4-byte dtypes pack 4/sizeof(T) elements per 32-bit tensor memory column
        if(col_offset + allocate_cols > cols) {
            if(laneid() == 0) printf("Tile allocation extends out of bounds of the tensor allocator! col_offset: %d, TT::cols: %d, allocator cols: %d\n", col_offset, TT::cols, cols);
            asm volatile("trap;");
        }
        if(superlane < 0 || superlane > 1) {
            printf("Superlane must be 0 or 1! superlane: %d\n", superlane);
            asm volatile("trap;");
        }
#endif
        return TT(get_addr(superlane, col_offset));
    }

    template<ducks::tt::full TT> __device__ inline auto allocate(int col_offset) {
        static_assert(tmem_cols<TT> <= cols, "Tile allocation extends out of bounds of the tensor allocator!");
#ifndef NDEBUG
        constexpr int allocate_cols = tmem_cols<TT>;
        if(col_offset + allocate_cols > cols) {
            if(laneid() == 0) printf("Tile allocation extends out of bounds of the tensor allocator! col_offset: %d, TT::cols: %d, allocator cols: %d\n", col_offset, TT::cols, cols);
            asm volatile("trap;");
        }
#endif
        return TT(get_addr(0, col_offset));
    }

    __device__ inline void deprovision() {
        // Two requirements that are not explictly checked for versatility:
        //   1. This function must be called by one entire warp in a CTA
        //   2. The current instance must have called provision() previously
        if constexpr (exclusive) {
            asm volatile(
                "tcgen05.dealloc.exclusive.cta_group::%2.sync.aligned.b32 %0, %1;\n"
                :: "r"(addr), "n"(cols), "n"(ncta)
            );
        } else {
            asm volatile(
                "tcgen05.dealloc.cta_group::%2.sync.aligned.b32 %0, %1;\n"
                :: "r"(addr), "n"(cols), "n"(ncta)
            );
        }
    }

    __device__ inline ~tensor_allocator() {
        if constexpr (managed) {
            asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
            if constexpr (ncta == 2) {
                asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
                asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
            } else {
                asm volatile("bar.sync 0;\n" ::: "memory");
            }
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
            if (warpid() == 0) {
                deprovision();
            }
        }
    }
};

} // namespace kittens
