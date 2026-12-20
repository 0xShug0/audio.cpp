#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

// Shared tile selection and geometry invariants for the scalar Q4_0 x F32
// Vulkan matmul pipeline. Kept header-only so unit tests exercise the exact
// initialization logic across all Vulkan subgroup sizes and shared-memory
// limits without requiring matching GPU hardware.
struct ggml_vk_q4_0_f32_tile_config {
    std::vector<uint32_t> l_warptile;
    std::vector<uint32_t> m_warptile;
    std::vector<uint32_t> s_warptile;
    std::array<uint32_t, 3> l_wg_denoms;
    std::array<uint32_t, 3> m_wg_denoms;
    std::array<uint32_t, 3> s_wg_denoms;
    uint32_t l_align;
    uint32_t m_align;
    uint32_t s_align;
};

inline uint64_t ggml_vk_q4_0_f32_shared_bytes(const std::vector<uint32_t> & tile) {
    // FP32 shared tiles need (BM + BN) * (BK + 2) floats, including bank padding.
    return (static_cast<uint64_t>(tile[1]) + static_cast<uint64_t>(tile[2])) *
           (static_cast<uint64_t>(tile[3]) + 2u) * sizeof(float);
}

inline bool ggml_vk_q4_0_f32_tile_geometry_valid(const std::vector<uint32_t> & tile) {
    if (tile.size() != 11) {
        return false;
    }
    const uint32_t block_size = tile[0];
    const uint32_t bm = tile[1];
    const uint32_t bn = tile[2];
    const uint32_t bk = tile[3];
    const uint32_t wm = tile[4];
    const uint32_t wn = tile[5];
    const uint32_t wmiter = tile[6];
    const uint32_t tm = tile[7];
    const uint32_t tn = tile[8];
    const uint32_t tk = tile[9];
    const uint32_t warp = tile[10];
    if (block_size == 0 || bm == 0 || bn == 0 || bk != 32 || wm == 0 || wn == 0 ||
            wmiter == 0 || tm == 0 || tm % 2 != 0 || tn == 0 || tk != 1 || warp == 0) {
        return false;
    }
    if (block_size % warp != 0 || bm % wm != 0 || bn % wn != 0) {
        return false;
    }
    if (static_cast<uint64_t>(block_size / warp) !=
            static_cast<uint64_t>(bm / wm) * static_cast<uint64_t>(bn / wn)) {
        return false;
    }
    if (wm % wmiter != 0) {
        return false;
    }
    const uint32_t wsubm = wm / wmiter;
    if (wsubm % tm != 0) {
        return false;
    }
    const uint64_t warp_tile_area = static_cast<uint64_t>(wm) * static_cast<uint64_t>(wn);
    const uint64_t warp_tile_denom =
        static_cast<uint64_t>(warp) * static_cast<uint64_t>(tm) *
        static_cast<uint64_t>(tn) * static_cast<uint64_t>(wmiter);
    if (warp_tile_denom == 0 || warp_tile_area % warp_tile_denom != 0) {
        return false;
    }
    const uint64_t wniter = warp_tile_area / warp_tile_denom;
    if (wniter == 0 || wn % wniter != 0) {
        return false;
    }
    const uint32_t wsubn = static_cast<uint32_t>(wn / wniter);
    if (wsubn % tn != 0) {
        return false;
    }
    if (static_cast<uint64_t>(wsubm / tm) * static_cast<uint64_t>(wsubn / tn) != warp) {
        return false;
    }
    // matmul_q4_0_f32 uses LOAD_VEC_A=8, LOAD_VEC_BATCH_A=1; LOAD_VEC_B=1 (unaligned, batch 2)
    // or LOAD_VEC_B=4 (aligned, batch 1). Each load stride must be positive and divide BM/BN.
    if (block_size % 16 != 0) {
        return false;
    }
    const uint32_t loadstride_a = block_size / 4;
    const uint32_t loadstride_b_unaligned = block_size / 16;
    const uint32_t loadstride_b_aligned = block_size / 8;
    return bm % loadstride_a == 0 &&
           bn % loadstride_b_unaligned == 0 &&
           bn % loadstride_b_aligned == 0;
}

inline ggml_vk_q4_0_f32_tile_config ggml_vk_select_q4_0_f32_tiles(
        uint32_t subgroup_size,
        uint32_t max_compute_shared_memory_size,
        uint32_t l_align,
        uint32_t m_align,
        uint32_t s_align) {
    // Select the largest power-of-two logical warp size in [8, 64] so every tile
    // satisfies BLOCK_SIZE / WARP == (BM / WM) * (BN / WN) across all Vulkan
    // subgroup sizes (1..128) and even non-power-of-two inputs.
    uint32_t q4_warp = 8;
    while (q4_warp < 64 && q4_warp * 2 <= subgroup_size) {
        q4_warp *= 2;
    }
    const uint32_t q4_s_block = std::max(q4_warp, 32u);
    const uint32_t q4_s_wm = std::min(q4_warp, 32u);

    ggml_vk_q4_0_f32_tile_config cfg{
        {128,        128, 128, 32, q4_warp * 2, 64, 2, 4, 4, 1, q4_warp},
        {128,         64,  64, 32, q4_warp,     32, 2, 4, 2, 1, q4_warp},
        {q4_s_block,  32,  32, 32, q4_s_wm,     32, 2, 2, 2, 1, q4_warp},
        {128, 128, 1},
        { 64,  64, 1},
        { 32,  32, 1},
        l_align,
        m_align,
        s_align,
    };

    if (ggml_vk_q4_0_f32_shared_bytes(cfg.m_warptile) > max_compute_shared_memory_size) {
        cfg.m_warptile = cfg.s_warptile;
        cfg.m_wg_denoms = cfg.s_wg_denoms;
        cfg.m_align = cfg.s_align;
    }
    if (ggml_vk_q4_0_f32_shared_bytes(cfg.l_warptile) > max_compute_shared_memory_size) {
        cfg.l_warptile = cfg.m_warptile;
        cfg.l_wg_denoms = cfg.m_wg_denoms;
        cfg.l_align = cfg.m_align;
    }
    return cfg;
}
