#pragma once

#include "ggml-vulkan-q4-f32-tiles.h"

#include <array>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

inline bool check_vulkan_q4_0_f32_tile_configurations(std::string & error) {
    if (ggml_vk_q4_0_f32_tile_geometry_valid({32, 32, 32, 32, 32, 32, 2, 2, 2, 1, 16})) {
        error = "tile validator must reject invalid subgroup-16 small tile";
        return false;
    }
    if (ggml_vk_q4_0_f32_tile_geometry_valid({128, 128, 128, 32, 256, 64, 2, 4, 4, 1, 128})) {
        error = "tile validator must reject WM > BM subgroup-128 tile";
        return false;
    }
    if (ggml_vk_q4_0_f32_tile_geometry_valid({128, 128, 128, 16, 64, 64, 2, 4, 4, 1, 32})) {
        error = "tile validator must reject BK != 32 for Q4_0 tile";
        return false;
    }
    if (ggml_vk_q4_0_f32_tile_geometry_valid({32, 32, 32, 32, 32, 32, 2, 1, 2, 1, 32})) {
        error = "tile validator must reject odd TM (mul_mm.comp iterates TM / 2)";
        return false;
    }

    constexpr uint32_t kSubgroupSizes[] = {0, 1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256};
    constexpr uint32_t kSharedLimits[] = {
        0, 8703, 8704, 16384, 17407, 17408, 32768, 34815, 34816, 49152, 65536, 131072,
    };
    for (uint32_t subgroup_size : kSubgroupSizes) {
        const uint32_t expected_warp =
            subgroup_size >= 64 ? 64u :
            subgroup_size >= 32 ? 32u :
            subgroup_size >= 16 ? 16u : 8u;
        for (uint32_t max_shared : kSharedLimits) {
            const auto cfg = ggml_vk_select_q4_0_f32_tiles(subgroup_size, max_shared, 128, 64, 32);
            const uint32_t expected_s = 32;
            const uint32_t expected_m = max_shared >= 17408u ? 64u : 32u;
            const uint32_t expected_l = max_shared >= 34816u ? 128u : expected_m;
            struct TileCheck {
                const char * name;
                const std::vector<uint32_t> * tile;
                const std::array<uint32_t, 3> * wg_denoms;
                uint32_t align;
                uint32_t expected_dim;
            };
            const TileCheck checks[] = {
                {"L", &cfg.l_warptile, &cfg.l_wg_denoms, cfg.l_align, expected_l},
                {"M", &cfg.m_warptile, &cfg.m_wg_denoms, cfg.m_align, expected_m},
                {"S", &cfg.s_warptile, &cfg.s_wg_denoms, cfg.s_align, expected_s},
            };
            for (const auto & item : checks) {
                const auto & t = *item.tile;
                const bool fits = max_shared < 8704u || ggml_vk_q4_0_f32_shared_bytes(t) <= max_shared;
                if (!ggml_vk_q4_0_f32_tile_geometry_valid(t) ||
                        t[10] != expected_warp ||
                        t[1] != item.expected_dim || t[2] != item.expected_dim ||
                        *item.wg_denoms != (std::array<uint32_t, 3>{item.expected_dim, item.expected_dim, 1u}) ||
                        item.align != item.expected_dim ||
                        !fits) {
                    std::ostringstream oss;
                    oss << "invalid Q4_0 F32 tile " << item.name
                        << " for subgroup_size=" << subgroup_size
                        << " max_shared=" << max_shared;
                    error = oss.str();
                    return false;
                }
            }
        }
    }
    return true;
}
