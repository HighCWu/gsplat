#include <ATen/Dispatch.h>
#include <ATen/core/Tensor.h>
#include <ATen/cuda/Atomic.cuh>
#include <c10/cuda/CUDAStream.h>
#include <cooperative_groups.h>

#include "Common.h"
#include "Rasterization.h"
#include "Utils.cuh"

namespace gsplat {

namespace cg = cooperative_groups;

namespace {
constexpr uint32_t TOPK_NORM_MAX_K = 32;
constexpr float TOPK_NORM_EPS = 1e-4f;
}

////////////////////////////////////////////////////////////////
// Backward
////////////////////////////////////////////////////////////////

template <uint32_t CDIM, typename scalar_t>
__global__ void rasterize_to_pixels_image_gs_topk_bwd_kernel(
    const uint32_t I,
    const uint32_t N,
    const bool packed,
    // fwd inputs
    const vec2 *__restrict__ means2d,         // [..., N, 2] or [nnz, 2]
    const vec3 *__restrict__ conics,          // [..., N, 3] or [nnz, 3]
    const scalar_t *__restrict__ colors,      // [..., N, CDIM] or [nnz, CDIM]
    const scalar_t *__restrict__ opacities,   // [..., N] or [nnz]
    const bool *__restrict__ masks,           // [..., tile_height, tile_width]
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_size,
    const uint32_t tile_width,
    const uint32_t tile_height,
    // fwd outputs
    const uint32_t topk,
    const int32_t *__restrict__ pixel_topk,   // [..., image_height, image_width, topk]
    // grad outputs
    const scalar_t *__restrict__ v_render_colors, // [..., image_height,
                                                  // image_width, CDIM]
    // grad inputs
    vec2 *__restrict__ v_means2d,      // [..., N, 2] or [nnz, 2]
    vec3 *__restrict__ v_conics,       // [..., N, 3] or [nnz, 3]
    scalar_t *__restrict__ v_colors,   // [..., N, CDIM] or [nnz, CDIM]
    scalar_t *__restrict__ v_opacities // [..., N] or [nnz]
) {
    // each thread draws one pixel and accumulates gradients for the
    // pre-selected top-k gaussians of that pixel

    auto block = cg::this_thread_block();
    uint32_t image_id = block.group_index().x;
    uint32_t tile_id = block.group_index().y * tile_width + block.group_index().z;
    uint32_t i = block.group_index().y * tile_size + block.thread_index().y;
    uint32_t j = block.group_index().z * tile_size + block.thread_index().x;

    v_render_colors += image_id * image_height * image_width * CDIM;
    pixel_topk += image_id * image_height * image_width * topk;
    if (masks != nullptr) {
        masks += image_id * tile_height * tile_width;
    }

    // when the mask is provided, do nothing and return if
    // this tile is labeled as False
    if (masks != nullptr && !masks[tile_id]) {
        return;
    }

    const float px = (float)j + 0.5f;
    const float py = (float)i + 0.5f;
    const int32_t pix_id = min(i * image_width + j, image_width * image_height - 1);

    // keep not rasterizing threads around for reading data
    const bool inside = (i < image_height && j < image_width);
    if (!inside) {
        return;
    }

    // df/d_out for this pixel
    scalar_t v_render_c[CDIM];
#pragma unroll
    for (uint32_t k = 0; k < CDIM; ++k) {
        v_render_c[k] = v_render_colors[pix_id * CDIM + k];
    }

    float vis_local[TOPK_NORM_MAX_K];
    float denom = TOPK_NORM_EPS;
#pragma unroll
    for (uint32_t k = 0; k < TOPK_NORM_MAX_K; ++k) {
        vis_local[k] = 0.f;
    }

    // compute the normalization factor using the selected top-k gaussians
    for (uint32_t k = 0; k < topk; ++k) {
        int32_t g = pixel_topk[pix_id * topk + k];
        if (g < 0) {
            continue;
        }
        const vec3 conic = conics[g];
        const vec2 xy = means2d[g];
        const float opac = opacities[g];
        const vec2 delta = {xy.x - px, xy.y - py};
        const float sigma = 0.5f * (conic.x * delta.x * delta.x +
                                    conic.z * delta.y * delta.y) +
                            conic.y * delta.x * delta.y;
        const float vis = opac * __expf(-sigma);
        vis_local[k] = vis;
        denom += vis;
    }

    float v_vis_local[TOPK_NORM_MAX_K];
#pragma unroll
    for (uint32_t k = 0; k < TOPK_NORM_MAX_K; ++k) {
        v_vis_local[k] = 0.f;
    }

    // compute gradients w.r.t. colors and normalized weights
    for (uint32_t k = 0; k < topk; ++k) {
        int32_t g = pixel_topk[pix_id * topk + k];
        if (g < 0) {
            continue;
        }
        const float vis = vis_local[k];
        const float norm_vis = vis / denom;

        scalar_t v_color_local[CDIM] = {0.f};
        scalar_t v_norm_vis = 0.f;
        const scalar_t *rgb = colors + g * CDIM;

#pragma unroll
        for (uint32_t c = 0; c < CDIM; ++c) {
            v_color_local[c] = norm_vis * v_render_c[c];
            v_norm_vis += rgb[c] * v_render_c[c];
        }

        scalar_t *v_color_ptr = v_colors + CDIM * g;
#pragma unroll
        for (uint32_t c = 0; c < CDIM; ++c) {
            gpuAtomicAdd(v_color_ptr + c, v_color_local[c]);
        }

        const float tmp = -vis / (denom * denom) * v_norm_vis;
        for (uint32_t l = 0; l < topk; ++l) {
            if (pixel_topk[pix_id * topk + l] < 0) {
                continue;
            }
            if (l == k) {
                v_vis_local[l] += v_norm_vis / denom + tmp;
            } else {
                v_vis_local[l] += tmp;
            }
        }
    }

    // propagate gradients from the selected normalized weights back to
    // Gaussian parameters
    for (uint32_t k = 0; k < topk; ++k) {
        int32_t g = pixel_topk[pix_id * topk + k];
        if (g < 0) {
            continue;
        }

        const vec3 conic = conics[g];
        const vec2 xy = means2d[g];
        const float opac = opacities[g];
        const vec2 delta = {xy.x - px, xy.y - py};
        const float sigma = 0.5f * (conic.x * delta.x * delta.x +
                                    conic.z * delta.y * delta.y) +
                            conic.y * delta.x * delta.y;
        const float exp_term = __expf(-sigma);
        const float v_vis = v_vis_local[k];
        const float v_opacity = v_vis * exp_term;
        const float v_sigma = -v_vis * opac * exp_term;

        const vec3 v_conic_local = {
            0.5f * v_sigma * delta.x * delta.x,
            v_sigma * delta.x * delta.y,
            0.5f * v_sigma * delta.y * delta.y
        };
        const vec2 v_mean_local = {
            v_sigma * (conic.x * delta.x + conic.y * delta.y),
            v_sigma * (conic.y * delta.x + conic.z * delta.y)
        };

        float *v_conic_ptr = (float *)(v_conics) + 3 * g;
        gpuAtomicAdd(v_conic_ptr, v_conic_local.x);
        gpuAtomicAdd(v_conic_ptr + 1, v_conic_local.y);
        gpuAtomicAdd(v_conic_ptr + 2, v_conic_local.z);

        float *v_mean_ptr = (float *)(v_means2d) + 2 * g;
        gpuAtomicAdd(v_mean_ptr, v_mean_local.x);
        gpuAtomicAdd(v_mean_ptr + 1, v_mean_local.y);

        gpuAtomicAdd(v_opacities + g, v_opacity);
    }
}

template <uint32_t CDIM>
void launch_rasterize_to_pixels_image_gs_topk_bwd_kernel(
    // Gaussian parameters
    const at::Tensor means2d,         // [..., N, 2] or [nnz, 2]
    const at::Tensor conics,          // [..., N, 3] or [nnz, 3]
    const at::Tensor colors,          // [..., N, channels] or [nnz, channels]
    const at::Tensor opacities,       // [..., N]  or [nnz]
    const at::optional<at::Tensor> masks, // [..., tile_height, tile_width]
    // image size
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_size,
    // intersections
    const at::Tensor tile_offsets,    // [..., tile_height, tile_width]
    const at::Tensor flatten_ids,     // [n_isects]
    // forward outputs
    const at::Tensor pixel_topk,      // [..., image_height, image_width, topk]
    // gradients of outputs
    const at::Tensor v_render_colors, // [..., image_height, image_width, channels]
    // top-k normalization
    const uint32_t topk,
    // outputs
    at::Tensor v_means2d,  // [..., N, 2] or [nnz, 2]
    at::Tensor v_conics,   // [..., N, 3] or [nnz, 3]
    at::Tensor v_colors,   // [..., N, channels] or [nnz, channels]
    at::Tensor v_opacities // [..., N] or [nnz]
) {
    bool packed = means2d.dim() == 2;

    uint32_t N = packed ? 0 : means2d.size(-2);
    uint32_t I = v_render_colors.numel() / (image_height * image_width * CDIM);
    uint32_t tile_height = tile_offsets.size(-2);
    uint32_t tile_width = tile_offsets.size(-1);

    dim3 threads = {tile_size, tile_size, 1};
    dim3 grid = {I, tile_height, tile_width};

    rasterize_to_pixels_image_gs_topk_bwd_kernel<CDIM, float>
        <<<grid, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            I,
            N,
            packed,
            reinterpret_cast<vec2 *>(means2d.data_ptr<float>()),
            reinterpret_cast<vec3 *>(conics.data_ptr<float>()),
            colors.data_ptr<float>(),
            opacities.data_ptr<float>(),
            masks.has_value() ? masks.value().data_ptr<bool>() : nullptr,
            image_width,
            image_height,
            tile_size,
            tile_width,
            tile_height,
            topk,
            pixel_topk.data_ptr<int32_t>(),
            v_render_colors.data_ptr<float>(),
            reinterpret_cast<vec2 *>(v_means2d.data_ptr<float>()),
            reinterpret_cast<vec3 *>(v_conics.data_ptr<float>()),
            v_colors.data_ptr<float>(),
            v_opacities.data_ptr<float>()
        );
}

#define __INS__(CDIM)                                                          \
    template void launch_rasterize_to_pixels_image_gs_topk_bwd_kernel<CDIM>(   \
        const at::Tensor means2d,                                              \
        const at::Tensor conics,                                               \
        const at::Tensor colors,                                               \
        const at::Tensor opacities,                                            \
        const at::optional<at::Tensor> masks,                                  \
        uint32_t image_width,                                                  \
        uint32_t image_height,                                                 \
        uint32_t tile_size,                                                    \
        const at::Tensor tile_offsets,                                         \
        const at::Tensor flatten_ids,                                          \
        const at::Tensor pixel_topk,                                           \
        const at::Tensor v_render_colors,                                      \
        uint32_t topk,                                                         \
        at::Tensor v_means2d,                                                  \
        at::Tensor v_conics,                                                   \
        at::Tensor v_colors,                                                   \
        at::Tensor v_opacities                                                 \
    );

__INS__(1)
__INS__(2)
__INS__(3)
__INS__(4)
__INS__(5)
__INS__(8)
__INS__(9)
__INS__(16)
__INS__(17)
__INS__(32)
__INS__(33)
__INS__(64)
__INS__(65)
__INS__(128)
__INS__(129)
__INS__(256)
__INS__(257)
__INS__(512)
__INS__(513)
#undef __INS__

} // namespace gsplat
