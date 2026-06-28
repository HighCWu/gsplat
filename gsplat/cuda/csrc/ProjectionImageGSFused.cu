#include <ATen/Dispatch.h>
#include <ATen/core/Tensor.h>
#include <ATen/cuda/Atomic.cuh>
#include <c10/cuda/CUDAStream.h>
#include <cooperative_groups.h>

#include "Common.h"
#include "Projection.h"
#include "Utils.cuh"

namespace gsplat {

namespace cg = cooperative_groups;

template <typename scalar_t>
__global__ void projection_image_gs_fused_fwd_kernel(
    const uint32_t B,
    const uint32_t N,
    const scalar_t *__restrict__ means,    // [B, N, 2]
    const scalar_t *__restrict__ covars,   // [B, N, 3] optional
    const scalar_t *__restrict__ thetas,   // [B, N] optional
    const scalar_t *__restrict__ scales,   // [B, N, 2] optional
    const scalar_t *__restrict__ opacities, // [B, N] optional
    const uint32_t image_width,
    const uint32_t image_height,
    const float eps2d,
    const float radius_clip,
    // outputs
    int32_t *__restrict__ radii,         // [B, N, 2]
    scalar_t *__restrict__ means2d,      // [B, N, 2]
    scalar_t *__restrict__ depths,       // [B, N]
    scalar_t *__restrict__ conics,       // [B, N, 3]
    scalar_t *__restrict__ compensations // [B, N] optional
) {
    // parallelize over B * N.
    uint32_t idx = cg::this_grid().thread_rank();
    if (idx >= B * N) {
        return;
    }

    // shift pointers to the current gaussian
    means += idx * 2;

    // Project means from normalized device coordinates (NDC) to pixel space
    vec2 mean2d(
        (means[0] + 1.0f) * image_width * 0.5f,
        (means[1] + 1.0f) * image_height * 0.5f
    );

    // transform Gaussian covariance to camera space
    mat2 covar2d;
    if (covars != nullptr) {
        covars += idx * 3;
        covar2d = mat2(
            covars[0],
            covars[1], // 1st column
            covars[1],
            covars[2] // 2nd column
        );
    } else {
        // compute from thetas (rotation angles) and scales
        scales += idx * 2;
        thetas += idx;

        scalar_t s_x = scales[0];
        scalar_t s_y = scales[1];
        scalar_t cos_t = cosf(thetas[0]);
        scalar_t sin_t = sinf(thetas[0]);

        mat2 R = mat2(cos_t, sin_t, -sin_t, cos_t);
        mat2 S = mat2(s_x, 0.0f, 0.0f, s_y);

        mat2 M = R * S;
        covar2d = M * glm::transpose(M);
    }

    float compensation;
    float det = add_blur(eps2d, covar2d, compensation);
    if (det <= 0.f) {
        radii[idx * 2] = 0;
        radii[idx * 2 + 1] = 0;
        return;
    }

    // compute the inverse of the 2d covariance
    mat2 covar2d_inv = glm::inverse(covar2d);

    float extend = 3.33f;
    if (opacities != nullptr) {
        float opacity = opacities[idx];
        if (compensations != nullptr) {
            // we assume compensation term will be applied later on.
            opacity *= compensation;
        }
        if (opacity < ALPHA_THRESHOLD) {
            radii[idx * 2] = 0;
            radii[idx * 2 + 1] = 0;
            return;
        }
        // Compute opacity-aware bounding box.
        // https://arxiv.org/pdf/2402.00525 Section B.2
        extend = min(extend, sqrt(2.0f * __logf(opacity / ALPHA_THRESHOLD)));
    }

    // compute tight rectangular bounding box (non differentiable)
    // https://arxiv.org/pdf/2402.00525
    float radius_x = ceilf(extend * sqrtf(covar2d[0][0]));
    float radius_y = ceilf(extend * sqrtf(covar2d[1][1]));

    if (radius_x <= radius_clip && radius_y <= radius_clip) {
        radii[idx * 2] = 0;
        radii[idx * 2 + 1] = 0;
        return;
    }

    // mask out gaussians outside the image region
    if (mean2d.x + radius_x <= 0 || mean2d.x - radius_x >= image_width ||
        mean2d.y + radius_y <= 0 || mean2d.y - radius_y >= image_height) {
        radii[idx * 2] = 0;
        radii[idx * 2 + 1] = 0;
        return;
    }

    // write to outputs
    radii[idx * 2] = (int32_t)radius_x;
    radii[idx * 2 + 1] = (int32_t)radius_y;
    means2d[idx * 2] = mean2d.x;
    means2d[idx * 2 + 1] = mean2d.y;
    depths[idx] = 0.0f; // 2D Gaussians have no depth
    conics[idx * 3] = covar2d_inv[0][0];
    conics[idx * 3 + 1] = covar2d_inv[0][1];
    conics[idx * 3 + 2] = covar2d_inv[1][1];
    if (compensations != nullptr) {
        compensations[idx] = compensation;
    }
}

void launch_projection_image_gs_fused_fwd_kernel(
    // inputs
    const at::Tensor means,                // [..., N, 2]
    const at::optional<at::Tensor> covars, // [..., N, 3] optional
    const at::optional<at::Tensor> thetas, // [..., N] optional
    const at::optional<at::Tensor> scales, // [..., N, 2] optional
    const at::optional<at::Tensor> opacities, // [..., N] optional
    const uint32_t image_width,
    const uint32_t image_height,
    const float eps2d,
    const float radius_clip,
    // outputs
    at::Tensor radii,                      // [..., N, 2]
    at::Tensor means2d,                    // [..., N, 2]
    at::Tensor depths,                     // [..., N]
    at::Tensor conics,                     // [..., N, 3]
    at::optional<at::Tensor> compensations // [..., N] optional
) {
    uint32_t N = means.size(-2);    // number of gaussians
    uint32_t B = means.numel() / (N * 2);    // number of batches

    int64_t n_elements = B * N;
    dim3 threads(256);
    dim3 grid((n_elements + threads.x - 1) / threads.x);
    int64_t shmem_size = 0; // No shared memory used in this kernel

    if (n_elements == 0) {
        // skip the kernel launch if there are no elements
        return;
    }

    AT_DISPATCH_FLOATING_TYPES(
        means.scalar_type(),
        "projection_image_gs_fused_fwd_kernel",
        [&]() {
            projection_image_gs_fused_fwd_kernel<scalar_t>
                <<<grid,
                   threads,
                   shmem_size,
                   at::cuda::getCurrentCUDAStream()>>>(
                    B,
                    N,
                    means.data_ptr<scalar_t>(),
                    covars.has_value() ? covars.value().data_ptr<scalar_t>()
                                       : nullptr,
                    thetas.has_value() ? thetas.value().data_ptr<scalar_t>()
                                       : nullptr,
                    scales.has_value() ? scales.value().data_ptr<scalar_t>()
                                       : nullptr,
                    opacities.has_value() ? opacities.value().data_ptr<scalar_t>()
                                          : nullptr,
                    image_width,
                    image_height,
                    eps2d,
                    radius_clip,
                    radii.data_ptr<int32_t>(),
                    means2d.data_ptr<scalar_t>(),
                    depths.data_ptr<scalar_t>(),
                    conics.data_ptr<scalar_t>(),
                    compensations.has_value()
                        ? compensations.value().data_ptr<scalar_t>()
                        : nullptr
                );
        }
    );
}

template <typename scalar_t>
__global__ void projection_image_gs_fused_bwd_kernel(
    // fwd inputs
    const uint32_t B,
    const uint32_t N,
    const scalar_t *__restrict__ means,    // [B, N, 2]
    const scalar_t *__restrict__ covars,   // [B, N, 3] optional
    const scalar_t *__restrict__ thetas,   // [B, N] optional
    const scalar_t *__restrict__ scales,   // [B, N, 2] optional
    const uint32_t image_width,
    const uint32_t image_height,
    const float eps2d,
    // fwd outputs
    const int32_t *__restrict__ radii,          // [B, N, 2]
    const scalar_t *__restrict__ conics,        // [B, N, 3]
    const scalar_t *__restrict__ compensations, // [B, N] optional
    // grad outputs
    const scalar_t *__restrict__ v_means2d,       // [B, N, 2]
    const scalar_t *__restrict__ v_depths,        // [B, N]
    const scalar_t *__restrict__ v_conics,        // [B, N, 3]
    const scalar_t *__restrict__ v_compensations, // [B, N] optional
    // grad inputs
    scalar_t *__restrict__ v_means,   // [B, N, 2]
    scalar_t *__restrict__ v_covars,  // [B, N, 3] optional
    scalar_t *__restrict__ v_thetas,  // [B, N] optional
    scalar_t *__restrict__ v_scales   // [B, N, 2] optional
) {
    // parallelize over B * N.
    uint32_t idx = cg::this_grid().thread_rank();
    if (idx >= B * N || radii[idx * 2] <= 0 || radii[idx * 2 + 1] <= 0) {
        return;
    }

    // shift pointers to the current gaussian
    conics += idx * 3;
    v_means2d += idx * 2;
    v_conics += idx * 3;

    // vjp: compute the inverse of the 2d covariance
    mat2 covar2d_inv = mat2(conics[0], conics[1], conics[1], conics[2]);
    mat2 v_covar2d_inv =
        mat2(v_conics[0], v_conics[1] * .5f, v_conics[1] * .5f, v_conics[2]);
    mat2 v_covar2d(0.f);
    inverse_vjp(covar2d_inv, v_covar2d_inv, v_covar2d);

    if (v_compensations != nullptr) {
        // vjp: compensation term
        const float compensation = compensations[idx];
        const float v_compensation = v_compensations[idx];
        add_blur_vjp(
            eps2d, covar2d_inv, compensation, v_compensation, v_covar2d
        );
    }
    
    // vjp: Project means from pixel to NDC space
    // Note: The v_depths gradient is ignored as depth is constant and not a function of any input.
    v_means[idx * 2] = v_means2d[0] * image_width * 0.5f;
    v_means[idx * 2 + 1] = v_means2d[1] * image_height * 0.5f;
    
    if (v_covars != nullptr) {
        // Output gradients w.r.t. the covariance matrix
        v_covars += idx * 3;
        v_covars[0] = v_covar2d[0][0];
        v_covars[1] = v_covar2d[0][1] + v_covar2d[1][0];
        v_covars[2] = v_covar2d[1][1];
    } else {
        // Directly output gradients w.r.t. the theta and scale
        const scalar_t s_x = scales[idx * 2];
        const scalar_t s_y = scales[idx * 2 + 1];
        const scalar_t theta = thetas[idx];
        
        const scalar_t cos_t = cosf(theta);
        const scalar_t sin_t = sinf(theta);

        mat2 R = mat2(cos_t, sin_t, -sin_t, cos_t);
        mat2 S = mat2(s_x, 0.0f, 0.0f, s_y);
        mat2 M = R * S;

        // vjp: V = M * M^T => v_M = 2 * v_V * M
        mat2 v_M = 2.0f * v_covar2d * M;

        //vjp: M = R * S => v_R = v_M * S^T, v_S = R^T * v_M
        mat2 v_S = glm::transpose(R) * v_M;
        mat2 v_R = v_M * glm::transpose(S);

        // vjp: From v_S to v_scales
        v_scales[idx * 2] = v_S[0][0];
        v_scales[idx * 2 + 1] = v_S[1][1];
        
        // vjp: From v_R to v_theta
        // dR/d_theta = [-sin_t, cos_t; -cos_t, -sin_t]
        // v_theta = sum(v_R * dR/d_theta) (element-wise product)
        v_thetas[idx] = v_R[0][0] * (-sin_t) + v_R[0][1] * cos_t + 
                        v_R[1][0] * (-cos_t) + v_R[1][1] * (-sin_t);
    }
}

void launch_projection_image_gs_fused_bwd_kernel(
    // fwd inputs
    const at::Tensor means,                // [..., N, 2]
    const at::optional<at::Tensor> covars, // [..., N, 3] optional
    const at::optional<at::Tensor> thetas, // [..., N] optional
    const at::optional<at::Tensor> scales, // [..., N, 2] optional
    const uint32_t image_width,
    const uint32_t image_height,
    const float eps2d,
    // fwd outputs
    const at::Tensor radii,                  // [..., N, 2]
    const at::Tensor conics,                 // [..., N, 3]
    const at::optional<at::Tensor> compensations, // [..., N] optional
    // grad outputs
    const at::Tensor v_means2d,              // [..., N, 2]
    const at::Tensor v_depths,                      // [..., N]
    const at::Tensor v_conics,               // [..., N, 3]
    const at::optional<at::Tensor> v_compensations, // [..., N] optional
    // outputs
    at::Tensor v_means,   // [..., N, 2]
    at::Tensor v_covars,  // [..., N, 3]
    at::Tensor v_thetas,  // [..., N]
    at::Tensor v_scales   // [..., N, 2]
) {
    uint32_t N = means.size(-2);    // number of gaussians
    uint32_t B = means.numel() / (N * 2); // number of batches

    int64_t n_elements = B * N;
    dim3 threads(256);
    dim3 grid((n_elements + threads.x - 1) / threads.x);
    int64_t shmem_size = 0; // No shared memory used in this kernel

    if (n_elements == 0) {
        // skip the kernel launch if there are no elements
        return;
    }

    AT_DISPATCH_FLOATING_TYPES(
        means.scalar_type(),
        "projection_image_gs_fused_bwd_kernel",
        [&]() {
            projection_image_gs_fused_bwd_kernel<scalar_t>
                <<<grid,
                   threads,
                   shmem_size,
                   at::cuda::getCurrentCUDAStream()>>>(
                    B, 
                    N,
                    means.data_ptr<scalar_t>(),
                    covars.has_value() ? covars.value().data_ptr<scalar_t>()
                                       : nullptr,
                    covars.has_value() ? nullptr
                                       : thetas.value().data_ptr<scalar_t>(),
                    covars.has_value() ? nullptr
                                       : scales.value().data_ptr<scalar_t>(),
                    image_width,
                    image_height,
                    eps2d,
                    radii.data_ptr<int32_t>(),
                    conics.data_ptr<scalar_t>(),
                    compensations.has_value()
                        ? compensations.value().data_ptr<scalar_t>()
                        : nullptr,
                    v_means2d.data_ptr<scalar_t>(),
                    v_depths.data_ptr<scalar_t>(),
                    v_conics.data_ptr<scalar_t>(),
                    v_compensations.has_value()
                        ? v_compensations.value().data_ptr<scalar_t>()
                        : nullptr,
                    v_means.data_ptr<scalar_t>(),
                    covars.has_value() ? v_covars.data_ptr<scalar_t>()
                                       : nullptr,
                    covars.has_value() ? nullptr : v_thetas.data_ptr<scalar_t>(),
                    covars.has_value() ? nullptr
                                       : v_scales.data_ptr<scalar_t>()
                );
        }
    );
}

} // namespace gsplat
