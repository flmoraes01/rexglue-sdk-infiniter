/**
 * @file        gpu/upscaler_status.h
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <string>

#include <rex/platform.h>
#include <rex/types.h>

namespace rex::gpu {

/** Hardware dependent image features a title's options can offer. */
enum class UpscalerFeature : u8 {
  kDlss,             /**< NVIDIA DLSS (Super Resolution and DLAA). */
  kFsr,              /**< AMD FSR through the FidelityFX loader. */
  kNeuralRendering,  /**< NVIDIA DLSS Neural Rendering. */
  kXess,             /**< Intel XeSS Super Resolution. */
  kDlssFrameGeneration,  /**< NVIDIA DLSS frame generation; the detail holds "up to Nx". */
  kFsrFrameGeneration,   /**< AMD FSR frame generation. */
  kHdrOutput,            /**< HDR10 output; the detail holds the display's peak in nits. */
  kCount,
};

enum class UpscalerFeatureState : u8 {
  kUnchecked,    /**< Not probed yet. */
  kAvailable,    /**< Probed and usable. */
  kUnavailable,  /**< Missing or failed; the reason says why. */
};

struct UpscalerFeatureStatus {
  UpscalerFeatureState state = UpscalerFeatureState::kUnchecked;
  std::string reason;  /**< Why it is unavailable, for an options screen; empty otherwise. */
  std::string detail;  /**< Extra for display when available (a version), may be empty. */
};

/**
 * Records what the driver found about a feature. The D3D12 driver writes it when it probes at start
 * and when a feature fails later; any thread may read it. In rexbase, so a title reads it too.
 */
REX_API void SetUpscalerFeatureStatus(UpscalerFeature feature, UpscalerFeatureState state,
                                      std::string reason = {}, std::string detail = {});
REX_API UpscalerFeatureStatus GetUpscalerFeatureStatus(UpscalerFeature feature);

}  // namespace rex::gpu
