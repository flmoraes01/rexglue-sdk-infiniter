/**
 * @file        gpu/frame_capture.h
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <functional>
#include <vector>

#include <rex/platform.h>
#include <rex/types.h>

namespace rex::gpu {

/** One presented frame as the player sees it, without the UI overlays. */
struct CapturedFrame {
  u32 width = 0;
  u32 height = 0;
  std::vector<u8> rgba;  /**< 8 bit RGBA rows, top down, alpha 255; empty when the capture failed. */
};

using FrameCaptureCallback = std::function<void(CapturedFrame frame)>;

/**
 * Asks for the next presented frame, as a screenshot. The presenter copies it before drawing the
 * UI overlays and calls on_captured on its paint thread once the GPU is done, so the callback
 * should hand slow work (encoding, writing a file) to another thread. A newer request replaces one
 * not taken yet. Any thread. In rexbase, so a title asks and a GPU driver answers.
 */
REX_API void RequestFrameCapture(FrameCaptureCallback on_captured);

/** For the presenter: takes the pending request, empty when there is none. */
REX_API FrameCaptureCallback TakeFrameCaptureRequest();

}  // namespace rex::gpu
