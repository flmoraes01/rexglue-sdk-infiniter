#include <rex/gpu/frame_capture.h>

#include <mutex>
#include <utility>

namespace rex::gpu {

namespace {

std::mutex& RequestMutex() {
  static std::mutex mutex;
  return mutex;
}

FrameCaptureCallback& PendingRequest() {
  static FrameCaptureCallback pending;
  return pending;
}

}  // namespace

void RequestFrameCapture(FrameCaptureCallback on_captured) {
  std::lock_guard lock(RequestMutex());
  PendingRequest() = std::move(on_captured);
}

FrameCaptureCallback TakeFrameCaptureRequest() {
  std::lock_guard lock(RequestMutex());
  return std::exchange(PendingRequest(), nullptr);
}

}  // namespace rex::gpu
