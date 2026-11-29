#include <rex/gpu/upscaler_status.h>

#include <array>
#include <mutex>

namespace rex::gpu {

namespace {

std::mutex& StatusMutex() {
  static std::mutex mutex;
  return mutex;
}

std::array<UpscalerFeatureStatus, static_cast<size_t>(UpscalerFeature::kCount)>& Statuses() {
  static std::array<UpscalerFeatureStatus, static_cast<size_t>(UpscalerFeature::kCount)> statuses;
  return statuses;
}

}  // namespace

void SetUpscalerFeatureStatus(UpscalerFeature feature, UpscalerFeatureState state,
                              std::string reason, std::string detail) {
  const size_t index = static_cast<size_t>(feature);
  if (index >= static_cast<size_t>(UpscalerFeature::kCount)) {
    return;
  }
  std::lock_guard lock(StatusMutex());
  Statuses()[index] = {state, std::move(reason), std::move(detail)};
}

UpscalerFeatureStatus GetUpscalerFeatureStatus(UpscalerFeature feature) {
  const size_t index = static_cast<size_t>(feature);
  if (index >= static_cast<size_t>(UpscalerFeature::kCount)) {
    return {};
  }
  std::lock_guard lock(StatusMutex());
  return Statuses()[index];
}

}  // namespace rex::gpu
