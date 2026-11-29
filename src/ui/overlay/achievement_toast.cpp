#include "ui/overlay/achievement_toast.h"
#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>

#include <rex/logging/log_category.h>
#include <rex/platform.h>

#if REX_PLATFORM_WIN32
#include <windows.h>
#endif

#include <rex/ui/style.h>

namespace rex::ui {

AchievementToastDialog::AchievementToastDialog(const ModuleOverlayContext& context)
    : AchievementNotificationDialog(context), icon_cache_(context.achievements) {}

AchievementToastDialog::~AchievementToastDialog() {}

void AchievementToastDialog::Push(const Achievement& achievement) {
  std::lock_guard<std::mutex> lock(mutex_);
  queue_.push_back({achievement, std::chrono::steady_clock::now()});
}

bool AchievementToastDialog::NeedsContinuousPaint() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return !queue_.empty();
}

namespace {

f32 Smooth(f32 x) {
  x = std::clamp(x, 0.0f, 1.0f);
  return x * x * (3.0f - 2.0f * x);
}

// Scales a PCM WAV's 16-bit samples in place; other formats are left as they are.
void ScaleWav(std::vector<char>& wav, f64 volume) {
  if (wav.size() < 44 || std::memcmp(wav.data(), "RIFF", 4) != 0 ||
      std::memcmp(wav.data() + 8, "WAVE", 4) != 0) {
    return;
  }
  size_t at = 12;
  u16 bits = 0;
  while (at + 8 <= wav.size()) {
    u32 size = 0;
    std::memcpy(&size, wav.data() + at + 4, 4);
    if (std::memcmp(wav.data() + at, "fmt ", 4) == 0 && size >= 16 && at + 8 + 16 <= wav.size()) {
      std::memcpy(&bits, wav.data() + at + 8 + 14, 2);
    } else if (std::memcmp(wav.data() + at, "data", 4) == 0 && bits == 16) {
      const size_t end = std::min(wav.size(), at + 8 + size);
      for (size_t i = at + 8; i + 1 < end; i += 2) {
        i16 sample;
        std::memcpy(&sample, wav.data() + i, 2);
        sample = static_cast<i16>(std::lround(sample * volume));
        std::memcpy(wav.data() + i, &sample, 2);
      }
      return;
    }
    at += 8 + size + (size & 1);
  }
}

}  // namespace

void AchievementToastDialog::PlayNotificationSound() {
#if REX_PLATFORM_WIN32
  const UISettings& settings = ui_.GetSettings();
  const std::string& path = settings.achievement_sound.Get();
  const f64 volume = settings.achievement_volume.Get();
  if (path.empty() || volume <= 0.0) {
    return;
  }
  if (path != sound_path_ || volume != sound_volume_) {
    sound_path_ = path;
    sound_volume_ = volume;
    sound_.clear();
    std::filesystem::path file(path);
    if (file.is_relative()) {
      wchar_t exe_path[MAX_PATH] = {};
      GetModuleFileNameW(nullptr, exe_path, MAX_PATH);
      file = std::filesystem::path(exe_path).parent_path() / file;
    }
    std::ifstream in(file, std::ios::binary);
    if (!in) {
      REXUI_WARN("achievement sound {} not found", path);
      return;
    }
    sound_.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    ScaleWav(sound_, volume);
  }
  if (!sound_.empty()) {
    // winmm's PlaySound, loaded on first use so the UI module links nothing more. The buffer
    // stays alive in the dialog while it plays.
    using PlaySoundFunction = BOOL(WINAPI*)(LPCSTR, HMODULE, DWORD);
    static const PlaySoundFunction play = [] {
      HMODULE winmm = LoadLibraryW(L"winmm.dll");
      return winmm ? reinterpret_cast<PlaySoundFunction>(GetProcAddress(winmm, "PlaySoundA"))
                   : nullptr;
    }();
    constexpr DWORD kMemory = 0x0004, kAsync = 0x0001, kNoDefault = 0x0002;  // SND_*
    if (play) {
      play(sound_.data(), nullptr, kMemory | kAsync | kNoDefault);
    }
  }
#endif
}

bool AchievementToastDialog::Draw(ImGuiIO& io) {
  auto now = std::chrono::steady_clock::now();

  PendingToast toast;
  f32 age = 0.0f;
  bool appeared = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    while (!queue_.empty()) {
      auto& visible_since = queue_.front().visible_since;
      if (!visible_since) {
        visible_since = now;
        appeared = true;
      }
      age = std::chrono::duration<f32>(now - *visible_since).count();
      if (age >= kDisplaySeconds) {
        queue_.pop_front();
      } else {
        break;
      }
    }
    if (queue_.empty()) {
      return true;
    }
    toast = queue_.front();
  }
  if (appeared) {
    PlayNotificationSound();
  }

  // A rounded bar that grows out of a circle holding the achievement's icon, holds, and shrinks
  // back into the circle before it fades.
  const f32 scale = std::max(1.0f, io.DisplaySize.y / 720.0f);
  const f32 height = 58.0f * scale;
  const f32 full_width = 440.0f * scale;
  const f32 appear = Smooth(age / 0.25f);
  const f32 grow = Smooth((age - 0.25f) / 0.4f);
  const f32 shrink = Smooth((age - (kDisplaySeconds - 0.75f)) / 0.4f);
  const f32 fade = 1.0f - Smooth((age - (kDisplaySeconds - 0.3f)) / 0.3f);
  const f32 open = grow * (1.0f - shrink);
  const f32 alpha = appear * fade;
  const f32 width = height + (full_width - height) * open;

  const std::string& position = ui_.GetSettings().achievement_toast_position.Get();
  const bool top = position.starts_with("top");
  const bool right = position.ends_with("right");
  const f32 margin = io.DisplaySize.y * 0.07f;
  // Centred on its full width, so it grows to the right of where the circle appears.
  const f32 x = right ? io.DisplaySize.x - full_width - margin * 0.6f
                      : (io.DisplaySize.x - full_width) * 0.5f;
  const f32 y = top ? margin : io.DisplaySize.y - margin - height;

  ImDrawList* draw = ImGui::GetForegroundDrawList();
  auto color = [alpha](int r, int g, int b, f32 a) {
    return IM_COL32(r, g, b, static_cast<int>(255.0f * a * alpha));
  };
  const ImVec2 bar_min(x, y), bar_max(x + width, y + height);
  const f32 radius = height * 0.5f;
  draw->AddRectFilled(ImVec2(x + 2 * scale, y + 3 * scale),
                      ImVec2(bar_max.x + 2 * scale, bar_max.y + 3 * scale), color(0, 0, 0, 0.45f),
                      radius);
  draw->AddRectFilled(bar_min, bar_max, color(34, 34, 38, 0.96f), radius);
  // A soft highlight on the upper half.
  draw->AddRectFilled(bar_min, ImVec2(bar_max.x, y + radius), color(255, 255, 255, 0.07f), radius,
                      ImDrawFlags_RoundCornersTop);
  draw->AddRect(bar_min, bar_max, color(150, 150, 156, 0.9f), radius, 0, 1.5f * scale);

  // The circle and its icon.
  const ImVec2 center(x + radius, y + radius);
  draw->AddCircleFilled(center, radius - 2.0f * scale, color(18, 18, 20, 1.0f), 48);
  draw->AddCircle(center, radius - 2.0f * scale, color(120, 190, 60, 1.0f), 48, 2.5f * scale);
  const f32 icon_half = radius - 7.0f * scale;
  if (ImTextureData* icon = icon_cache_.GetIcon(toast.achievement)) {
    draw->AddImageRounded(icon->GetTexRef(), ImVec2(center.x - icon_half, center.y - icon_half),
                          ImVec2(center.x + icon_half, center.y + icon_half), ImVec2(0, 0),
                          ImVec2(1, 1), color(255, 255, 255, 1.0f), icon_half);
  } else {
    ImFont* font = ImGui::GetFont();
    const f32 size = height * 0.42f;
    const ImVec2 text = font->CalcTextSizeA(size, FLT_MAX, 0.0f, "G");
    draw->AddText(font, size, ImVec2(center.x - text.x * 0.5f, center.y - text.y * 0.5f),
                  color(120, 190, 60, 1.0f), "G");
  }

  // The text, revealed as the bar grows.
  if (open > 0.05f) {
    ImFont* font = ImGui::GetFont();
    const f32 small = 15.0f * scale;
    const f32 large = 19.0f * scale;
    const f32 text_x = x + height + 6.0f * scale;
    const f32 text_alpha = Smooth((open - 0.4f) / 0.6f);
    auto text_color = [&](int r, int g, int b) {
      return IM_COL32(r, g, b, static_cast<int>(255.0f * alpha * text_alpha));
    };
    draw->PushClipRect(ImVec2(x + height * 0.5f, y), ImVec2(bar_max.x - radius * 0.5f, bar_max.y),
                       true);
    draw->AddText(font, small, ImVec2(text_x, y + 8.0f * scale), text_color(190, 190, 196),
                  "Achievement unlocked");
    const std::string line =
        std::to_string(toast.achievement.gamerscore) + "G - " + toast.achievement.label;
    draw->AddText(font, large, ImVec2(text_x, y + height - large - 9.0f * scale),
                  text_color(250, 250, 250), line.c_str());
    draw->PopClipRect();
  }
  return true;
}

}  // namespace rex::ui
