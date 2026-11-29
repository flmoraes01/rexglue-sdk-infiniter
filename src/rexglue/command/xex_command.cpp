#include "xex_command.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include <CLI/CLI.hpp>
#include <format>

#include <rex/filesystem/file_system_factory.h>
#include <rex/kernel/types/xex.h>
#include <rex/module.h>
#include <rex/result.h>

#include "codegen/tool_runtime.h"

namespace rexglue::cli {

namespace {

namespace fs = rex::filesystem;

struct XEXIconOptions {
  std::string source;
  std::string destination;
};

[[nodiscard]] rex::Result<void> WriteIcon(const XEXIconOptions& args,
                                          rex::codegen::ToolApp& tools) {
  REX_TRY_VOID(tools.Start());
  fs::IFileSystemFactory* files = REX_INTERFACE(fs::IFileSystemFactory);
  if (!files) {
    return rex::Err<void>(rex::ErrorCategory::kModule, "the file system module is not running");
  }
  std::ifstream in(args.source, std::ios::binary);
  if (!in) {
    return rex::Err<void>(rex::ErrorCategory::kNotFound, std::format("cannot read {}", args.source));
  }
  const std::vector<rex::u8> file((std::istreambuf_iterator<char>(in)),
                                  std::istreambuf_iterator<char>());
  auto parsed = files->ParseXEX(file);
  if (!parsed) {
    return rex::Err(parsed.error());
  }
  const std::unique_ptr<fs::IXEXImage> xex = std::move(*parsed);
  std::vector<rex::u8> image(xex->GetImageSize());
  REX_TRY_VOID(xex->Decode(file, image));

  // The title's XDBF database is one of the image's named resources.
  const auto* resources =
      xex->GetOptHeader<rex::kernel::XEXOptResourceInfo>(rex::kernel::kXEXHeaderResourceInfo);
  if (!resources) {
    return rex::Err<void>(rex::ErrorCategory::kNotFound, "the XEX has no resources");
  }
  const rex::u32 load_address = xex->GetSecurity().load_address;
  const rex::u32 count = (static_cast<rex::u32>(resources->size) - 4) / 16;
  for (rex::u32 i = 0; i < count; ++i) {
    const rex::kernel::XEXResource& resource = resources->resources[i];
    const rex::u32 address = resource.address;
    const rex::u32 size = resource.size;
    if (address < load_address || address - load_address > image.size() ||
        size > image.size() - (address - load_address) || size < 4 ||
        std::memcmp(image.data() + (address - load_address), "XDBF", 4) != 0) {
      continue;
    }
    const auto xdbf = files->OpenXDBF(image.data() + (address - load_address), size);
    if (!xdbf || !xdbf->IsValid()) {
      continue;
    }
    const fs::XDBFBlock icon = xdbf->GetIcon();
    if (!icon) {
      continue;
    }
    std::filesystem::create_directories(
        std::filesystem::path(args.destination).parent_path().empty()
            ? std::filesystem::path(".")
            : std::filesystem::path(args.destination).parent_path());
    std::ofstream out(args.destination, std::ios::binary);
    out.write(reinterpret_cast<const char*>(icon.buffer), static_cast<std::streamsize>(icon.size));
    if (!out) {
      return rex::Err<void>(rex::ErrorCategory::kIO,
                            std::format("cannot write {}", args.destination));
    }
    return {};
  }
  return rex::Err<void>(rex::ErrorCategory::kNotFound, "the XEX has no title icon");
}

}  // namespace

void RegisterXEX(CLI::App& parent, const CLIContext& ctx, DeferredAction& pending) {
  auto* xex = parent.add_subcommand("xex", "Read resources out of an XEX")->fallthrough();
  xex->require_subcommand(1);
  auto* icon = xex->add_subcommand("icon", "Write the title's icon (PNG) from its XDBF resource")
                   ->fallthrough();
  auto args = std::make_shared<XEXIconOptions>();
  icon->add_option("source", args->source, "XEX file")->type_name("PATH")->required();
  icon->add_option("destination", args->destination, "PNG file to write")
      ->type_name("PATH")
      ->required();
  icon->callback([args, &pending, tools = ctx.tools]() {
    pending = [args, tools]() { return WriteIcon(*args, *tools); };
  });
}

}  // namespace rexglue::cli
