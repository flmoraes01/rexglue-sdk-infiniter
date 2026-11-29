/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <filesystem>
#include <bit>
#include <algorithm>
#include <chrono>
#include <format>
#include <cstdio>
#include <cmath>
#include <cstdio>

#include <rex/gpu/scene_camera.h>
#include <rex/gpu/upscaler_status.h>
#include <cstdarg>
#include <cstring>
#include <sstream>
#include <utility>

#include <rex/bit.h>
#include <rex/math.h>
#include <rex/assert.h>
#include <rex/platform/perf.h>
#include "gpu/xenos/d3d12/command_processor.h"
#include "gpu/xenos/host/d3d12/streamline_runtime.h"
#include "gpu/xenos/physical_memory.h"
#include "gpu/xenos/d3d12/d3d12_xenos_graphics_driver.h"
#include "gpu/xenos/d3d12/shader.h"
#include <rex/title.h>
#include <rex/xenos/register.h>
#include "gpu/xenos/draw_state.h"
#include <rex/xenos/fetch.h>
#include <rex/xenos/format.h>
#include <rex/xenos/state.h>
#include <rex/logging/log_category.h>
#include <rex/memory/endian.h>
#include "gpu/xenos/host/d3d12/d3d12_presenter.h"
#include "gpu/xenos/host/d3d12/d3d12_objects.h"
#include "gpu/xenos/host/renderdoc_api.h"

#define REXGPU_FINE_GRAINED_DRAW_SCOPES 1

namespace rex::gpu::d3d12 {

namespace shaders {
#include "../shaders/bytecode/d3d12_5_1/apply_gamma_pwl_cs.h"
#include "../shaders/bytecode/d3d12_5_1/apply_gamma_pwl_fxaa_luma_cs.h"
#include "../shaders/bytecode/d3d12_5_1/apply_gamma_table_cs.h"
#include "../shaders/bytecode/d3d12_5_1/apply_gamma_table_fxaa_luma_cs.h"
#include "../shaders/bytecode/d3d12_5_1/fxaa_cs.h"
#include "../shaders/bytecode/d3d12_5_1/fxaa_extreme_cs.h"
#include "../shaders/bytecode/d3d12_5_1/resolve_downscale_cs.h"
}  // namespace shaders

D3D12CommandProcessor::D3D12CommandProcessor(D3D12XenosGraphicsDriver* graphics_system,
                                             const TitleInfo& info, IPhysicalMemory& memory,
                                             IPhysicalWriteWatch& watch,
                                             IGuestInterrupts& interrupts)
    : CommandProcessor(graphics_system, info, memory, watch, interrupts),
      deferred_command_list_(*this) {
  driver_readback_memexport_ = &GetD3D12Settings().readback_memexport;
}
D3D12CommandProcessor::~D3D12CommandProcessor() = default;

const D3D12Settings& D3D12CommandProcessor::GetD3D12Settings() const {
  return static_cast<const D3D12XenosGraphicsDriver*>(graphics_system_)->GetD3D12Settings();
}

namespace {

bool IsGPUDebugMarkersEnabled(const D3D12Settings& settings) {
  static bool cached = false;
  static bool result = false;
  if (!cached) {
    cached = true;
    if (settings.debug_markers.Get()) {
      result = true;
      REXGPU_INFO("GPU debug markers enabled via CVar");
    } else {
      auto renderdoc_api = rex::gpu::RenderDocAPI::CreateIfConnected();
      if (renderdoc_api) {
        result = true;
        REXGPU_INFO("GPU debug markers auto-enabled (RenderDoc detected)");
      }
    }
  }
  return result;
}

}  // namespace

void D3D12CommandProcessor::UpdateDebugMarkersEnabled() {
  debug_markers_enabled_ = IsGPUDebugMarkersEnabled(GetD3D12Settings());
}

void D3D12CommandProcessor::PushDebugMarker(const char* format, ...) {
  if (!debug_markers_enabled_) {
    return;
  }
  char label[256];
  va_list args;
  va_start(args, format);
  vsnprintf(label, sizeof(label), format, args);
  va_end(args);
  deferred_command_list_.BeginDebugMarker(label);
}

void D3D12CommandProcessor::PopDebugMarker() {
  if (!debug_markers_enabled_) {
    return;
  }
  deferred_command_list_.EndDebugMarker();
}

void D3D12CommandProcessor::InsertDebugMarker(const char* format, ...) {
  if (!debug_markers_enabled_) {
    return;
  }
  char label[256];
  va_list args;
  va_start(args, format);
  vsnprintf(label, sizeof(label), format, args);
  va_end(args);
  deferred_command_list_.InsertDebugMarker(label);
}

void D3D12CommandProcessor::ClearCaches() {
  CommandProcessor::ClearCaches();
  InvalidateAllVertexBufferResidency();
  cache_clear_requested_ = true;
}

void D3D12CommandProcessor::InvalidateGPUMemory() {
  if (shared_memory_) {
    shared_memory_->InvalidateAllPages();
  }
}

void D3D12CommandProcessor::InitializeShaderStorage(const std::filesystem::path& cache_root,
                                                    u32 title_id, bool blocking) {
  CommandProcessor::InitializeShaderStorage(cache_root, title_id, blocking);
  pipeline_cache_->InitializeShaderStorage(cache_root, title_id, blocking);
}

bool D3D12CommandProcessor::ExecutePacketType3_EVENT_WRITE_ZPD(memory::RingBuffer* reader,
                                                               u32 packet, u32 count) {
  if (!GetXenosSettings().occlusion_query_enable.Get() || !occlusion_query_resources_available_) {
    return CommandProcessor::ExecutePacketType3_EVENT_WRITE_ZPD(reader, packet, count);
  }

  REX_ASSERT(count == 1);
  u32 initiator = reader->ReadAndSwap<u32>();
  WriteRegister(std::to_underlying(xenos::Register::VGT_EVENT_INITIATOR), initiator & 0x3F);

  u32 sample_count_addr =
      register_file_->values[std::to_underlying(xenos::Register::RB_SAMPLE_COUNT_ADDR)];
  auto* sample_counts = GetPhysicalForWrite<xenos::DepthSampleCounts>(
      physical_memory_, sample_count_addr, sizeof(xenos::DepthSampleCounts));
  if (!sample_counts) {
    DisableHostOcclusionQueries();
    return true;
  }

  auto write_fallback_result = [this, sample_counts]() -> bool {
    auto fake_sample_count = GetXenosSettings().query_occlusion_fake_sample_count.Get();
    if (fake_sample_count < 0) {
      return true;
    }
    bool is_end_via_z_pass =
        sample_counts->ZPass_A == kQueryFinished || sample_counts->ZPass_B == kQueryFinished;
    bool is_end_via_z_fail =
        sample_counts->ZFail_A == kQueryFinished || sample_counts->ZFail_B == kQueryFinished;
    WriteSampleCounts(*sample_counts, is_end_via_z_pass || is_end_via_z_fail
                                          ? static_cast<u32>(fake_sample_count)
                                          : 0);
    return true;
  };

  bool is_end_via_z_pass =
      sample_counts->ZPass_A == kQueryFinished || sample_counts->ZPass_B == kQueryFinished;
  bool is_end_via_z_fail =
      sample_counts->ZFail_A == kQueryFinished || sample_counts->ZFail_B == kQueryFinished;
  bool is_end = is_end_via_z_pass || is_end_via_z_fail;

  if (!is_end) {
    if (active_occlusion_query_.valid &&
        active_occlusion_query_.sample_count_address != sample_count_addr) {
      DisableHostOcclusionQueries();
      return write_fallback_result();
    }
    if (!BeginGuestOcclusionQuery(sample_count_addr)) {
      return write_fallback_result();
    }
    return true;
  }

  if (!active_occlusion_query_.valid ||
      active_occlusion_query_.sample_count_address != sample_count_addr) {
    DisableHostOcclusionQueries();
    return write_fallback_result();
  }

  if (!EndGuestOcclusionQuery(sample_counts)) {
    return write_fallback_result();
  }

  return true;
}

bool D3D12CommandProcessor::PushTransitionBarrier(ID3D12Resource* resource,
                                                  D3D12_RESOURCE_STATES old_state,
                                                  D3D12_RESOURCE_STATES new_state,
                                                  UINT subresource) {
  if (old_state == new_state) {
    return false;
  }
  D3D12_RESOURCE_BARRIER barrier;
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
  barrier.Transition.pResource = resource;
  barrier.Transition.Subresource = subresource;
  barrier.Transition.StateBefore = old_state;
  barrier.Transition.StateAfter = new_state;
  barriers_.push_back(barrier);
  return true;
}

void D3D12CommandProcessor::PushAliasingBarrier(ID3D12Resource* old_resource,
                                                ID3D12Resource* new_resource) {
  D3D12_RESOURCE_BARRIER barrier;
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_ALIASING;
  barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
  barrier.Aliasing.pResourceBefore = old_resource;
  barrier.Aliasing.pResourceAfter = new_resource;
  barriers_.push_back(barrier);
}

void D3D12CommandProcessor::PushUAVBarrier(ID3D12Resource* resource) {
  D3D12_RESOURCE_BARRIER barrier;
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
  barrier.UAV.pResource = resource;
  barriers_.push_back(barrier);
}

void D3D12CommandProcessor::SubmitBarriers() {
  UINT barrier_count = static_cast<UINT>(barriers_.size());
  if (barrier_count != 0) {
    deferred_command_list_.D3DResourceBarrier(barrier_count, barriers_.data());
    barriers_.clear();
  }
}

ID3D12RootSignature* D3D12CommandProcessor::GetRootSignature(const DXBCShader* vertex_shader,
                                                             const DXBCShader* pixel_shader,
                                                             bool tessellated) {
  if (bindless_resources_used_) {
    return tessellated ? root_signature_bindless_ds_ : root_signature_bindless_vs_;
  }

  D3D12_SHADER_VISIBILITY vertex_visibility =
      tessellated ? D3D12_SHADER_VISIBILITY_DOMAIN : D3D12_SHADER_VISIBILITY_VERTEX;

  u32 texture_count_vertex =
      static_cast<u32>(vertex_shader->GetTextureBindingsAfterTranslation().size());
  u32 sampler_count_vertex =
      static_cast<u32>(vertex_shader->GetSamplerBindingsAfterTranslation().size());
  u32 texture_count_pixel =
      pixel_shader ? static_cast<u32>(pixel_shader->GetTextureBindingsAfterTranslation().size())
                   : 0;
  u32 sampler_count_pixel =
      pixel_shader ? static_cast<u32>(pixel_shader->GetSamplerBindingsAfterTranslation().size())
                   : 0;

  // Pixel texture and sampler counts go in the lower bits as they change often.
  u32 index = 0;
  u32 index_offset = 0;
  index |= texture_count_pixel << index_offset;
  index_offset += D3D12Shader::kMaxTextureBindingIndexBits;
  index |= sampler_count_pixel << index_offset;
  index_offset += D3D12Shader::kMaxSamplerBindingIndexBits;
  index |= texture_count_vertex << index_offset;
  index_offset += D3D12Shader::kMaxTextureBindingIndexBits;
  index |= sampler_count_vertex << index_offset;
  index_offset += D3D12Shader::kMaxSamplerBindingIndexBits;
  index |= static_cast<u32>(vertex_visibility == D3D12_SHADER_VISIBILITY_DOMAIN) << index_offset;
  ++index_offset;
  REX_ASSERT(index_offset <= 32);

  auto it = root_signatures_bindful_.find(index);
  if (it != root_signatures_bindful_.end()) {
    return it->second;
  }

  D3D12_ROOT_SIGNATURE_DESC desc;
  D3D12_ROOT_PARAMETER parameters[kRootParameterBindfulCountMax];
  desc.NumParameters = kRootParameterBindfulCountBase;
  desc.pParameters = parameters;
  desc.NumStaticSamplers = 0;
  desc.pStaticSamplers = nullptr;
  desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;

  {
    auto& parameter = parameters[kRootParameterBindfulFetchConstants];
    parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    parameter.Descriptor.ShaderRegister =
        std::to_underlying(DXBCShaderTranslator::CbufferRegister::kFetchConstants);
    parameter.Descriptor.RegisterSpace = 0;
    parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  }

  {
    auto& parameter = parameters[kRootParameterBindfulFloatConstantsVertex];
    parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    parameter.Descriptor.ShaderRegister =
        std::to_underlying(DXBCShaderTranslator::CbufferRegister::kFloatConstants);
    parameter.Descriptor.RegisterSpace = 0;
    parameter.ShaderVisibility = vertex_visibility;
  }

  {
    auto& parameter = parameters[kRootParameterBindfulFloatConstantsPixel];
    parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    parameter.Descriptor.ShaderRegister =
        std::to_underlying(DXBCShaderTranslator::CbufferRegister::kFloatConstants);
    parameter.Descriptor.RegisterSpace = 0;
    parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
  }

  {
    auto& parameter = parameters[kRootParameterBindfulSystemConstants];
    parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    parameter.Descriptor.ShaderRegister =
        std::to_underlying(DXBCShaderTranslator::CbufferRegister::kSystemConstants);
    parameter.Descriptor.RegisterSpace = 0;
    parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  }

  {
    auto& parameter = parameters[kRootParameterBindfulBoolLoopConstants];
    parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    parameter.Descriptor.ShaderRegister =
        std::to_underlying(DXBCShaderTranslator::CbufferRegister::kBoolLoopConstants);
    parameter.Descriptor.RegisterSpace = 0;
    parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  }

  D3D12_DESCRIPTOR_RANGE shared_memory_and_edram_ranges[3];
  {
    auto& parameter = parameters[kRootParameterBindfulSharedMemoryAndEDRAM];
    parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    parameter.DescriptorTable.NumDescriptorRanges = 2;
    parameter.DescriptorTable.pDescriptorRanges = shared_memory_and_edram_ranges;
    parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    shared_memory_and_edram_ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    shared_memory_and_edram_ranges[0].NumDescriptors = 1;
    shared_memory_and_edram_ranges[0].BaseShaderRegister =
        std::to_underlying(DXBCShaderTranslator::SRVMainRegister::kSharedMemory);
    shared_memory_and_edram_ranges[0].RegisterSpace =
        std::to_underlying(DXBCShaderTranslator::SRVSpace::kMain);
    shared_memory_and_edram_ranges[0].OffsetInDescriptorsFromTableStart = 0;
    shared_memory_and_edram_ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    shared_memory_and_edram_ranges[1].NumDescriptors = 1;
    shared_memory_and_edram_ranges[1].BaseShaderRegister =
        static_cast<UINT>(DXBCShaderTranslator::UAVRegister::kSharedMemory);
    shared_memory_and_edram_ranges[1].RegisterSpace = 0;
    shared_memory_and_edram_ranges[1].OffsetInDescriptorsFromTableStart = 1;
    if (render_target_cache_->GetPath() == RenderTargetCache::Path::kPixelShaderInterlock) {
      ++parameter.DescriptorTable.NumDescriptorRanges;
      shared_memory_and_edram_ranges[2].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
      shared_memory_and_edram_ranges[2].NumDescriptors = 1;
      shared_memory_and_edram_ranges[2].BaseShaderRegister =
          static_cast<UINT>(DXBCShaderTranslator::UAVRegister::kEDRAM);
      shared_memory_and_edram_ranges[2].RegisterSpace = 0;
      shared_memory_and_edram_ranges[2].OffsetInDescriptorsFromTableStart = 2;
    }
  }

  D3D12_DESCRIPTOR_RANGE range_textures_pixel;
  if (texture_count_pixel > 0) {
    auto& parameter = parameters[desc.NumParameters];
    parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    parameter.DescriptorTable.NumDescriptorRanges = 1;
    parameter.DescriptorTable.pDescriptorRanges = &range_textures_pixel;
    parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    range_textures_pixel.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    range_textures_pixel.NumDescriptors = texture_count_pixel;
    range_textures_pixel.BaseShaderRegister =
        std::to_underlying(DXBCShaderTranslator::SRVMainRegister::kBindfulTexturesStart);
    range_textures_pixel.RegisterSpace = std::to_underlying(DXBCShaderTranslator::SRVSpace::kMain);
    range_textures_pixel.OffsetInDescriptorsFromTableStart = 0;
    ++desc.NumParameters;
  }

  D3D12_DESCRIPTOR_RANGE range_samplers_pixel;
  if (sampler_count_pixel > 0) {
    auto& parameter = parameters[desc.NumParameters];
    parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    parameter.DescriptorTable.NumDescriptorRanges = 1;
    parameter.DescriptorTable.pDescriptorRanges = &range_samplers_pixel;
    parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    range_samplers_pixel.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER;
    range_samplers_pixel.NumDescriptors = sampler_count_pixel;
    range_samplers_pixel.BaseShaderRegister = 0;
    range_samplers_pixel.RegisterSpace = 0;
    range_samplers_pixel.OffsetInDescriptorsFromTableStart = 0;
    ++desc.NumParameters;
  }

  D3D12_DESCRIPTOR_RANGE range_textures_vertex;
  if (texture_count_vertex > 0) {
    auto& parameter = parameters[desc.NumParameters];
    parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    parameter.DescriptorTable.NumDescriptorRanges = 1;
    parameter.DescriptorTable.pDescriptorRanges = &range_textures_vertex;
    parameter.ShaderVisibility = vertex_visibility;
    range_textures_vertex.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    range_textures_vertex.NumDescriptors = texture_count_vertex;
    range_textures_vertex.BaseShaderRegister =
        std::to_underlying(DXBCShaderTranslator::SRVMainRegister::kBindfulTexturesStart);
    range_textures_vertex.RegisterSpace = std::to_underlying(DXBCShaderTranslator::SRVSpace::kMain);
    range_textures_vertex.OffsetInDescriptorsFromTableStart = 0;
    ++desc.NumParameters;
  }

  D3D12_DESCRIPTOR_RANGE range_samplers_vertex;
  if (sampler_count_vertex > 0) {
    auto& parameter = parameters[desc.NumParameters];
    parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    parameter.DescriptorTable.NumDescriptorRanges = 1;
    parameter.DescriptorTable.pDescriptorRanges = &range_samplers_vertex;
    parameter.ShaderVisibility = vertex_visibility;
    range_samplers_vertex.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER;
    range_samplers_vertex.NumDescriptors = sampler_count_vertex;
    range_samplers_vertex.BaseShaderRegister = 0;
    range_samplers_vertex.RegisterSpace = 0;
    range_samplers_vertex.OffsetInDescriptorsFromTableStart = 0;
    ++desc.NumParameters;
  }

  ID3D12RootSignature* root_signature =
      gpu::d3d12::objects::CreateRootSignature(GetD3D12Provider(), desc);
  if (root_signature == nullptr) {
    REXGPU_FAIL(nullptr,
                "Failed to create a root signature with {} pixel textures, {} pixel "
                "samplers, {} vertex textures and {} vertex samplers",
                texture_count_pixel, sampler_count_pixel, texture_count_vertex,
                sampler_count_vertex);
  }
  root_signatures_bindful_.emplace(index, root_signature);
  return root_signature;
}

u32 D3D12CommandProcessor::GetRootBindfulExtraParameterIndices(
    const DXBCShader* vertex_shader, const DXBCShader* pixel_shader,
    RootBindfulExtraParameterIndices& indices_out) {
  u32 index = kRootParameterBindfulCountBase;
  if (pixel_shader && !pixel_shader->GetTextureBindingsAfterTranslation().empty()) {
    indices_out.textures_pixel = index++;
  } else {
    indices_out.textures_pixel = RootBindfulExtraParameterIndices::kUnavailable;
  }
  if (pixel_shader && !pixel_shader->GetSamplerBindingsAfterTranslation().empty()) {
    indices_out.samplers_pixel = index++;
  } else {
    indices_out.samplers_pixel = RootBindfulExtraParameterIndices::kUnavailable;
  }
  if (!vertex_shader->GetTextureBindingsAfterTranslation().empty()) {
    indices_out.textures_vertex = index++;
  } else {
    indices_out.textures_vertex = RootBindfulExtraParameterIndices::kUnavailable;
  }
  if (!vertex_shader->GetSamplerBindingsAfterTranslation().empty()) {
    indices_out.samplers_vertex = index++;
  } else {
    indices_out.samplers_vertex = RootBindfulExtraParameterIndices::kUnavailable;
  }
  return index;
}

u64 D3D12CommandProcessor::RequestViewBindfulDescriptors(
    u64 previous_heap_index, u32 count_for_partial_update, u32 count_for_full_update,
    D3D12_CPU_DESCRIPTOR_HANDLE& cpu_handle_out, D3D12_GPU_DESCRIPTOR_HANDLE& gpu_handle_out) {
  REX_ASSERT(!bindless_resources_used_);
  REX_ASSERT(submission_open_);
  u32 descriptor_index;
  u64 current_heap_index = view_bindful_heap_pool_->Request(
      frame_current_, previous_heap_index, count_for_partial_update, count_for_full_update,
      descriptor_index);
  if (current_heap_index == gpu::d3d12::D3D12DescriptorHeapPool::kHeapIndexInvalid) {
    return gpu::d3d12::D3D12DescriptorHeapPool::kHeapIndexInvalid;
  }
  ID3D12DescriptorHeap* heap = view_bindful_heap_pool_->GetLastRequestHeap();
  if (view_bindful_heap_current_ != heap) {
    view_bindful_heap_current_ = heap;
    deferred_command_list_.SetDescriptorHeaps(view_bindful_heap_current_,
                                              sampler_bindful_heap_current_);
  }
  const gpu::d3d12::D3D12Provider& provider = GetD3D12Provider();
  cpu_handle_out = provider.OffsetViewDescriptor(
      view_bindful_heap_pool_->GetLastRequestHeapCPUStart(), descriptor_index);
  gpu_handle_out = provider.OffsetViewDescriptor(
      view_bindful_heap_pool_->GetLastRequestHeapGPUStart(), descriptor_index);
  return current_heap_index;
}

u32 D3D12CommandProcessor::RequestPersistentViewBindlessDescriptor() {
  REX_ASSERT(bindless_resources_used_);
  if (view_bindless_heap_free_count_) {
    return view_bindless_heap_free_[--view_bindless_heap_free_count_];
  }
  if (view_bindless_heap_allocated_ >= kViewBindlessHeapSize) {
    return UINT32_MAX;
  }
  return view_bindless_heap_allocated_++;
}

void D3D12CommandProcessor::ReleaseViewBindlessDescriptorImmediately(
    u32 descriptor_index) noexcept {
  REX_ASSERT(bindless_resources_used_);
  view_bindless_heap_free_[view_bindless_heap_free_count_++] = descriptor_index;
}

bool D3D12CommandProcessor::RequestOneUseSingleViewDescriptors(
    u32 count, gpu::d3d12::objects::DescriptorCPUGPUHandlePair* handles_out) {
  REX_ASSERT(submission_open_);
  if (!count) {
    return true;
  }
  REX_ASSERT(handles_out != nullptr);
  const gpu::d3d12::D3D12Provider& provider = GetD3D12Provider();
  if (bindless_resources_used_) {
    // Bindless descriptors are freed when the GPU completes this submission.
    if (count >
        kViewBindlessHeapSize - view_bindless_heap_allocated_ + view_bindless_heap_free_count_) {
      return false;
    }
    for (u32 i = 0; i < count; ++i) {
      u32 descriptor_index;
      if (view_bindless_heap_free_count_) {
        descriptor_index = view_bindless_heap_free_[--view_bindless_heap_free_count_];
      } else {
        descriptor_index = view_bindless_heap_allocated_++;
      }
      view_bindless_one_use_descriptors_.push_back(
          std::make_pair(descriptor_index, submission_current_));
      handles_out[i] = std::make_pair(
          provider.OffsetViewDescriptor(view_bindless_heap_cpu_start_, descriptor_index),
          provider.OffsetViewDescriptor(view_bindless_heap_gpu_start_, descriptor_index));
    }
  } else {
    D3D12_CPU_DESCRIPTOR_HANDLE cpu_handle_start;
    D3D12_GPU_DESCRIPTOR_HANDLE gpu_handle_start;
    if (RequestViewBindfulDescriptors(gpu::d3d12::D3D12DescriptorHeapPool::kHeapIndexInvalid, count,
                                      count, cpu_handle_start, gpu_handle_start) ==
        gpu::d3d12::D3D12DescriptorHeapPool::kHeapIndexInvalid) {
      return false;
    }
    for (u32 i = 0; i < count; ++i) {
      handles_out[i] = std::make_pair(provider.OffsetViewDescriptor(cpu_handle_start, i),
                                      provider.OffsetViewDescriptor(gpu_handle_start, i));
    }
  }
  return true;
}

gpu::d3d12::objects::DescriptorCPUGPUHandlePair
D3D12CommandProcessor::GetSystemBindlessViewHandlePair(SystemBindlessView view) const {
  REX_ASSERT(bindless_resources_used_);
  const gpu::d3d12::D3D12Provider& provider = GetD3D12Provider();
  return std::make_pair(
      provider.OffsetViewDescriptor(view_bindless_heap_cpu_start_, static_cast<u32>(view)),
      provider.OffsetViewDescriptor(view_bindless_heap_gpu_start_, static_cast<u32>(view)));
}

gpu::d3d12::objects::DescriptorCPUGPUHandlePair
D3D12CommandProcessor::GetSharedMemoryUintPow2BindlessSRVHandlePair(
    u32 element_size_bytes_pow2) const {
  SystemBindlessView view;
  switch (element_size_bytes_pow2) {
    case 2:
      view = SystemBindlessView::kSharedMemoryR32UintSRV;
      break;
    case 3:
      view = SystemBindlessView::kSharedMemoryR32G32UintSRV;
      break;
    case 4:
      view = SystemBindlessView::kSharedMemoryR32G32B32A32UintSRV;
      break;
    default:
      REX_UNHANDLED_CASE(element_size_bytes_pow2);
      view = SystemBindlessView::kSharedMemoryR32UintSRV;
  }
  return GetSystemBindlessViewHandlePair(view);
}

gpu::d3d12::objects::DescriptorCPUGPUHandlePair
D3D12CommandProcessor::GetSharedMemoryUintPow2BindlessUAVHandlePair(
    u32 element_size_bytes_pow2) const {
  SystemBindlessView view;
  switch (element_size_bytes_pow2) {
    case 2:
      view = SystemBindlessView::kSharedMemoryR32UintUAV;
      break;
    case 3:
      view = SystemBindlessView::kSharedMemoryR32G32UintUAV;
      break;
    case 4:
      view = SystemBindlessView::kSharedMemoryR32G32B32A32UintUAV;
      break;
    default:
      REX_UNHANDLED_CASE(element_size_bytes_pow2);
      view = SystemBindlessView::kSharedMemoryR32UintUAV;
  }
  return GetSystemBindlessViewHandlePair(view);
}

gpu::d3d12::objects::DescriptorCPUGPUHandlePair
D3D12CommandProcessor::GetEDRAMUintPow2BindlessSRVHandlePair(u32 element_size_bytes_pow2) const {
  SystemBindlessView view;
  switch (element_size_bytes_pow2) {
    case 2:
      view = SystemBindlessView::kEDRAMR32UintSRV;
      break;
    case 3:
      view = SystemBindlessView::kEDRAMR32G32UintSRV;
      break;
    case 4:
      view = SystemBindlessView::kEDRAMR32G32B32A32UintSRV;
      break;
    default:
      REX_UNHANDLED_CASE(element_size_bytes_pow2);
      view = SystemBindlessView::kEDRAMR32UintSRV;
  }
  return GetSystemBindlessViewHandlePair(view);
}

gpu::d3d12::objects::DescriptorCPUGPUHandlePair
D3D12CommandProcessor::GetEDRAMUintPow2BindlessUAVHandlePair(u32 element_size_bytes_pow2) const {
  SystemBindlessView view;
  switch (element_size_bytes_pow2) {
    case 2:
      view = SystemBindlessView::kEDRAMR32UintUAV;
      break;
    case 3:
      view = SystemBindlessView::kEDRAMR32G32UintUAV;
      break;
    case 4:
      view = SystemBindlessView::kEDRAMR32G32B32A32UintUAV;
      break;
    default:
      REX_UNHANDLED_CASE(element_size_bytes_pow2);
      view = SystemBindlessView::kEDRAMR32UintUAV;
  }
  return GetSystemBindlessViewHandlePair(view);
}

u64 D3D12CommandProcessor::RequestSamplerBindfulDescriptors(
    u64 previous_heap_index, u32 count_for_partial_update, u32 count_for_full_update,
    D3D12_CPU_DESCRIPTOR_HANDLE& cpu_handle_out, D3D12_GPU_DESCRIPTOR_HANDLE& gpu_handle_out) {
  REX_ASSERT(!bindless_resources_used_);
  REX_ASSERT(submission_open_);
  u32 descriptor_index;
  u64 current_heap_index = sampler_bindful_heap_pool_->Request(
      frame_current_, previous_heap_index, count_for_partial_update, count_for_full_update,
      descriptor_index);
  if (current_heap_index == gpu::d3d12::D3D12DescriptorHeapPool::kHeapIndexInvalid) {
    return gpu::d3d12::D3D12DescriptorHeapPool::kHeapIndexInvalid;
  }
  ID3D12DescriptorHeap* heap = sampler_bindful_heap_pool_->GetLastRequestHeap();
  if (sampler_bindful_heap_current_ != heap) {
    sampler_bindful_heap_current_ = heap;
    deferred_command_list_.SetDescriptorHeaps(view_bindful_heap_current_,
                                              sampler_bindful_heap_current_);
  }
  const gpu::d3d12::D3D12Provider& provider = GetD3D12Provider();
  cpu_handle_out = provider.OffsetSamplerDescriptor(
      sampler_bindful_heap_pool_->GetLastRequestHeapCPUStart(), descriptor_index);
  gpu_handle_out = provider.OffsetSamplerDescriptor(
      sampler_bindful_heap_pool_->GetLastRequestHeapGPUStart(), descriptor_index);
  return current_heap_index;
}

ID3D12Resource* D3D12CommandProcessor::RequestScratchGPUBuffer(u32 size,
                                                               D3D12_RESOURCE_STATES state) {
  REX_ASSERT(submission_open_);
  REX_ASSERT(!scratch_buffer_used_);
  if (!submission_open_ || scratch_buffer_used_ || size == 0) {
    return nullptr;
  }

  if (size <= scratch_buffer_size_) {
    PushTransitionBarrier(scratch_buffer_, scratch_buffer_state_, state);
    scratch_buffer_state_ = state;
    scratch_buffer_used_ = true;
    return scratch_buffer_;
  }

  size = rex::RoundUpPow2(size, kScratchBufferSizeIncrement);

  const gpu::d3d12::D3D12Provider& provider = GetD3D12Provider();
  ID3D12Device* device = provider.GetDevice();
  D3D12_RESOURCE_DESC buffer_desc;
  gpu::d3d12::objects::FillBufferResourceDesc(buffer_desc, size,
                                              D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  ID3D12Resource* buffer;
  if (FAILED(device->CreateCommittedResource(&gpu::d3d12::objects::kHeapPropertiesDefault,
                                             provider.GetHeapFlagCreateNotZeroed(), &buffer_desc,
                                             state, nullptr, IID_PPV_ARGS(&buffer)))) {
    REXGPU_FAIL(nullptr, "Failed to create a {} MB scratch GPU buffer", size >> 20);
  }
  if (scratch_buffer_ != nullptr) {
    resources_for_deletion_.emplace_back(submission_current_, scratch_buffer_);
  }
  scratch_buffer_ = buffer;
  scratch_buffer_size_ = size;
  scratch_buffer_state_ = state;
  scratch_buffer_used_ = true;
  return scratch_buffer_;
}

void D3D12CommandProcessor::ReleaseScratchGPUBuffer(ID3D12Resource* buffer,
                                                    D3D12_RESOURCE_STATES new_state) {
  REX_ASSERT(submission_open_);
  REX_ASSERT(scratch_buffer_used_);
  scratch_buffer_used_ = false;
  if (buffer == scratch_buffer_) {
    scratch_buffer_state_ = new_state;
  }
}

void D3D12CommandProcessor::SetExternalPipeline(ID3D12PipelineState* pipeline) {
  if (current_external_pipeline_ != pipeline) {
    current_external_pipeline_ = pipeline;
    current_guest_pipeline_ = nullptr;
    deferred_command_list_.D3DSetPipelineState(pipeline);
  }
}

void D3D12CommandProcessor::SetExternalGraphicsRootSignature(ID3D12RootSignature* root_signature) {
  if (current_graphics_root_signature_ != root_signature) {
    current_graphics_root_signature_ = root_signature;
    deferred_command_list_.D3DSetGraphicsRootSignature(root_signature);
  }
  // Force invalidation, as this is a non guest root signature.
  current_graphics_root_up_to_date_ = 0;
}

void D3D12CommandProcessor::SetViewport(const D3D12_VIEWPORT& viewport) {
  ff_viewport_update_needed_ |= ff_viewport_.TopLeftX != viewport.TopLeftX;
  ff_viewport_update_needed_ |= ff_viewport_.TopLeftY != viewport.TopLeftY;
  ff_viewport_update_needed_ |= ff_viewport_.Width != viewport.Width;
  ff_viewport_update_needed_ |= ff_viewport_.Height != viewport.Height;
  ff_viewport_update_needed_ |= ff_viewport_.MinDepth != viewport.MinDepth;
  ff_viewport_update_needed_ |= ff_viewport_.MaxDepth != viewport.MaxDepth;
  if (ff_viewport_update_needed_) {
    ff_viewport_ = viewport;
    deferred_command_list_.D3DRSSetViewport(ff_viewport_);
    ff_viewport_update_needed_ = false;
  }
}

void D3D12CommandProcessor::SetScissorRect(const D3D12_RECT& scissor_rect) {
  ff_scissor_update_needed_ |= ff_scissor_.left != scissor_rect.left;
  ff_scissor_update_needed_ |= ff_scissor_.top != scissor_rect.top;
  ff_scissor_update_needed_ |= ff_scissor_.right != scissor_rect.right;
  ff_scissor_update_needed_ |= ff_scissor_.bottom != scissor_rect.bottom;
  if (ff_scissor_update_needed_) {
    ff_scissor_ = scissor_rect;
    deferred_command_list_.D3DRSSetScissorRect(ff_scissor_);
    ff_scissor_update_needed_ = false;
  }
}

void D3D12CommandProcessor::SetStencilReference(u32 stencil_ref) {
  ff_stencil_ref_update_needed_ |= ff_stencil_ref_ != stencil_ref;
  if (ff_stencil_ref_update_needed_) {
    ff_stencil_ref_ = stencil_ref;
    deferred_command_list_.D3DOMSetStencilRef(stencil_ref);
    ff_stencil_ref_update_needed_ = false;
  }
}

void D3D12CommandProcessor::SetPrimitiveTopology(D3D12_PRIMITIVE_TOPOLOGY primitive_topology) {
  if (primitive_topology_ != primitive_topology) {
    primitive_topology_ = primitive_topology;
    deferred_command_list_.D3DIASetPrimitiveTopology(primitive_topology);
  }
}

std::string D3D12CommandProcessor::GetWindowTitleText() const {
  std::ostringstream title;
  title << "Direct3D 12";
  const u32 state = window_title_state_.load(std::memory_order_acquire);
  if (state & kWindowTitleStateValid) {
    switch (static_cast<RenderTargetCache::Path>(state & 0xFF)) {
      case RenderTargetCache::Path::kHostRenderTargets:
        title << " - RTV/DSV";
        break;
      case RenderTargetCache::Path::kPixelShaderInterlock:
        title << " - ROV";
        break;
      default:
        break;
    }
    const u32 draw_resolution_scale_x = (state >> 8) & 0xFF;
    const u32 draw_resolution_scale_y = (state >> 16) & 0xFF;
    if (draw_resolution_scale_x > 1 || draw_resolution_scale_y > 1) {
      title << ' ' << draw_resolution_scale_x << 'x' << draw_resolution_scale_y;
    }
  }
  return title.str();
}

bool D3D12CommandProcessor::SetupContext() {
  if (!CommandProcessor::SetupContext()) {
    REXGPU_FAIL(false, "Failed to initialize base command processor context");
  }
  InvalidateAllVertexBufferResidency();
  UpdateDebugMarkersEnabled();

  const gpu::d3d12::D3D12Provider& provider = GetD3D12Provider();
  ID3D12Device* device = provider.GetDevice();

  fence_completion_event_ = CreateEvent(nullptr, FALSE, FALSE, nullptr);
  if (fence_completion_event_ == nullptr) {
    REXGPU_FAIL(false, "Failed to create the fence completion event");
  }
  if (FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&submission_fence_)))) {
    REXGPU_FAIL(false, "Failed to create the submission fence");
  }
  if (FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE,
                                 IID_PPV_ARGS(&queue_operations_since_submission_fence_)))) {
    REXGPU_FAIL(false,
                "Failed to create the fence for awaiting queue operations done since "
                "the latest submission");
  }

  pass_timing_enabled_ = GetD3D12Settings().pass_timing.Get();
  if (pass_timing_enabled_) {
    D3D12_QUERY_HEAP_DESC query_heap_desc = {};
    query_heap_desc.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    query_heap_desc.Count = kPassTimingQueryCount;
    D3D12_RESOURCE_DESC readback_desc;
    gpu::d3d12::objects::FillBufferResourceDesc(
        readback_desc, sizeof(u64) * kPassTimingQueryCount, D3D12_RESOURCE_FLAG_NONE);
    if (FAILED(device->CreateQueryHeap(&query_heap_desc,
                                       IID_PPV_ARGS(&pass_timing_query_heap_))) ||
        FAILED(device->CreateCommittedResource(
            &gpu::d3d12::objects::kHeapPropertiesReadback, D3D12_HEAP_FLAG_NONE, &readback_desc,
            D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&pass_timing_readback_))) ||
        FAILED(provider.GetDirectQueue()->GetTimestampFrequency(&pass_timing_frequency_))) {
      REXGPU_WARN("gpu.d3d12.pass_timing: could not create the timestamp resources");
      pass_timing_enabled_ = false;
    } else {
      REXGPU_INFO("gpu.d3d12.pass_timing: logging GPU time per guest pass every 2 s");
    }
  }

  ID3D12CommandAllocator* command_allocator;
  if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                                            IID_PPV_ARGS(&command_allocator)))) {
    REXGPU_FAIL(false, "Failed to create a command allocator");
  }
  command_allocator_writable_first_ = new CommandAllocator;
  command_allocator_writable_first_->command_allocator = command_allocator;
  command_allocator_writable_first_->last_usage_submission = 0;
  command_allocator_writable_first_->next = nullptr;
  command_allocator_writable_last_ = command_allocator_writable_first_;
  if (FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, command_allocator,
                                       nullptr, IID_PPV_ARGS(&command_list_)))) {
    REXGPU_FAIL(false, "Failed to create the graphics command list");
  }
  // Command lists are created open, so close it until a deferred submission.
  command_list_->Close();
  // Optional, added in Creators Update (SDK 10.0.15063.0).
  command_list_->QueryInterface(IID_PPV_ARGS(&command_list_1_));

  bindless_resources_used_ = GetD3D12Settings().bindless.Get() &&
                             provider.GetResourceBindingTier() >= D3D12_RESOURCE_BINDING_TIER_2;

  u32 draw_resolution_scale_x, draw_resolution_scale_y;
  bool draw_resolution_scale_not_clamped = TextureCache::GetConfigDrawResolutionScale(
      GetGraphicsDriver().GetResolutionScaleX(), GetGraphicsDriver().GetResolutionScaleY(),
      draw_resolution_scale_x, draw_resolution_scale_y);
  if (!D3D12TextureCache::ClampDrawResolutionScaleToMaxSupported(
          draw_resolution_scale_x, draw_resolution_scale_y, provider)) {
    draw_resolution_scale_not_clamped = false;
  }
  if (!draw_resolution_scale_not_clamped) {
    REXGPU_WARN(
        "The requested draw resolution scale is not supported by the device or "
        "the emulator, reducing to {}x{}",
        draw_resolution_scale_x, draw_resolution_scale_y);
  }

  shared_memory_ = std::make_unique<D3D12SharedMemory>(*this, physical_memory_, write_watch_);
  if (!shared_memory_->Initialize()) {
    REXGPU_FAIL(false, "Failed to initialize shared memory");
  }

  // The render target cache comes first, as the bindless root signature depends on ROV use.
  render_target_cache_ = std::make_unique<D3D12RenderTargetCache>(
      *register_file_, GetXenosSettings(), physical_memory_, draw_resolution_scale_x,
      draw_resolution_scale_y, *this, bindless_resources_used_);
  if (!render_target_cache_->Initialize()) {
    REXGPU_FAIL(false, "Failed to initialize the render target cache");
  }
  window_title_state_.store(kWindowTitleStateValid |
                                static_cast<u32>(render_target_cache_->GetPath()) |
                                (draw_resolution_scale_x << 8) | (draw_resolution_scale_y << 16),
                            std::memory_order_release);

  constant_buffer_pool_ = std::make_unique<gpu::d3d12::D3D12UploadBufferPool>(
      provider, std::max(gpu::d3d12::D3D12UploadBufferPool::kDefaultPageSize,
                         sizeof(f32) * 4 * D3D12_REQ_CONSTANT_BUFFER_ELEMENT_COUNT));
  if (bindless_resources_used_) {
    D3D12_DESCRIPTOR_HEAP_DESC view_bindless_heap_desc;
    view_bindless_heap_desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    view_bindless_heap_desc.NumDescriptors = kViewBindlessHeapSize;
    view_bindless_heap_desc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    view_bindless_heap_desc.NodeMask = 0;
    if (FAILED(device->CreateDescriptorHeap(&view_bindless_heap_desc,
                                            IID_PPV_ARGS(&view_bindless_heap_)))) {
      REXGPU_FAIL(false, "Failed to create the bindless CBV/SRV/UAV descriptor heap");
    }
    view_bindless_heap_cpu_start_ = view_bindless_heap_->GetCPUDescriptorHandleForHeapStart();
    view_bindless_heap_gpu_start_ = view_bindless_heap_->GetGPUDescriptorHandleForHeapStart();
    view_bindless_heap_allocated_ = std::to_underlying(SystemBindlessView::kCount);
    view_bindless_heap_free_.resize(kViewBindlessHeapSize);
    view_bindless_heap_free_count_ = 0;

    D3D12_DESCRIPTOR_HEAP_DESC sampler_bindless_heap_desc;
    sampler_bindless_heap_desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
    sampler_bindless_heap_desc.NumDescriptors = kSamplerHeapSize;
    sampler_bindless_heap_desc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    sampler_bindless_heap_desc.NodeMask = 0;
    if (FAILED(device->CreateDescriptorHeap(&sampler_bindless_heap_desc,
                                            IID_PPV_ARGS(&sampler_bindless_heap_current_)))) {
      REXGPU_FAIL(false, "Failed to create the bindless sampler descriptor heap");
    }
    sampler_bindless_heap_cpu_start_ =
        sampler_bindless_heap_current_->GetCPUDescriptorHandleForHeapStart();
    sampler_bindless_heap_gpu_start_ =
        sampler_bindless_heap_current_->GetGPUDescriptorHandleForHeapStart();
    sampler_bindless_heap_allocated_ = 0;
  } else {
    view_bindful_heap_pool_ = std::make_unique<gpu::d3d12::D3D12DescriptorHeapPool>(
        device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kViewBindfulHeapSize);
    sampler_bindful_heap_pool_ = std::make_unique<gpu::d3d12::D3D12DescriptorHeapPool>(
        device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, kSamplerHeapSize);
  }

  if (bindless_resources_used_) {
    // Dynamic CBV and UAV ranges would overlap the unbounded SRV range, banned on Nvidia Fermi.
    D3D12_ROOT_SIGNATURE_DESC root_signature_bindless_desc;
    D3D12_ROOT_PARAMETER
    root_parameters_bindless[kRootParameterBindlessCount];
    root_signature_bindless_desc.NumParameters = kRootParameterBindlessCount;
    root_signature_bindless_desc.pParameters = root_parameters_bindless;
    root_signature_bindless_desc.NumStaticSamplers = 0;
    root_signature_bindless_desc.pStaticSamplers = nullptr;
    root_signature_bindless_desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
    {
      auto& parameter = root_parameters_bindless[kRootParameterBindlessFetchConstants];
      parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
      parameter.Descriptor.ShaderRegister =
          std::to_underlying(DXBCShaderTranslator::CbufferRegister::kFetchConstants);
      parameter.Descriptor.RegisterSpace = 0;
      parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    }
    {
      auto& parameter = root_parameters_bindless[kRootParameterBindlessFloatConstantsVertex];
      parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
      parameter.Descriptor.ShaderRegister =
          std::to_underlying(DXBCShaderTranslator::CbufferRegister::kFloatConstants);
      parameter.Descriptor.RegisterSpace = 0;
      parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_VERTEX;
    }
    {
      auto& parameter = root_parameters_bindless[kRootParameterBindlessFloatConstantsPixel];
      parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
      parameter.Descriptor.ShaderRegister =
          std::to_underlying(DXBCShaderTranslator::CbufferRegister::kFloatConstants);
      parameter.Descriptor.RegisterSpace = 0;
      parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    }
    {
      auto& parameter = root_parameters_bindless[kRootParameterBindlessDescriptorIndicesPixel];
      parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
      parameter.Descriptor.ShaderRegister =
          std::to_underlying(DXBCShaderTranslator::CbufferRegister::kDescriptorIndices);
      parameter.Descriptor.RegisterSpace = 0;
      parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    }
    {
      auto& parameter = root_parameters_bindless[kRootParameterBindlessDescriptorIndicesVertex];
      parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
      parameter.Descriptor.ShaderRegister =
          std::to_underlying(DXBCShaderTranslator::CbufferRegister::kDescriptorIndices);
      parameter.Descriptor.RegisterSpace = 0;
      parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_VERTEX;
    }
    {
      auto& parameter = root_parameters_bindless[kRootParameterBindlessSystemConstants];
      parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
      parameter.Descriptor.ShaderRegister =
          std::to_underlying(DXBCShaderTranslator::CbufferRegister::kSystemConstants);
      parameter.Descriptor.RegisterSpace = 0;
      parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    }
    {
      auto& parameter = root_parameters_bindless[kRootParameterBindlessBoolLoopConstants];
      parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
      parameter.Descriptor.ShaderRegister =
          std::to_underlying(DXBCShaderTranslator::CbufferRegister::kBoolLoopConstants);
      parameter.Descriptor.RegisterSpace = 0;
      parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    }
    D3D12_DESCRIPTOR_RANGE root_shared_memory_view_ranges[2];
    {
      auto& parameter = root_parameters_bindless[kRootParameterBindlessSharedMemory];
      parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
      parameter.DescriptorTable.NumDescriptorRanges =
          static_cast<u32>(rex::CountOf(root_shared_memory_view_ranges));
      parameter.DescriptorTable.pDescriptorRanges = root_shared_memory_view_ranges;
      parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
      {
        auto& range = root_shared_memory_view_ranges[0];
        range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        range.NumDescriptors = 1;
        range.BaseShaderRegister =
            static_cast<UINT>(DXBCShaderTranslator::SRVMainRegister::kSharedMemory);
        range.RegisterSpace = static_cast<UINT>(DXBCShaderTranslator::SRVSpace::kMain);
        range.OffsetInDescriptorsFromTableStart = 0;
      }
      {
        auto& range = root_shared_memory_view_ranges[1];
        range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
        range.NumDescriptors = 1;
        range.BaseShaderRegister =
            static_cast<UINT>(DXBCShaderTranslator::UAVRegister::kSharedMemory);
        range.RegisterSpace = 0;
        range.OffsetInDescriptorsFromTableStart = 1;
      }
    }
    D3D12_DESCRIPTOR_RANGE root_bindless_sampler_range;
    {
      auto& parameter = root_parameters_bindless[kRootParameterBindlessSamplerHeap];
      parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
      parameter.DescriptorTable.NumDescriptorRanges = 1;
      parameter.DescriptorTable.pDescriptorRanges = &root_bindless_sampler_range;
      parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
      root_bindless_sampler_range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER;
      root_bindless_sampler_range.NumDescriptors = UINT_MAX;
      root_bindless_sampler_range.BaseShaderRegister = 0;
      root_bindless_sampler_range.RegisterSpace = 0;
      root_bindless_sampler_range.OffsetInDescriptorsFromTableStart = 0;
    }
    D3D12_DESCRIPTOR_RANGE root_bindless_view_ranges[4];
    {
      auto& parameter = root_parameters_bindless[kRootParameterBindlessViewHeap];
      parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
      parameter.DescriptorTable.NumDescriptorRanges = 0;
      parameter.DescriptorTable.pDescriptorRanges = root_bindless_view_ranges;
      parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
      if (render_target_cache_->GetPath() == RenderTargetCache::Path::kPixelShaderInterlock) {
        REX_ASSERT(parameter.DescriptorTable.NumDescriptorRanges <
                   rex::CountOf(root_bindless_view_ranges));
        auto& range = root_bindless_view_ranges[parameter.DescriptorTable.NumDescriptorRanges++];
        range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
        range.NumDescriptors = 1;
        range.BaseShaderRegister = static_cast<UINT>(DXBCShaderTranslator::UAVRegister::kEDRAM);
        range.RegisterSpace = 0;
        range.OffsetInDescriptorsFromTableStart =
            static_cast<UINT>(SystemBindlessView::kEDRAMR32UintUAV);
      }
      // Nvidia Fermi forbids overlapping UAV and SRV ranges, so textures follow static ones.
      {
        REX_ASSERT(parameter.DescriptorTable.NumDescriptorRanges <
                   rex::CountOf(root_bindless_view_ranges));
        auto& range = root_bindless_view_ranges[parameter.DescriptorTable.NumDescriptorRanges++];
        range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        range.NumDescriptors = UINT_MAX;
        range.BaseShaderRegister = 0;
        range.RegisterSpace =
            static_cast<UINT>(DXBCShaderTranslator::SRVSpace::kBindlessTextures2DArray);
        range.OffsetInDescriptorsFromTableStart =
            static_cast<UINT>(SystemBindlessView::kUnboundedSRVsStart);
      }
      {
        REX_ASSERT(parameter.DescriptorTable.NumDescriptorRanges <
                   rex::CountOf(root_bindless_view_ranges));
        auto& range = root_bindless_view_ranges[parameter.DescriptorTable.NumDescriptorRanges++];
        range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        range.NumDescriptors = UINT_MAX;
        range.BaseShaderRegister = 0;
        range.RegisterSpace =
            static_cast<UINT>(DXBCShaderTranslator::SRVSpace::kBindlessTextures3D);
        range.OffsetInDescriptorsFromTableStart =
            static_cast<UINT>(SystemBindlessView::kUnboundedSRVsStart);
      }
      {
        REX_ASSERT(parameter.DescriptorTable.NumDescriptorRanges <
                   rex::CountOf(root_bindless_view_ranges));
        auto& range = root_bindless_view_ranges[parameter.DescriptorTable.NumDescriptorRanges++];
        range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        range.NumDescriptors = UINT_MAX;
        range.BaseShaderRegister = 0;
        range.RegisterSpace =
            static_cast<UINT>(DXBCShaderTranslator::SRVSpace::kBindlessTexturesCube);
        range.OffsetInDescriptorsFromTableStart =
            static_cast<UINT>(SystemBindlessView::kUnboundedSRVsStart);
      }
    }
    root_signature_bindless_vs_ =
        gpu::d3d12::objects::CreateRootSignature(provider, root_signature_bindless_desc);
    if (!root_signature_bindless_vs_) {
      REXGPU_FAIL(false,
                  "Failed to create the global root signature for bindless resources, "
                  "the version for use without tessellation");
    }
    root_parameters_bindless[kRootParameterBindlessFloatConstantsVertex].ShaderVisibility =
        D3D12_SHADER_VISIBILITY_DOMAIN;
    root_parameters_bindless[kRootParameterBindlessDescriptorIndicesVertex].ShaderVisibility =
        D3D12_SHADER_VISIBILITY_DOMAIN;
    root_signature_bindless_ds_ =
        gpu::d3d12::objects::CreateRootSignature(provider, root_signature_bindless_desc);
    if (!root_signature_bindless_ds_) {
      REXGPU_FAIL(false,
                  "Failed to create the global root signature for bindless resources, "
                  "the version for use with tessellation");
    }
  }

  primitive_processor_ = std::make_unique<D3D12PrimitiveProcessor>(
      *register_file_, GetXenosSettings(), physical_memory_, write_watch_, *shared_memory_, *this);
  if (!primitive_processor_->Initialize()) {
    REXGPU_FAIL(false, "Failed to initialize the geometric primitive processor");
  }

  texture_cache_ = D3D12TextureCache::Create(*register_file_, GetXenosSettings(), *shared_memory_,
                                             draw_resolution_scale_x, draw_resolution_scale_y,
                                             *this, bindless_resources_used_);
  if (!texture_cache_) {
    REXGPU_FAIL(false, "Failed to initialize the texture cache");
  }

  pipeline_cache_ = std::make_unique<PipelineCache>(*this, *register_file_, *render_target_cache_,
                                                    bindless_resources_used_);
  if (!pipeline_cache_->Initialize()) {
    REXGPU_FAIL(false, "Failed to initialize the graphics pipeline cache");
  }

  D3D12_HEAP_FLAGS heap_flag_create_not_zeroed = provider.GetHeapFlagCreateNotZeroed();

  gamma_ramp_256_entry_table_up_to_date_ = false;
  gamma_ramp_pwl_up_to_date_ = false;
  D3D12_RESOURCE_DESC gamma_ramp_buffer_desc;
  gpu::d3d12::objects::FillBufferResourceDesc(gamma_ramp_buffer_desc, u64{256 + 128 * 3} * 4,
                                              D3D12_RESOURCE_FLAG_NONE);
  gamma_ramp_buffer_state_ = D3D12_RESOURCE_STATE_COPY_DEST;
  if (FAILED(device->CreateCommittedResource(&gpu::d3d12::objects::kHeapPropertiesDefault,
                                             heap_flag_create_not_zeroed, &gamma_ramp_buffer_desc,
                                             gamma_ramp_buffer_state_, nullptr,
                                             IID_PPV_ARGS(&gamma_ramp_buffer_)))) {
    REXGPU_FAIL(false, "Failed to create the gamma ramp buffer");
  }
  gamma_ramp_buffer_desc.Width *= kQueueFrames;
  if (FAILED(device->CreateCommittedResource(&gpu::d3d12::objects::kHeapPropertiesUpload,
                                             heap_flag_create_not_zeroed, &gamma_ramp_buffer_desc,
                                             D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                             IID_PPV_ARGS(&gamma_ramp_upload_buffer_)))) {
    REXGPU_FAIL(false, "Failed to create the gamma ramp upload buffer");
  }
  if (FAILED(gamma_ramp_upload_buffer_->Map(
          0, nullptr, reinterpret_cast<void**>(&gamma_ramp_upload_buffer_mapping_)))) {
    REXGPU_ERROR("Failed to map the gamma ramp upload buffer");
    gamma_ramp_upload_buffer_mapping_ = nullptr;
    return false;
  }

  D3D12_ROOT_PARAMETER
  apply_gamma_root_parameters[static_cast<UINT>(ApplyGammaRootParameter::kCount)];
  {
    D3D12_ROOT_PARAMETER& apply_gamma_root_parameter_constants =
        apply_gamma_root_parameters[static_cast<UINT>(ApplyGammaRootParameter::kConstants)];
    apply_gamma_root_parameter_constants.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    apply_gamma_root_parameter_constants.Constants.ShaderRegister = 0;
    apply_gamma_root_parameter_constants.Constants.RegisterSpace = 0;
    apply_gamma_root_parameter_constants.Constants.Num32BitValues =
        sizeof(ApplyGammaConstants) / sizeof(u32);
    apply_gamma_root_parameter_constants.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  }
  D3D12_DESCRIPTOR_RANGE apply_gamma_root_descriptor_range_dest;
  apply_gamma_root_descriptor_range_dest.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
  apply_gamma_root_descriptor_range_dest.NumDescriptors = 1;
  apply_gamma_root_descriptor_range_dest.BaseShaderRegister = 0;
  apply_gamma_root_descriptor_range_dest.RegisterSpace = 0;
  apply_gamma_root_descriptor_range_dest.OffsetInDescriptorsFromTableStart = 0;
  {
    D3D12_ROOT_PARAMETER& apply_gamma_root_parameter_dest =
        apply_gamma_root_parameters[static_cast<UINT>(ApplyGammaRootParameter::kDestination)];
    apply_gamma_root_parameter_dest.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    apply_gamma_root_parameter_dest.DescriptorTable.NumDescriptorRanges = 1;
    apply_gamma_root_parameter_dest.DescriptorTable.pDescriptorRanges =
        &apply_gamma_root_descriptor_range_dest;
    apply_gamma_root_parameter_dest.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  }
  D3D12_DESCRIPTOR_RANGE apply_gamma_root_descriptor_range_source;
  apply_gamma_root_descriptor_range_source.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
  apply_gamma_root_descriptor_range_source.NumDescriptors = 1;
  apply_gamma_root_descriptor_range_source.BaseShaderRegister = 1;
  apply_gamma_root_descriptor_range_source.RegisterSpace = 0;
  apply_gamma_root_descriptor_range_source.OffsetInDescriptorsFromTableStart = 0;
  {
    D3D12_ROOT_PARAMETER& apply_gamma_root_parameter_source =
        apply_gamma_root_parameters[static_cast<UINT>(ApplyGammaRootParameter::kSource)];
    apply_gamma_root_parameter_source.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    apply_gamma_root_parameter_source.DescriptorTable.NumDescriptorRanges = 1;
    apply_gamma_root_parameter_source.DescriptorTable.pDescriptorRanges =
        &apply_gamma_root_descriptor_range_source;
    apply_gamma_root_parameter_source.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  }
  D3D12_DESCRIPTOR_RANGE apply_gamma_root_descriptor_range_ramp;
  apply_gamma_root_descriptor_range_ramp.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
  apply_gamma_root_descriptor_range_ramp.NumDescriptors = 1;
  apply_gamma_root_descriptor_range_ramp.BaseShaderRegister = 0;
  apply_gamma_root_descriptor_range_ramp.RegisterSpace = 0;
  apply_gamma_root_descriptor_range_ramp.OffsetInDescriptorsFromTableStart = 0;
  {
    D3D12_ROOT_PARAMETER& apply_gamma_root_parameter_gamma_ramp =
        apply_gamma_root_parameters[static_cast<UINT>(ApplyGammaRootParameter::kRamp)];
    apply_gamma_root_parameter_gamma_ramp.ParameterType =
        D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    apply_gamma_root_parameter_gamma_ramp.DescriptorTable.NumDescriptorRanges = 1;
    apply_gamma_root_parameter_gamma_ramp.DescriptorTable.pDescriptorRanges =
        &apply_gamma_root_descriptor_range_ramp;
    apply_gamma_root_parameter_gamma_ramp.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  }
  D3D12_ROOT_SIGNATURE_DESC apply_gamma_root_signature_desc;
  apply_gamma_root_signature_desc.NumParameters =
      static_cast<UINT>(ApplyGammaRootParameter::kCount);
  apply_gamma_root_signature_desc.pParameters = apply_gamma_root_parameters;
  apply_gamma_root_signature_desc.NumStaticSamplers = 0;
  apply_gamma_root_signature_desc.pStaticSamplers = nullptr;
  apply_gamma_root_signature_desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
  *(apply_gamma_root_signature_.ReleaseAndGetAddressOf()) =
      gpu::d3d12::objects::CreateRootSignature(provider, apply_gamma_root_signature_desc);
  if (!apply_gamma_root_signature_) {
    REXGPU_FAIL(false, "Failed to create the gamma ramp application root signature");
  }
  *(apply_gamma_table_pipeline_.ReleaseAndGetAddressOf()) =
      gpu::d3d12::objects::CreateComputePipeline(device, shaders::kApplyGammaTableCS,
                                                 sizeof(shaders::kApplyGammaTableCS),
                                                 apply_gamma_root_signature_.Get());
  if (!apply_gamma_table_pipeline_) {
    REXGPU_FAIL(false,
                "Failed to create the 256-entry table gamma ramp application compute "
                "pipeline");
  }
  *(apply_gamma_table_fxaa_luma_pipeline_.ReleaseAndGetAddressOf()) =
      gpu::d3d12::objects::CreateComputePipeline(device, shaders::kApplyGammaTableFXAALumaCS,
                                                 sizeof(shaders::kApplyGammaTableFXAALumaCS),
                                                 apply_gamma_root_signature_.Get());
  if (!apply_gamma_table_fxaa_luma_pipeline_) {
    REXGPU_FAIL(false,
                "Failed to create the 256-entry table gamma ramp application compute "
                "pipeline with perceptual luma output");
  }
  *(apply_gamma_pwl_pipeline_.ReleaseAndGetAddressOf()) =
      gpu::d3d12::objects::CreateComputePipeline(device, shaders::kApplyGammaPWLCS,
                                                 sizeof(shaders::kApplyGammaPWLCS),
                                                 apply_gamma_root_signature_.Get());
  if (!apply_gamma_pwl_pipeline_) {
    REXGPU_FAIL(false, "Failed to create the PWL gamma ramp application compute pipeline");
  }
  *(apply_gamma_pwl_fxaa_luma_pipeline_.ReleaseAndGetAddressOf()) =
      gpu::d3d12::objects::CreateComputePipeline(device, shaders::kApplyGammaPWLFXAALumaCS,
                                                 sizeof(shaders::kApplyGammaPWLFXAALumaCS),
                                                 apply_gamma_root_signature_.Get());
  if (!apply_gamma_pwl_fxaa_luma_pipeline_) {
    REXGPU_FAIL(false,
                "Failed to create the PWL gamma ramp application compute pipeline with "
                "perceptual luma output");
  }

  D3D12_ROOT_PARAMETER fxaa_root_parameters[static_cast<UINT>(FXAARootParameter::kCount)];
  {
    D3D12_ROOT_PARAMETER& fxaa_root_parameter_constants =
        fxaa_root_parameters[static_cast<UINT>(FXAARootParameter::kConstants)];
    fxaa_root_parameter_constants.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    fxaa_root_parameter_constants.Constants.ShaderRegister = 0;
    fxaa_root_parameter_constants.Constants.RegisterSpace = 0;
    fxaa_root_parameter_constants.Constants.Num32BitValues = sizeof(FXAAConstants) / sizeof(u32);
    fxaa_root_parameter_constants.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  }
  D3D12_DESCRIPTOR_RANGE fxaa_root_descriptor_range_dest;
  fxaa_root_descriptor_range_dest.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
  fxaa_root_descriptor_range_dest.NumDescriptors = 1;
  fxaa_root_descriptor_range_dest.BaseShaderRegister = 0;
  fxaa_root_descriptor_range_dest.RegisterSpace = 0;
  fxaa_root_descriptor_range_dest.OffsetInDescriptorsFromTableStart = 0;
  {
    D3D12_ROOT_PARAMETER& fxaa_root_parameter_dest =
        fxaa_root_parameters[static_cast<UINT>(FXAARootParameter::kDestination)];
    fxaa_root_parameter_dest.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    fxaa_root_parameter_dest.DescriptorTable.NumDescriptorRanges = 1;
    fxaa_root_parameter_dest.DescriptorTable.pDescriptorRanges = &fxaa_root_descriptor_range_dest;
    fxaa_root_parameter_dest.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  }
  D3D12_DESCRIPTOR_RANGE fxaa_root_descriptor_range_source;
  fxaa_root_descriptor_range_source.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
  fxaa_root_descriptor_range_source.NumDescriptors = 1;
  fxaa_root_descriptor_range_source.BaseShaderRegister = 0;
  fxaa_root_descriptor_range_source.RegisterSpace = 0;
  fxaa_root_descriptor_range_source.OffsetInDescriptorsFromTableStart = 0;
  {
    D3D12_ROOT_PARAMETER& fxaa_root_parameter_source =
        fxaa_root_parameters[static_cast<UINT>(FXAARootParameter::kSource)];
    fxaa_root_parameter_source.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    fxaa_root_parameter_source.DescriptorTable.NumDescriptorRanges = 1;
    fxaa_root_parameter_source.DescriptorTable.pDescriptorRanges =
        &fxaa_root_descriptor_range_source;
    fxaa_root_parameter_source.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  }
  D3D12_STATIC_SAMPLER_DESC fxaa_root_sampler;
  fxaa_root_sampler.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
  fxaa_root_sampler.AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  fxaa_root_sampler.AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  fxaa_root_sampler.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  fxaa_root_sampler.MipLODBias = 0.0f;
  fxaa_root_sampler.MaxAnisotropy = 1;
  fxaa_root_sampler.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
  fxaa_root_sampler.BorderColor = D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK;
  fxaa_root_sampler.MinLOD = 0.0f;
  fxaa_root_sampler.MaxLOD = 0.0f;
  fxaa_root_sampler.ShaderRegister = 0;
  fxaa_root_sampler.RegisterSpace = 0;
  fxaa_root_sampler.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  D3D12_ROOT_SIGNATURE_DESC fxaa_root_signature_desc;
  fxaa_root_signature_desc.NumParameters = static_cast<UINT>(FXAARootParameter::kCount);
  fxaa_root_signature_desc.pParameters = fxaa_root_parameters;
  fxaa_root_signature_desc.NumStaticSamplers = 1;
  fxaa_root_signature_desc.pStaticSamplers = &fxaa_root_sampler;
  fxaa_root_signature_desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
  *(fxaa_root_signature_.ReleaseAndGetAddressOf()) =
      gpu::d3d12::objects::CreateRootSignature(provider, fxaa_root_signature_desc);
  if (!fxaa_root_signature_) {
    REXGPU_FAIL(false, "Failed to create the FXAA root signature");
  }
  *(fxaa_pipeline_.ReleaseAndGetAddressOf()) = gpu::d3d12::objects::CreateComputePipeline(
      device, shaders::kFXAACS, sizeof(shaders::kFXAACS), fxaa_root_signature_.Get());
  if (!fxaa_pipeline_) {
    REXGPU_FAIL(false, "Failed to create the FXAA compute pipeline");
  }
  *(fxaa_extreme_pipeline_.ReleaseAndGetAddressOf()) = gpu::d3d12::objects::CreateComputePipeline(
      device, shaders::kFXAAExtremeCS, sizeof(shaders::kFXAAExtremeCS), fxaa_root_signature_.Get());
  if (!fxaa_extreme_pipeline_) {
    REXGPU_FAIL(false, "Failed to create the extreme quality FXAA compute pipeline");
  }

  D3D12_ROOT_PARAMETER
  resolve_downscale_root_parameters[static_cast<UINT>(ResolveDownscaleRootParameter::kCount)];
  {
    D3D12_ROOT_PARAMETER& constants_parameter = resolve_downscale_root_parameters[static_cast<UINT>(
        ResolveDownscaleRootParameter::kConstants)];
    constants_parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    constants_parameter.Constants.ShaderRegister = 0;
    constants_parameter.Constants.RegisterSpace = 0;
    constants_parameter.Constants.Num32BitValues = sizeof(ResolveDownscaleConstants) / sizeof(u32);
    constants_parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  }
  D3D12_DESCRIPTOR_RANGE resolve_downscale_source_range;
  resolve_downscale_source_range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
  resolve_downscale_source_range.NumDescriptors = 1;
  resolve_downscale_source_range.BaseShaderRegister = 0;
  resolve_downscale_source_range.RegisterSpace = 0;
  resolve_downscale_source_range.OffsetInDescriptorsFromTableStart = 0;
  {
    D3D12_ROOT_PARAMETER& source_parameter = resolve_downscale_root_parameters[static_cast<UINT>(
        ResolveDownscaleRootParameter::kSource)];
    source_parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    source_parameter.DescriptorTable.NumDescriptorRanges = 1;
    source_parameter.DescriptorTable.pDescriptorRanges = &resolve_downscale_source_range;
    source_parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  }
  D3D12_DESCRIPTOR_RANGE resolve_downscale_destination_range;
  resolve_downscale_destination_range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
  resolve_downscale_destination_range.NumDescriptors = 1;
  resolve_downscale_destination_range.BaseShaderRegister = 0;
  resolve_downscale_destination_range.RegisterSpace = 0;
  resolve_downscale_destination_range.OffsetInDescriptorsFromTableStart = 0;
  {
    D3D12_ROOT_PARAMETER& destination_parameter =
        resolve_downscale_root_parameters[static_cast<UINT>(
            ResolveDownscaleRootParameter::kDestination)];
    destination_parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    destination_parameter.DescriptorTable.NumDescriptorRanges = 1;
    destination_parameter.DescriptorTable.pDescriptorRanges = &resolve_downscale_destination_range;
    destination_parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  }
  D3D12_ROOT_SIGNATURE_DESC resolve_downscale_root_signature_desc;
  resolve_downscale_root_signature_desc.NumParameters =
      static_cast<UINT>(ResolveDownscaleRootParameter::kCount);
  resolve_downscale_root_signature_desc.pParameters = resolve_downscale_root_parameters;
  resolve_downscale_root_signature_desc.NumStaticSamplers = 0;
  resolve_downscale_root_signature_desc.pStaticSamplers = nullptr;
  resolve_downscale_root_signature_desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
  *(resolve_downscale_root_signature_.ReleaseAndGetAddressOf()) =
      gpu::d3d12::objects::CreateRootSignature(provider, resolve_downscale_root_signature_desc);
  if (resolve_downscale_root_signature_) {
    *(resolve_downscale_pipeline_.ReleaseAndGetAddressOf()) =
        gpu::d3d12::objects::CreateComputePipeline(device, shaders::kResolveDownscaleCS,
                                                   sizeof(shaders::kResolveDownscaleCS),
                                                   resolve_downscale_root_signature_.Get());
  }
  if (!resolve_downscale_root_signature_ || !resolve_downscale_pipeline_) {
    resolve_downscale_pipeline_.Reset();
    resolve_downscale_root_signature_.Reset();
    REXGPU_WARN("Failed to initialize D3D12 resolve downscale readback pipeline");
  }

  if (bindless_resources_used_) {
    // System bindless descriptors are created once all resources are initialized.
    gpu::d3d12::objects::CreateBufferRawSRV(
        device,
        provider.OffsetViewDescriptor(view_bindless_heap_cpu_start_,
                                      std::to_underlying(SystemBindlessView::kNullRawSRV)),
        nullptr, 0);
    gpu::d3d12::objects::CreateBufferRawUAV(
        device,
        provider.OffsetViewDescriptor(view_bindless_heap_cpu_start_,
                                      std::to_underlying(SystemBindlessView::kNullRawUAV)),
        nullptr, 0);
    D3D12_SHADER_RESOURCE_VIEW_DESC null_srv_desc;
    null_srv_desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    null_srv_desc.Shader4ComponentMapping = D3D12_ENCODE_SHADER_4_COMPONENT_MAPPING(
        D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_0, D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_0,
        D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_0, D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_0);
    null_srv_desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
    null_srv_desc.Texture2DArray.MostDetailedMip = 0;
    null_srv_desc.Texture2DArray.MipLevels = 1;
    null_srv_desc.Texture2DArray.FirstArraySlice = 0;
    null_srv_desc.Texture2DArray.ArraySize = 1;
    null_srv_desc.Texture2DArray.PlaneSlice = 0;
    null_srv_desc.Texture2DArray.ResourceMinLODClamp = 0.0f;
    device->CreateShaderResourceView(
        nullptr, &null_srv_desc,
        provider.OffsetViewDescriptor(view_bindless_heap_cpu_start_,
                                      std::to_underlying(SystemBindlessView::kNullTexture2DArray)));
    null_srv_desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
    null_srv_desc.Texture3D.MostDetailedMip = 0;
    null_srv_desc.Texture3D.MipLevels = 1;
    null_srv_desc.Texture3D.ResourceMinLODClamp = 0.0f;
    device->CreateShaderResourceView(
        nullptr, &null_srv_desc,
        provider.OffsetViewDescriptor(view_bindless_heap_cpu_start_,
                                      std::to_underlying(SystemBindlessView::kNullTexture3D)));
    null_srv_desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
    null_srv_desc.TextureCube.MostDetailedMip = 0;
    null_srv_desc.TextureCube.MipLevels = 1;
    null_srv_desc.TextureCube.ResourceMinLODClamp = 0.0f;
    device->CreateShaderResourceView(
        nullptr, &null_srv_desc,
        provider.OffsetViewDescriptor(view_bindless_heap_cpu_start_,
                                      std::to_underlying(SystemBindlessView::kNullTextureCube)));
    shared_memory_->WriteRawSRVDescriptor(
        provider.OffsetViewDescriptor(view_bindless_heap_cpu_start_,
                                      std::to_underlying(SystemBindlessView::kSharedMemoryRawSRV)));
    shared_memory_->WriteUintPow2SRVDescriptor(
        provider.OffsetViewDescriptor(
            view_bindless_heap_cpu_start_,
            std::to_underlying(SystemBindlessView::kSharedMemoryR32UintSRV)),
        2);
    shared_memory_->WriteUintPow2SRVDescriptor(
        provider.OffsetViewDescriptor(
            view_bindless_heap_cpu_start_,
            std::to_underlying(SystemBindlessView::kSharedMemoryR32G32UintSRV)),
        3);
    shared_memory_->WriteUintPow2SRVDescriptor(
        provider.OffsetViewDescriptor(
            view_bindless_heap_cpu_start_,
            std::to_underlying(SystemBindlessView::kSharedMemoryR32G32B32A32UintSRV)),
        4);
    shared_memory_->WriteRawUAVDescriptor(
        provider.OffsetViewDescriptor(view_bindless_heap_cpu_start_,
                                      std::to_underlying(SystemBindlessView::kSharedMemoryRawUAV)));
    shared_memory_->WriteUintPow2UAVDescriptor(
        provider.OffsetViewDescriptor(
            view_bindless_heap_cpu_start_,
            std::to_underlying(SystemBindlessView::kSharedMemoryR32UintUAV)),
        2);
    shared_memory_->WriteUintPow2UAVDescriptor(
        provider.OffsetViewDescriptor(
            view_bindless_heap_cpu_start_,
            std::to_underlying(SystemBindlessView::kSharedMemoryR32G32UintUAV)),
        3);
    shared_memory_->WriteUintPow2UAVDescriptor(
        provider.OffsetViewDescriptor(
            view_bindless_heap_cpu_start_,
            std::to_underlying(SystemBindlessView::kSharedMemoryR32G32B32A32UintUAV)),
        4);
    render_target_cache_->WriteEDRAMRawSRVDescriptor(provider.OffsetViewDescriptor(
        view_bindless_heap_cpu_start_, std::to_underlying(SystemBindlessView::kEDRAMRawSRV)));
    render_target_cache_->WriteEDRAMUintPow2SRVDescriptor(
        provider.OffsetViewDescriptor(view_bindless_heap_cpu_start_,
                                      std::to_underlying(SystemBindlessView::kEDRAMR32UintSRV)),
        2);
    render_target_cache_->WriteEDRAMUintPow2SRVDescriptor(
        provider.OffsetViewDescriptor(view_bindless_heap_cpu_start_,
                                      std::to_underlying(SystemBindlessView::kEDRAMR32G32UintSRV)),
        3);
    render_target_cache_->WriteEDRAMUintPow2SRVDescriptor(
        provider.OffsetViewDescriptor(
            view_bindless_heap_cpu_start_,
            std::to_underlying(SystemBindlessView::kEDRAMR32G32B32A32UintSRV)),
        4);
    render_target_cache_->WriteEDRAMRawUAVDescriptor(provider.OffsetViewDescriptor(
        view_bindless_heap_cpu_start_, std::to_underlying(SystemBindlessView::kEDRAMRawUAV)));
    render_target_cache_->WriteEDRAMUintPow2UAVDescriptor(
        provider.OffsetViewDescriptor(view_bindless_heap_cpu_start_,
                                      std::to_underlying(SystemBindlessView::kEDRAMR32UintUAV)),
        2);
    render_target_cache_->WriteEDRAMUintPow2UAVDescriptor(
        provider.OffsetViewDescriptor(view_bindless_heap_cpu_start_,
                                      std::to_underlying(SystemBindlessView::kEDRAMR32G32UintUAV)),
        3);
    render_target_cache_->WriteEDRAMUintPow2UAVDescriptor(
        provider.OffsetViewDescriptor(
            view_bindless_heap_cpu_start_,
            std::to_underlying(SystemBindlessView::kEDRAMR32G32B32A32UintUAV)),
        4);
    WriteGammaRampSRV(false, provider.OffsetViewDescriptor(
                                 view_bindless_heap_cpu_start_,
                                 std::to_underlying(SystemBindlessView::kGammaRampTableSRV)));
    WriteGammaRampSRV(true, provider.OffsetViewDescriptor(
                                view_bindless_heap_cpu_start_,
                                std::to_underlying(SystemBindlessView::kGammaRampPWLSRV)));
  }

  occlusion_query_resources_available_ = InitializeOcclusionQueryResources();

  std::memset(&system_constants_, 0, sizeof(system_constants_));

  ProbeUpscalers();
  return true;
}

void D3D12CommandProcessor::ProbeUpscalers() {
  // Once at start, so the title's options show what this machine offers (and why not) before a
  // feature is chosen. DLSS, FSR and XeSS load their libraries; Neural Rendering only checks its files,
  // as loading the model is heavy.
  dlss_initialize_attempted_ = true;
  dlss_pass_.Initialize(GetD3D12Provider().GetDevice());
  dlss_pass_.IsFsrSupported();
  dlss_pass_.IsXessSupported();
  wchar_t exe_path[MAX_PATH] = {};
  GetModuleFileNameW(nullptr, exe_path, MAX_PATH);
  const std::filesystem::path directory = std::filesystem::path(exe_path).parent_path();
  using rex::gpu::UpscalerFeature;
  using rex::gpu::UpscalerFeatureState;
  if (!dlss_pass_.IsDlssSupported()) {
    rex::gpu::SetUpscalerFeatureStatus(UpscalerFeature::kNeuralRendering,
                                       UpscalerFeatureState::kUnavailable,
                                       "Neural Rendering runs with NVIDIA DLSS, which is unavailable");
  } else if (!std::filesystem::exists(directory / "nvngx_dlssnr.dll")) {
    rex::gpu::SetUpscalerFeatureStatus(
        UpscalerFeature::kNeuralRendering, UpscalerFeatureState::kUnavailable,
        "nvngx_dlssnr.dll (NVIDIA's model, not included) is not next to the executable");
  } else if (!std::filesystem::exists(directory / "nvngx.dll_nr_forwarder.dll")) {
    rex::gpu::SetUpscalerFeatureStatus(UpscalerFeature::kNeuralRendering,
                                       UpscalerFeatureState::kUnavailable,
                                       "nvngx.dll_nr_forwarder.dll is not next to the executable");
  }
}

void D3D12CommandProcessor::ShutdownContext() {
  window_title_state_.store(0, std::memory_order_release);
  AwaitAllQueueOperationsCompletion();
  dlss_pass_.Shutdown();
  dlss_calls_.clear();
  InvalidateAllVertexBufferResidency();
  ShutdownOcclusionQueryResources();

  gpu::d3d12::objects::ReleaseAndNull(readback_buffer_);
  readback_buffer_size_ = 0;
  for (auto& resolve_readback_pair : readback_buffers_) {
    auto& readback = resolve_readback_pair.second;
    for (u32 i = 0; i < 2; ++i) {
      if (readback.buffers[i]) {
        if (readback.mapped_data[i]) {
          readback.buffers[i]->Unmap(0, nullptr);
          readback.mapped_data[i] = nullptr;
        }
        readback.buffers[i]->Release();
        readback.buffers[i] = nullptr;
      }
      readback.sizes[i] = 0;
      readback.submission_written[i] = 0;
      readback.written_size[i] = 0;
    }
  }
  readback_buffers_.clear();
  for (auto& memexport_readback_pair : memexport_readback_buffers_) {
    auto& readback = memexport_readback_pair.second;
    for (u32 i = 0; i < 2; ++i) {
      if (readback.buffers[i]) {
        if (readback.mapped_data[i]) {
          readback.buffers[i]->Unmap(0, nullptr);
          readback.mapped_data[i] = nullptr;
        }
        readback.buffers[i]->Release();
        readback.buffers[i] = nullptr;
      }
      readback.sizes[i] = 0;
      readback.submission_written[i] = 0;
      readback.written_size[i] = 0;
    }
  }
  memexport_readback_buffers_.clear();

  gpu::d3d12::objects::ReleaseAndNull(scratch_buffer_);
  scratch_buffer_size_ = 0;
  resolve_downscale_buffer_size_ = 0;
  resolve_downscale_buffer_.Reset();

  for (const std::pair<u64, ID3D12Resource*>& resource_for_deletion : resources_for_deletion_) {
    resource_for_deletion.second->Release();
  }
  resources_for_deletion_.clear();

  fxaa_source_texture_submission_ = 0;
  fxaa_source_texture_.Reset();

  fxaa_extreme_pipeline_.Reset();
  fxaa_pipeline_.Reset();
  fxaa_root_signature_.Reset();
  resolve_downscale_pipeline_.Reset();
  resolve_downscale_root_signature_.Reset();

  apply_gamma_pwl_fxaa_luma_pipeline_.Reset();
  apply_gamma_pwl_pipeline_.Reset();
  apply_gamma_table_fxaa_luma_pipeline_.Reset();
  apply_gamma_table_pipeline_.Reset();
  apply_gamma_root_signature_.Reset();

  gamma_ramp_upload_buffer_mapping_ = nullptr;
  gamma_ramp_upload_buffer_.Reset();
  gamma_ramp_buffer_.Reset();

  texture_cache_.reset();

  pipeline_cache_.reset();

  primitive_processor_.reset();

  // Root signatures are used by pipelines, so they are freed after the pipelines.
  gpu::d3d12::objects::ReleaseAndNull(root_signature_bindless_ds_);
  gpu::d3d12::objects::ReleaseAndNull(root_signature_bindless_vs_);
  for (auto it : root_signatures_bindful_) {
    it.second->Release();
  }
  root_signatures_bindful_.clear();

  if (bindless_resources_used_) {
    texture_cache_bindless_sampler_map_.clear();
    for (const auto& sampler_bindless_heap_overflowed : sampler_bindless_heaps_overflowed_) {
      sampler_bindless_heap_overflowed.first->Release();
    }
    sampler_bindless_heaps_overflowed_.clear();
    sampler_bindless_heap_allocated_ = 0;
    gpu::d3d12::objects::ReleaseAndNull(sampler_bindless_heap_current_);
    view_bindless_one_use_descriptors_.clear();
    view_bindless_heap_free_.clear();
    view_bindless_heap_free_count_ = 0;
    gpu::d3d12::objects::ReleaseAndNull(view_bindless_heap_);
  } else {
    sampler_bindful_heap_pool_.reset();
    view_bindful_heap_pool_.reset();
  }
  constant_buffer_pool_.reset();

  render_target_cache_.reset();

  shared_memory_.reset();

  deferred_command_list_.Reset();
  gpu::d3d12::objects::ReleaseAndNull(command_list_1_);
  gpu::d3d12::objects::ReleaseAndNull(command_list_);
  ClearCommandAllocatorCache();

  frame_open_ = false;
  frame_current_ = 1;
  frame_completed_ = 0;
  std::memset(closed_frame_submissions_, 0, sizeof(closed_frame_submissions_));

  // Release the fences first, as they may reference fence_completion_event_.
  queue_operations_done_since_submission_signal_ = false;
  queue_operations_since_submission_fence_last_ = 0;
  gpu::d3d12::objects::ReleaseAndNull(queue_operations_since_submission_fence_);

  gpu::d3d12::objects::ReleaseAndNull(submission_fence_);
  submission_open_ = false;
  submission_current_ = 1;
  submission_completed_ = 0;

  if (fence_completion_event_) {
    CloseHandle(fence_completion_event_);
    fence_completion_event_ = nullptr;
  }

  device_removed_ = false;

  CommandProcessor::ShutdownContext();
}

void D3D12CommandProcessor::WriteRegister(u32 index, u32 value) {
  CommandProcessor::WriteRegister(index, value);

  if (index >= std::to_underlying(xenos::Register::SHADER_CONSTANT_000_X) &&
      index <= std::to_underlying(xenos::Register::SHADER_CONSTANT_511_W)) {
    if (frame_open_) {
      u32 float_constant_index =
          (index - std::to_underlying(xenos::Register::SHADER_CONSTANT_000_X)) >> 2;
      if (float_constant_index >= 256) {
        float_constant_index -= 256;
        if (current_float_constant_map_pixel_[float_constant_index >> 6] &
            (1ull << (float_constant_index & 63))) {
          cbuffer_binding_float_pixel_.up_to_date = false;
        }
      } else {
        if (current_float_constant_map_vertex_[float_constant_index >> 6] &
            (1ull << (float_constant_index & 63))) {
          cbuffer_binding_float_vertex_.up_to_date = false;
        }
      }
    }
  } else if (index >= std::to_underlying(xenos::Register::SHADER_CONSTANT_BOOL_000_031) &&
             index <= std::to_underlying(xenos::Register::SHADER_CONSTANT_LOOP_31)) {
    cbuffer_binding_bool_loop_.up_to_date = false;
  } else if (index >= std::to_underlying(xenos::Register::SHADER_CONSTANT_FETCH_00_0) &&
             index <= std::to_underlying(xenos::Register::SHADER_CONSTANT_FETCH_31_5)) {
    cbuffer_binding_fetch_.up_to_date = false;
    if (texture_cache_ != nullptr) {
      texture_cache_->TextureFetchConstantWritten(
          (index - std::to_underlying(xenos::Register::SHADER_CONSTANT_FETCH_00_0)) / 6);
    }
    InvalidateVertexBufferResidency(
        (index - std::to_underlying(xenos::Register::SHADER_CONSTANT_FETCH_00_0)) / 2);
  }
}

void D3D12CommandProcessor::WriteRegistersFromMem(u32 start_index, u32* base, u32 num_registers) {
  if (!num_registers) {
    return;
  }
  u32 end_index = start_index + num_registers - 1;

  auto range_has_any_constant_usage = [](const u64* usage_map, u32 first_constant,
                                         u32 last_constant) -> bool {
    if (first_constant > last_constant) {
      return false;
    }
    u32 first_word = first_constant >> 6;
    u32 last_word = last_constant >> 6;
    u32 first_bit = first_constant & 63;
    u32 last_bit = last_constant & 63;
    if (first_word == last_word) {
      u32 bit_count = last_bit - first_bit + 1;
      u64 mask = bit_count == 64 ? UINT64_MAX : ((UINT64_C(1) << bit_count) - 1) << first_bit;
      return (usage_map[first_word] & mask) != 0;
    }
    if (usage_map[first_word] & (UINT64_MAX << first_bit)) {
      return true;
    }
    for (u32 word = first_word + 1; word < last_word; ++word) {
      if (usage_map[word]) {
        return true;
      }
    }
    u64 last_mask = last_bit == 63 ? UINT64_MAX : ((UINT64_C(1) << (last_bit + 1)) - 1);
    return (usage_map[last_word] & last_mask) != 0;
  };

  if (start_index >= std::to_underlying(xenos::Register::SHADER_CONSTANT_000_X) &&
      end_index <= std::to_underlying(xenos::Register::SHADER_CONSTANT_511_W)) {
    memory::copy_and_swap(register_file_->values + start_index, base, num_registers);
    if (frame_open_) {
      u32 first_float_constant =
          (start_index - std::to_underlying(xenos::Register::SHADER_CONSTANT_000_X)) >> 2;
      u32 last_float_constant =
          (end_index - std::to_underlying(xenos::Register::SHADER_CONSTANT_000_X)) >> 2;
      if (first_float_constant < 256) {
        u32 last_vertex_constant = std::min(last_float_constant, 255u);
        if (range_has_any_constant_usage(current_float_constant_map_vertex_, first_float_constant,
                                         last_vertex_constant)) {
          cbuffer_binding_float_vertex_.up_to_date = false;
        }
      }
      if (last_float_constant >= 256) {
        u32 first_pixel_constant = first_float_constant >= 256 ? first_float_constant - 256 : 0;
        u32 last_pixel_constant = last_float_constant - 256;
        if (range_has_any_constant_usage(current_float_constant_map_pixel_, first_pixel_constant,
                                         last_pixel_constant)) {
          cbuffer_binding_float_pixel_.up_to_date = false;
        }
      }
    }
    return;
  }

  if (start_index >= std::to_underlying(xenos::Register::SHADER_CONSTANT_BOOL_000_031) &&
      end_index <= std::to_underlying(xenos::Register::SHADER_CONSTANT_LOOP_31)) {
    memory::copy_and_swap(register_file_->values + start_index, base, num_registers);
    cbuffer_binding_bool_loop_.up_to_date = false;
    return;
  }

  if (start_index >= std::to_underlying(xenos::Register::SHADER_CONSTANT_FETCH_00_0) &&
      end_index <= std::to_underlying(xenos::Register::SHADER_CONSTANT_FETCH_31_5)) {
    memory::copy_and_swap(register_file_->values + start_index, base, num_registers);
    cbuffer_binding_fetch_.up_to_date = false;
    u32 first_fetch_dword =
        start_index - std::to_underlying(xenos::Register::SHADER_CONSTANT_FETCH_00_0);
    u32 last_fetch_dword =
        end_index - std::to_underlying(xenos::Register::SHADER_CONSTANT_FETCH_00_0);
    if (texture_cache_) {
      texture_cache_->TextureFetchConstantsWritten(first_fetch_dword / 6, last_fetch_dword / 6);
    }
    InvalidateVertexBufferResidencyRange(first_fetch_dword / 2, last_fetch_dword / 2);
    return;
  }

  CommandProcessor::WriteRegistersFromMem(start_index, base, num_registers);
}

void D3D12CommandProcessor::OnGammaRamp256EntryTableValueWritten() {
  gamma_ramp_256_entry_table_up_to_date_ = false;
}

void D3D12CommandProcessor::OnGammaRampPWLValueWritten() {
  gamma_ramp_pwl_up_to_date_ = false;
}

void D3D12CommandProcessor::IssueSwap([[maybe_unused]] u32 frontbuffer_ptr, u32 frontbuffer_width,
                                      u32 frontbuffer_height) {
  REX_PROFILE_SCOPE("gpu");
  vertex_buffers_in_sync_[0] = 0;
  vertex_buffers_in_sync_[1] = 0;

  if (!graphics_system_)
    return;
  if (render_target_cache_) {
    render_target_cache_->EndFrameResolveTrace(frame_current_, frontbuffer_ptr, frontbuffer_width,
                                               frontbuffer_height);
  }
  EndDlssFrame(frontbuffer_width, frontbuffer_height);
  shared_memory_->EndFrameUploads(GetXenosSettings().upload_prefetch.Get());
  gpu::Presenter* presenter = graphics_system_->GetHostPresenter();
  if (!presenter) {
    REXGPU_ERROR("IssueSwap: presenter is null");
    return;
  }

  if (!BeginSubmission(true)) {
    REXGPU_ERROR("IssueSwap: BeginSubmission failed");
    return;
  }

  D3D12_SHADER_RESOURCE_VIEW_DESC swap_texture_srv_desc;
  xenos::TextureFormat frontbuffer_format;
  u32 frontbuffer_width_unscaled = 0, frontbuffer_height_unscaled = 0;
  ID3D12Resource* swap_texture_resource =
      texture_cache_->RequestSwapTexture(swap_texture_srv_desc, frontbuffer_format,
                                         &frontbuffer_width_unscaled, &frontbuffer_height_unscaled);
  if (!swap_texture_resource) {
    const auto& regs = *register_file_;
    auto fetch = regs.GetTextureFetch(0);
    REXGPU_ERROR(
        "IssueSwap: RequestSwapTexture failed, fetch0: {:08X} {:08X} {:08X} {:08X} {:08X} {:08X}",
        fetch.dword_0, fetch.dword_1, fetch.dword_2, fetch.dword_3, fetch.dword_4, fetch.dword_5);
    return;
  }
  D3D12_RESOURCE_DESC swap_texture_desc = swap_texture_resource->GetDesc();
  // Swap textures may be allocation padded, so use the swap packet region scaled to the source.
  u32 source_width_scaled = static_cast<u32>(swap_texture_desc.Width);
  u32 source_height_scaled = static_cast<u32>(swap_texture_desc.Height);
  auto get_active_swap_dimension = [](u32 packet_unscaled, u32 source_unscaled,
                                      u32 source_scaled) -> u32 {
    if (!source_scaled) {
      return 0;
    }
    u32 active_unscaled = packet_unscaled ? packet_unscaled : source_unscaled;
    if (!active_unscaled) {
      return source_scaled;
    }
    if (source_unscaled) {
      active_unscaled = std::min(active_unscaled, source_unscaled);
      u64 active_scaled =
          (static_cast<u64>(active_unscaled) * source_scaled + (source_unscaled >> 1)) /
          source_unscaled;
      return static_cast<u32>(std::clamp<u64>(active_scaled, 1, source_scaled));
    }
    return std::min(active_unscaled, source_scaled);
  };
  u32 guest_output_width =
      get_active_swap_dimension(frontbuffer_width, frontbuffer_width_unscaled, source_width_scaled);
  u32 guest_output_height = get_active_swap_dimension(
      frontbuffer_height, frontbuffer_height_unscaled, source_height_scaled);
  if (!guest_output_width) {
    guest_output_width = source_width_scaled
                             ? source_width_scaled
                             : (frontbuffer_width ? frontbuffer_width : frontbuffer_width_unscaled);
  }
  if (!guest_output_height) {
    guest_output_height = source_height_scaled ? source_height_scaled
                                               : (frontbuffer_height ? frontbuffer_height
                                                                     : frontbuffer_height_unscaled);
  }
  bool swap_source_scaled = frontbuffer_width_unscaled && frontbuffer_height_unscaled &&
                            (source_width_scaled != frontbuffer_width_unscaled ||
                             source_height_scaled != frontbuffer_height_unscaled);
  if (texture_cache_->IsDrawResolutionScaled() && !swap_source_scaled) {
    static bool draw_scale_swap_unscaled_logged = false;
    if (!draw_scale_swap_unscaled_logged) {
      draw_scale_swap_unscaled_logged = true;
      REXGPU_WARN(
          "D3D12 draw resolution scaling is enabled, but the swap source is "
          "unscaled ({}x{}). This title may be presenting from an unscaled "
          "resolve path.",
          guest_output_width, guest_output_height);
    }
  }

  const VideoMode video_mode = title_info_.video_mode;
  u32 display_width = std::max(static_cast<u32>(1), video_mode.width);
  u32 display_height = std::max(static_cast<u32>(1), video_mode.height);

  presenter->RefreshGuestOutput(
      guest_output_width, guest_output_height, display_width, display_height,
      [this, &swap_texture_srv_desc, frontbuffer_format, swap_texture_resource, guest_output_width,
       guest_output_height](gpu::Presenter::GuestOutputRefreshContext& context) -> bool {
        const gpu::d3d12::D3D12Provider& provider = GetD3D12Provider();
        ID3D12Device* device = provider.GetDevice();

        SwapPostEffect swap_post_effect = GetActualSwapPostEffect();
        bool use_fxaa = swap_post_effect == SwapPostEffect::kFXAA ||
                        swap_post_effect == SwapPostEffect::kFXAAExtreme;
        if (use_fxaa) {
          if (fxaa_source_texture_) {
            D3D12_RESOURCE_DESC fxaa_source_texture_desc = fxaa_source_texture_->GetDesc();
            if (fxaa_source_texture_desc.Width != guest_output_width ||
                fxaa_source_texture_desc.Height != guest_output_height) {
              if (submission_completed_ < fxaa_source_texture_submission_) {
                fxaa_source_texture_->AddRef();
                resources_for_deletion_.emplace_back(fxaa_source_texture_submission_,
                                                     fxaa_source_texture_.Get());
              }
              fxaa_source_texture_.Reset();
              fxaa_source_texture_submission_ = 0;
            }
          }
          if (!fxaa_source_texture_) {
            D3D12_RESOURCE_DESC fxaa_source_texture_desc;
            fxaa_source_texture_desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            fxaa_source_texture_desc.Alignment = 0;
            fxaa_source_texture_desc.Width = guest_output_width;
            fxaa_source_texture_desc.Height = guest_output_height;
            fxaa_source_texture_desc.DepthOrArraySize = 1;
            fxaa_source_texture_desc.MipLevels = 1;
            fxaa_source_texture_desc.Format = kFXAASourceTextureFormat;
            fxaa_source_texture_desc.SampleDesc.Count = 1;
            fxaa_source_texture_desc.SampleDesc.Quality = 0;
            fxaa_source_texture_desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
            fxaa_source_texture_desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            if (FAILED(device->CreateCommittedResource(
                    &gpu::d3d12::objects::kHeapPropertiesDefault,
                    provider.GetHeapFlagCreateNotZeroed(), &fxaa_source_texture_desc,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr,
                    IID_PPV_ARGS(&fxaa_source_texture_)))) {
              REXGPU_ERROR("Failed to create the FXAA input texture");
              swap_post_effect = SwapPostEffect::kNone;
              use_fxaa = false;
            }
          }
        }

        // 8_8_8_8 output uses the 256 entry table gamma ramp, 2_10_10_10 uses the PWL gamma ramp.
        bool use_pwl_gamma_ramp =
            frontbuffer_format == xenos::TextureFormat::k_2_10_10_10 ||
            frontbuffer_format == xenos::TextureFormat::k_2_10_10_10_AS_16_16_16_16;

        context.SetIs8bpc(!use_pwl_gamma_ramp && !use_fxaa);

        // The frame closes after this, so the ramp is written at most once per frame.
        if (!(use_pwl_gamma_ramp ? gamma_ramp_pwl_up_to_date_
                                 : gamma_ramp_256_entry_table_up_to_date_)) {
          u32 gamma_ramp_offset_bytes = use_pwl_gamma_ramp ? 256 * 4 : 0;
          u32 gamma_ramp_upload_offset_bytes =
              static_cast<u32>(frame_current_ % kQueueFrames) * ((256 + 128 * 3) * 4) +
              gamma_ramp_offset_bytes;
          u32 gamma_ramp_size_bytes = (use_pwl_gamma_ramp ? 128 * 3 : 256) * 4;
          if (std::endian::native != std::endian::little && use_pwl_gamma_ramp) {
            // The shader expects base in R16 and delta in G16, so swap the halves of each entry.
            auto gamma_ramp_pwl_upload_buffer = reinterpret_cast<xenos::reg::DC_LUT_PWL_DATA*>(
                gamma_ramp_upload_buffer_mapping_ + gamma_ramp_upload_offset_bytes);
            const xenos::reg::DC_LUT_PWL_DATA* gamma_ramp_pwl = GetGammaRampPWLRGB();
            for (size_t i = 0; i < size_t{128} * 3; ++i) {
              xenos::reg::DC_LUT_PWL_DATA& gamma_ramp_pwl_upload_buffer_entry =
                  gamma_ramp_pwl_upload_buffer[i];
              xenos::reg::DC_LUT_PWL_DATA gamma_ramp_pwl_entry = gamma_ramp_pwl[i];
              gamma_ramp_pwl_upload_buffer_entry.base = gamma_ramp_pwl_entry.delta;
              gamma_ramp_pwl_upload_buffer_entry.delta = gamma_ramp_pwl_entry.base;
            }
          } else {
            std::memcpy(gamma_ramp_upload_buffer_mapping_ + gamma_ramp_upload_offset_bytes,
                        use_pwl_gamma_ramp ? static_cast<const void*>(GetGammaRampPWLRGB())
                                           : static_cast<const void*>(GetGammaRamp256EntryTable()),
                        gamma_ramp_size_bytes);
          }
          PushTransitionBarrier(gamma_ramp_buffer_.Get(), gamma_ramp_buffer_state_,
                                D3D12_RESOURCE_STATE_COPY_DEST);
          gamma_ramp_buffer_state_ = D3D12_RESOURCE_STATE_COPY_DEST;
          SubmitBarriers();
          deferred_command_list_.D3DCopyBufferRegion(
              gamma_ramp_buffer_.Get(), gamma_ramp_offset_bytes, gamma_ramp_upload_buffer_.Get(),
              gamma_ramp_upload_offset_bytes, gamma_ramp_size_bytes);
          (use_pwl_gamma_ramp ? gamma_ramp_pwl_up_to_date_
                              : gamma_ramp_256_entry_table_up_to_date_) = true;
        }

        gpu::d3d12::objects::DescriptorCPUGPUHandlePair apply_gamma_descriptors[3];
        gpu::d3d12::objects::DescriptorCPUGPUHandlePair apply_gamma_descriptor_gamma_ramp;
        if (!RequestOneUseSingleViewDescriptors(bindless_resources_used_ ? 2 : 3,
                                                apply_gamma_descriptors)) {
          return false;
        }
        // Must not call anything that can change the descriptor heap from now on.
        if (bindless_resources_used_) {
          apply_gamma_descriptor_gamma_ramp = GetSystemBindlessViewHandlePair(
              use_pwl_gamma_ramp ? SystemBindlessView::kGammaRampPWLSRV
                                 : SystemBindlessView::kGammaRampTableSRV);
        } else {
          apply_gamma_descriptor_gamma_ramp = apply_gamma_descriptors[2];
          WriteGammaRampSRV(use_pwl_gamma_ramp, apply_gamma_descriptor_gamma_ramp.first);
        }

        ID3D12Resource* guest_output_resource =
            static_cast<gpu::d3d12::D3D12Presenter::D3D12GuestOutputRefreshContext&>(context)
                .GetResourceUAVCapable();

        if (use_fxaa) {
          fxaa_source_texture_submission_ = submission_current_;
        }

        ID3D12Resource* apply_gamma_dest =
            use_fxaa ? fxaa_source_texture_.Get() : guest_output_resource;
        D3D12_RESOURCE_STATES apply_gamma_dest_initial_state =
            use_fxaa ? D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                     : gpu::d3d12::D3D12Presenter::kGuestOutputInternalState;
        static_cast<gpu::d3d12::D3D12Presenter::D3D12GuestOutputRefreshContext&>(context)
            .GetResourceUAVCapable();
        PushTransitionBarrier(apply_gamma_dest, apply_gamma_dest_initial_state,
                              D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        // apply_gamma_dest must return to apply_gamma_dest_initial_state on every failure path.
        D3D12_UNORDERED_ACCESS_VIEW_DESC apply_gamma_dest_uav_desc;
        apply_gamma_dest_uav_desc.Format =
            use_fxaa ? kFXAASourceTextureFormat : gpu::d3d12::D3D12Presenter::kGuestOutputFormat;
        apply_gamma_dest_uav_desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        apply_gamma_dest_uav_desc.Texture2D.MipSlice = 0;
        apply_gamma_dest_uav_desc.Texture2D.PlaneSlice = 0;
        device->CreateUnorderedAccessView(apply_gamma_dest, nullptr, &apply_gamma_dest_uav_desc,
                                          apply_gamma_descriptors[0].first);

        device->CreateShaderResourceView(swap_texture_resource, &swap_texture_srv_desc,
                                         apply_gamma_descriptors[1].first);

        PushTransitionBarrier(gamma_ramp_buffer_.Get(), gamma_ramp_buffer_state_,
                              D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        gamma_ramp_buffer_state_ = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

        deferred_command_list_.D3DSetComputeRootSignature(apply_gamma_root_signature_.Get());
        ApplyGammaConstants apply_gamma_constants;
        apply_gamma_constants.size[0] = guest_output_width;
        apply_gamma_constants.size[1] = guest_output_height;
        deferred_command_list_.D3DSetComputeRoot32BitConstants(
            static_cast<UINT>(ApplyGammaRootParameter::kConstants),
            sizeof(apply_gamma_constants) / sizeof(u32), &apply_gamma_constants, 0);
        deferred_command_list_.D3DSetComputeRootDescriptorTable(
            static_cast<UINT>(ApplyGammaRootParameter::kDestination),
            apply_gamma_descriptors[0].second);
        deferred_command_list_.D3DSetComputeRootDescriptorTable(
            static_cast<UINT>(ApplyGammaRootParameter::kSource), apply_gamma_descriptors[1].second);
        deferred_command_list_.D3DSetComputeRootDescriptorTable(
            static_cast<UINT>(ApplyGammaRootParameter::kRamp),
            apply_gamma_descriptor_gamma_ramp.second);
        ID3D12PipelineState* apply_gamma_pipeline;
        if (use_pwl_gamma_ramp) {
          apply_gamma_pipeline = use_fxaa ? apply_gamma_pwl_fxaa_luma_pipeline_.Get()
                                          : apply_gamma_pwl_pipeline_.Get();
        } else {
          apply_gamma_pipeline = use_fxaa ? apply_gamma_table_fxaa_luma_pipeline_.Get()
                                          : apply_gamma_table_pipeline_.Get();
        }
        SetExternalPipeline(apply_gamma_pipeline);
        SubmitBarriers();
        u32 group_count_x = (guest_output_width + 15) / 16;
        u32 group_count_y = (guest_output_height + 7) / 8;
        deferred_command_list_.D3DDispatch(group_count_x, group_count_y, 1);

        if (use_fxaa) {
          gpu::d3d12::objects::DescriptorCPUGPUHandlePair fxaa_descriptors[2];
          if (!RequestOneUseSingleViewDescriptors(static_cast<u32>(rex::CountOf(fxaa_descriptors)),
                                                  fxaa_descriptors)) {
            PushTransitionBarrier(apply_gamma_dest, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                  D3D12_RESOURCE_STATE_COPY_SOURCE);
            PushTransitionBarrier(guest_output_resource,
                                  gpu::d3d12::D3D12Presenter::kGuestOutputInternalState,
                                  D3D12_RESOURCE_STATE_COPY_DEST);
            SubmitBarriers();
            deferred_command_list_.D3DCopyResource(guest_output_resource, apply_gamma_dest);
            PushTransitionBarrier(apply_gamma_dest, D3D12_RESOURCE_STATE_COPY_SOURCE,
                                  apply_gamma_dest_initial_state);
            PushTransitionBarrier(guest_output_resource, D3D12_RESOURCE_STATE_COPY_DEST,
                                  gpu::d3d12::D3D12Presenter::kGuestOutputInternalState);
            return false;
          } else {
            REX_ASSERT(apply_gamma_dest_initial_state ==
                       D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            PushTransitionBarrier(apply_gamma_dest, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                  apply_gamma_dest_initial_state);
            PushTransitionBarrier(guest_output_resource,
                                  gpu::d3d12::D3D12Presenter::kGuestOutputInternalState,
                                  D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            // guest_output_resource must return to kGuestOutputInternalState on failure.
            deferred_command_list_.D3DSetComputeRootSignature(fxaa_root_signature_.Get());
            FXAAConstants fxaa_constants;
            fxaa_constants.size[0] = guest_output_width;
            fxaa_constants.size[1] = guest_output_height;
            fxaa_constants.size_inv[0] = 1.0f / static_cast<f32>(fxaa_constants.size[0]);
            fxaa_constants.size_inv[1] = 1.0f / static_cast<f32>(fxaa_constants.size[1]);
            deferred_command_list_.D3DSetComputeRoot32BitConstants(
                static_cast<UINT>(FXAARootParameter::kConstants),
                sizeof(fxaa_constants) / sizeof(u32), &fxaa_constants, 0);
            D3D12_UNORDERED_ACCESS_VIEW_DESC fxaa_dest_uav_desc;
            fxaa_dest_uav_desc.Format = gpu::d3d12::D3D12Presenter::kGuestOutputFormat;
            fxaa_dest_uav_desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            fxaa_dest_uav_desc.Texture2D.MipSlice = 0;
            fxaa_dest_uav_desc.Texture2D.PlaneSlice = 0;
            device->CreateUnorderedAccessView(guest_output_resource, nullptr, &fxaa_dest_uav_desc,
                                              fxaa_descriptors[0].first);
            deferred_command_list_.D3DSetComputeRootDescriptorTable(
                static_cast<UINT>(FXAARootParameter::kDestination), fxaa_descriptors[0].second);
            D3D12_SHADER_RESOURCE_VIEW_DESC fxaa_source_srv_desc;
            fxaa_source_srv_desc.Format = kFXAASourceTextureFormat;
            fxaa_source_srv_desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            fxaa_source_srv_desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            fxaa_source_srv_desc.Texture2D.MostDetailedMip = 0;
            fxaa_source_srv_desc.Texture2D.MipLevels = 1;
            fxaa_source_srv_desc.Texture2D.PlaneSlice = 0;
            fxaa_source_srv_desc.Texture2D.ResourceMinLODClamp = 0.0f;
            device->CreateShaderResourceView(fxaa_source_texture_.Get(), &fxaa_source_srv_desc,
                                             fxaa_descriptors[1].first);
            deferred_command_list_.D3DSetComputeRootDescriptorTable(
                static_cast<UINT>(FXAARootParameter::kSource), fxaa_descriptors[1].second);
            SetExternalPipeline(swap_post_effect == SwapPostEffect::kFXAAExtreme
                                    ? fxaa_extreme_pipeline_.Get()
                                    : fxaa_pipeline_.Get());
            SubmitBarriers();
            deferred_command_list_.D3DDispatch(group_count_x, group_count_y, 1);
            PushTransitionBarrier(guest_output_resource, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                  gpu::d3d12::D3D12Presenter::kGuestOutputInternalState);
          }
        } else {
          REX_ASSERT(apply_gamma_dest_initial_state ==
                     gpu::d3d12::D3D12Presenter::kGuestOutputInternalState);
          PushTransitionBarrier(apply_gamma_dest, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                apply_gamma_dest_initial_state);
        }

        // Submit all commands before returning the image, as the presenter submits its own after.
        SubmitBarriers();
        EndSubmission(true);
        return true;
      });

  // End the frame even without presenting, to prevent leaking per frame resources.
  EndSubmission(true);
}

void D3D12CommandProcessor::OnPrimaryBufferEnd() {
  if (GetD3D12Settings().submit_on_primary_buffer_end.Get() && submission_open_ &&
      CanEndSubmissionImmediately()) {
    EndSubmission(false);
  }
}

Shader* D3D12CommandProcessor::LoadShader(xenos::ShaderType shader_type,
                                          [[maybe_unused]] u32 guest_address,
                                          const u32* host_address, u32 dword_count) {
  return pipeline_cache_->LoadShader(shader_type, host_address, dword_count);
}

bool D3D12CommandProcessor::IssueDraw([[maybe_unused]] xenos::PrimitiveType primitive_type,
                                      [[maybe_unused]] u32 index_count,
                                      [[maybe_unused]] IndexBuffer* index_buffer_info,
                                      [[maybe_unused]] bool major_mode_explicit) {
#if REXGPU_FINE_GRAINED_DRAW_SCOPES
  REX_PROFILE_SCOPE("gpu");
#endif  // REXGPU_FINE_GRAINED_DRAW_SCOPES

  const xenos::RegisterFile& regs = *register_file_;

  xenos::EDRAMMode edram_mode = regs.Get<xenos::reg::RB_MODECONTROL>().edram_mode;
  if (edram_mode == xenos::EDRAMMode::kCopy) {
    return IssueCopy();
  }
  if (render_target_cache_) {
    render_target_cache_->NoteDrawForResolveTrace();
  }

  bool surface_pitch_is_zero = regs.Get<xenos::reg::RB_SURFACE_INFO>().surface_pitch == 0;

  auto vertex_shader = static_cast<D3D12Shader*>(GetActiveVertexShader());
  if (!vertex_shader) {
    return false;
  }
  pipeline_cache_->AnalyzeShaderUCode(*vertex_shader);
  bool memexport_used_vertex = vertex_shader->GetMemExportEMWritten() != 0;

  bool primitive_polygonal = draw_state::IsPrimitivePolygonal(regs);
  bool is_rasterization_done =
      draw_state::IsRasterizationPotentiallyDone(regs, primitive_polygonal);
  if (surface_pitch_is_zero && is_rasterization_done) {
    return true;
  }
  D3D12Shader* pixel_shader = nullptr;
  if (is_rasterization_done) {
    // The pixel shader is only used in kColorDepth mode, see xenos::EDRAMMode.
    if (edram_mode == xenos::EDRAMMode::kColorDepth) {
      pixel_shader = static_cast<D3D12Shader*>(GetActivePixelShader());
      if (pixel_shader) {
        pipeline_cache_->AnalyzeShaderUCode(*pixel_shader);
        if (!draw_state::IsPixelShaderNeededWithRasterization(*pixel_shader, regs)) {
          pixel_shader = nullptr;
        }
      }
    }
  } else {
    // The pipeline cache requires the pixel shader to be disabled in this case.
    if (!memexport_used_vertex) {
      return true;
    }
  }
  bool memexport_used_pixel = pixel_shader && (pixel_shader->GetMemExportEMWritten() != 0);
  if (is_rasterization_done &&
      !draw_state::IsRasterizationDone(regs, primitive_polygonal, memexport_used_pixel)) {
    is_rasterization_done = false;
    pixel_shader = nullptr;
    memexport_used_pixel = false;
    if (!memexport_used_vertex) {
      return true;
    }
  }
  bool memexport_used = memexport_used_vertex || memexport_used_pixel;

  if (render_target_cache_ && GetXenosSettings().log_resolves.Get() &&
      GetXenosSettings().log_resolve_draws.Get()) {
    std::string line = std::format(
        "draw VS {:016X} PS {:016X} z {} blend0 {:08X}", vertex_shader->GetUcodeDataHash(),
        pixel_shader ? pixel_shader->GetUcodeDataHash() : 0,
        static_cast<u32>(draw_state::GetNormalizedDepthControl(regs).z_enable),
        regs.Get<xenos::reg::RB_BLENDCONTROL>(xenos::Register::RB_BLENDCONTROL0).value);
    if (pixel_shader) {
      u32 seen = 0;
      for (const Shader::TextureBinding& binding : pixel_shader->GetTextureBindings()) {
        if (seen & (1u << binding.fetch_constant)) {
          continue;
        }
        seen |= 1u << binding.fetch_constant;
        const xenos::TextureFetch fetch = regs.GetTextureFetch(binding.fetch_constant);
        const u32 format = static_cast<u32>(fetch.format);
        const u32 width = fetch.size_2d.width + 1;
        const u32 height = fetch.size_2d.height + 1;
        const u32 mag = static_cast<u32>(fetch.mag_filter);
        line += std::format(" | t{} fmt {} {}x{} @{:08X} mag {}", binding.fetch_constant, format,
                            width, height, static_cast<u32>(fetch.base_address) << 12, mag);
      }
    }
    if (GetXenosSettings().log_draw_constants.Get()) {
      const Shader::ConstantRegisterMap& map = vertex_shader->GetConstantRegisterMap();
      line += " | c";
      for (u32 i = 0; i < 256; ++i) {
        if (!(map.float_bitmap[i >> 6] & (u64{1} << (i & 63)))) {
          continue;
        }
        const u32 reg = std::to_underlying(xenos::Register::SHADER_CONSTANT_000_X) + (i << 2);
        line += std::format(" {}:{:g},{:g},{:g},{:g}", i, regs.Get<f32>(reg),
                            regs.Get<f32>(reg + 1), regs.Get<f32>(reg + 2), regs.Get<f32>(reg + 3));
      }
    }
    render_target_cache_->TraceDraw(line, pixel_shader ? pixel_shader->GetUcodeDataHash() : 0);
  }

  if (!BeginSubmission(true)) {
    return false;
  }

  PrimitiveProcessor::ProcessingResult primitive_processing_result;
  if (!primitive_processor_->Process(primitive_processing_result)) {
    return false;
  }
  if (!primitive_processing_result.host_draw_vertex_count) {
    return true;
  }

  xenos::reg::RB_DEPTHCONTROL normalized_depth_control =
      draw_state::GetNormalizedDepthControl(regs);

  u32 ps_param_gen_pos = UINT32_MAX;
  u32 interpolator_mask = pixel_shader
                              ? (vertex_shader->GetWritesInterpolators() &
                                 pixel_shader->GetInterpolatorInputMask(
                                     regs.Get<xenos::reg::SQ_PROGRAM_CNTL>(),
                                     regs.Get<xenos::reg::SQ_CONTEXT_MISC>(), ps_param_gen_pos))
                              : 0;
  DXBCShaderTranslator::Modification vertex_shader_modification =
      pipeline_cache_->GetCurrentVertexShaderModification(
          *vertex_shader, primitive_processing_result.host_vertex_shader_type, interpolator_mask);
  DXBCShaderTranslator::Modification pixel_shader_modification =
      pixel_shader
          ? pipeline_cache_->GetCurrentPixelShaderModification(
                *pixel_shader, interpolator_mask, ps_param_gen_pos, normalized_depth_control)
          : DXBCShaderTranslator::Modification(0);

  u32 normalized_color_mask =
      pixel_shader ? draw_state::GetNormalizedColorMask(regs, pixel_shader->GetWritesColorTargets())
                   : 0;
  if (pass_timing_enabled_) {
    const auto surface_info = regs.Get<xenos::reg::RB_SURFACE_INFO>();
    const auto depth_info = regs.Get<xenos::reg::RB_DEPTH_INFO>();
    const auto color_info = regs.Get<xenos::reg::RB_COLOR_INFO>(
        xenos::reg::RB_COLOR_INFO::kRTRegisterIndices[0]);
    const bool depth_used =
        normalized_depth_control.z_enable || normalized_depth_control.stencil_enable;
    const u64 key = u64{surface_info.value & 0x3FFFF} |
                    (u64{color_info.value & 0xFFFFF} << 18) |
                    (u64{normalized_color_mask & 0xF} << 38) |
                    (u64{depth_used ? (depth_info.value & 0x1FFFF) : 0x1FFFF} << 42);
    if (key != pass_timing_key_) {
      pass_timing_key_ = key;
      char label[160];
      std::snprintf(label, sizeof(label), "draw pitch %u msaa %u rt-mask %X c0 fmt %u @%u%s",
                    surface_info.surface_pitch, static_cast<u32>(surface_info.msaa_samples),
                    normalized_color_mask & 0xF, static_cast<u32>(color_info.color_format),
                    color_info.color_base, depth_used ? " +depth" : "");
      PassTimingBoundary(label);
    }
  }
  if (!render_target_cache_->Update(is_rasterization_done, normalized_depth_control,
                                    normalized_color_mask, *vertex_shader)) {
    return false;
  }
  NoteDlssDraw(*vertex_shader);
  NoteDlssMotionDraw(*vertex_shader, pixel_shader, primitive_processing_result, memexport_used,
                     normalized_depth_control, vertex_shader_modification,
                     pixel_shader_modification);

  // Translation precedes the pipeline, which needs the used textures and render target formats.
  D3D12Shader::D3D12Translation* vertex_shader_translation =
      static_cast<D3D12Shader::D3D12Translation*>(
          vertex_shader->GetOrCreateTranslation(vertex_shader_modification.value));
  D3D12Shader::D3D12Translation* pixel_shader_translation =
      pixel_shader ? static_cast<D3D12Shader::D3D12Translation*>(
                         pixel_shader->GetOrCreateTranslation(pixel_shader_modification.value))
                   : nullptr;
  u32 bound_depth_and_color_render_target_bits;
  u32 bound_depth_and_color_render_target_formats[1 + xenos::kMaxColorRenderTargets];
  bool host_render_targets_used =
      render_target_cache_->GetPath() == RenderTargetCache::Path::kHostRenderTargets;
  if (host_render_targets_used) {
    bound_depth_and_color_render_target_bits =
        render_target_cache_->GetLastUpdateBoundRenderTargets(
            bound_depth_and_color_render_target_formats);
  } else {
    bound_depth_and_color_render_target_bits = 0;
  }
  void* pipeline_handle;
  ID3D12RootSignature* root_signature;
  if (!pipeline_cache_->ConfigurePipeline(
          vertex_shader_translation, pixel_shader_translation, primitive_processing_result,
          normalized_depth_control, normalized_color_mask, bound_depth_and_color_render_target_bits,
          bound_depth_and_color_render_target_formats, &pipeline_handle, &root_signature)) {
    return false;
  }
  if (GetXenosSettings().async_shader_compilation.Get() &&
      pipeline_cache_->GetD3D12PipelineByHandle(pipeline_handle) == nullptr) {
    return true;
  }

  // Updating textures may bind pipelines.
  u32 used_texture_mask =
      vertex_shader->GetUsedTextureMaskAfterTranslation() |
      (pixel_shader != nullptr ? pixel_shader->GetUsedTextureMaskAfterTranslation() : 0);
  texture_cache_->RequestTextures(used_texture_mask);

  // Bind the pipeline after everything that may bind other pipelines.
  if (current_guest_pipeline_ != pipeline_handle) {
    deferred_command_list_.SetPipelineStateHandle(pipeline_handle);
    current_guest_pipeline_ = pipeline_handle;
    current_external_pipeline_ = nullptr;
  }

  u32 draw_resolution_scale_x = texture_cache_->GetDrawResolutionScaleX();
  u32 draw_resolution_scale_y = texture_cache_->GetDrawResolutionScaleY();

  bool convert_z_to_float24 =
      host_render_targets_used && render_target_cache_->IsDepthFloat24ConvertedInPixelShader();
  bool ps_writes_depth = pixel_shader && pixel_shader->IsDepthWritten();

  ViewportCacheKey viewport_key;
  viewport_key.pa_cl_clip_cntl = regs[std::to_underlying(xenos::Register::PA_CL_CLIP_CNTL)];
  viewport_key.pa_cl_vte_cntl = regs[std::to_underlying(xenos::Register::PA_CL_VTE_CNTL)];
  viewport_key.pa_su_sc_mode_cntl = regs[std::to_underlying(xenos::Register::PA_SU_SC_MODE_CNTL)];
  viewport_key.pa_su_vtx_cntl = regs[std::to_underlying(xenos::Register::PA_SU_VTX_CNTL)];
  viewport_key.pa_sc_window_offset = regs[std::to_underlying(xenos::Register::PA_SC_WINDOW_OFFSET)];
  viewport_key.normalized_depth_control = normalized_depth_control.value;
  std::memcpy(viewport_key.vport_regs,
              &regs[std::to_underlying(xenos::Register::PA_CL_VPORT_XSCALE)],
              sizeof(viewport_key.vport_regs));
  viewport_key.flags = (static_cast<u32>(convert_z_to_float24) << 0) |
                       (static_cast<u32>(host_render_targets_used) << 1) |
                       (static_cast<u32>(ps_writes_depth) << 2);

  draw_state::HostViewport viewport_info;
  if (viewport_cache_valid_ && viewport_key == previous_viewport_key_) {
    viewport_info = previous_host_viewport_;
  } else {
    draw_state::GetHostViewport(
        GetXenosSettings(), regs, draw_resolution_scale_x, draw_resolution_scale_y, true,
        D3D12_VIEWPORT_BOUNDS_MAX, D3D12_VIEWPORT_BOUNDS_MAX, false, normalized_depth_control,
        convert_z_to_float24, host_render_targets_used, ps_writes_depth, viewport_info);
    previous_viewport_key_ = viewport_key;
    previous_host_viewport_ = viewport_info;
    viewport_cache_valid_ = true;
  }

  draw_state::Scissor scissor;
  draw_state::GetScissor(regs, scissor);
  if (dlss_motion_draw_) {
    dlss_motion_viewport_[0] = viewport_info.xy_extent[0];
    dlss_motion_viewport_[1] = viewport_info.xy_extent[1];
  }
  scissor.offset[0] *= draw_resolution_scale_x;
  scissor.offset[1] *= draw_resolution_scale_y;
  scissor.extent[0] *= draw_resolution_scale_x;
  scissor.extent[1] *= draw_resolution_scale_y;
  if (dlss_shrink_draw_ && dlss_tiled_shrink_ && !dlss_tile_shrink_.empty()) {
    // The scissor is squeezed like the geometry (rounded outwards): passes the title splits into
    // strips by scissor keep their strips.
    const f32 offset = DlssTileShrinkOffset();
    const f32 left = dlss_tile_ratio_[0] * static_cast<f32>(scissor.offset[0]) + offset;
    const f32 right =
        dlss_tile_ratio_[0] * static_cast<f32>(scissor.offset[0] + scissor.extent[0]) + offset;
    const f32 top = dlss_tile_ratio_[1] * static_cast<f32>(scissor.offset[1]);
    const f32 bottom =
        dlss_tile_ratio_[1] * static_cast<f32>(scissor.offset[1] + scissor.extent[1]);
    scissor.offset[0] = static_cast<u32>(std::max(0.0f, std::floor(left)));
    scissor.offset[1] = static_cast<u32>(std::max(0.0f, std::floor(top)));
    scissor.extent[0] = static_cast<u32>(std::max(0.0f, std::ceil(right))) - scissor.offset[0];
    scissor.extent[1] = static_cast<u32>(std::max(0.0f, std::ceil(bottom))) - scissor.offset[1];
  }

  UpdateFixedFunctionState(viewport_info, scissor, primitive_polygonal, normalized_depth_control);

  UpdateSystemConstantValues(memexport_used, primitive_polygonal,
                             primitive_processing_result.line_loop_closing_index,
                             primitive_processing_result.host_shader_index_endian, viewport_info,
                             used_texture_mask, normalized_depth_control, normalized_color_mask);

  if (!UpdateBindings(vertex_shader, pixel_shader, root_signature, memexport_used)) {
    return false;
  }
  // Must not call anything that can change the descriptor heap from now on.

  const Shader::ConstantRegisterMap& constant_map_vertex = vertex_shader->GetConstantRegisterMap();
  for (u32 i = 0; i < rex::CountOf(constant_map_vertex.vertex_fetch_bitmap); ++i) {
    u32 vfetch_bits_remaining = constant_map_vertex.vertex_fetch_bitmap[i];
    u32 j;
    while (rex::bit_scan_forward(vfetch_bits_remaining, &j)) {
      vfetch_bits_remaining &= ~(static_cast<u32>(1) << j);
      u32 vfetch_index = i * 32 + j;
      u64 vfetch_bit = static_cast<u64>(1) << (vfetch_index & 63);
      if (vertex_buffers_in_sync_[vfetch_index >> 6] & vfetch_bit) {
        continue;
      }
      xenos::VertexFetch vfetch_constant = regs.GetVertexFetch(vfetch_index);
      switch (vfetch_constant.type) {
        case xenos::FetchConstantType::kVertex:
          break;
        case xenos::FetchConstantType::kInvalidVertex:
          if (GetXenosSettings().allow_invalid_fetch_constants.Get()) {
            break;
          }
          REXGPU_WARN(
              "Vertex fetch constant {} ({:08X} {:08X}) has \"invalid\" type! "
              "This is incorrect behavior, but you can try bypassing this by "
              "setting xenos.allow_invalid_fetch_constants=true.",
              vfetch_index, vfetch_constant.dword_0, vfetch_constant.dword_1);
          return false;
        default:
          REXGPU_WARN("Vertex fetch constant {} ({:08X} {:08X}) is completely invalid!",
                      vfetch_index, vfetch_constant.dword_0, vfetch_constant.dword_1);
          return false;
      }
      if (!shared_memory_->RequestRange(vfetch_constant.address << 2, vfetch_constant.size << 2)) {
        REXGPU_FAIL(false,
                    "Failed to request vertex buffer at 0x{:08X} (size {}) in the "
                    "shared memory",
                    vfetch_constant.address << 2, vfetch_constant.size << 2);
      }
      vertex_buffers_in_sync_[vfetch_index >> 6] |= vfetch_bit;
    }
  }

  memexport_ranges_.clear();
  if (memexport_used_vertex) {
    draw_state::AddMemExportRanges(regs, *vertex_shader, memexport_ranges_);
  }
  if (memexport_used_pixel) {
    draw_state::AddMemExportRanges(regs, *pixel_shader, memexport_ranges_);
  }
  for (const draw_state::MemExportRange& memexport_range : memexport_ranges_) {
    if (!shared_memory_->RequestRange(memexport_range.base_address_dwords << 2,
                                      memexport_range.size_bytes)) {
      REXGPU_FAIL(false,
                  "Failed to request memexport stream at 0x{:08X} (size {}) in the "
                  "shared memory",
                  memexport_range.base_address_dwords << 2, memexport_range.size_bytes);
    }
  }
  if (memexport_used && memexport_ranges_.empty()) {
    if (!shared_memory_->RequestRange(0, SharedMemory::kBufferSize)) {
      REXGPU_FAIL(false,
                  "Failed to request full shared memory residency for unresolved "
                  "memexport destinations");
    }
  }

  D3D_PRIMITIVE_TOPOLOGY primitive_topology;
  if (primitive_processing_result.IsTessellated()) {
    switch (primitive_processing_result.host_primitive_type) {
      case xenos::PrimitiveType::kTriangleList:
        primitive_topology = D3D_PRIMITIVE_TOPOLOGY_3_CONTROL_POINT_PATCHLIST;
        break;
      case xenos::PrimitiveType::kQuadList:
        primitive_topology = D3D_PRIMITIVE_TOPOLOGY_4_CONTROL_POINT_PATCHLIST;
        break;
      case xenos::PrimitiveType::kTrianglePatch:
        primitive_topology =
            (regs.Get<xenos::reg::VGT_HOS_CNTL>().tess_mode == xenos::TessellationMode::kAdaptive)
                ? D3D_PRIMITIVE_TOPOLOGY_3_CONTROL_POINT_PATCHLIST
                : D3D_PRIMITIVE_TOPOLOGY_1_CONTROL_POINT_PATCHLIST;
        break;
      case xenos::PrimitiveType::kQuadPatch:
        primitive_topology =
            (regs.Get<xenos::reg::VGT_HOS_CNTL>().tess_mode == xenos::TessellationMode::kAdaptive)
                ? D3D_PRIMITIVE_TOPOLOGY_4_CONTROL_POINT_PATCHLIST
                : D3D_PRIMITIVE_TOPOLOGY_1_CONTROL_POINT_PATCHLIST;
        break;
      default:
        REXGPU_ERROR(
            "Host tessellated primitive type {} returned by the primitive "
            "processor is not supported by the Direct3D 12 command processor",
            static_cast<u32>(primitive_processing_result.host_primitive_type));
        REX_UNHANDLED_CASE(primitive_processing_result.host_primitive_type);
        return false;
    }
  } else {
    switch (primitive_processing_result.host_primitive_type) {
      case xenos::PrimitiveType::kPointList:
        primitive_topology = D3D_PRIMITIVE_TOPOLOGY_POINTLIST;
        break;
      case xenos::PrimitiveType::kLineList:
        primitive_topology = D3D_PRIMITIVE_TOPOLOGY_LINELIST;
        break;
      case xenos::PrimitiveType::kLineStrip:
        primitive_topology = D3D_PRIMITIVE_TOPOLOGY_LINESTRIP;
        break;
      case xenos::PrimitiveType::kTriangleList:
      case xenos::PrimitiveType::kRectangleList:
        primitive_topology = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
        break;
      case xenos::PrimitiveType::kTriangleStrip:
        primitive_topology = D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP;
        break;
      case xenos::PrimitiveType::kQuadList:
        primitive_topology = D3D_PRIMITIVE_TOPOLOGY_LINELIST_ADJ;
        break;
      default:
        REXGPU_ERROR(
            "Host primitive type {} returned by the primitive processor is not "
            "supported by the Direct3D 12 command processor",
            static_cast<u32>(primitive_processing_result.host_primitive_type));
        REX_UNHANDLED_CASE(primitive_processing_result.host_primitive_type);
        return false;
    }
  }
  SetPrimitiveTopology(primitive_topology);
  // Must not call anything that may change the primitive topology from now on.

  if (primitive_processing_result.index_buffer_type ==
      PrimitiveProcessor::ProcessedIndexBufferType::kNone) {
    if (memexport_used) {
      shared_memory_->UseForWriting();
    } else {
      shared_memory_->UseForReading();
    }
    SubmitBarriers();
    REX_PERF_INC("draw_calls");
    REX_PERF_ADD("vertices_processed", primitive_processing_result.host_draw_vertex_count);
    deferred_command_list_.D3DDrawInstanced(primitive_processing_result.host_draw_vertex_count, 1,
                                            0, 0);
  } else {
    D3D12_INDEX_BUFFER_VIEW index_buffer_view;
    index_buffer_view.SizeInBytes = primitive_processing_result.host_draw_vertex_count;
    if (primitive_processing_result.host_index_format == xenos::IndexFormat::kInt16) {
      index_buffer_view.SizeInBytes *= sizeof(u16);
      index_buffer_view.Format = DXGI_FORMAT_R16_UINT;
    } else {
      index_buffer_view.SizeInBytes *= sizeof(u32);
      index_buffer_view.Format = DXGI_FORMAT_R32_UINT;
    }
    ID3D12Resource* scratch_index_buffer = nullptr;
    switch (primitive_processing_result.index_buffer_type) {
      case PrimitiveProcessor::ProcessedIndexBufferType::kGuestDMA: {
        if (memexport_used) {
          // Shared memory in the UAV state cannot be an index buffer, so copy the indices.
          scratch_index_buffer = RequestScratchGPUBuffer(index_buffer_view.SizeInBytes,
                                                         D3D12_RESOURCE_STATE_COPY_DEST);
          if (scratch_index_buffer == nullptr) {
            return false;
          }
          shared_memory_->UseAsCopySource();
          SubmitBarriers();
          deferred_command_list_.D3DCopyBufferRegion(
              scratch_index_buffer, 0, shared_memory_->GetBuffer(),
              primitive_processing_result.guest_index_base, index_buffer_view.SizeInBytes);
          PushTransitionBarrier(scratch_index_buffer, D3D12_RESOURCE_STATE_COPY_DEST,
                                D3D12_RESOURCE_STATE_INDEX_BUFFER);
          index_buffer_view.BufferLocation = scratch_index_buffer->GetGPUVirtualAddress();
        } else {
          index_buffer_view.BufferLocation =
              shared_memory_->GetGPUAddress() + primitive_processing_result.guest_index_base;
        }
      } break;
      case PrimitiveProcessor::ProcessedIndexBufferType::kHostConverted:
        index_buffer_view.BufferLocation = primitive_processor_->GetConvertedIndexBufferGPUAddress(
            primitive_processing_result.host_index_buffer_handle);
        break;
      case PrimitiveProcessor::ProcessedIndexBufferType::kHostBuiltinForAuto:
      case PrimitiveProcessor::ProcessedIndexBufferType::kHostBuiltinForDMA:
        index_buffer_view.BufferLocation = primitive_processor_->GetBuiltinIndexBufferGPUAddress(
            primitive_processing_result.host_index_buffer_handle);
        break;
      default:
        REX_UNHANDLED_CASE(primitive_processing_result.index_buffer_type);
        return false;
    }
    deferred_command_list_.D3DIASetIndexBuffer(&index_buffer_view);
    if (memexport_used) {
      shared_memory_->UseForWriting();
    } else {
      shared_memory_->UseForReading();
    }
    SubmitBarriers();
    REX_PERF_INC("draw_calls");
    REX_PERF_ADD("vertices_processed", primitive_processing_result.host_draw_vertex_count);
    deferred_command_list_.D3DDrawIndexedInstanced(
        primitive_processing_result.host_draw_vertex_count, 1, 0, 0, 0);
    if (scratch_index_buffer != nullptr) {
      ReleaseScratchGPUBuffer(scratch_index_buffer, D3D12_RESOURCE_STATE_INDEX_BUFFER);
    }
  }

  if (memexport_used) {
    shared_memory_->MarkUAVWritesCommitNeeded();
    if (!memexport_ranges_.empty()) {
      for (const draw_state::MemExportRange& memexport_range : memexport_ranges_) {
        shared_memory_->RangeWrittenByGPU(memexport_range.base_address_dwords << 2,
                                          memexport_range.size_bytes);
      }
    } else {
      // Stream constants can be invalid or dynamic, so destinations may be unknown.
      shared_memory_->RangeWrittenByGPU(0, SharedMemory::kBufferSize);
    }
    if (IsReadbackMemexportEnabled() && !memexport_ranges_.empty()) {
      u32 memexport_total_size = 0;
      for (const draw_state::MemExportRange& memexport_range : memexport_ranges_) {
        memexport_total_size += memexport_range.size_bytes;
      }
      if (memexport_total_size != 0) {
        if (GetXenosSettings().readback_memexport_fast.Get()) {
          IssueDrawMemexportReadbackFastPath(memexport_total_size);
        } else {
          IssueDrawMemexportReadbackFullPath(memexport_total_size);
        }
      }
    }
  }

  return true;
}

bool D3D12CommandProcessor::IssueDrawMemexportReadbackFullPath(u32 total_size) {
  if (!total_size || memexport_ranges_.empty()) {
    return true;
  }

  ID3D12Resource* readback_buffer = RequestReadbackBuffer(total_size);
  if (!readback_buffer) {
    return true;
  }

  shared_memory_->UseAsCopySource();
  SubmitBarriers();
  ID3D12Resource* shared_memory_buffer = shared_memory_->GetBuffer();
  u32 readback_buffer_offset = 0;
  for (const draw_state::MemExportRange& memexport_range : memexport_ranges_) {
    deferred_command_list_.D3DCopyBufferRegion(
        readback_buffer, readback_buffer_offset, shared_memory_buffer,
        memexport_range.base_address_dwords << 2, memexport_range.size_bytes);
    readback_buffer_offset += memexport_range.size_bytes;
  }

  if (!AwaitAllQueueOperationsCompletion()) {
    return true;
  }

  D3D12_RANGE readback_range = {};
  readback_range.Begin = 0;
  readback_range.End = total_size;
  void* readback_mapping = nullptr;
  if (FAILED(readback_buffer->Map(0, &readback_range, &readback_mapping))) {
    return true;
  }

  const u8* readback_bytes = reinterpret_cast<const u8*>(readback_mapping);
  for (const draw_state::MemExportRange& memexport_range : memexport_ranges_) {
    if (u8* memexport_destination =
            GetPhysicalForWrite(physical_memory_, memexport_range.base_address_dwords << 2,
                                memexport_range.size_bytes)) {
      std::memcpy(memexport_destination, readback_bytes, memexport_range.size_bytes);
    }
    readback_bytes += memexport_range.size_bytes;
  }

  D3D12_RANGE readback_write_range = {};
  readback_buffer->Unmap(0, &readback_write_range);
  return true;
}

bool D3D12CommandProcessor::IssueDrawMemexportReadbackFastPath(u32 total_size) {
  if (!total_size || memexport_ranges_.empty()) {
    return true;
  }

  const u64 readback_key =
      BuildMemexportReadbackKey(memexport_ranges_.front().base_address_dwords, total_size);
  ReadbackBuffer& readback = memexport_readback_buffers_[readback_key];
  readback.last_used_frame = frame_current_;

  auto prepare_readback_slot = [&](u32 index, u32 size) -> bool {
    if (readback.buffers[index] && readback.mapped_data[index] && size <= readback.sizes[index]) {
      return true;
    }

    const gpu::d3d12::D3D12Provider& provider = GetD3D12Provider();
    ID3D12Device* device = provider.GetDevice();
    D3D12_RESOURCE_DESC buffer_desc;
    gpu::d3d12::objects::FillBufferResourceDesc(buffer_desc, size, D3D12_RESOURCE_FLAG_NONE);
    ID3D12Resource* buffer = nullptr;
    if (FAILED(device->CreateCommittedResource(
            &gpu::d3d12::objects::kHeapPropertiesReadback, provider.GetHeapFlagCreateNotZeroed(),
            &buffer_desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&buffer)))) {
      return false;
    }

    D3D12_RANGE read_range = {0, size};
    void* mapped_data = nullptr;
    if (FAILED(buffer->Map(0, &read_range, &mapped_data))) {
      buffer->Release();
      return false;
    }

    if (readback.buffers[index]) {
      if (!AwaitAllQueueOperationsCompletion()) {
        buffer->Unmap(0, nullptr);
        buffer->Release();
        return false;
      }
      if (readback.mapped_data[index]) {
        readback.buffers[index]->Unmap(0, nullptr);
      }
      readback.buffers[index]->Release();
    }

    readback.buffers[index] = buffer;
    readback.mapped_data[index] = mapped_data;
    readback.sizes[index] = size;
    readback.submission_written[index] = 0;
    readback.written_size[index] = 0;
    return true;
  };

  const u32 write_index = readback.current_index;
  const u32 read_index = 1 - write_index;
  const u32 readback_size = AlignReadbackBufferSize(total_size);
  if (!prepare_readback_slot(write_index, readback_size)) {
    return IssueDrawMemexportReadbackFullPath(total_size);
  }

  shared_memory_->UseAsCopySource();
  SubmitBarriers();
  ID3D12Resource* shared_memory_buffer = shared_memory_->GetBuffer();
  u32 readback_offset = 0;
  for (const draw_state::MemExportRange& memexport_range : memexport_ranges_) {
    deferred_command_list_.D3DCopyBufferRegion(
        readback.buffers[write_index], readback_offset, shared_memory_buffer,
        memexport_range.base_address_dwords << 2, memexport_range.size_bytes);
    readback_offset += memexport_range.size_bytes;
  }
  readback.submission_written[write_index] = submission_current_;
  readback.written_size[write_index] = total_size;

  CheckSubmissionFence(0);
  bool previous_slot_ready = readback.buffers[read_index] && readback.mapped_data[read_index] &&
                             total_size <= readback.sizes[read_index] &&
                             total_size <= readback.written_size[read_index] &&
                             readback.submission_written[read_index] &&
                             readback.submission_written[read_index] <= submission_completed_;
  if (!previous_slot_ready) {
    IssueDrawMemexportReadbackFullPath(total_size);
    readback.current_index = read_index;
    return true;
  }

  const u8* readback_bytes = static_cast<const u8*>(readback.mapped_data[read_index]);
  for (const draw_state::MemExportRange& memexport_range : memexport_ranges_) {
    if (u8* memexport_destination =
            GetPhysicalForWrite(physical_memory_, memexport_range.base_address_dwords << 2,
                                memexport_range.size_bytes)) {
      std::memcpy(memexport_destination, readback_bytes, memexport_range.size_bytes);
    }
    readback_bytes += memexport_range.size_bytes;
  }
  readback.current_index = read_index;
  return true;
}

void D3D12CommandProcessor::InvalidateCommandListBindings() {
  ff_viewport_update_needed_ = true;
  ff_scissor_update_needed_ = true;
  ff_blend_factor_update_needed_ = true;
  ff_stencil_ref_update_needed_ = true;
  viewport_cache_valid_ = false;
  current_guest_pipeline_ = nullptr;
  current_external_pipeline_ = nullptr;
  current_graphics_root_signature_ = nullptr;
  current_graphics_root_up_to_date_ = 0;
  if (bindless_resources_used_) {
    deferred_command_list_.SetDescriptorHeaps(view_bindless_heap_, sampler_bindless_heap_current_);
  } else {
    view_bindful_heap_current_ = nullptr;
    sampler_bindful_heap_current_ = nullptr;
  }
  primitive_topology_ = D3D_PRIMITIVE_TOPOLOGY_UNDEFINED;
  render_target_cache_->InvalidateCommandListRenderTargets();
}

void D3D12CommandProcessor::PassTimingBoundary(const char* label) {
  // Keep a query for the final stamp of the submission.
  if (!submission_open_ || pass_timing_next_query_ + 2 >= kPassTimingQueryCount) {
    return;
  }
  auto [it, inserted] = pass_timing_label_index_.try_emplace(
      label, static_cast<u32>(pass_timing_label_names_.size()));
  if (inserted) {
    pass_timing_label_names_.emplace_back(label);
    pass_timing_totals_.emplace_back(0.0, 0);
  }
  deferred_command_list_.D3DEndQuery(pass_timing_query_heap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP,
                                     pass_timing_next_query_++);
  pass_timing_labels_.push_back(it->second);
  pass_timing_frame_sequence_.push_back(it->second);
}

void D3D12CommandProcessor::PassTimingEndSubmission() {
  pass_timing_key_ = UINT64_MAX;
  if (pass_timing_labels_.empty()) {
    return;
  }
  const u32 first = pass_timing_submission_first_query_;
  deferred_command_list_.D3DEndQuery(pass_timing_query_heap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP,
                                     pass_timing_next_query_++);
  const u32 count = pass_timing_next_query_ - first;
  deferred_command_list_.D3DResolveQueryData(pass_timing_query_heap_.Get(),
                                             D3D12_QUERY_TYPE_TIMESTAMP, first, count,
                                             pass_timing_readback_.Get(), sizeof(u64) * first);
  pass_timing_pending_.push_back({submission_current_, first, std::move(pass_timing_labels_)});
  pass_timing_labels_.clear();
  // Wrap while plenty of the ring is left for the submissions the GPU may still be reading.
  if (pass_timing_next_query_ > kPassTimingQueryCount / 2) {
    pass_timing_next_query_ = 0;
  }
  pass_timing_submission_first_query_ = pass_timing_next_query_;
}

void D3D12CommandProcessor::PassTimingCollect() {
  const u64 completed = submission_fence_->GetCompletedValue();
  while (!pass_timing_pending_.empty() && pass_timing_pending_.front().submission <= completed) {
    const PassTimingSubmission& done = pass_timing_pending_.front();
    const size_t count = done.labels.size() + 1;
    const D3D12_RANGE range{sizeof(u64) * done.first_query,
                            sizeof(u64) * (done.first_query + count)};
    u64* stamps = nullptr;
    if (SUCCEEDED(pass_timing_readback_->Map(0, &range, reinterpret_cast<void**>(&stamps)))) {
      const u64* first = stamps + done.first_query;
      for (size_t i = 0; i < done.labels.size(); ++i) {
        if (first[i + 1] >= first[i]) {
          auto& total = pass_timing_totals_[done.labels[i]];
          total.first += static_cast<f64>(first[i + 1] - first[i]) * 1000.0 /
                         static_cast<f64>(pass_timing_frequency_);
          ++total.second;
        }
      }
      const D3D12_RANGE written{0, 0};
      pass_timing_readback_->Unmap(0, &written);
    }
    pass_timing_pending_.pop_front();
  }
  const u64 now_ms = static_cast<u64>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                          std::chrono::steady_clock::now().time_since_epoch())
                                          .count());
  if (pass_timing_window_start_ms_ == 0) {
    pass_timing_window_start_ms_ = now_ms;
    pass_timing_frames_ = 0;
    return;
  }
  if (now_ms - pass_timing_window_start_ms_ < 2000 || pass_timing_frames_ == 0) {
    return;
  }
  std::vector<u32> order(pass_timing_totals_.size());
  f64 sum = 0.0;
  for (u32 i = 0; i < order.size(); ++i) {
    order[i] = i;
    sum += pass_timing_totals_[i].first;
  }
  std::sort(order.begin(), order.end(), [this](u32 a, u32 b) {
    return pass_timing_totals_[a].first > pass_timing_totals_[b].first;
  });
  const f64 frames = static_cast<f64>(pass_timing_frames_);
  REXGPU_INFO("pass_timing: {:.0f} frames, measured GPU time {:.2f} ms/frame", frames,
              sum / frames);
  for (size_t i = 0; i < order.size() && i < 12; ++i) {
    const auto& total = pass_timing_totals_[order[i]];
    if (total.first <= 0.0) {
      break;
    }
    REXGPU_INFO("pass_timing:  {:6.2f} ms/frame {:5.1f} passes/frame  {}", total.first / frames,
                static_cast<f64>(total.second) / frames, pass_timing_label_names_[order[i]]);
  }
  for (auto& total : pass_timing_totals_) {
    total = {0.0, 0};
  }
  pass_timing_frames_ = 0;
  pass_timing_window_start_ms_ = now_ms;
}

bool D3D12CommandProcessor::IssueCopy() {
#if REXGPU_FINE_GRAINED_DRAW_SCOPES
  REX_PROFILE_SCOPE("gpu");
#endif  // REXGPU_FINE_GRAINED_DRAW_SCOPES
  if (!BeginSubmission(true)) {
    return false;
  }
  if (pass_timing_enabled_) {
    const xenos::RegisterFile& regs = *register_file_;
    const auto copy_control = regs.Get<xenos::reg::RB_COPY_CONTROL>();
    const auto dest_info = regs.Get<xenos::reg::RB_COPY_DEST_INFO>();
    const auto dest_pitch = regs.Get<xenos::reg::RB_COPY_DEST_PITCH>();
    const u32 dest_base = regs[std::to_underlying(xenos::Register::RB_COPY_DEST_BASE)];
    char label[160];
    if (copy_control.copy_src_select >= 4) {
      std::snprintf(label, sizeof(label), "resolve depth -> %08X %ux%u fmt %u", dest_base,
                    dest_pitch.copy_dest_pitch, dest_pitch.copy_dest_height,
                    static_cast<u32>(dest_info.copy_dest_format));
    } else {
      std::snprintf(label, sizeof(label), "resolve color%u -> %08X %ux%u fmt %u",
                    copy_control.copy_src_select, dest_base, dest_pitch.copy_dest_pitch,
                    dest_pitch.copy_dest_height, static_cast<u32>(dest_info.copy_dest_format));
    }
    PassTimingBoundary(label);
    pass_timing_key_ = UINT64_MAX;  // the next draw opens a new pass
  }
  ReadbackResolveMode readback_mode =
      GetReadbackResolveMode(GetD3D12Settings().readback_resolve.Get());
  if (readback_mode == ReadbackResolveMode::kDisabled) {
    u32 written_address, written_length;
    return render_target_cache_->Resolve(physical_memory_, *shared_memory_, *texture_cache_,
                                         written_address, written_length);
  }
  return IssueCopyReadbackResolvePath();
}

bool D3D12CommandProcessor::IssueCopyReadbackResolvePath() {
  u32 written_address, written_length;
  if (!render_target_cache_->Resolve(physical_memory_, *shared_memory_, *texture_cache_,
                                     written_address, written_length)) {
    return false;
  }

  if (!written_length) {
    return true;
  }

  if (!GetPhysicalForWrite(physical_memory_, written_address, written_length)) {
    return true;
  }

  bool is_scaled = texture_cache_->IsDrawResolutionScaled();
  u64 resolve_key = BuildReadbackResolveKey(written_address, written_length);
  ReadbackBuffer& rb = readback_buffers_[resolve_key];
  rb.last_used_frame = frame_current_;

  u32 write_index = rb.current_index;
  u32 size = AlignReadbackBufferSize(written_length);

  if (size > rb.sizes[write_index]) {
    const gpu::d3d12::D3D12Provider& provider = GetD3D12Provider();
    ID3D12Device* device = provider.GetDevice();
    D3D12_RESOURCE_DESC buffer_desc;
    gpu::d3d12::objects::FillBufferResourceDesc(buffer_desc, size, D3D12_RESOURCE_FLAG_NONE);
    ID3D12Resource* buffer = nullptr;
    if (FAILED(device->CreateCommittedResource(
            &gpu::d3d12::objects::kHeapPropertiesReadback, provider.GetHeapFlagCreateNotZeroed(),
            &buffer_desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&buffer)))) {
      REXGPU_FAIL(true, "Failed to create a {} MB readback buffer", size >> 20);
    }
    if (rb.buffers[write_index]) {
      if (rb.mapped_data[write_index]) {
        rb.buffers[write_index]->Unmap(0, nullptr);
        rb.mapped_data[write_index] = nullptr;
      }
      rb.buffers[write_index]->Release();
    }
    rb.buffers[write_index] = buffer;
    rb.sizes[write_index] = size;
    D3D12_RANGE read_range = {0, size};
    if (FAILED(buffer->Map(0, &read_range, &rb.mapped_data[write_index]))) {
      REXGPU_ERROR("Failed to persistently map resolve readback buffer");
      rb.mapped_data[write_index] = nullptr;
    }
  }

  if (!rb.buffers[write_index]) {
    return true;
  }

  if (is_scaled) {
    if (!resolve_downscale_pipeline_ || !resolve_downscale_root_signature_) {
      return true;
    }

    xenos::reg::RB_COPY_DEST_INFO copy_dest_info =
        register_file_->Get<xenos::reg::RB_COPY_DEST_INFO>();
    const xenos::FormatInfo* format_info =
        xenos::FormatInfo::Get(static_cast<u32>(copy_dest_info.copy_dest_format));
    u32 bits_per_pixel = format_info->bits_per_pixel;
    if (bits_per_pixel != 8 && bits_per_pixel != 16 && bits_per_pixel != 32 &&
        bits_per_pixel != 64) {
      return true;
    }

    u32 pixel_size_log2;
    if (!rex::bit_scan_forward(bits_per_pixel >> 3, &pixel_size_log2)) {
      return true;
    }
    u32 tile_size_1x = 32 * 32 * (static_cast<u32>(1) << pixel_size_log2);
    u32 tile_count = written_length / tile_size_1x;
    if (!tile_count) {
      return true;
    }

    u32 scaled_length = static_cast<u32>(texture_cache_->GetCurrentScaledResolveRangeLength());
    u64 scaled_address = texture_cache_->GetCurrentScaledResolveRangeStart();
    if (!scaled_length) {
      return true;
    }

    u32 downscale_buffer_size = AlignReadbackBufferSize(written_length);
    if (downscale_buffer_size > resolve_downscale_buffer_size_) {
      const gpu::d3d12::D3D12Provider& provider = GetD3D12Provider();
      ID3D12Device* device = provider.GetDevice();
      D3D12_RESOURCE_DESC buffer_desc;
      gpu::d3d12::objects::FillBufferResourceDesc(buffer_desc, downscale_buffer_size,
                                                  D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
      ID3D12Resource* buffer = nullptr;
      if (FAILED(device->CreateCommittedResource(
              &gpu::d3d12::objects::kHeapPropertiesDefault, provider.GetHeapFlagCreateNotZeroed(),
              &buffer_desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
              IID_PPV_ARGS(&buffer)))) {
        REXGPU_FAIL(true, "Failed to create a {} MB resolve downscale buffer",
                    downscale_buffer_size >> 20);
      }
      if (resolve_downscale_buffer_) {
        resources_for_deletion_.emplace_back(GetCurrentSubmission(),
                                             resolve_downscale_buffer_.Detach());
      }
      resolve_downscale_buffer_.Attach(buffer);
      resolve_downscale_buffer_size_ = downscale_buffer_size;
    }

    if (!resolve_downscale_buffer_) {
      return true;
    }

    ID3D12Resource* scaled_resolve_buffer = texture_cache_->GetCurrentScaledResolveBufferResource();
    size_t scaled_resolve_buffer_index = texture_cache_->GetCurrentScaledResolveBufferIndex();
    if (!scaled_resolve_buffer) {
      return true;
    }
    u64 scaled_buffer_base = static_cast<u64>(scaled_resolve_buffer_index) << 30;
    if (scaled_address < scaled_buffer_base) {
      return true;
    }
    u64 source_offset = scaled_address - scaled_buffer_base;

    gpu::d3d12::objects::DescriptorCPUGPUHandlePair downscale_descriptors[2];
    if (!RequestOneUseSingleViewDescriptors(2, downscale_descriptors)) {
      return true;
    }

    const gpu::d3d12::D3D12Provider& provider = GetD3D12Provider();
    ID3D12Device* device = provider.GetDevice();
    u32 aligned_scaled_length =
        rex::RoundUpPow2(scaled_length, static_cast<u32>(D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT));
    gpu::d3d12::objects::CreateBufferRawSRV(device, downscale_descriptors[0].first,
                                            scaled_resolve_buffer, aligned_scaled_length,
                                            source_offset);
    u32 aligned_written_length =
        rex::RoundUpPow2(written_length, static_cast<u32>(D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT));
    gpu::d3d12::objects::CreateBufferRawUAV(device, downscale_descriptors[1].first,
                                            resolve_downscale_buffer_.Get(), aligned_written_length,
                                            0);

    PushUAVBarrier(scaled_resolve_buffer);
    texture_cache_->TransitionCurrentScaledResolveRange(
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    SubmitBarriers();

    SetExternalPipeline(resolve_downscale_pipeline_.Get());
    deferred_command_list_.D3DSetComputeRootSignature(resolve_downscale_root_signature_.Get());
    ResolveDownscaleConstants constants;
    constants.scale_x = texture_cache_->GetDrawResolutionScaleX();
    constants.scale_y = texture_cache_->GetDrawResolutionScaleY();
    constants.pixel_size_log2 = pixel_size_log2;
    constants.tile_count = tile_count;
    constants.half_pixel_offset = (GetXenosSettings().readback_resolve_half_pixel_offset.Get() &&
                                   (constants.scale_x > 1 || constants.scale_y > 1))
                                      ? 1u
                                      : 0u;
    deferred_command_list_.D3DSetComputeRoot32BitConstants(
        static_cast<UINT>(ResolveDownscaleRootParameter::kConstants),
        sizeof(constants) / sizeof(u32), &constants, 0);
    deferred_command_list_.D3DSetComputeRootDescriptorTable(
        static_cast<UINT>(ResolveDownscaleRootParameter::kSource), downscale_descriptors[0].second);
    deferred_command_list_.D3DSetComputeRootDescriptorTable(
        static_cast<UINT>(ResolveDownscaleRootParameter::kDestination),
        downscale_descriptors[1].second);
    deferred_command_list_.D3DDispatch(tile_count, 1, 1);

    PushUAVBarrier(resolve_downscale_buffer_.Get());
    PushTransitionBarrier(resolve_downscale_buffer_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                          D3D12_RESOURCE_STATE_COPY_SOURCE);
    SubmitBarriers();
    deferred_command_list_.D3DCopyBufferRegion(rb.buffers[write_index], 0,
                                               resolve_downscale_buffer_.Get(), 0, written_length);
    PushTransitionBarrier(resolve_downscale_buffer_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
                          D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    texture_cache_->TransitionCurrentScaledResolveRange(D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    SubmitBarriers();
  } else {
    shared_memory_->UseAsCopySource();
    SubmitBarriers();
    ID3D12Resource* shared_memory_buffer = shared_memory_->GetBuffer();
    deferred_command_list_.D3DCopyBufferRegion(rb.buffers[write_index], 0, shared_memory_buffer,
                                               written_address, written_length);
  }

  ReadbackResolveMode readback_mode =
      GetReadbackResolveMode(GetD3D12Settings().readback_resolve.Get());
  bool use_delayed_sync =
      readback_mode == ReadbackResolveMode::kFast || readback_mode == ReadbackResolveMode::kSome;
  u32 read_index = write_index;
  if (use_delayed_sync) {
    read_index = 1 - write_index;
  } else if (!AwaitAllQueueOperationsCompletion()) {
    return true;
  }

  bool is_cache_miss = false;
  if (use_delayed_sync && (!rb.buffers[read_index] || written_length > rb.sizes[read_index] ||
                           !rb.mapped_data[read_index])) {
    is_cache_miss = true;
    read_index = write_index;
    if (!AwaitAllQueueOperationsCompletion()) {
      return true;
    }
  }

  bool should_copy = (readback_mode == ReadbackResolveMode::kSome) ? is_cache_miss : true;
  if (should_copy && rb.buffers[read_index] && written_length <= rb.sizes[read_index] &&
      rb.mapped_data[read_index]) {
    u8* destination = GetPhysicalForWrite(physical_memory_, written_address, written_length);
    if (destination) {
      std::memcpy(destination, static_cast<u8*>(rb.mapped_data[read_index]), written_length);
    }
  }

  rb.current_index = 1 - rb.current_index;
  return true;
}

void D3D12CommandProcessor::CheckSubmissionFence(u64 await_submission) {
  if (await_submission >= submission_current_) {
    if (submission_open_) {
      EndSubmission(false);
    }
    // Queue operations done outside a submission, or after a failed end, must be awaited here.
    if (queue_operations_done_since_submission_signal_) {
      UINT64 fence_value = ++queue_operations_since_submission_fence_last_;
      ID3D12CommandQueue* direct_queue = GetD3D12Provider().GetDirectQueue();
      if (SUCCEEDED(direct_queue->Signal(queue_operations_since_submission_fence_, fence_value) &&
                    SUCCEEDED(queue_operations_since_submission_fence_->SetEventOnCompletion(
                        fence_value, fence_completion_event_)))) {
        REX_PERF_INC("command_buffer_stalls");
        WaitForSingleObject(fence_completion_event_, INFINITE);
        queue_operations_done_since_submission_signal_ = false;
      } else {
        REXGPU_ERROR(
            "Failed to await a queue operation completion outside a submission "
            "Direct3D 12 fence");
      }
    }
    // A submission is not ended if not started or if ending failed, so clamp the index.
    await_submission = submission_current_ - 1;
  }

  u64 submission_completed_before = submission_completed_;
  submission_completed_ = submission_fence_->GetCompletedValue();
  if (submission_completed_ < await_submission) {
    if (SUCCEEDED(
            submission_fence_->SetEventOnCompletion(await_submission, fence_completion_event_))) {
      REX_PERF_INC("command_buffer_stalls");
      WaitForSingleObject(fence_completion_event_, INFINITE);
      submission_completed_ = submission_fence_->GetCompletedValue();
    }
  }
  if (submission_completed_ < await_submission) {
    REXGPU_ERROR("Failed to await a submission completion Direct3D 12 fence");
  }
  if (submission_completed_ <= submission_completed_before) {
    return;
  }

  while (command_allocator_submitted_first_) {
    if (command_allocator_submitted_first_->last_usage_submission > submission_completed_) {
      break;
    }
    if (command_allocator_writable_last_) {
      command_allocator_writable_last_->next = command_allocator_submitted_first_;
    } else {
      command_allocator_writable_first_ = command_allocator_submitted_first_;
    }
    command_allocator_writable_last_ = command_allocator_submitted_first_;
    command_allocator_submitted_first_ = command_allocator_submitted_first_->next;
    command_allocator_writable_last_->next = nullptr;
  }
  if (!command_allocator_submitted_first_) {
    command_allocator_submitted_last_ = nullptr;
  }

  while (!view_bindless_one_use_descriptors_.empty()) {
    if (view_bindless_one_use_descriptors_.front().second > submission_completed_) {
      break;
    }
    ReleaseViewBindlessDescriptorImmediately(view_bindless_one_use_descriptors_.front().first);
    view_bindless_one_use_descriptors_.pop_front();
  }

  while (!resources_for_deletion_.empty()) {
    if (resources_for_deletion_.front().first > submission_completed_) {
      break;
    }
    resources_for_deletion_.front().second->Release();
    resources_for_deletion_.pop_front();
  }

  shared_memory_->CompletedSubmissionUpdated();

  render_target_cache_->CompletedSubmissionUpdated();

  primitive_processor_->CompletedSubmissionUpdated();

  texture_cache_->CompletedSubmissionUpdated(submission_completed_);
}

void D3D12CommandProcessor::LogDeviceRemovalDiagnostics(ID3D12Device* device, HRESULT reason) {
  const char* reason_str = "Unknown";
  switch (reason) {
    case DXGI_ERROR_DEVICE_HUNG:
      reason_str = "DEVICE_HUNG (TDR, GPU command took too long)";
      break;
    case DXGI_ERROR_DEVICE_REMOVED:
      reason_str = "DEVICE_REMOVED (driver internal error or hot-unplug)";
      break;
    case DXGI_ERROR_DEVICE_RESET:
      reason_str = "DEVICE_RESET (bad GPU command)";
      break;
    case DXGI_ERROR_DRIVER_INTERNAL_ERROR:
      reason_str = "DRIVER_INTERNAL_ERROR";
      break;
    case DXGI_ERROR_INVALID_CALL:
      reason_str = "INVALID_CALL";
      break;
    default:
      break;
  }
  REXGPU_ERROR("D3D12 device removed: HRESULT 0x{:08X}, {}", static_cast<unsigned>(reason),
               reason_str);

  Microsoft::WRL::ComPtr<ID3D12DeviceRemovedExtendedData> dred;
  if (FAILED(device->QueryInterface(IID_PPV_ARGS(&dred)))) {
    return;
  }

  D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT breadcrumbs = {};
  if (SUCCEEDED(dred->GetAutoBreadcrumbsOutput(&breadcrumbs))) {
    for (const D3D12_AUTO_BREADCRUMB_NODE* node = breadcrumbs.pHeadAutoBreadcrumbNode; node;
         node = node->pNext) {
      if (!node->pLastBreadcrumbValue || !node->pCommandHistory ||
          *node->pLastBreadcrumbValue == 0) {
        continue;
      }
      REXGPU_ERROR("DRED breadcrumb: completed {} of {} ops", *node->pLastBreadcrumbValue,
                   node->BreadcrumbCount);
      u32 last = std::min(*node->pLastBreadcrumbValue, node->BreadcrumbCount);
      u32 start = last > 3 ? last - 3 : 0;
      u32 end = std::min(last + 1, node->BreadcrumbCount);
      for (u32 i = start; i < end; i++) {
        REXGPU_ERROR("  [{}] op type {}{}", i, static_cast<int>(node->pCommandHistory[i]),
                     i == last ? " <-- FAULT" : "");
      }
    }
  }

  D3D12_DRED_PAGE_FAULT_OUTPUT page_fault = {};
  if (SUCCEEDED(dred->GetPageFaultAllocationOutput(&page_fault)) && page_fault.PageFaultVA != 0) {
    REXGPU_ERROR("DRED page fault at VA 0x{:016X}", page_fault.PageFaultVA);
  }
}

namespace {

// Halton low-discrepancy sequence, the usual temporal jitter pattern.
f32 Halton(u32 index, u32 base) {
  f32 fraction = 1.0f;
  f32 result = 0.0f;
  while (index) {
    fraction /= static_cast<f32>(base);
    result += fraction * static_cast<f32>(index % base);
    index /= base;
  }
  return result;
}

// Inverts a row-major 4x4 matrix; false when it is singular.
bool InvertMatrix4(const std::array<f32, 16>& in, std::array<f32, 16>& out) {
  f64 a[4][8];
  for (u32 r = 0; r < 4; ++r) {
    for (u32 c = 0; c < 4; ++c) {
      a[r][c] = in[r * 4 + c];
      a[r][c + 4] = r == c ? 1.0 : 0.0;
    }
  }
  for (u32 c = 0; c < 4; ++c) {
    u32 pivot = c;
    for (u32 r = c + 1; r < 4; ++r) {
      if (std::abs(a[r][c]) > std::abs(a[pivot][c])) {
        pivot = r;
      }
    }
    if (std::abs(a[pivot][c]) < 1.0e-12) {
      return false;
    }
    if (pivot != c) {
      for (u32 k = 0; k < 8; ++k) {
        std::swap(a[c][k], a[pivot][k]);
      }
    }
    const f64 inverse_pivot = 1.0 / a[c][c];
    for (u32 k = 0; k < 8; ++k) {
      a[c][k] *= inverse_pivot;
    }
    for (u32 r = 0; r < 4; ++r) {
      if (r != c) {
        const f64 factor = a[r][c];
        for (u32 k = 0; k < 8; ++k) {
          a[r][k] -= factor * a[c][k];
        }
      }
    }
  }
  for (u32 r = 0; r < 4; ++r) {
    for (u32 c = 0; c < 4; ++c) {
      out[r * 4 + c] = static_cast<f32>(a[r][c + 4]);
    }
  }
  return true;
}

std::array<f32, 16> MultiplyMatrix4(const std::array<f32, 16>& a, const std::array<f32, 16>& b) {
  std::array<f32, 16> out{};
  for (u32 r = 0; r < 4; ++r) {
    for (u32 c = 0; c < 4; ++c) {
      f32 sum = 0.0f;
      for (u32 k = 0; k < 4; ++k) {
        sum += a[r * 4 + k] * b[k * 4 + c];
      }
      out[r * 4 + c] = sum;
    }
  }
  return out;
}

}  // namespace

D3D12CommandProcessor::DlssMode D3D12CommandProcessor::GetDlssMode() const {
  const std::string& mode = GetD3D12Settings().dlss.Get();
  // NVSDK_NGX_PerfQuality_Value: 0 MaxPerf, 1 Balanced, 2 MaxQuality, 3 UltraPerformance,
  // 5 DLAA.
  if (mode == "dlaa") {
    return {true, 5, 1.0f};
  }
  if (mode == "quality") {
    return {true, 2, 2.0f / 3.0f};
  }
  if (mode == "balanced") {
    return {true, 1, 0.58f};
  }
  if (mode == "performance") {
    return {true, 0, 0.5f};
  }
  if (mode == "ultra_performance") {
    return {true, 3, 1.0f / 3.0f};
  }
  if (mode == "smaa") {
    return {false, 5, 1.0f, true};
  }
  return {};
}

bool D3D12CommandProcessor::IsDlssCameraCut(const std::array<f32, 16>& reproject) {
  // Reproject a grid of screen points at near and far depths; a cut moves them by more than a
  // quarter of the screen, or puts them behind the previous camera.
  for (f32 depth : {0.9f, 0.999f}) {
    for (f32 y : {-0.5f, 0.0f, 0.5f}) {
      for (f32 x : {-0.5f, 0.0f, 0.5f}) {
        const f32 v[4] = {x, y, depth, 1.0f};
        f32 p[4] = {};
        for (u32 c = 0; c < 4; ++c) {
          for (u32 r = 0; r < 4; ++r) {
            p[c] += v[r] * reproject[r * 4 + c];
          }
        }
        if (p[3] <= 1.0e-6f) {
          return true;
        }
        if (std::abs(p[0] / p[3] - x) > 0.5f || std::abs(p[1] / p[3] - y) > 0.5f) {
          return true;
        }
      }
    }
  }
  return false;
}

bool D3D12CommandProcessor::IsUpscalerSupported() {
  if (GetD3D12Settings().upscaler.Get() == "xess") {
    return dlss_pass_.IsXessSupported();
  }
  return GetD3D12Settings().upscaler.Get() == "fsr" ? dlss_pass_.IsFsrSupported()
                                                     : dlss_pass_.IsDlssSupported();
}

u32 D3D12CommandProcessor::DlssRenderSize(u32 size, f32 ratio) {
  return std::max(u32(1), static_cast<u32>(std::lround(static_cast<f32>(size) * ratio)));
}

bool D3D12CommandProcessor::IsDlssActive() {
  const D3D12Settings& settings = GetD3D12Settings();
  const DlssMode active_mode = GetDlssMode();
  if ((!active_mode.dlss && !active_mode.smaa && !settings.dlss_nr.Get() &&
       settings.sharpening.Get() <= 0.0 && settings.frame_generation.Get() == "off" &&
       !settings.ssgi.Get()) ||
      (settings.dlss_scene_address.Get().empty() && settings.dlss_scene_texture.Get().empty()) ||
      (settings.dlss_scene_texture.Get().empty() &&
       render_target_cache_->GetPath() != RenderTargetCache::Path::kHostRenderTargets)) {
    return false;
  }
  if (!dlss_initialize_attempted_) {
    dlss_initialize_attempted_ = true;
    dlss_pass_.Initialize(GetD3D12Provider().GetDevice());
  }
  if (settings.dlss_nr.Get()) {
    // Loads the model early (only once), so a missing file is reported before gameplay.
    dlss_pass_.InitializeNeuralRendering();
  }
  if (!dlss_pass_.IsAvailable()) {
    NoteDlssState("the DLSS pass is off (see the DLSS warning above)");
    return false;
  }
  return true;
}

bool D3D12CommandProcessor::IsDlssCameraShader(u64 ucode_hash) {
  const std::string& text = GetD3D12Settings().dlss_camera_shaders.Get();
  if (text != dlss_camera_shaders_text_) {
    dlss_camera_shaders_text_ = text;
    dlss_camera_shaders_.clear();
    size_t position = 0;
    while (position < text.size()) {
      size_t comma = text.find(',', position);
      if (comma == std::string::npos) {
        comma = text.size();
      }
      const std::string item = text.substr(position, comma - position);
      if (!item.empty()) {
        dlss_camera_shaders_.push_back(std::strtoull(item.c_str(), nullptr, 16));
      }
      position = comma + 1;
    }
  }
  return std::find(dlss_camera_shaders_.begin(), dlss_camera_shaders_.end(), ucode_hash) !=
         dlss_camera_shaders_.end();
}

void D3D12CommandProcessor::NoteDlssMotionDraw(
    const Shader& vertex_shader, const Shader* pixel_shader,
    const PrimitiveProcessor::ProcessingResult& primitive_processing_result, bool memexport_used,
    xenos::reg::RB_DEPTHCONTROL normalized_depth_control,
    DXBCShaderTranslator::Modification& vertex_shader_modification,
    DXBCShaderTranslator::Modification& pixel_shader_modification) {
  dlss_motion_draw_ = false;
  dlss_motion_valid_ = false;
  dlss_motion_previous_constants_ = nullptr;
  // Projected scene triangles with a pixel shader; the depth test decides which surface's motion a
  // pixel keeps. Draws that do not write depth (after a depth prepass) write it only when opaque,
  // so a blended surface does not take the motion of what is behind it.
  const xenos::RegisterFile& regs = *register_file_;
  const xenos::PrimitiveType primitive_type = primitive_processing_result.host_primitive_type;
  const auto blend = regs.Get<xenos::reg::RB_BLENDCONTROL>(
      xenos::reg::RB_BLENDCONTROL::kRTRegisterIndices[0]);
  const bool opaque = blend.color_srcblend == xenos::BlendFactor::kOne &&
                      blend.color_destblend == xenos::BlendFactor::kZero &&
                      blend.color_comb_fcn == xenos::BlendOp::kAdd;
  const bool object_motion =
      GetD3D12Settings().dlss_object_motion.Get() &&
      render_target_cache_->GetPath() == RenderTargetCache::Path::kPixelShaderInterlock;
  // Blended scene draws (particles, effects) mark the reactive mask instead: their colour has no
  // motion of its own and no history worth keeping.
  if (dlss_scene_draw_ && !opaque && pixel_shader && !memexport_used && object_motion &&
      GetD3D12Settings().dlss_reactive_mask.Get()) {
    pixel_shader_modification.pixel.reactive_mask = 1;
  }
  if (!dlss_jitter_draw_ || !pixel_shader || memexport_used || !object_motion ||
      primitive_processing_result.host_vertex_shader_type != Shader::HostVertexShaderType::kVertex ||
      (primitive_type != xenos::PrimitiveType::kTriangleList &&
       primitive_type != xenos::PrimitiveType::kTriangleStrip) ||
      !normalized_depth_control.z_enable ||
      (!normalized_depth_control.z_write_enable && !opaque)) {
    return;
  }
  vertex_shader_modification.vertex.motion_vectors = 1;
  pixel_shader_modification.pixel.motion_vectors = 1;
  dlss_motion_draw_ = true;

  // This draw's packed vertex float constants, and the same draw's in the previous frame: the
  // same shader and vertex buffer, the same order among those.
  const Shader::ConstantRegisterMap& constant_map = vertex_shader.GetConstantRegisterMap();
  dlss_motion_current_constants_.resize(size_t{constant_map.float_count} * 4);
  u32* constants = dlss_motion_current_constants_.data();
  for (u32 i = 0; i < 4; ++i) {
    u64 bits = constant_map.float_bitmap[i];
    u32 index;
    while (rex::bit_scan_forward(bits, &index)) {
      bits &= ~(u64{1} << index);
      std::memcpy(constants,
                  &regs[std::to_underlying(xenos::Register::SHADER_CONSTANT_000_X) + (i << 8) +
                        (index << 2)],
                  4 * sizeof(u32));
      constants += 4;
    }
  }
  u32 vertex_buffer_address = 0;
  for (u32 i = 0; i < 3 && !vertex_buffer_address; ++i) {
    u32 bits = constant_map.vertex_fetch_bitmap[i];
    u32 index;
    if (rex::bit_scan_forward(bits, &index)) {
      vertex_buffer_address = regs.GetVertexFetch(i * 32 + index).address;
    }
  }
  const u64 base = vertex_shader.GetUcodeDataHash() * 31 + vertex_buffer_address;
  const u64 key = base * 131 + dlss_motion_occurrences_[base]++;
  dlss_motion_constants_[dlss_motion_frame_][key] = dlss_motion_current_constants_;
  const auto& previous = dlss_motion_constants_[dlss_motion_frame_ ^ 1];
  if (auto it = previous.find(key);
      it != previous.end() && it->second.size() == dlss_motion_current_constants_.size()) {
    dlss_motion_previous_constants_ = &it->second;
    dlss_motion_valid_ = true;
  }
}

void D3D12CommandProcessor::NoteDlssDraw(const Shader& vertex_shader) {
  dlss_jitter_draw_ = false;
  dlss_scene_draw_ = false;
  dlss_shrink_draw_ = false;
  if (dlss_scene_done_ || !dlss_backbuffer_size_[0] || !IsDlssActive()) {
    return;
  }
  const xenos::RegisterFile& regs = *register_file_;
  if (const std::string& target = GetD3D12Settings().dlss_scene_texture.Get(); !target.empty()) {
    // Texture mode: the scene draws are the ones into the scene render target (by its format and
    // MSAA, as tiles of the frame are not full-frame draws).
    const std::string& scene_target = GetD3D12Settings().dlss_scene_target.Get();
    if (scene_target != dlss_scene_target_text_) {
      // Comma-separated FORMAT:MSAA entries; MSAA * matches any.
      dlss_scene_target_text_ = scene_target;
      dlss_scene_targets_.clear();
      size_t position = 0;
      while (position < scene_target.size()) {
        size_t comma = scene_target.find(',', position);
        if (comma == std::string::npos) {
          comma = scene_target.size();
        }
        const std::string item = scene_target.substr(position, comma - position);
        if (const size_t colon = item.find(':'); colon != std::string::npos) {
          const u32 format = static_cast<u32>(std::strtoul(item.c_str(), nullptr, 10));
          const u32 msaa = item[colon + 1] == '*'
                               ? UINT32_MAX
                               : static_cast<u32>(std::strtoul(item.c_str() + colon + 1, nullptr, 10));
          dlss_scene_targets_.push_back({format, msaa});
        }
        position = comma + 1;
      }
    }
    const auto color_info =
        regs.Get<xenos::reg::RB_COLOR_INFO>(xenos::reg::RB_COLOR_INFO::kRTRegisterIndices[0]);
    const auto surface_info = regs.Get<xenos::reg::RB_SURFACE_INFO>();
    const u32 format = static_cast<u32>(color_info.color_format);
    const u32 msaa = static_cast<u32>(surface_info.msaa_samples);
    // Depth-only passes into the same target (a depth prepass) need the same jitter.
    const bool scene_draw = std::any_of(
        dlss_scene_targets_.begin(), dlss_scene_targets_.end(), [&](const std::pair<u32, u32>& t) {
          return t.first == format && (t.second == UINT32_MAX || t.second == msaa);
        });
    // Only geometry with a depth test: full-screen quads (clears, copies, composites) cover the
    // tile exactly, and jittered they leave a column at the tile edge uncovered, with stale data.
    const bool depth_tested = regs.Get<xenos::reg::RB_DEPTHCONTROL>().z_enable;
    // Geometry given in screen pixels (no viewport transform) is not projected by the camera and
    // stays put: jittered, it leaves columns of stale data where its pieces meet.
    const bool projected = regs.Get<xenos::reg::PA_CL_VTE_CNTL>().vport_x_scale_ena;
    // Super Resolution squeezes everything drawn into the scene's targets, so the passes of a
    // tile that read what an earlier one drew find it where they draw.
    dlss_shrink_draw_ = scene_draw && dlss_tiled_shrink_ && dlss_ran_last_frame_;
    if (scene_draw && depth_tested && projected) {
      dlss_tile_viewport_recorded_ = std::max(
          dlss_tile_viewport_recorded_,
          static_cast<u32>(2.0f * std::abs(regs.Get<f32>(xenos::Register::PA_CL_VPORT_XSCALE)) +
                           0.5f));
    }
    if (scene_draw && depth_tested) {
      dlss_scene_draw_ = true;
      dlss_jitter_draw_ = projected && GetD3D12Settings().dlss_jitter.Get() &&
                          GetDlssMode().dlss && IsUpscalerSupported() && dlss_ran_last_frame_;
      dlss_texture_jittered_draws_ += dlss_jitter_draw_ ? 1 : 0;
      ++dlss_texture_scene_draws_;
    }
    return;
  }
  // Scene draws cover the whole frame; shadow maps and half-resolution passes do not.
  const auto vte = regs.Get<xenos::reg::PA_CL_VTE_CNTL>();
  const f32 width =
      vte.vport_x_scale_ena ? 2.0f * std::abs(regs.Get<f32>(xenos::Register::PA_CL_VPORT_XSCALE))
                            : 0.0f;
  const f32 height =
      vte.vport_y_scale_ena ? 2.0f * std::abs(regs.Get<f32>(xenos::Register::PA_CL_VPORT_YSCALE))
                            : 0.0f;
  const u32 bound = render_target_cache_->GetLastUpdateBoundRenderTargets();
  if ((bound & ~1u) && width * height > f32(dlss_colour_viewport_[0]) * f32(dlss_colour_viewport_[1])) {
    dlss_colour_viewport_[0] = static_cast<u32>(width);
    dlss_colour_viewport_[1] = static_cast<u32>(height);
  }
  if (std::abs(width - static_cast<f32>(dlss_backbuffer_size_[0])) < 1.0f &&
      std::abs(height - static_cast<f32>(dlss_backbuffer_size_[1])) < 1.0f) {
    ++dlss_full_frame_draws_[0];
    dlss_full_frame_draws_[1] += (bound & ~1u) ? 1 : 0;
    dlss_full_frame_draws_[2] += (bound & 1u) ? 1 : 0;
    // Jitter and the smaller scene feed DLSS only; Neural Rendering alone sees the scene as drawn.
    // Both wait for a frame DLSS ran on, so a screen it cannot handle is left untouched.
    dlss_jitter_draw_ = GetD3D12Settings().dlss_jitter.Get() && GetDlssMode().dlss &&
                        IsUpscalerSupported() && dlss_ran_last_frame_;
    dlss_shrink_draw_ = dlss_render_ratio_ < 1.0f && dlss_ran_last_frame_;
    render_target_cache_->NoteDlssSceneDraw();
    // The camera comes from scene draws only: shadow passes use the same shaders with a light.
    if (!dlss_view_projection_valid_ && IsDlssCameraShader(vertex_shader.GetUcodeDataHash())) {
      const u32 first = std::to_underlying(xenos::Register::SHADER_CONSTANT_000_X) +
                        static_cast<u32>(GetD3D12Settings().dlss_camera_register.Get()) * 4;
      for (u32 i = 0; i < 16; ++i) {
        dlss_view_projection_[i] = regs.Get<f32>(first + i);
      }
      dlss_view_projection_valid_ = true;
    }
  }
}

const D3D12CommandProcessor::DlssSceneTextureSpec&
D3D12CommandProcessor::GetDlssSceneTextureSpec() {
  const std::string& text = GetD3D12Settings().dlss_scene_texture.Get();
  if (text != dlss_scene_texture_text_) {
    dlss_scene_texture_text_ = text;
    DlssSceneTextureSpec spec;
    unsigned width = 0, height = 0, color = 0, depth = 0;
    if (sscanf_s(text.c_str(), "%ux%u:%u:%u", &width, &height, &color, &depth) == 4) {
      spec = {width, height, color, depth, true};
    }
    dlss_scene_texture_spec_ = spec;
  }
  return dlss_scene_texture_spec_;
}

void D3D12CommandProcessor::RunDlssOnSceneTexture(ID3D12Resource* color,
                                                  D3D12_RESOURCE_STATES color_state,
                                                  ID3D12Resource* depth,
                                                  D3D12_RESOURCE_STATES depth_state, u32 width,
                                                  u32 height) {
  if (dlss_scene_done_ || !IsDlssActive()) {
    return;
  }
  dlss_scene_done_ = true;
  if (dlss_texture_scene_draws_ == 0) {
    NoteDlssState("texture mode: no draw this frame went to gpu.d3d12.dlss_scene_target");
  }
  // Logos and menus can keep a small 3D scene behind them; temporal AA there only adds artifacts.
  if (dlss_texture_scene_draws_ <
      static_cast<u32>(GetD3D12Settings().dlss_scene_min_draws.Get())) {
    NoteDlssState(std::format("texture mode: {} scene draws, below gpu.d3d12.dlss_scene_min_draws",
                              dlss_texture_scene_draws_));
    return;
  }
  // The title's camera for the frame being processed (the swaps it presented before it).
  std::array<f32, 16> view_projection;
  dlss_view_projection_valid_ = rex::gpu::GetSceneCamera(dlss_swaps_processed_, view_projection);
  if (dlss_view_projection_valid_) {
    dlss_view_projection_ = view_projection;
    ++dlss_texture_cameras_found_;
  } else {
    // No 3D camera this frame (logos, menus, loading screens drawn the same way): nothing to
    // reconstruct, and DLSS without motion would smear the screen. The texture is left as loaded,
    // and without a DLSS frame the next one is not jittered either.
    ++dlss_texture_cameras_missing_;
    NoteDlssState("texture mode: no scene camera this frame (not a 3D scene)");
    return;
  }
  auto call = std::make_unique<DlssCall>();
  call->processor = this;
  DlssPass::Inputs& inputs = call->inputs;
  inputs.color = color;
  inputs.color_state = color_state;
  inputs.depth = depth;
  inputs.depth_state = depth_state;
  inputs.width = width;
  inputs.height = height;
  inputs.color_scale = dlss_scene_color_scale_;
  inputs.object_motion = dlss_motion_copies_ != 0;
  inputs.reactive_mask = GetD3D12Settings().dlss_reactive_mask.Get();
  inputs.debug_motion = GetD3D12Settings().dlss_debug_view.Get() == "motion";
  RecordDlssCall(std::move(call));
}

f32 D3D12CommandProcessor::DlssTileShrinkOffset() {
  // The same for every target of the tile: scaling it by a target's pitch misplaced a pass by a
  // fraction of a pixel and left a column of stale EDRAM in it.
  return dlss_tile_shrink_[std::min<size_t>(dlss_tile_index_, dlss_tile_shrink_.size() - 1)]
      .offset;
}

bool D3D12CommandProcessor::FindDlssSceneDest(const draw_state::ResolveRequest& resolve_info,
                                              u32 base, u32& x_out, u32& y_out) {
  const DlssSceneTextureSpec& spec = GetDlssSceneTextureSpec();
  if (!spec.valid || !base || resolve_info.copy_dest_base < base) {
    return false;
  }
  // The 32x32 tile of the texture the resolve's base address starts, plus the offset within it.
  const u32 pitch = resolve_info.copy_dest_coordinate_info.pitch_aligned_div_32 * 32;
  const u32 offset = resolve_info.copy_dest_base - base;
  for (u32 y = 0; y < spec.height; y += xenos::kTextureTileWidthHeight) {
    for (u32 x = 0; x < spec.width; x += xenos::kTextureTileWidthHeight) {
      if (xenos::GetTiledAddressLowerBound2D(x, y, pitch, 2) == offset) {
        x_out = x + resolve_info.copy_dest_coordinate_info.offset_x_div_8 * 8;
        y_out = y + resolve_info.copy_dest_coordinate_info.offset_y_div_8 * 8;
        return x_out + resolve_info.coordinate_info.width_div_8 * 8 <= spec.width &&
               y_out + resolve_info.height_div_8 * 8 <= spec.height;
      }
    }
  }
  return false;
}

void D3D12CommandProcessor::CopyDlssSceneMotion(const draw_state::ResolveRequest& resolve_info) {
  const DlssSceneTextureSpec& spec = GetDlssSceneTextureSpec();
  if (!spec.valid || !resolve_info.IsCopyingDepth() || !dlss_scene_depth_address_ ||
      !dlss_motion_viewport_[0] || !dlss_motion_viewport_[1] ||
      static_cast<u32>(resolve_info.copy_dest_info.copy_dest_format) != spec.depth_format ||
      resolve_info.height_div_8 * 8 != spec.height || !GetD3D12Settings().dlss_object_motion.Get() ||
      render_target_cache_->GetPath() != RenderTargetCache::Path::kPixelShaderInterlock ||
      !IsDlssActive() || resolve_info.copy_dest_base < dlss_scene_depth_address_) {
    return;
  }
  u32 dest_x = 0, dest_y = 0;
  if (!FindDlssSceneDest(resolve_info, dlss_scene_depth_address_, dest_x, dest_y)) {
    return;
  }
  const u32 width = resolve_info.coordinate_info.width_div_8 * 8;
  const u32 height = resolve_info.height_div_8 * 8;
  const u32 scale_x = render_target_cache_->GetDrawResolutionScaleX();
  const u32 scale_y = render_target_cache_->GetDrawResolutionScaleY();
  const draw_state::ResolveEDRAMLayout& edram = resolve_info.depth_edram_info;
  auto call = std::make_unique<DlssMotionCopyCall>();
  call->processor = this;
  DlssPass::MotionCopy& copy = call->copy;
  copy.base_tiles = edram.base_tiles;
  copy.pitch_tiles = edram.pitch_tiles;
  copy.sample_count_log2[0] = edram.msaa_samples >= xenos::MSAASamples::k4X ? 1 : 0;
  copy.sample_count_log2[1] = edram.msaa_samples >= xenos::MSAASamples::k2X ? 1 : 0;
  copy.tile_size[0] = xenos::kEDRAMTileWidthSamples * scale_x;
  copy.tile_size[1] = xenos::kEDRAMTileHeightSamples * scale_y;
  copy.source_origin[0] = resolve_info.coordinate_info.edram_offset_x_div_8 * 8 * scale_x;
  copy.source_origin[1] = resolve_info.coordinate_info.edram_offset_y_div_8 * 8 * scale_y;
  copy.size[0] = width * scale_x;
  copy.size[1] = height * scale_y;
  copy.dest_origin[0] = dest_x * scale_x;
  copy.dest_origin[1] = dest_y * scale_y;
  copy.ndc_to_pixels[0] = 0.5f * static_cast<f32>(dlss_motion_viewport_[0]);
  copy.ndc_to_pixels[1] = -0.5f * static_cast<f32>(dlss_motion_viewport_[1]);
  copy.motion_region = copy.tile_size[0] * copy.tile_size[1] * xenos::kEDRAMTileCount;
  call->edram_size_bytes = copy.motion_region * 2 * sizeof(u32);
  call->scene_width = spec.width * scale_x;
  call->scene_height = spec.height * scale_y;
  call->edram = render_target_cache_->BeginEDRAMHostAccess();
  SubmitBarriers();
  deferred_command_list_.HostCall(&DlssMotionCopyHostCall, call.get());
  dlss_motion_copy_calls_.push_back(std::move(call));
  InvalidateCommandListState();
  ++dlss_motion_copies_;
}

void D3D12CommandProcessor::DlssMotionCopyHostCall(void* user,
                                                   ID3D12GraphicsCommandList* command_list) {
  auto& call = *static_cast<DlssMotionCopyCall*>(user);
  call.processor->dlss_pass_.CopySceneMotion(command_list, call.edram, call.edram_size_bytes,
                                             call.copy, call.scene_width, call.scene_height);
}

void D3D12CommandProcessor::UnshrinkDlssTextureIfResolved(u32 address, u32 width, u32 height,
                                                          ID3D12Resource* texture,
                                                          D3D12_RESOURCE_STATES state) {
  const auto found = dlss_unshrink_.find(address);
  if (found == dlss_unshrink_.end() || found->second.width != width ||
      found->second.height != height) {
    return;
  }
  auto call = std::make_unique<DlssUnshrinkCall>();
  call->processor = this;
  call->texture = texture;
  call->state = state;
  call->unshrink = found->second;
  SubmitBarriers();
  deferred_command_list_.HostCall(&DlssUnshrinkHostCall, call.get());
  dlss_unshrink_calls_.push_back(std::move(call));
  InvalidateCommandListState();
}

void D3D12CommandProcessor::DlssUnshrinkHostCall(void* user,
                                                 ID3D12GraphicsCommandList* command_list) {
  auto& call = *static_cast<DlssUnshrinkCall*>(user);
  call.processor->dlss_pass_.Unshrink(command_list, call.texture, call.state,
                                      call.unshrink.ratio[0], call.unshrink.ratio[1],
                                      call.unshrink.offset[0], call.unshrink.offset[1]);
}

void D3D12CommandProcessor::RunDlssBeforeResolve(const draw_state::ResolveRequest& resolve_info) {
  if (!resolve_info.IsCopyingDepth()) {
    // A colour resolve of a scene pass drawn smaller into another texture than the scene's (an
    // intermediate copy the title samples later, water reflecting the scene): remembered, so the
    // texture is stretched back when it is loaded. Any other resolve there forgets it.
    const DlssSceneTextureSpec& spec = GetDlssSceneTextureSpec();
    const u32 dest = resolve_info.copy_dest_base;
    const bool scene_texture =
        spec.valid &&
        static_cast<u32>(resolve_info.copy_dest_info.copy_dest_format) == spec.color_format &&
        resolve_info.copy_dest_coordinate_info.pitch_aligned_div_32 * 32 == spec.width;
    const draw_state::ResolveEDRAMLayout& edram = resolve_info.color_edram_info;
    const bool shrunk_source =
        dlss_tiled_shrink_ && dlss_ran_last_frame_ && !dlss_scene_done_ &&
        !dlss_tile_shrink_.empty() &&
        std::any_of(dlss_scene_targets_.begin(), dlss_scene_targets_.end(),
                    [&](const std::pair<u32, u32>& t) {
                      return t.first == static_cast<u32>(edram.format) &&
                             (t.second == UINT32_MAX ||
                              t.second == static_cast<u32>(edram.msaa_samples));
                    });
    if (!scene_texture && shrunk_source) {
      const f32 scale_x = static_cast<f32>(render_target_cache_->GetDrawResolutionScaleX());
      const f32 scale_y = static_cast<f32>(render_target_cache_->GetDrawResolutionScaleY());
      const f32 edram_x = resolve_info.coordinate_info.edram_offset_x_div_8 * 8 * scale_x;
      const f32 edram_y = resolve_info.coordinate_info.edram_offset_y_div_8 * 8 * scale_y;
      DlssUnshrink unshrink;
      unshrink.width = resolve_info.coordinate_info.width_div_8 * 8;
      unshrink.height = resolve_info.height_div_8 * 8;
      unshrink.ratio[0] = dlss_tile_ratio_[0];
      unshrink.ratio[1] = dlss_tile_ratio_[1];
      // The pass drew EDRAM column e at r e + c; the texture starts at the resolve's column.
      unshrink.offset[0] = DlssTileShrinkOffset() + (dlss_tile_ratio_[0] - 1.0f) * edram_x;
      unshrink.offset[1] = (dlss_tile_ratio_[1] - 1.0f) * edram_y;
      dlss_unshrink_[dest] = unshrink;
    } else {
      dlss_unshrink_.erase(dest);
    }
  }
  if (const DlssSceneTextureSpec& spec = GetDlssSceneTextureSpec();
      spec.valid && resolve_info.IsCopyingDepth() &&
      static_cast<u32>(resolve_info.copy_dest_info.copy_dest_format) == spec.depth_format &&
      resolve_info.height_div_8 * 8 == spec.height) {
    // A scene tile ends: the draws after it belong to the next one.
    u32 dest_x = 0, dest_y = 0;
    if (FindDlssSceneDest(resolve_info, dlss_scene_depth_address_, dest_x, dest_y) && !dest_y) {
      dlss_tiles_recorded_.push_back({dest_x,
                                      u32(resolve_info.coordinate_info.edram_offset_x_div_8 * 8),
                                      u32(resolve_info.coordinate_info.width_div_8 * 8)});
    }
    ++dlss_tile_index_;
  }
  CopyDlssSceneMotion(resolve_info);
  if (const DlssSceneTextureSpec& spec = GetDlssSceneTextureSpec();
      spec.valid && !resolve_info.IsCopyingDepth() &&
      static_cast<u32>(resolve_info.copy_dest_info.copy_dest_format) == spec.color_format &&
      resolve_info.height_div_8 * 8 == spec.height) {
    dlss_scene_color_scale_ =
        std::ldexp(1.0f, -static_cast<i32>(resolve_info.copy_dest_info.copy_dest_exp_bias));
  }
  if (dlss_scene_done_ || resolve_info.IsCopyingDepth() || !IsDlssActive()) {
    return;
  }
  const D3D12Settings& settings = GetD3D12Settings();
  const u32 scene_address =
      static_cast<u32>(std::strtoull(settings.dlss_scene_address.Get().c_str(), nullptr, 16));
  // The scene's own resolve covers the whole back buffer. The title also clears the same address
  // at half size at the start of the frame, which must not count as the end of the scene.
  if (resolve_info.copy_dest_base != scene_address ||
      resolve_info.coordinate_info.width_div_8 * 8 != dlss_backbuffer_size_[0] ||
      resolve_info.height_div_8 * 8 != dlss_backbuffer_size_[1]) {
    return;
  }
  dlss_scene_done_ = true;
  auto call = std::make_unique<DlssCall>();
  call->processor = this;
  DlssPass::Inputs& inputs = call->inputs;
  std::string why_not;
  if (!render_target_cache_->GetDlssSceneTargets(resolve_info, inputs, why_not)) {
    NoteDlssState(std::format("{} ({} full-frame draws, {} with colour, {} with depth; largest "
                              "colour viewport {}x{}, back buffer {}x{})",
                              why_not, dlss_full_frame_draws_[0], dlss_full_frame_draws_[1],
                              dlss_full_frame_draws_[2], dlss_colour_viewport_[0],
                              dlss_colour_viewport_[1], dlss_backbuffer_size_[0],
                              dlss_backbuffer_size_[1]));
    return;
  }
  RecordDlssCall(std::move(call));
}

void D3D12CommandProcessor::RecordDlssCall(std::unique_ptr<DlssCall> call) {
  DlssPass::Inputs& inputs = call->inputs;
  const D3D12Settings& settings = GetD3D12Settings();
  NoteDlssState("");
  dlss_ran_this_frame_ = true;
  const DlssMode mode = GetDlssMode();
  inputs.fsr = settings.upscaler.Get() == "fsr";
  inputs.xess = settings.upscaler.Get() == "xess";
  inputs.fsr_version = settings.fsr_version.Get();
  inputs.dlss = mode.dlss && IsUpscalerSupported();
  inputs.frame_time_ms = dlss_frame_time_ms_;
  inputs.frame_generation_camera.streamline_token = dlss_streamline_token_;
  if (settings.frame_generation.Get() != "off") {
    inputs.frame_generation = &GetD3D12Provider().GetFrameGenerationExchange();
  }
  inputs.smaa = mode.smaa;
  inputs.sharpen = static_cast<f32>(settings.sharpening.Get());
  inputs.gi = settings.ssgi.Get() && dlss_view_projection_valid_;
  inputs.gi_strength = static_cast<f32>(settings.ssgi_strength.Get());
  inputs.gi_ao_strength = static_cast<f32>(settings.ssgi_ao_strength.Get());
  inputs.gi_radius = static_cast<f32>(settings.ssgi_radius.Get());
  inputs.quality = mode.quality;
  if (!settings.dlss_scene_texture.Get().empty() && dlss_render_ratio_ >= 1.0f) {
    inputs.quality = 5;  // NVSDK_NGX_PerfQuality_Value_DLAA
  }
  if (dlss_render_ratio_ < 1.0f) {
    if (!dlss_ran_last_frame_) {
      // This frame was drawn at full size; Super Resolution starts with the next one.
      return;
    }
    inputs.render_width = DlssRenderSize(inputs.width, dlss_render_ratio_);
    inputs.render_height = DlssRenderSize(inputs.height, dlss_render_ratio_);
    if (dlss_tiled_shrink_) {
      // The tiles side by side: render pixels from tile_split on are the second tile's.
      const u32 scale_x = render_target_cache_->GetDrawResolutionScaleX();
      inputs.tile_shift[0] = dlss_tile_shrink_[0].shift;
      if (dlss_tile_shrink_.size() > 1) {
        inputs.tile_split = static_cast<u32>(std::ceil(
            dlss_tile_ratio_[0] * static_cast<f32>(dlss_tiles_[1].dest_x * scale_x) - 0.5f));
        inputs.tile_shift[1] = dlss_tile_shrink_[1].shift;
      }
    }
  } else {
    inputs.render_width = inputs.width;
    inputs.render_height = inputs.height;
  }
  // The jitter the scene was drawn with this frame (none on the first frame DLSS runs).
  const f32 jitter_sign = settings.dlss_jitter_invert.Get() ? -1.0f : 1.0f;
  // Texture mode: DLSS is told the jitter only if the scene draws really had it this frame.
  const bool texture_mode = !settings.dlss_scene_texture.Get().empty();
  const bool jittered = settings.dlss_jitter.Get() && inputs.dlss && dlss_ran_last_frame_ &&
                        (!texture_mode || dlss_texture_jittered_draws_ > 0);
  inputs.jitter_x = jittered ? jitter_sign * dlss_jitter_[0] : 0.0f;
  inputs.jitter_y = jittered ? jitter_sign * dlss_jitter_[1] : 0.0f;
  if (dlss_view_projection_valid_) {
    // Near, far and vertical field of view from the view-projection (row vector): the z column
    // is a times the w column plus b in the last row, with a = f / (f - n) and b = -n a.
    const std::array<f32, 16>& m = dlss_view_projection_;
    u32 row = 0;
    for (u32 r = 1; r < 3; ++r) {
      if (std::abs(m[r * 4 + 3]) > std::abs(m[row * 4 + 3])) {
        row = r;
      }
    }
    const f32 a = m[row * 4 + 3] != 0.0f ? m[row * 4 + 2] / m[row * 4 + 3] : 0.0f;
    const f32 b = m[14] - a * m[15];
    if (a > 1.0f && b < 0.0f) {
      inputs.camera_near = -b / a;
      inputs.camera_far = a * inputs.camera_near / (a - 1.0f);
    }
    const f32 y_scale = std::sqrt(m[1] * m[1] + m[5] * m[5] + m[9] * m[9]);
    if (y_scale > 0.0f) {
      inputs.camera_fov_y = 2.0f * std::atan(1.0f / y_scale);
    }
    if (settings.frame_generation.Get() != "off") {
      // World-space camera axes are the x, y and w columns; its position is where clip x, y and
      // w are all zero (a 3x3 system, solved by Cramer's rule).
      FrameGenerationFrame& camera = inputs.frame_generation_camera;
      auto axis = [&](u32 column, f32* out) {
        const f32 v[3] = {m[column], m[4 + column], m[8 + column]};
        const f32 length = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        for (u32 i = 0; i < 3; ++i) {
          out[i] = length > 0.0f ? v[i] / length : 0.0f;
        }
      };
      axis(0, camera.camera_right);
      axis(1, camera.camera_up);
      axis(3, camera.camera_forward);
      const u32 columns[3] = {0, 1, 3};
      f64 system[3][3];
      f64 rhs[3];
      for (u32 eq = 0; eq < 3; ++eq) {
        for (u32 k = 0; k < 3; ++k) {
          system[eq][k] = m[k * 4 + columns[eq]];
        }
        rhs[eq] = -m[12 + columns[eq]];
      }
      auto det3 = [](const f64 (&q)[3][3]) {
        return q[0][0] * (q[1][1] * q[2][2] - q[1][2] * q[2][1]) -
               q[0][1] * (q[1][0] * q[2][2] - q[1][2] * q[2][0]) +
               q[0][2] * (q[1][0] * q[2][1] - q[1][1] * q[2][0]);
      };
      const f64 det = det3(system);
      if (std::abs(det) > 1.0e-12) {
        for (u32 k = 0; k < 3; ++k) {
          f64 replaced[3][3];
          for (u32 eq = 0; eq < 3; ++eq) {
            for (u32 col = 0; col < 3; ++col) {
              replaced[eq][col] = col == k ? rhs[eq] : system[eq][col];
            }
          }
          camera.camera_position[k] = static_cast<f32>(det3(replaced) / det);
        }
      }
      // View matrix from those axes (row vector: view = world * V), and the projection that,
      // after it, gives the title's view-projection exactly: P = inverse(V) * VP.
      std::array<f32, 16> view = {};
      const f32* axes[3] = {camera.camera_right, camera.camera_up, camera.camera_forward};
      for (u32 axis_index = 0; axis_index < 3; ++axis_index) {
        f32 dot = 0.0f;
        for (u32 r = 0; r < 3; ++r) {
          view[r * 4 + axis_index] = axes[axis_index][r];
          dot += axes[axis_index][r] * camera.camera_position[r];
        }
        view[12 + axis_index] = -dot;
      }
      view[15] = 1.0f;
      std::array<f32, 16> view_inverse;
      if (InvertMatrix4(view, view_inverse)) {
        const std::array<f32, 16> projection = MultiplyMatrix4(view_inverse, m);
        std::array<f32, 16> projection_inverse;
        if (InvertMatrix4(projection, projection_inverse)) {
          std::copy(projection.begin(), projection.end(), camera.view_to_clip);
          std::copy(projection_inverse.begin(), projection_inverse.end(), camera.clip_to_view);
        }
      }
    }
  }
  std::array<f32, 16> inverse;
  if (dlss_view_projection_valid_ && dlss_previous_view_projection_valid_ &&
      InvertMatrix4(dlss_view_projection_, inverse)) {
    inputs.reproject = MultiplyMatrix4(inverse, dlss_previous_view_projection_);
    std::copy(inputs.reproject.begin(), inputs.reproject.end(),
              inputs.frame_generation_camera.clip_to_prev_clip);
    std::array<f32, 16> reproject_inverse;
    if (InvertMatrix4(inputs.reproject, reproject_inverse)) {
      std::copy(reproject_inverse.begin(), reproject_inverse.end(),
                inputs.frame_generation_camera.prev_clip_to_clip);
    }
    if (IsDlssCameraCut(inputs.reproject)) {
      // A cut or a jump: the previous frame does not belong to this one, and keeping it leaves a
      // trail of the old view in DLSS and Neural Rendering.
      inputs.reset = true;
    }
  } else {
    inputs.reproject = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    inputs.reset = true;
  }
  if (!dlss_ran_last_frame_) {
    inputs.reset = true;
  }
  // NVSDK_NGX_DLSS_Hint_Render_Preset: E (5) is the last convolutional model, J to M transformers.
  const std::string& preset = settings.dlss_preset.Get();
  inputs.preset = preset == "cnn"  ? 5
                  : preset == "J" ? 10
                  : preset == "K" ? 11
                  : preset == "L" ? 12
                  : preset == "M" ? 13
                                  : 0;
  inputs.nr.enabled = settings.dlss_nr.Get();
  inputs.nr.before_dlss = settings.dlss_nr_placement.Get() == "before";
  inputs.nr_detail_strength = static_cast<f32>(settings.dlss_nr_detail_strength.Get());
  inputs.nr_colour_strength = static_cast<f32>(settings.dlss_nr_colour_strength.Get());
  const std::string& debug = settings.dlss_nr_debug.Get();
  inputs.nr_debug_view = debug == "difference" ? 1 : debug == "model" ? 2 : 0;
  const std::string& style = settings.dlss_nr_style.Get();
  inputs.nr.style = style == "natural" ? 1 : style == "cinematic" ? 2 : 0;
  inputs.nr.intensity = static_cast<f32>(settings.dlss_nr_intensity.Get());
  inputs.nr.local_structure = static_cast<f32>(settings.dlss_nr_local_structure.Get());
  inputs.nr.local_tone = static_cast<f32>(settings.dlss_nr_local_tone.Get());
  inputs.nr.skin_structure = static_cast<f32>(settings.dlss_nr_skin_structure.Get());
  inputs.nr.resolution = static_cast<f32>(settings.dlss_nr_resolution.Get());
  const std::string& hdr = settings.dlss_nr_hdr_correction.Get();
  inputs.nr_hdr_mode = hdr == "off" ? 0 : hdr == "soft" ? 1 : 2;
  deferred_command_list_.HostCall(&DlssHostCall, call.get());
  dlss_calls_.push_back(std::move(call));
  InvalidateCommandListState();
}

void D3D12CommandProcessor::DlssHostCall(void* user, ID3D12GraphicsCommandList* command_list) {
  auto& call = *static_cast<DlssCall*>(user);
  call.processor->dlss_pass_.Record(command_list, call.inputs);
}

void D3D12CommandProcessor::NoteDlssState(std::string state) {
  // Compared without the per-frame counts in parentheses, and logged at most every 2 seconds:
  // logging every frame on screens that flip between states slows the whole game down. A change
  // held back is logged by EndDlssFrame once the 2 seconds have passed.
  const std::string key = state.substr(0, state.find(" ("));
  if (key == dlss_state_) {
    return;
  }
  dlss_state_ = key;
  dlss_state_message_ = std::move(state);
  ++dlss_state_changes_unlogged_;
  if (std::chrono::steady_clock::now() - dlss_state_logged_at_ >= std::chrono::seconds(2)) {
    LogDlssState();
  }
}

void D3D12CommandProcessor::LogDlssState() {
  dlss_state_logged_at_ = std::chrono::steady_clock::now();
  const std::string skipped =
      dlss_state_changes_unlogged_ > 1
          ? std::format(" [{} changes since the last line]", dlss_state_changes_unlogged_)
          : std::string();
  dlss_state_changes_unlogged_ = 0;
  if (dlss_state_message_.empty()) {
    REXGPU_INFO("DLSS: running on the scene{}", skipped);
  } else {
    REXGPU_INFO("DLSS: not running: {}{}", dlss_state_message_, skipped);
  }
}

void D3D12CommandProcessor::EndDlssFrame(u32 frontbuffer_width, u32 frontbuffer_height) {
  // Streamline's Reflex markers follow the title's frames on this thread.
  if (StreamlineRuntime* streamline = StreamlineRuntime::Get()) {
    streamline->EndTitleFrame(dlss_streamline_token_);
    dlss_streamline_token_ = streamline->BeginTitleFrame();
  }
  if (dlss_state_changes_unlogged_ &&
      std::chrono::steady_clock::now() - dlss_state_logged_at_ >= std::chrono::seconds(2)) {
    LogDlssState();
  }
  if (!dlss_scene_done_ && dlss_initialize_attempted_ && IsDlssActive()) {
    NoteDlssState(GetD3D12Settings().dlss_scene_texture.Get().empty()
                      ? std::format("no colour resolve to the scene address this frame ({}x{} swap)",
                                    frontbuffer_width, frontbuffer_height)
                      : std::format("no load of the scene texture this frame ({}x{} swap)",
                                    frontbuffer_width, frontbuffer_height));
  }
  dlss_backbuffer_size_[0] = frontbuffer_width;
  dlss_backbuffer_size_[1] = frontbuffer_height;
  ++dlss_swaps_processed_;
  if (dlss_texture_scene_draws_ && dlss_swaps_processed_ % 600 == 0) {
    REXGPU_INFO("DLSS texture mode: {} scene draws, {} jittered; title camera for {} of the last "
                "{} frames",
                dlss_texture_scene_draws_, dlss_texture_jittered_draws_,
                dlss_texture_cameras_found_,
                dlss_texture_cameras_found_ + dlss_texture_cameras_missing_);
    dlss_texture_cameras_found_ = dlss_texture_cameras_missing_ = 0;
  }
  dlss_texture_scene_draws_ = 0;
  dlss_texture_jittered_draws_ = 0;
  // Object motion: this frame's constants become the previous ones.
  dlss_motion_copies_ = 0;
  dlss_motion_frame_ ^= 1;
  dlss_motion_constants_[dlss_motion_frame_].clear();
  dlss_motion_occurrences_.clear();
  if (dlss_scene_done_) {
    dlss_previous_view_projection_ = dlss_view_projection_;
    dlss_previous_view_projection_valid_ = dlss_view_projection_valid_;
  }
  dlss_view_projection_valid_ = false;
  dlss_scene_done_ = false;
  dlss_ran_last_frame_ = dlss_ran_this_frame_;
  dlss_ran_this_frame_ = false;
  dlss_jitter_draw_ = false;
  dlss_shrink_draw_ = false;
  dlss_colour_viewport_[0] = dlss_colour_viewport_[1] = 0;
  dlss_full_frame_draws_[0] = dlss_full_frame_draws_[1] = dlss_full_frame_draws_[2] = 0;
  if (render_target_cache_) {
    render_target_cache_->ResetDlssScene();
  }
  // The next frame's mode. A mode change restarts DLSS from a full-size frame.
  // Without the chosen upscaler there is nothing to upscale with: the scene stays full size.
  dlss_tiles_ = std::move(dlss_tiles_recorded_);
  dlss_tiles_recorded_.clear();
  std::sort(dlss_tiles_.begin(), dlss_tiles_.end(),
            [](const DlssTile& a, const DlssTile& b) { return a.dest_x < b.dest_x; });
  dlss_tile_index_ = 0;
  dlss_tile_viewport_ = dlss_tile_viewport_recorded_;
  dlss_tile_viewport_recorded_ = 0;
  // Texture mode squeezes per tile: up to two tiles side by side, whose viewport is known.
  const bool texture_mode = !GetD3D12Settings().dlss_scene_texture.Get().empty();
  const DlssSceneTextureSpec& texture_spec = GetDlssSceneTextureSpec();
  const bool tiles_known = texture_spec.valid && !dlss_tiles_.empty() && dlss_tiles_.size() <= 2 &&
                           dlss_tile_viewport_ && dlss_scene_color_scale_ != 1.0f;
  const f32 ratio = IsUpscalerSupported() && (!texture_mode || tiles_known)
                        ? GetDlssMode().ratio
                        : 1.0f;
  dlss_tiled_shrink_ = false;
  dlss_tile_shrink_.clear();
  if (texture_mode && ratio < 1.0f && tiles_known) {
    const u32 scale_x = render_target_cache_->GetDrawResolutionScaleX();
    const u32 scale_y = render_target_cache_->GetDrawResolutionScaleY();
    const u32 width = texture_spec.width * scale_x, height = texture_spec.height * scale_y;
    dlss_tile_ratio_[0] =
        static_cast<f32>(DlssRenderSize(width, ratio)) / static_cast<f32>(width);
    dlss_tile_ratio_[1] =
        static_cast<f32>(DlssRenderSize(height, ratio)) / static_cast<f32>(height);
    const f64 r = dlss_tile_ratio_[0];
    // A tile drawn at EDRAM column e (host pixels) is squeezed to e' = a + r (e - a) + d around
    // an anchor a a few pixels into the columns it resolves, so all of them stay inside. Its
    // pixel lands in the scene texture at r x + (1 - r)(origin + a) + d for its x in the whole
    // scene: d < 0 makes that shift whole, so the tiles' pixels sit on one grid.
    for (const DlssTile& tile : dlss_tiles_) {
      const f64 origin = (static_cast<f64>(tile.dest_x) - tile.edram_x) * scale_x;
      // (1 - r) times the anchor's margin covers |d| < 1.
      const f64 anchor =
          static_cast<f64>(tile.edram_x * scale_x) + std::ceil(1.0 / (1.0 - r)) + 1.0;
      const f64 exact = (1.0 - r) * (origin + anchor);
      const f64 shift = std::floor(exact);
      dlss_tile_shrink_.push_back(
          {static_cast<f32>(anchor * (1.0 - r) + (shift - exact)), static_cast<u32>(shift)});
    }
    dlss_tiled_shrink_ = true;
  }
  const auto now = std::chrono::steady_clock::now();
  if (dlss_last_frame_time_.time_since_epoch().count()) {
    dlss_frame_time_ms_ = std::clamp(
        std::chrono::duration<f32, std::milli>(now - dlss_last_frame_time_).count(), 0.1f, 100.0f);
  }
  dlss_last_frame_time_ = now;
  if (ratio != dlss_render_ratio_) {
    dlss_render_ratio_ = ratio;
    dlss_ran_last_frame_ = false;
  }
  // Halton(2, 3) in host pixels; NVIDIA advises 8 phases times the upscale factor squared.
  dlss_phase_count_ = std::clamp(static_cast<u32>(std::ceil(8.0f / (ratio * ratio))), 8u, 64u);
  dlss_frame_index_ = dlss_frame_index_ % dlss_phase_count_ + 1;
  dlss_jitter_[0] = Halton(dlss_frame_index_, 2) - 0.5f;
  dlss_jitter_[1] = Halton(dlss_frame_index_, 3) - 0.5f;
}

void D3D12CommandProcessor::InvalidateCommandListState() {
  // An outside pass recorded on the command list; forget every binding cached about it.
  ff_viewport_update_needed_ = true;
  ff_scissor_update_needed_ = true;
  ff_blend_factor_update_needed_ = true;
  ff_stencil_ref_update_needed_ = true;
  viewport_cache_valid_ = false;
  current_guest_pipeline_ = nullptr;
  current_external_pipeline_ = nullptr;
  current_graphics_root_signature_ = nullptr;
  current_graphics_root_up_to_date_ = 0;
  if (bindless_resources_used_) {
    deferred_command_list_.SetDescriptorHeaps(view_bindless_heap_, sampler_bindless_heap_current_);
  } else {
    view_bindful_heap_current_ = nullptr;
    sampler_bindful_heap_current_ = nullptr;
  }
  primitive_topology_ = D3D_PRIMITIVE_TOPOLOGY_UNDEFINED;
  render_target_cache_->InvalidateCommandListRenderTargets();
}

bool D3D12CommandProcessor::BeginSubmission(bool is_guest_command) {
#if REXGPU_FINE_GRAINED_DRAW_SCOPES
  REX_PROFILE_SCOPE("gpu");
#endif  // REXGPU_FINE_GRAINED_DRAW_SCOPES

  if (device_removed_) {
    return false;
  }

  bool is_opening_frame = is_guest_command && !frame_open_;
  if (submission_open_ && !is_opening_frame) {
    return true;
  }

  ID3D12Device* device = GetD3D12Provider().GetDevice();
  HRESULT device_removed_reason = device->GetDeviceRemovedReason();
  if (FAILED(device_removed_reason)) {
    device_removed_ = true;
    LogDeviceRemovalDiagnostics(device, device_removed_reason);
    if (graphics_system_) {
      graphics_system_->OnHostGPULossFromAnyThread(device_removed_reason !=
                                                   DXGI_ERROR_DEVICE_REMOVED);
    }
    return false;
  }

  CheckSubmissionFence(is_opening_frame ? closed_frame_submissions_[frame_current_ % kQueueFrames]
                                        : 0);
  if (is_opening_frame) {
    frame_completed_ = std::max(frame_current_, static_cast<u64>(kQueueFrames)) - kQueueFrames;
    for (u64 frame = frame_completed_ + 1; frame < frame_current_; ++frame) {
      if (closed_frame_submissions_[frame % kQueueFrames] > submission_completed_) {
        break;
      }
      frame_completed_ = frame;
    }
  }

  if (!submission_open_) {
    submission_open_ = true;

    deferred_command_list_.Reset();
    dlss_calls_.clear();
    dlss_motion_copy_calls_.clear();
    dlss_unshrink_calls_.clear();

    ff_viewport_update_needed_ = true;
    ff_scissor_update_needed_ = true;
    ff_blend_factor_update_needed_ = true;
    ff_stencil_ref_update_needed_ = true;
    viewport_cache_valid_ = false;
    current_guest_pipeline_ = nullptr;
    current_external_pipeline_ = nullptr;
    current_graphics_root_signature_ = nullptr;
    current_graphics_root_up_to_date_ = 0;
    if (bindless_resources_used_) {
      deferred_command_list_.SetDescriptorHeaps(view_bindless_heap_,
                                                sampler_bindless_heap_current_);
    } else {
      view_bindful_heap_current_ = nullptr;
      sampler_bindful_heap_current_ = nullptr;
    }
    primitive_topology_ = D3D_PRIMITIVE_TOPOLOGY_UNDEFINED;

    render_target_cache_->BeginSubmission();

    primitive_processor_->BeginSubmission();

    texture_cache_->BeginSubmission(submission_current_);
  }

  if (is_opening_frame) {
    frame_open_ = true;

    std::memset(current_float_constant_map_vertex_, 0, sizeof(current_float_constant_map_vertex_));
    std::memset(current_float_constant_map_pixel_, 0, sizeof(current_float_constant_map_pixel_));
    cbuffer_binding_system_.up_to_date = false;
    cbuffer_binding_float_vertex_.up_to_date = false;
    cbuffer_binding_float_pixel_.up_to_date = false;
    cbuffer_binding_bool_loop_.up_to_date = false;
    cbuffer_binding_fetch_.up_to_date = false;
    current_shared_memory_binding_is_uav_.reset();
    if (bindless_resources_used_) {
      cbuffer_binding_descriptor_indices_vertex_.up_to_date = false;
      cbuffer_binding_descriptor_indices_pixel_.up_to_date = false;
    } else {
      draw_view_bindful_heap_index_ = gpu::d3d12::D3D12DescriptorHeapPool::kHeapIndexInvalid;
      draw_sampler_bindful_heap_index_ = gpu::d3d12::D3D12DescriptorHeapPool::kHeapIndexInvalid;
      bindful_textures_written_vertex_ = false;
      bindful_textures_written_pixel_ = false;
      bindful_samplers_written_vertex_ = false;
      bindful_samplers_written_pixel_ = false;
    }

    constant_buffer_pool_->Reclaim(frame_completed_);
    if (!bindless_resources_used_) {
      view_bindful_heap_pool_->Reclaim(frame_completed_);
      sampler_bindful_heap_pool_->Reclaim(frame_completed_);
    }
    EvictOldReadbackBuffers(readback_buffers_);
    EvictOldReadbackBuffers(memexport_readback_buffers_);

    primitive_processor_->BeginFrame();

    texture_cache_->BeginFrame();
  }

  return true;
}

bool D3D12CommandProcessor::EndSubmission(bool is_swap) {
  const gpu::d3d12::D3D12Provider& provider = GetD3D12Provider();

  if (submission_open_ && !command_allocator_writable_first_) {
    ID3D12CommandAllocator* command_allocator;
    if (FAILED(provider.GetDevice()->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                                                            IID_PPV_ARGS(&command_allocator)))) {
      REXGPU_ERROR("Failed to create a command allocator");
      // The submission cannot be skipped, as resources would be left in an undefined state.
      return false;
    }
    command_allocator_writable_first_ = new CommandAllocator;
    command_allocator_writable_first_->command_allocator = command_allocator;
    command_allocator_writable_first_->last_usage_submission = 0;
    command_allocator_writable_first_->next = nullptr;
    command_allocator_writable_last_ = command_allocator_writable_first_;
  }

  bool is_closing_frame = is_swap && frame_open_;

  if (is_closing_frame) {
    texture_cache_->EndFrame();

    primitive_processor_->EndFrame();
  }

  if (submission_open_) {
    REX_ASSERT(!scratch_buffer_used_);

    if (active_occlusion_query_.valid && occlusion_query_heap_) {
      deferred_command_list_.D3DEndQuery(occlusion_query_heap_.Get(), D3D12_QUERY_TYPE_OCCLUSION,
                                         active_occlusion_query_.host_index);
      active_occlusion_query_ = {};
    }

    pipeline_cache_->EndSubmission();

    if (pass_timing_enabled_) {
      PassTimingEndSubmission();
    }

    // Resources with queued barriers may be destroyed between frames, so submit barriers now.
    SubmitBarriers();

    ID3D12CommandQueue* direct_queue = provider.GetDirectQueue();

    // ExecuteCommandLists boundaries are full UAV and aliasing barriers, so use one list per call.
    ID3D12CommandAllocator* command_allocator =
        command_allocator_writable_first_->command_allocator;
    command_allocator->Reset();
    command_list_->Reset(command_allocator, nullptr);
    deferred_command_list_.Execute(command_list_, command_list_1_);
    command_list_->Close();
    ID3D12CommandList* execute_command_lists[] = {command_list_};
    direct_queue->ExecuteCommandLists(1, execute_command_lists);
    command_allocator_writable_first_->last_usage_submission = submission_current_;
    if (command_allocator_submitted_last_) {
      command_allocator_submitted_last_->next = command_allocator_writable_first_;
    } else {
      command_allocator_submitted_first_ = command_allocator_writable_first_;
    }
    command_allocator_submitted_last_ = command_allocator_writable_first_;
    command_allocator_writable_first_ = command_allocator_writable_first_->next;
    command_allocator_submitted_last_->next = nullptr;
    if (!command_allocator_writable_first_) {
      command_allocator_writable_last_ = nullptr;
    }

    direct_queue->Signal(submission_fence_, submission_current_++);
    if (pass_timing_enabled_) {
      PassTimingCollect();
    }

    submission_open_ = false;

    queue_operations_done_since_submission_signal_ = false;
  }

  if (is_closing_frame) {
    if (GetXenosSettings().clear_memory_page_state.Get() && shared_memory_) {
      shared_memory_->SetSystemPageFlagsValidWithGPUDataWritten();
    }
    frame_open_ = false;
    closed_frame_submissions_[(frame_current_++) % kQueueFrames] = submission_current_ - 1;
    ++pass_timing_frames_;
    // Every 600 frames, the ordered passes of the frame that just closed.
    if (pass_timing_enabled_ && frame_current_ % 600 == 0) {
      REXGPU_INFO("pass_timing: sequence of frame {}", frame_current_ - 1);
      u32 previous = UINT32_MAX;
      u32 repeat = 0;
      auto flush = [&]() {
        if (previous != UINT32_MAX) {
          REXGPU_INFO("pass_timing:   {}{}", pass_timing_label_names_[previous],
                      repeat > 1 ? std::format(" (x{})", repeat) : std::string());
        }
      };
      for (u32 label : pass_timing_frame_sequence_) {
        if (label == previous) {
          ++repeat;
          continue;
        }
        flush();
        previous = label;
        repeat = 1;
      }
      flush();
    }
    pass_timing_frame_sequence_.clear();

    if (cache_clear_requested_ && AwaitAllQueueOperationsCompletion()) {
      cache_clear_requested_ = false;

      ClearCommandAllocatorCache();

      gpu::d3d12::objects::ReleaseAndNull(scratch_buffer_);
      scratch_buffer_size_ = 0;

      if (bindless_resources_used_) {
        texture_cache_bindless_sampler_map_.clear();
        for (const auto& sampler_bindless_heap_overflowed : sampler_bindless_heaps_overflowed_) {
          sampler_bindless_heap_overflowed.first->Release();
        }
        sampler_bindless_heaps_overflowed_.clear();
        sampler_bindless_heap_allocated_ = 0;
      } else {
        sampler_bindful_heap_pool_->ClearCache();
        view_bindful_heap_pool_->ClearCache();
      }
      constant_buffer_pool_->ClearCache();

      texture_cache_->ClearCache();

      // Root signatures are not cleared, as the pipelines that reference them are not destroyed.

      primitive_processor_->ClearCache();

      render_target_cache_->ClearCache();

      shared_memory_->ClearCache();
    }
  }

  return true;
}

bool D3D12CommandProcessor::CanEndSubmissionImmediately() const {
  return !submission_open_ || !pipeline_cache_->IsCreatingPipelines();
}

void D3D12CommandProcessor::ClearCommandAllocatorCache() {
  while (command_allocator_submitted_first_) {
    auto next = command_allocator_submitted_first_->next;
    command_allocator_submitted_first_->command_allocator->Release();
    delete command_allocator_submitted_first_;
    command_allocator_submitted_first_ = next;
  }
  command_allocator_submitted_last_ = nullptr;
  while (command_allocator_writable_first_) {
    auto next = command_allocator_writable_first_->next;
    command_allocator_writable_first_->command_allocator->Release();
    delete command_allocator_writable_first_;
    command_allocator_writable_first_ = next;
  }
  command_allocator_writable_last_ = nullptr;
}

void D3D12CommandProcessor::UpdateFixedFunctionState(
    const draw_state::HostViewport& viewport_info, const draw_state::Scissor& scissor,
    bool primitive_polygonal, xenos::reg::RB_DEPTHCONTROL normalized_depth_control) {
#if REXGPU_FINE_GRAINED_DRAW_SCOPES
  REX_PROFILE_SCOPE("gpu");
#endif  // REXGPU_FINE_GRAINED_DRAW_SCOPES

  D3D12_VIEWPORT viewport;
  viewport.TopLeftX = static_cast<f32>(viewport_info.xy_offset[0]);
  viewport.TopLeftY = static_cast<f32>(viewport_info.xy_offset[1]);
  viewport.Width = static_cast<f32>(viewport_info.xy_extent[0]);
  viewport.Height = static_cast<f32>(viewport_info.xy_extent[1]);
  viewport.MinDepth = viewport_info.z_min;
  viewport.MaxDepth = viewport_info.z_max;
  SetViewport(viewport);

  D3D12_RECT scissor_rect;
  scissor_rect.left = static_cast<LONG>(scissor.offset[0]);
  scissor_rect.top = static_cast<LONG>(scissor.offset[1]);
  scissor_rect.right = static_cast<LONG>(scissor.offset[0]) + static_cast<LONG>(scissor.extent[0]);
  scissor_rect.bottom = static_cast<LONG>(scissor.offset[1]) + static_cast<LONG>(scissor.extent[1]);
  SetScissorRect(scissor_rect);

  if (render_target_cache_->GetPath() == RenderTargetCache::Path::kHostRenderTargets) {
    const xenos::RegisterFile& regs = *register_file_;

    f32 blend_factor[] = {
        regs.Get<f32>(xenos::Register::RB_BLEND_RED),
        regs.Get<f32>(xenos::Register::RB_BLEND_GREEN),
        regs.Get<f32>(xenos::Register::RB_BLEND_BLUE),
        regs.Get<f32>(xenos::Register::RB_BLEND_ALPHA),
    };
    // Bit pattern comparison instead of != so NaN does not invalidate it on every draw.
    ff_blend_factor_update_needed_ |= !AreBitsEqual(ff_blend_factor_, blend_factor);
    if (ff_blend_factor_update_needed_) {
      std::memcpy(ff_blend_factor_, blend_factor, sizeof(f32) * 4);
      deferred_command_list_.D3DOMSetBlendFactor(ff_blend_factor_);
      ff_blend_factor_update_needed_ = false;
    }

    // No per face reference in Direct3D 12, use the back one only if drawing only back faces.
    xenos::Register stencil_ref_mask_reg;
    auto pa_su_sc_mode_cntl = regs.Get<xenos::reg::PA_SU_SC_MODE_CNTL>();
    if (primitive_polygonal && normalized_depth_control.backface_enable &&
        pa_su_sc_mode_cntl.cull_front && !pa_su_sc_mode_cntl.cull_back) {
      stencil_ref_mask_reg = xenos::Register::RB_STENCILREFMASK_BF;
    } else {
      stencil_ref_mask_reg = xenos::Register::RB_STENCILREFMASK;
    }
    u32 stencil_ref = regs.Get<xenos::reg::RB_STENCILREFMASK>(stencil_ref_mask_reg).stencilref;
    ff_stencil_ref_update_needed_ |= ff_stencil_ref_ != stencil_ref;
    if (ff_stencil_ref_update_needed_) {
      ff_stencil_ref_ = stencil_ref;
      deferred_command_list_.D3DOMSetStencilRef(ff_stencil_ref_);
      ff_stencil_ref_update_needed_ = false;
    }
  }
}

void D3D12CommandProcessor::UpdateSystemConstantValues(
    bool shared_memory_is_uav, bool primitive_polygonal, u32 line_loop_closing_index,
    xenos::Endian index_endian, const draw_state::HostViewport& viewport_info,
    u32 used_texture_mask, xenos::reg::RB_DEPTHCONTROL normalized_depth_control,
    u32 normalized_color_mask) {
#if REXGPU_FINE_GRAINED_DRAW_SCOPES
  REX_PROFILE_SCOPE("gpu");
#endif  // REXGPU_FINE_GRAINED_DRAW_SCOPES

  const xenos::RegisterFile& regs = *register_file_;
  auto pa_cl_clip_cntl = regs.Get<xenos::reg::PA_CL_CLIP_CNTL>();
  auto pa_cl_vte_cntl = regs.Get<xenos::reg::PA_CL_VTE_CNTL>();
  auto pa_su_sc_mode_cntl = regs.Get<xenos::reg::PA_SU_SC_MODE_CNTL>();
  auto rb_alpha_ref = regs.Get<f32>(xenos::Register::RB_ALPHA_REF);
  auto rb_colorcontrol = regs.Get<xenos::reg::RB_COLORCONTROL>();
  auto rb_depth_info = regs.Get<xenos::reg::RB_DEPTH_INFO>();
  auto rb_stencilrefmask = regs.Get<xenos::reg::RB_STENCILREFMASK>();
  auto rb_stencilrefmask_bf =
      regs.Get<xenos::reg::RB_STENCILREFMASK>(xenos::Register::RB_STENCILREFMASK_BF);
  auto rb_surface_info = regs.Get<xenos::reg::RB_SURFACE_INFO>();
  auto vgt_draw_initiator = regs.Get<xenos::reg::VGT_DRAW_INITIATOR>();
  u32 vgt_indx_offset = regs.Get<xenos::reg::VGT_INDX_OFFSET>().indx_offset;
  u32 vgt_max_vtx_indx = regs.Get<xenos::reg::VGT_MAX_VTX_INDX>().max_indx;
  u32 vgt_min_vtx_indx = regs.Get<xenos::reg::VGT_MIN_VTX_INDX>().min_indx;

  bool edram_rov_used =
      render_target_cache_->GetPath() == RenderTargetCache::Path::kPixelShaderInterlock;
  u32 draw_resolution_scale_x = texture_cache_->GetDrawResolutionScaleX();
  u32 draw_resolution_scale_y = texture_cache_->GetDrawResolutionScaleY();

  // Fully overlapping render targets are not excluded, dynamic control flow may pick one of them.
  xenos::reg::RB_COLOR_INFO color_infos[4];
  f32 rt_clamp[4][4];
  // Both UINT32_MAX when no component present in the render target is written.
  u32 rt_keep_masks[4][2];
  for (u32 i = 0; i < 4; ++i) {
    auto color_info =
        regs.Get<xenos::reg::RB_COLOR_INFO>(xenos::reg::RB_COLOR_INFO::kRTRegisterIndices[i]);
    color_infos[i] = color_info;
    if (edram_rov_used) {
      RenderTargetCache::GetPSIColorClampsAndKeepMasks(
          color_info.color_format, (normalized_color_mask >> (i * 4)) & 0b1111, rt_clamp[i][0],
          rt_clamp[i][1], rt_clamp[i][2], rt_clamp[i][3], rt_keep_masks[i][0], rt_keep_masks[i][1]);
    }
  }

  // Depth and stencil are disabled if they alias a color render target.
  bool depth_stencil_enabled =
      normalized_depth_control.stencil_enable || normalized_depth_control.z_enable;
  if (edram_rov_used && depth_stencil_enabled) {
    for (u32 i = 0; i < 4; ++i) {
      if (rb_depth_info.depth_base == color_infos[i].color_base &&
          (rt_keep_masks[i][0] != UINT32_MAX || rt_keep_masks[i][1] != UINT32_MAX)) {
        depth_stencil_enabled = false;
        break;
      }
    }
  }

  bool dirty = false;

  u32 flags = 0;
  // A resource cannot be in UAV and read only states at once, so memexport requires a UAV.
  if (shared_memory_is_uav) {
    flags |= DXBCShaderTranslator::kSysFlagSharedMemoryIsUAV;
  }
  // VTX_XY_FMT and VTX_Z_FMT mean pre divided by W0, VTX_W0_FMT means W0 is not 1/W0.
  if (pa_cl_vte_cntl.vtx_xy_fmt) {
    flags |= DXBCShaderTranslator::kSysFlagXYDividedByW;
  }
  if (pa_cl_vte_cntl.vtx_z_fmt) {
    flags |= DXBCShaderTranslator::kSysFlagZDividedByW;
  }
  if (pa_cl_vte_cntl.vtx_w0_fmt) {
    flags |= DXBCShaderTranslator::kSysFlagWNotReciprocal;
  }
  if (primitive_polygonal) {
    flags |= DXBCShaderTranslator::kSysFlagPrimitivePolygonal;
  }
  if (draw_state::IsPrimitiveLine(regs)) {
    flags |= DXBCShaderTranslator::kSysFlagPrimitiveLine;
  }
  if (rb_depth_info.depth_format == xenos::DepthRenderTargetFormat::kD24FS8) {
    flags |= DXBCShaderTranslator::kSysFlagDepthFloat24;
  }
  xenos::CompareFunction alpha_test_function = rb_colorcontrol.alpha_test_enable
                                                   ? rb_colorcontrol.alpha_func
                                                   : xenos::CompareFunction::kAlways;
  flags |= static_cast<u32>(alpha_test_function)
           << DXBCShaderTranslator::kSysFlagAlphaPassIfLessShift;
  if (!render_target_cache_->IsGammaRenderTargetAsUnorm16()) {
    for (u32 i = 0; i < 4; ++i) {
      if (color_infos[i].color_format == xenos::ColorRenderTargetFormat::k_8_8_8_8_GAMMA) {
        flags |= DXBCShaderTranslator::kSysFlagConvertColor0ToGamma << i;
      }
    }
  }
  if (edram_rov_used && depth_stencil_enabled) {
    flags |= DXBCShaderTranslator::kSysFlagROVDepthStencil;
    if (normalized_depth_control.z_enable) {
      flags |= static_cast<u32>(normalized_depth_control.zfunc)
               << DXBCShaderTranslator::kSysFlagROVDepthPassIfLessShift;
      if (normalized_depth_control.z_write_enable) {
        flags |= DXBCShaderTranslator::kSysFlagROVDepthWrite;
      }
    } else {
      // Stencil without depth testing always passes and keeps the stored depth.
      flags |= DXBCShaderTranslator::kSysFlagROVDepthPassIfLess |
               DXBCShaderTranslator::kSysFlagROVDepthPassIfEqual |
               DXBCShaderTranslator::kSysFlagROVDepthPassIfGreater;
    }
    if (normalized_depth_control.stencil_enable) {
      flags |= DXBCShaderTranslator::kSysFlagROVStencilTest;
    }
    if (alpha_test_function == xenos::CompareFunction::kAlways &&
        !rb_colorcontrol.alpha_to_mask_enable) {
      flags |= DXBCShaderTranslator::kSysFlagROVDepthStencilEarlyWrite;
    }
  }
  if (dlss_motion_valid_) {
    flags |= DXBCShaderTranslator::kSysFlagMotionValid;
  }
  dirty |= system_constants_.flags != flags;
  system_constants_.flags = flags;

  // The tessellation factor range is offset by 1.0.
  f32 tessellation_factor_min = regs.Get<f32>(xenos::Register::VGT_HOS_MIN_TESS_LEVEL) + 1.0f;
  f32 tessellation_factor_max = regs.Get<f32>(xenos::Register::VGT_HOS_MAX_TESS_LEVEL) + 1.0f;
  dirty |= system_constants_.tessellation_factor_range_min != tessellation_factor_min;
  system_constants_.tessellation_factor_range_min = tessellation_factor_min;
  dirty |= system_constants_.tessellation_factor_range_max != tessellation_factor_max;
  system_constants_.tessellation_factor_range_max = tessellation_factor_max;

  // The line loop closing index is 0 when drawing other primitives or using an index buffer.
  dirty |= system_constants_.line_loop_closing_index != line_loop_closing_index;
  system_constants_.line_loop_closing_index = line_loop_closing_index;

  dirty |= system_constants_.vertex_index_endian != index_endian;
  system_constants_.vertex_index_endian = index_endian;

  dirty |= system_constants_.vertex_index_offset != vgt_indx_offset;
  system_constants_.vertex_index_offset = vgt_indx_offset;

  dirty |= system_constants_.vertex_index_min != vgt_min_vtx_indx;
  dirty |= system_constants_.vertex_index_max != vgt_max_vtx_indx;
  system_constants_.vertex_index_min = vgt_min_vtx_indx;
  system_constants_.vertex_index_max = vgt_max_vtx_indx;

  // The used user clip planes are tightly packed, the shader knows only the total count.
  if (!pa_cl_clip_cntl.clip_disable) {
    f32* user_clip_plane_write_ptr = system_constants_.user_clip_planes[0];
    u32 user_clip_planes_remaining = pa_cl_clip_cntl.ucp_ena;
    u32 user_clip_plane_index;
    while (rex::bit_scan_forward(user_clip_planes_remaining, &user_clip_plane_index)) {
      user_clip_planes_remaining &= ~(UINT32_C(1) << user_clip_plane_index);
      const u32 user_clip_plane_reg =
          std::to_underlying(xenos::Register::PA_CL_UCP_0_X) + user_clip_plane_index * 4;
      const f32 user_clip_plane_regs[4] = {
          regs.Get<f32>(user_clip_plane_reg),
          regs.Get<f32>(user_clip_plane_reg + 1),
          regs.Get<f32>(user_clip_plane_reg + 2),
          regs.Get<f32>(user_clip_plane_reg + 3),
      };
      if (!AreBitsEqual(std::span<const f32>(user_clip_plane_write_ptr, 4), user_clip_plane_regs)) {
        dirty = true;
        std::ranges::copy(user_clip_plane_regs, user_clip_plane_write_ptr);
      }
      user_clip_plane_write_ptr += 4;
    }
  }

  for (u32 i = 0; i < 3; ++i) {
    dirty |= system_constants_.ndc_scale[i] != viewport_info.ndc_scale[i];
    dirty |= system_constants_.ndc_offset[i] != viewport_info.ndc_offset[i];
    system_constants_.ndc_scale[i] = viewport_info.ndc_scale[i];
    system_constants_.ndc_offset[i] = viewport_info.ndc_offset[i];
  }
  if (dlss_shrink_draw_ && dlss_tiled_shrink_ && !dlss_tile_shrink_.empty() &&
      viewport_info.xy_extent[0] && viewport_info.xy_extent[1]) {
    // A tile of a tiled scene, in the render target's pixels: x' = r x + c, y' = r y. The tile's
    // offset c puts its pixels on the grid of the whole render image (dlss_tile_shrink_). Worked
    // through the viewport (origin o, extent e), so draws with a fake viewport (positions already
    // in pixels) land the same: ndc' = r ndc + (r - 1) + 2 ((r - 1) o + c) / e, with y pointing up
    // and no c.
    const f32 ratio_x = dlss_tile_ratio_[0], ratio_y = dlss_tile_ratio_[1];
    const f32 offset = DlssTileShrinkOffset();
    const f32 origin_x = static_cast<f32>(viewport_info.xy_offset[0]);
    const f32 origin_y = static_cast<f32>(viewport_info.xy_offset[1]);
    const f32 extent_x = static_cast<f32>(viewport_info.xy_extent[0]);
    const f32 extent_y = static_cast<f32>(viewport_info.xy_extent[1]);
    system_constants_.ndc_scale[0] *= ratio_x;
    system_constants_.ndc_scale[1] *= ratio_y;
    system_constants_.ndc_offset[0] =
        system_constants_.ndc_offset[0] * ratio_x + (ratio_x - 1.0f) +
        2.0f * ((ratio_x - 1.0f) * origin_x + offset) / extent_x;
    system_constants_.ndc_offset[1] = system_constants_.ndc_offset[1] * ratio_y + (1.0f - ratio_y) -
                                      2.0f * (ratio_y - 1.0f) * origin_y / extent_y;
    dirty = true;
  } else if (dlss_shrink_draw_ && viewport_info.xy_extent[0] && viewport_info.xy_extent[1]) {
    // NDC [-1, 1] lands on the top-left render_width x render_height of the viewport:
    // x' = r x + (r - 1) w, y' = r y + (1 - r) w (y points up).
    const f32 ratio_x =
        f32(DlssRenderSize(viewport_info.xy_extent[0], dlss_render_ratio_)) /
        f32(viewport_info.xy_extent[0]);
    const f32 ratio_y =
        f32(DlssRenderSize(viewport_info.xy_extent[1], dlss_render_ratio_)) /
        f32(viewport_info.xy_extent[1]);
    system_constants_.ndc_scale[0] *= ratio_x;
    system_constants_.ndc_scale[1] *= ratio_y;
    system_constants_.ndc_offset[0] = system_constants_.ndc_offset[0] * ratio_x + (ratio_x - 1.0f);
    system_constants_.ndc_offset[1] = system_constants_.ndc_offset[1] * ratio_y + (1.0f - ratio_y);
    dirty = true;
  }
  if (dlss_jitter_draw_ && viewport_info.xy_extent[0] && viewport_info.xy_extent[1]) {
    // Sub-pixel jitter for DLSS: one NDC unit spans half the host viewport.
    const f32 jitter_ndc[2] = {
        2.0f * dlss_jitter_[0] / static_cast<f32>(viewport_info.xy_extent[0]),
        -2.0f * dlss_jitter_[1] / static_cast<f32>(viewport_info.xy_extent[1])};
    for (u32 i = 0; i < 2; ++i) {
      system_constants_.ndc_offset[i] += jitter_ndc[i];
    }
    dirty = true;
  }

  if (vgt_draw_initiator.prim_type == xenos::PrimitiveType::kPointList) {
    auto pa_su_point_minmax = regs.Get<xenos::reg::PA_SU_POINT_MINMAX>();
    auto pa_su_point_size = regs.Get<xenos::reg::PA_SU_POINT_SIZE>();
    f32 point_vertex_diameter_min = static_cast<f32>(pa_su_point_minmax.min_size) * (2.0f / 16.0f);
    f32 point_vertex_diameter_max = static_cast<f32>(pa_su_point_minmax.max_size) * (2.0f / 16.0f);
    f32 point_constant_diameter_x = static_cast<f32>(pa_su_point_size.width) * (2.0f / 16.0f);
    f32 point_constant_diameter_y = static_cast<f32>(pa_su_point_size.height) * (2.0f / 16.0f);
    dirty |= system_constants_.point_vertex_diameter_min != point_vertex_diameter_min;
    dirty |= system_constants_.point_vertex_diameter_max != point_vertex_diameter_max;
    dirty |= system_constants_.point_constant_diameter[0] != point_constant_diameter_x;
    dirty |= system_constants_.point_constant_diameter[1] != point_constant_diameter_y;
    system_constants_.point_vertex_diameter_min = point_vertex_diameter_min;
    system_constants_.point_vertex_diameter_max = point_vertex_diameter_max;
    system_constants_.point_constant_diameter[0] = point_constant_diameter_x;
    system_constants_.point_constant_diameter[1] = point_constant_diameter_y;
    // 2 because 1 in NDC is half the viewport axis, 0.5 for the diameter to radius conversion.
    f32 point_screen_diameter_to_ndc_radius_x =
        (static_cast<f32>(draw_resolution_scale_x)) /
        static_cast<f32>(std::max(viewport_info.xy_extent[0], u32{1}));
    f32 point_screen_diameter_to_ndc_radius_y =
        (static_cast<f32>(draw_resolution_scale_y)) /
        static_cast<f32>(std::max(viewport_info.xy_extent[1], u32{1}));
    dirty |= system_constants_.point_screen_diameter_to_ndc_radius[0] !=
             point_screen_diameter_to_ndc_radius_x;
    dirty |= system_constants_.point_screen_diameter_to_ndc_radius[1] !=
             point_screen_diameter_to_ndc_radius_y;
    system_constants_.point_screen_diameter_to_ndc_radius[0] =
        point_screen_diameter_to_ndc_radius_x;
    system_constants_.point_screen_diameter_to_ndc_radius[1] =
        point_screen_diameter_to_ndc_radius_y;
  }

  u32 textures_resolution_scaled = 0;
  u32 textures_remaining = used_texture_mask;
  u32 texture_index;
  while (rex::bit_scan_forward(textures_remaining, &texture_index)) {
    textures_remaining &= ~(static_cast<u32>(1) << texture_index);
    u32& texture_signs_uint = system_constants_.texture_swizzled_signs[texture_index >> 2];
    u32 texture_signs_shift = (texture_index & 3) * 8;
    u8 texture_signs = texture_cache_->GetActiveTextureSwizzledSigns(texture_index);
    u32 texture_signs_shifted = static_cast<u32>(texture_signs) << texture_signs_shift;
    u32 texture_signs_mask = static_cast<u32>(0b11111111) << texture_signs_shift;
    dirty |= (texture_signs_uint & texture_signs_mask) != texture_signs_shifted;
    texture_signs_uint = (texture_signs_uint & ~texture_signs_mask) | texture_signs_shifted;
    textures_resolution_scaled |=
        static_cast<u32>(texture_cache_->IsActiveTextureResolutionScaled(texture_index))
        << texture_index;
  }
  dirty |= system_constants_.textures_resolution_scaled != textures_resolution_scaled;
  system_constants_.textures_resolution_scaled = textures_resolution_scaled;

  // Log2 of sample count, for alpha to mask and for ROV EDRAM addressing with MSAA.
  u32 sample_count_log2_x = rb_surface_info.msaa_samples >= xenos::MSAASamples::k4X ? 1 : 0;
  u32 sample_count_log2_y = rb_surface_info.msaa_samples >= xenos::MSAASamples::k2X ? 1 : 0;
  dirty |= system_constants_.sample_count_log2[0] != sample_count_log2_x;
  dirty |= system_constants_.sample_count_log2[1] != sample_count_log2_y;
  system_constants_.sample_count_log2[0] = sample_count_log2_x;
  system_constants_.sample_count_log2[1] = sample_count_log2_y;

  dirty |= system_constants_.alpha_test_reference != rb_alpha_ref;
  system_constants_.alpha_test_reference = rb_alpha_ref;
  u32 alpha_to_mask =
      rb_colorcontrol.alpha_to_mask_enable ? (rb_colorcontrol.value >> 24) | (1 << 8) : 0;
  dirty |= system_constants_.alpha_to_mask != alpha_to_mask;
  system_constants_.alpha_to_mask = alpha_to_mask;

  u32 edram_tile_dwords_scaled = xenos::kEDRAMTileWidthSamples * xenos::kEDRAMTileHeightSamples *
                                 (draw_resolution_scale_x * draw_resolution_scale_y);

  if (edram_rov_used) {
    u32 edram_32bpp_tile_pitch_dwords_scaled =
        ((rb_surface_info.surface_pitch *
          (rb_surface_info.msaa_samples >= xenos::MSAASamples::k4X ? 2 : 1)) +
         (xenos::kEDRAMTileWidthSamples - 1)) /
        xenos::kEDRAMTileWidthSamples * edram_tile_dwords_scaled;
    dirty |= system_constants_.edram_32bpp_tile_pitch_dwords_scaled !=
             edram_32bpp_tile_pitch_dwords_scaled;
    system_constants_.edram_32bpp_tile_pitch_dwords_scaled = edram_32bpp_tile_pitch_dwords_scaled;
  }

  for (u32 i = 0; i < 4; ++i) {
    xenos::reg::RB_COLOR_INFO color_info = color_infos[i];
    // Exponent bias is in bits 20:25 of RB_COLOR_INFO.
    i32 color_exp_bias = color_info.color_exp_bias;
    if (color_info.color_format == xenos::ColorRenderTargetFormat::k_16_16 ||
        color_info.color_format == xenos::ColorRenderTargetFormat::k_16_16_16_16) {
      if (render_target_cache_->GetPath() == RenderTargetCache::Path::kHostRenderTargets &&
          !render_target_cache_->IsFixed16TruncatedToMinus1To1()) {
        // Remap from -32...32 to -1...1, losing blending correctness but keeping the range.
        color_exp_bias -= 5;
      }
    }
    auto color_exp_bias_scale =
        std::bit_cast<f32>(static_cast<i32>(0x3F800000 + (color_exp_bias << 23)));
    dirty |= system_constants_.color_exp_bias[i] != color_exp_bias_scale;
    system_constants_.color_exp_bias[i] = color_exp_bias_scale;
    if (edram_rov_used) {
      dirty |= system_constants_.edram_rt_keep_mask[i][0] != rt_keep_masks[i][0];
      system_constants_.edram_rt_keep_mask[i][0] = rt_keep_masks[i][0];
      dirty |= system_constants_.edram_rt_keep_mask[i][1] != rt_keep_masks[i][1];
      system_constants_.edram_rt_keep_mask[i][1] = rt_keep_masks[i][1];
      if (rt_keep_masks[i][0] != UINT32_MAX || rt_keep_masks[i][1] != UINT32_MAX) {
        u32 rt_base_dwords_scaled = color_info.color_base * edram_tile_dwords_scaled;
        dirty |= system_constants_.edram_rt_base_dwords_scaled[i] != rt_base_dwords_scaled;
        system_constants_.edram_rt_base_dwords_scaled[i] = rt_base_dwords_scaled;
        u32 format_flags = RenderTargetCache::AddPSIColorFormatFlags(color_info.color_format);
        dirty |= system_constants_.edram_rt_format_flags[i] != format_flags;
        system_constants_.edram_rt_format_flags[i] = format_flags;
        // Float comparisons would make NaNs always set the dirty flag.
        dirty |= !AreBitsEqual(system_constants_.edram_rt_clamp[i], rt_clamp[i]);
        std::memcpy(system_constants_.edram_rt_clamp[i], rt_clamp[i], 4 * sizeof(f32));
        u32 blend_factors_ops =
            regs[xenos::reg::RB_BLENDCONTROL::kRTRegisterIndices[i]] & 0x1FFF1FFF;
        dirty |= system_constants_.edram_rt_blend_factors_ops[i] != blend_factors_ops;
        system_constants_.edram_rt_blend_factors_ops[i] = blend_factors_ops;
      }
    }
  }

  if (edram_rov_used) {
    u32 depth_base_dwords_scaled = rb_depth_info.depth_base * edram_tile_dwords_scaled;
    dirty |= system_constants_.edram_depth_base_dwords_scaled != depth_base_dwords_scaled;
    system_constants_.edram_depth_base_dwords_scaled = depth_base_dwords_scaled;

    // Non polygons use the front offset (POLY_OFFSET_PARA_ENABLED), polygons use front and back.
    f32 poly_offset_front_scale = 0.0f, poly_offset_front_offset = 0.0f;
    f32 poly_offset_back_scale = 0.0f, poly_offset_back_offset = 0.0f;
    if (primitive_polygonal) {
      if (pa_su_sc_mode_cntl.poly_offset_front_enable) {
        poly_offset_front_scale = regs.Get<f32>(xenos::Register::PA_SU_POLY_OFFSET_FRONT_SCALE);
        poly_offset_front_offset = regs.Get<f32>(xenos::Register::PA_SU_POLY_OFFSET_FRONT_OFFSET);
      }
      if (pa_su_sc_mode_cntl.poly_offset_back_enable) {
        poly_offset_back_scale = regs.Get<f32>(xenos::Register::PA_SU_POLY_OFFSET_BACK_SCALE);
        poly_offset_back_offset = regs.Get<f32>(xenos::Register::PA_SU_POLY_OFFSET_BACK_OFFSET);
      }
    } else {
      if (pa_su_sc_mode_cntl.poly_offset_para_enable) {
        poly_offset_front_scale = regs.Get<f32>(xenos::Register::PA_SU_POLY_OFFSET_FRONT_SCALE);
        poly_offset_front_offset = regs.Get<f32>(xenos::Register::PA_SU_POLY_OFFSET_FRONT_OFFSET);
        poly_offset_back_scale = poly_offset_front_scale;
        poly_offset_back_offset = poly_offset_front_offset;
      }
    }
    // Non square scaling takes the max to revert the worst case, as less bias means Z fighting.
    f32 poly_offset_scale_factor =
        xenos::kPolygonOffsetScaleSubpixelUnit *
        static_cast<f32>(std::max(draw_resolution_scale_x, draw_resolution_scale_y));
    poly_offset_front_scale *= poly_offset_scale_factor;
    poly_offset_back_scale *= poly_offset_scale_factor;
    dirty |= system_constants_.edram_poly_offset_front_scale != poly_offset_front_scale;
    system_constants_.edram_poly_offset_front_scale = poly_offset_front_scale;
    dirty |= system_constants_.edram_poly_offset_front_offset != poly_offset_front_offset;
    system_constants_.edram_poly_offset_front_offset = poly_offset_front_offset;
    dirty |= system_constants_.edram_poly_offset_back_scale != poly_offset_back_scale;
    system_constants_.edram_poly_offset_back_scale = poly_offset_back_scale;
    dirty |= system_constants_.edram_poly_offset_back_offset != poly_offset_back_offset;
    system_constants_.edram_poly_offset_back_offset = poly_offset_back_offset;

    if (depth_stencil_enabled && normalized_depth_control.stencil_enable) {
      dirty |= system_constants_.edram_stencil_front_reference != rb_stencilrefmask.stencilref;
      system_constants_.edram_stencil_front_reference = rb_stencilrefmask.stencilref;
      dirty |= system_constants_.edram_stencil_front_read_mask != rb_stencilrefmask.stencilmask;
      system_constants_.edram_stencil_front_read_mask = rb_stencilrefmask.stencilmask;
      dirty |=
          system_constants_.edram_stencil_front_write_mask != rb_stencilrefmask.stencilwritemask;
      system_constants_.edram_stencil_front_write_mask = rb_stencilrefmask.stencilwritemask;
      u32 stencil_func_ops = (normalized_depth_control.value >> 8) & ((1 << 12) - 1);
      dirty |= system_constants_.edram_stencil_front_func_ops != stencil_func_ops;
      system_constants_.edram_stencil_front_func_ops = stencil_func_ops;

      if (primitive_polygonal && normalized_depth_control.backface_enable) {
        dirty |= system_constants_.edram_stencil_back_reference != rb_stencilrefmask_bf.stencilref;
        system_constants_.edram_stencil_back_reference = rb_stencilrefmask_bf.stencilref;
        dirty |= system_constants_.edram_stencil_back_read_mask != rb_stencilrefmask_bf.stencilmask;
        system_constants_.edram_stencil_back_read_mask = rb_stencilrefmask_bf.stencilmask;
        dirty |= system_constants_.edram_stencil_back_write_mask !=
                 rb_stencilrefmask_bf.stencilwritemask;
        system_constants_.edram_stencil_back_write_mask = rb_stencilrefmask_bf.stencilwritemask;
        u32 stencil_func_ops_bf = (normalized_depth_control.value >> 20) & ((1 << 12) - 1);
        dirty |= system_constants_.edram_stencil_back_func_ops != stencil_func_ops_bf;
        system_constants_.edram_stencil_back_func_ops = stencil_func_ops_bf;
      } else {
        dirty |= !std::ranges::equal(system_constants_.edram_stencil_back,
                                     system_constants_.edram_stencil_front);
        std::memcpy(system_constants_.edram_stencil_back, system_constants_.edram_stencil_front,
                    4 * sizeof(u32));
      }
    }

    dirty |=
        system_constants_.edram_blend_constant[0] != regs.Get<f32>(xenos::Register::RB_BLEND_RED);
    system_constants_.edram_blend_constant[0] = regs.Get<f32>(xenos::Register::RB_BLEND_RED);
    dirty |=
        system_constants_.edram_blend_constant[1] != regs.Get<f32>(xenos::Register::RB_BLEND_GREEN);
    system_constants_.edram_blend_constant[1] = regs.Get<f32>(xenos::Register::RB_BLEND_GREEN);
    dirty |=
        system_constants_.edram_blend_constant[2] != regs.Get<f32>(xenos::Register::RB_BLEND_BLUE);
    system_constants_.edram_blend_constant[2] = regs.Get<f32>(xenos::Register::RB_BLEND_BLUE);
    dirty |=
        system_constants_.edram_blend_constant[3] != regs.Get<f32>(xenos::Register::RB_BLEND_ALPHA);
    system_constants_.edram_blend_constant[3] = regs.Get<f32>(xenos::Register::RB_BLEND_ALPHA);
  }

  cbuffer_binding_system_.up_to_date &= !dirty;
}

bool D3D12CommandProcessor::UpdateBindings(const D3D12Shader* vertex_shader,
                                           const D3D12Shader* pixel_shader,
                                           ID3D12RootSignature* root_signature,
                                           bool shared_memory_is_uav) {
  const gpu::d3d12::D3D12Provider& provider = GetD3D12Provider();
  ID3D12Device* device = provider.GetDevice();
  const xenos::RegisterFile& regs = *register_file_;

#if REXGPU_FINE_GRAINED_DRAW_SCOPES
  REX_PROFILE_SCOPE("gpu");
#endif  // REXGPU_FINE_GRAINED_DRAW_SCOPES

  if (current_graphics_root_signature_ != root_signature) {
    current_graphics_root_signature_ = root_signature;
    if (!bindless_resources_used_) {
      GetRootBindfulExtraParameterIndices(vertex_shader, pixel_shader,
                                          current_graphics_root_bindful_extras_);
    }
    current_graphics_root_up_to_date_ = 0;
    deferred_command_list_.D3DSetGraphicsRootSignature(root_signature);
  }

  u32 root_parameter_fetch_constants = bindless_resources_used_
                                           ? kRootParameterBindlessFetchConstants
                                           : kRootParameterBindfulFetchConstants;
  u32 root_parameter_float_constants_vertex = bindless_resources_used_
                                                  ? kRootParameterBindlessFloatConstantsVertex
                                                  : kRootParameterBindfulFloatConstantsVertex;
  u32 root_parameter_float_constants_pixel = bindless_resources_used_
                                                 ? kRootParameterBindlessFloatConstantsPixel
                                                 : kRootParameterBindfulFloatConstantsPixel;
  u32 root_parameter_system_constants = bindless_resources_used_
                                            ? kRootParameterBindlessSystemConstants
                                            : kRootParameterBindfulSystemConstants;
  u32 root_parameter_bool_loop_constants = bindless_resources_used_
                                               ? kRootParameterBindlessBoolLoopConstants
                                               : kRootParameterBindfulBoolLoopConstants;
  u32 root_parameter_shared_memory_and_bindful_edram =
      bindless_resources_used_ ? kRootParameterBindlessSharedMemory
                               : kRootParameterBindfulSharedMemoryAndEDRAM;

  // Shader constant base addresses are hardcoded, as they never differ in practice.
  REX_ASSERT(regs[std::to_underlying(xenos::Register::SQ_VS_CONST)] == 0x000FF000 ||
             regs[std::to_underlying(xenos::Register::SQ_VS_CONST)] == 0x00000000);
  REX_ASSERT(regs[std::to_underlying(xenos::Register::SQ_PS_CONST)] == 0x000FF100 ||
             regs[std::to_underlying(xenos::Register::SQ_PS_CONST)] == 0x00000000);
  const Shader::ConstantRegisterMap& float_constant_map_vertex =
      vertex_shader->GetConstantRegisterMap();
  u32 float_constant_count_vertex = float_constant_map_vertex.float_count;
  for (u32 i = 0; i < 4; ++i) {
    if (current_float_constant_map_vertex_[i] != float_constant_map_vertex.float_bitmap[i]) {
      current_float_constant_map_vertex_[i] = float_constant_map_vertex.float_bitmap[i];
      // With no float constants any buffer can be reused, so do not invalidate.
      if (float_constant_count_vertex) {
        cbuffer_binding_float_vertex_.up_to_date = false;
      }
    }
  }
  u32 float_constant_count_pixel = 0;
  if (pixel_shader != nullptr) {
    const Shader::ConstantRegisterMap& float_constant_map_pixel =
        pixel_shader->GetConstantRegisterMap();
    float_constant_count_pixel = float_constant_map_pixel.float_count;
    for (u32 i = 0; i < 4; ++i) {
      if (current_float_constant_map_pixel_[i] != float_constant_map_pixel.float_bitmap[i]) {
        current_float_constant_map_pixel_[i] = float_constant_map_pixel.float_bitmap[i];
        if (float_constant_count_pixel) {
          cbuffer_binding_float_pixel_.up_to_date = false;
        }
      }
    }
  } else {
    std::memset(current_float_constant_map_pixel_, 0, sizeof(current_float_constant_map_pixel_));
  }

  if (!cbuffer_binding_system_.up_to_date) {
    u8* system_constants = constant_buffer_pool_->Request(
        frame_current_, sizeof(system_constants_), D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT,
        nullptr, nullptr, &cbuffer_binding_system_.address);
    if (system_constants == nullptr) {
      return false;
    }
    std::memcpy(system_constants, &system_constants_, sizeof(system_constants_));
    cbuffer_binding_system_.up_to_date = true;
    current_graphics_root_up_to_date_ &= ~(1u << root_parameter_system_constants);
  }
  if (dlss_motion_draw_) {
    // The previous constants follow the current ones, and differ per draw.
    cbuffer_binding_float_vertex_.up_to_date = false;
  }
  if (!cbuffer_binding_float_vertex_.up_to_date) {
    // A valid binding is required even without float constants, so allocate an empty buffer.
    const u32 float_constant_buffer_count =
        float_constant_count_vertex * (dlss_motion_draw_ ? 2 : 1);
    u8* float_constants = constant_buffer_pool_->Request(
        frame_current_,
        sizeof(f32) * 4 * std::max(float_constant_buffer_count, static_cast<u32>(1)),
        D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT, nullptr, nullptr,
        &cbuffer_binding_float_vertex_.address);
    if (float_constants == nullptr) {
      return false;
    }
    for (u32 i = 0; i < 4; ++i) {
      u64 float_constant_map_entry = float_constant_map_vertex.float_bitmap[i];
      u32 float_constant_index;
      while (rex::bit_scan_forward(float_constant_map_entry, &float_constant_index)) {
        float_constant_map_entry &= ~(1ull << float_constant_index);
        std::memcpy(float_constants,
                    &regs[std::to_underlying(xenos::Register::SHADER_CONSTANT_000_X) + (i << 8) +
                          (float_constant_index << 2)],
                    4 * sizeof(f32));
        float_constants += 4 * sizeof(f32);
      }
    }
    if (dlss_motion_draw_ && float_constant_count_vertex) {
      const std::vector<u32>& previous = dlss_motion_previous_constants_
                                             ? *dlss_motion_previous_constants_
                                             : dlss_motion_current_constants_;
      std::memcpy(float_constants, previous.data(), sizeof(f32) * 4 * float_constant_count_vertex);
    }
    cbuffer_binding_float_vertex_.up_to_date = true;
    current_graphics_root_up_to_date_ &= ~(1u << root_parameter_float_constants_vertex);
  }
  if (!cbuffer_binding_float_pixel_.up_to_date) {
    u8* float_constants = constant_buffer_pool_->Request(
        frame_current_, sizeof(f32) * 4 * std::max(float_constant_count_pixel, static_cast<u32>(1)),
        D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT, nullptr, nullptr,
        &cbuffer_binding_float_pixel_.address);
    if (float_constants == nullptr) {
      return false;
    }
    if (pixel_shader != nullptr) {
      const Shader::ConstantRegisterMap& float_constant_map_pixel =
          pixel_shader->GetConstantRegisterMap();
      for (u32 i = 0; i < 4; ++i) {
        u64 float_constant_map_entry = float_constant_map_pixel.float_bitmap[i];
        u32 float_constant_index;
        while (rex::bit_scan_forward(float_constant_map_entry, &float_constant_index)) {
          float_constant_map_entry &= ~(1ull << float_constant_index);
          std::memcpy(float_constants,
                      &regs[std::to_underlying(xenos::Register::SHADER_CONSTANT_256_X) + (i << 8) +
                            (float_constant_index << 2)],
                      4 * sizeof(f32));
          float_constants += 4 * sizeof(f32);
        }
      }
    }
    cbuffer_binding_float_pixel_.up_to_date = true;
    current_graphics_root_up_to_date_ &= ~(1u << root_parameter_float_constants_pixel);
  }
  if (!cbuffer_binding_bool_loop_.up_to_date) {
    constexpr u32 kBoolLoopConstantsSize = (8 + 32) * sizeof(u32);
    u8* bool_loop_constants = constant_buffer_pool_->Request(
        frame_current_, kBoolLoopConstantsSize, D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT,
        nullptr, nullptr, &cbuffer_binding_bool_loop_.address);
    if (bool_loop_constants == nullptr) {
      return false;
    }
    std::memcpy(bool_loop_constants,
                &regs[std::to_underlying(xenos::Register::SHADER_CONSTANT_BOOL_000_031)],
                kBoolLoopConstantsSize);
    cbuffer_binding_bool_loop_.up_to_date = true;
    current_graphics_root_up_to_date_ &= ~(1u << root_parameter_bool_loop_constants);
  }
  if (!cbuffer_binding_fetch_.up_to_date) {
    constexpr u32 kFetchConstantsSize = 32 * 6 * u32{sizeof(u32)};
    u8* fetch_constants = constant_buffer_pool_->Request(
        frame_current_, kFetchConstantsSize, D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT,
        nullptr, nullptr, &cbuffer_binding_fetch_.address);
    if (fetch_constants == nullptr) {
      return false;
    }
    std::memcpy(fetch_constants,
                &regs[std::to_underlying(xenos::Register::SHADER_CONSTANT_FETCH_00_0)],
                kFetchConstantsSize);
    cbuffer_binding_fetch_.up_to_date = true;
    current_graphics_root_up_to_date_ &= ~(1u << root_parameter_fetch_constants);
  }

  if (!current_shared_memory_binding_is_uav_.has_value() ||
      current_shared_memory_binding_is_uav_.value() != shared_memory_is_uav) {
    current_shared_memory_binding_is_uav_ = shared_memory_is_uav;
    current_graphics_root_up_to_date_ &= ~(1u << root_parameter_shared_memory_and_bindful_edram);
  }

  size_t texture_layout_uid_vertex = vertex_shader->GetTextureBindingLayoutUserUID();
  size_t sampler_layout_uid_vertex = vertex_shader->GetSamplerBindingLayoutUserUID();
  const std::vector<D3D12Shader::TextureBinding>& textures_vertex =
      vertex_shader->GetTextureBindingsAfterTranslation();
  const std::vector<D3D12Shader::SamplerBinding>& samplers_vertex =
      vertex_shader->GetSamplerBindingsAfterTranslation();
  size_t texture_count_vertex = textures_vertex.size();
  size_t sampler_count_vertex = samplers_vertex.size();
  if (sampler_count_vertex) {
    if (current_sampler_layout_uid_vertex_ != sampler_layout_uid_vertex) {
      current_sampler_layout_uid_vertex_ = sampler_layout_uid_vertex;
      cbuffer_binding_descriptor_indices_vertex_.up_to_date = false;
      bindful_samplers_written_vertex_ = false;
    }
    current_samplers_vertex_.resize(
        std::max(current_samplers_vertex_.size(), sampler_count_vertex));
    for (size_t i = 0; i < sampler_count_vertex; ++i) {
      D3D12TextureCache::SamplerParameters parameters =
          texture_cache_->GetSamplerParameters(samplers_vertex[i]);
      if (current_samplers_vertex_[i] != parameters) {
        cbuffer_binding_descriptor_indices_vertex_.up_to_date = false;
        bindful_samplers_written_vertex_ = false;
        current_samplers_vertex_[i] = parameters;
      }
    }
  }

  size_t texture_layout_uid_pixel, sampler_layout_uid_pixel;
  const std::vector<D3D12Shader::TextureBinding>* textures_pixel;
  const std::vector<D3D12Shader::SamplerBinding>* samplers_pixel;
  size_t texture_count_pixel, sampler_count_pixel;
  if (pixel_shader != nullptr) {
    texture_layout_uid_pixel = pixel_shader->GetTextureBindingLayoutUserUID();
    sampler_layout_uid_pixel = pixel_shader->GetSamplerBindingLayoutUserUID();
    textures_pixel = &pixel_shader->GetTextureBindingsAfterTranslation();
    texture_count_pixel = textures_pixel->size();
    samplers_pixel = &pixel_shader->GetSamplerBindingsAfterTranslation();
    sampler_count_pixel = samplers_pixel->size();
    if (sampler_count_pixel) {
      if (current_sampler_layout_uid_pixel_ != sampler_layout_uid_pixel) {
        current_sampler_layout_uid_pixel_ = sampler_layout_uid_pixel;
        cbuffer_binding_descriptor_indices_pixel_.up_to_date = false;
        bindful_samplers_written_pixel_ = false;
      }
      current_samplers_pixel_.resize(std::max(current_samplers_pixel_.size(), sampler_count_pixel));
      for (u32 i = 0; i < sampler_count_pixel; ++i) {
        D3D12TextureCache::SamplerParameters parameters =
            texture_cache_->GetSamplerParameters((*samplers_pixel)[i]);
        if (current_samplers_pixel_[i] != parameters) {
          current_samplers_pixel_[i] = parameters;
          cbuffer_binding_descriptor_indices_pixel_.up_to_date = false;
          bindful_samplers_written_pixel_ = false;
        }
      }
    }
  } else {
    texture_layout_uid_pixel = PipelineCache::kLayoutUIDEmpty;
    sampler_layout_uid_pixel = PipelineCache::kLayoutUIDEmpty;
    textures_pixel = nullptr;
    texture_count_pixel = 0;
    samplers_pixel = nullptr;
    sampler_count_pixel = 0;
  }

  REX_ASSERT(sampler_count_vertex + sampler_count_pixel <= kSamplerHeapSize);

  if (bindless_resources_used_) {
    if (texture_count_vertex && cbuffer_binding_descriptor_indices_vertex_.up_to_date &&
        (current_texture_layout_uid_vertex_ != texture_layout_uid_vertex ||
         !texture_cache_->IsActiveTextureSRVKeysUpToDate(current_texture_srv_keys_vertex_.data(),
                                                         textures_vertex.data(),
                                                         texture_count_vertex))) {
      cbuffer_binding_descriptor_indices_vertex_.up_to_date = false;
    }
    if (texture_count_pixel && cbuffer_binding_descriptor_indices_pixel_.up_to_date &&
        (current_texture_layout_uid_pixel_ != texture_layout_uid_pixel ||
         !texture_cache_->IsActiveTextureSRVKeysUpToDate(current_texture_srv_keys_pixel_.data(),
                                                         textures_pixel->data(),
                                                         texture_count_pixel))) {
      cbuffer_binding_descriptor_indices_pixel_.up_to_date = false;
    }

    if ((sampler_count_vertex && !cbuffer_binding_descriptor_indices_vertex_.up_to_date) ||
        (sampler_count_pixel && !cbuffer_binding_descriptor_indices_pixel_.up_to_date)) {
      for (u32 i = 0; i < 2; ++i) {
        if (i) {
          // After an overflow, sampler indices are undefined even if heap creation fails.
          cbuffer_binding_descriptor_indices_vertex_.up_to_date = false;
          cbuffer_binding_descriptor_indices_pixel_.up_to_date = false;
          ID3D12DescriptorHeap* sampler_heap_new;
          if (!sampler_bindless_heaps_overflowed_.empty() &&
              sampler_bindless_heaps_overflowed_.front().second <= submission_completed_) {
            sampler_heap_new = sampler_bindless_heaps_overflowed_.front().first;
            sampler_bindless_heaps_overflowed_.pop_front();
          } else {
            D3D12_DESCRIPTOR_HEAP_DESC sampler_heap_new_desc;
            sampler_heap_new_desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
            sampler_heap_new_desc.NumDescriptors = kSamplerHeapSize;
            sampler_heap_new_desc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
            sampler_heap_new_desc.NodeMask = 0;
            if (FAILED(device->CreateDescriptorHeap(&sampler_heap_new_desc,
                                                    IID_PPV_ARGS(&sampler_heap_new)))) {
              REXGPU_FAIL(false,
                          "Failed to create a new bindless sampler descriptor heap "
                          "after an overflow of the previous one");
            }
          }
          // The heap changes only after successful creation, so failure leaves values defined.
          sampler_bindless_heaps_overflowed_.push_back(
              std::make_pair(sampler_bindless_heap_current_, submission_current_));
          sampler_bindless_heap_current_ = sampler_heap_new;
          sampler_bindless_heap_cpu_start_ =
              sampler_bindless_heap_current_->GetCPUDescriptorHandleForHeapStart();
          sampler_bindless_heap_gpu_start_ =
              sampler_bindless_heap_current_->GetGPUDescriptorHandleForHeapStart();
          sampler_bindless_heap_allocated_ = 0;
          // The heap only holds texture cache samplers, so invalidate all of them.
          texture_cache_bindless_sampler_map_.clear();
          deferred_command_list_.SetDescriptorHeaps(view_bindless_heap_,
                                                    sampler_bindless_heap_current_);
          current_graphics_root_up_to_date_ &= ~(1u << kRootParameterBindlessSamplerHeap);
        }
        bool samplers_overflowed = false;
        if (sampler_count_vertex && !cbuffer_binding_descriptor_indices_vertex_.up_to_date) {
          current_sampler_bindless_indices_vertex_.resize(
              std::max(current_sampler_bindless_indices_vertex_.size(), sampler_count_vertex));
          for (u32 j = 0; j < sampler_count_vertex; ++j) {
            D3D12TextureCache::SamplerParameters sampler_parameters = current_samplers_vertex_[j];
            u32 sampler_index;
            auto it = texture_cache_bindless_sampler_map_.find(sampler_parameters.value);
            if (it != texture_cache_bindless_sampler_map_.end()) {
              sampler_index = it->second;
            } else {
              if (sampler_bindless_heap_allocated_ >= kSamplerHeapSize) {
                samplers_overflowed = true;
                break;
              }
              sampler_index = sampler_bindless_heap_allocated_++;
              texture_cache_->WriteSampler(sampler_parameters,
                                           provider.OffsetSamplerDescriptor(
                                               sampler_bindless_heap_cpu_start_, sampler_index));
              texture_cache_bindless_sampler_map_.emplace(sampler_parameters.value, sampler_index);
            }
            current_sampler_bindless_indices_vertex_[j] = sampler_index;
          }
        }
        if (samplers_overflowed) {
          continue;
        }
        if (sampler_count_pixel && !cbuffer_binding_descriptor_indices_pixel_.up_to_date) {
          current_sampler_bindless_indices_pixel_.resize(
              std::max(current_sampler_bindless_indices_pixel_.size(), sampler_count_pixel));
          for (u32 j = 0; j < sampler_count_pixel; ++j) {
            D3D12TextureCache::SamplerParameters sampler_parameters = current_samplers_pixel_[j];
            u32 sampler_index;
            auto it = texture_cache_bindless_sampler_map_.find(sampler_parameters.value);
            if (it != texture_cache_bindless_sampler_map_.end()) {
              sampler_index = it->second;
            } else {
              if (sampler_bindless_heap_allocated_ >= kSamplerHeapSize) {
                samplers_overflowed = true;
                break;
              }
              sampler_index = sampler_bindless_heap_allocated_++;
              texture_cache_->WriteSampler(sampler_parameters,
                                           provider.OffsetSamplerDescriptor(
                                               sampler_bindless_heap_cpu_start_, sampler_index));
              texture_cache_bindless_sampler_map_.emplace(sampler_parameters.value, sampler_index);
            }
            current_sampler_bindless_indices_pixel_[j] = sampler_index;
          }
        }
        if (!samplers_overflowed) {
          break;
        }
      }
    }

    if (!cbuffer_binding_descriptor_indices_vertex_.up_to_date) {
      u32* descriptor_indices = reinterpret_cast<u32*>(constant_buffer_pool_->Request(
          frame_current_,
          std::max(texture_count_vertex + sampler_count_vertex, static_cast<size_t>(1)) *
              sizeof(u32),
          D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT, nullptr, nullptr,
          &cbuffer_binding_descriptor_indices_vertex_.address));
      if (!descriptor_indices) {
        return false;
      }
      for (size_t i = 0; i < texture_count_vertex; ++i) {
        const D3D12Shader::TextureBinding& texture = textures_vertex[i];
        descriptor_indices[texture.bindless_descriptor_index] =
            texture_cache_->GetActiveTextureBindlessSRVIndex(texture) -
            std::to_underlying(SystemBindlessView::kUnboundedSRVsStart);
      }
      current_texture_layout_uid_vertex_ = texture_layout_uid_vertex;
      if (texture_count_vertex) {
        current_texture_srv_keys_vertex_.resize(
            std::max(current_texture_srv_keys_vertex_.size(), texture_count_vertex));
        texture_cache_->WriteActiveTextureSRVKeys(current_texture_srv_keys_vertex_.data(),
                                                  textures_vertex.data(), texture_count_vertex);
      }
      for (size_t i = 0; i < sampler_count_vertex; ++i) {
        descriptor_indices[samplers_vertex[i].bindless_descriptor_index] =
            current_sampler_bindless_indices_vertex_[i];
      }
      cbuffer_binding_descriptor_indices_vertex_.up_to_date = true;
      current_graphics_root_up_to_date_ &= ~(1u << kRootParameterBindlessDescriptorIndicesVertex);
    }

    if (!cbuffer_binding_descriptor_indices_pixel_.up_to_date) {
      u32* descriptor_indices = reinterpret_cast<u32*>(constant_buffer_pool_->Request(
          frame_current_,
          std::max(texture_count_pixel + sampler_count_pixel, static_cast<size_t>(1)) * sizeof(u32),
          D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT, nullptr, nullptr,
          &cbuffer_binding_descriptor_indices_pixel_.address));
      if (!descriptor_indices) {
        return false;
      }
      for (size_t i = 0; i < texture_count_pixel; ++i) {
        const D3D12Shader::TextureBinding& texture = (*textures_pixel)[i];
        descriptor_indices[texture.bindless_descriptor_index] =
            texture_cache_->GetActiveTextureBindlessSRVIndex(texture) -
            std::to_underlying(SystemBindlessView::kUnboundedSRVsStart);
      }
      current_texture_layout_uid_pixel_ = texture_layout_uid_pixel;
      if (texture_count_pixel) {
        current_texture_srv_keys_pixel_.resize(
            std::max(current_texture_srv_keys_pixel_.size(), texture_count_pixel));
        texture_cache_->WriteActiveTextureSRVKeys(current_texture_srv_keys_pixel_.data(),
                                                  textures_pixel->data(), texture_count_pixel);
      }
      for (size_t i = 0; i < sampler_count_pixel; ++i) {
        descriptor_indices[(*samplers_pixel)[i].bindless_descriptor_index] =
            current_sampler_bindless_indices_pixel_[i];
      }
      cbuffer_binding_descriptor_indices_pixel_.up_to_date = true;
      current_graphics_root_up_to_date_ &= ~(1u << kRootParameterBindlessDescriptorIndicesPixel);
    }
  } else {
    bool write_textures_vertex =
        texture_count_vertex && (!bindful_textures_written_vertex_ ||
                                 current_texture_layout_uid_vertex_ != texture_layout_uid_vertex ||
                                 !texture_cache_->IsActiveTextureSRVKeysUpToDate(
                                     current_texture_srv_keys_vertex_.data(),
                                     textures_vertex.data(), texture_count_vertex));
    bool write_textures_pixel =
        texture_count_pixel &&
        (!bindful_textures_written_pixel_ ||
         current_texture_layout_uid_pixel_ != texture_layout_uid_pixel ||
         !texture_cache_->IsActiveTextureSRVKeysUpToDate(
             current_texture_srv_keys_pixel_.data(), textures_pixel->data(), texture_count_pixel));
    bool write_samplers_vertex = sampler_count_vertex && !bindful_samplers_written_vertex_;
    bool write_samplers_pixel = sampler_count_pixel && !bindful_samplers_written_pixel_;
    bool edram_rov_used =
        render_target_cache_->GetPath() == RenderTargetCache::Path::kPixelShaderInterlock;

    size_t view_count_partial_update = 0;
    if (write_textures_vertex) {
      view_count_partial_update += texture_count_vertex;
    }
    if (write_textures_pixel) {
      view_count_partial_update += texture_count_pixel;
    }
    // 4 descriptors for shared memory SRV, null UAV, null SRV and shared memory UAV.
    size_t view_count_full_update = 4 + texture_count_vertex + texture_count_pixel;
    if (edram_rov_used) {
      // 2 more for the EDRAM UAV in both tables.
      view_count_full_update += 2;
    }
    D3D12_CPU_DESCRIPTOR_HANDLE view_cpu_handle;
    D3D12_GPU_DESCRIPTOR_HANDLE view_gpu_handle;
    u32 descriptor_size_view = provider.GetViewDescriptorSize();
    u64 view_heap_index = RequestViewBindfulDescriptors(
        draw_view_bindful_heap_index_, static_cast<u32>(view_count_partial_update),
        static_cast<u32>(view_count_full_update), view_cpu_handle, view_gpu_handle);
    if (view_heap_index == gpu::d3d12::D3D12DescriptorHeapPool::kHeapIndexInvalid) {
      REXGPU_FAIL(false, "Failed to allocate view descriptors");
    }
    size_t sampler_count_partial_update = 0;
    if (write_samplers_vertex) {
      sampler_count_partial_update += sampler_count_vertex;
    }
    if (write_samplers_pixel) {
      sampler_count_partial_update += sampler_count_pixel;
    }
    D3D12_CPU_DESCRIPTOR_HANDLE sampler_cpu_handle = {};
    D3D12_GPU_DESCRIPTOR_HANDLE sampler_gpu_handle = {};
    u32 descriptor_size_sampler = provider.GetSamplerDescriptorSize();
    u64 sampler_heap_index = gpu::d3d12::D3D12DescriptorHeapPool::kHeapIndexInvalid;
    if (sampler_count_vertex != 0 || sampler_count_pixel != 0) {
      sampler_heap_index = RequestSamplerBindfulDescriptors(
          draw_sampler_bindful_heap_index_, static_cast<u32>(sampler_count_partial_update),
          static_cast<u32>(sampler_count_vertex + sampler_count_pixel), sampler_cpu_handle,
          sampler_gpu_handle);
      if (sampler_heap_index == gpu::d3d12::D3D12DescriptorHeapPool::kHeapIndexInvalid) {
        REXGPU_FAIL(false, "Failed to allocate sampler descriptors");
      }
    }
    if (draw_view_bindful_heap_index_ != view_heap_index) {
      write_textures_vertex = texture_count_vertex != 0;
      write_textures_pixel = texture_count_pixel != 0;
      bindful_textures_written_vertex_ = false;
      bindful_textures_written_pixel_ = false;
      gpu_handle_shared_memory_srv_and_edram_ = view_gpu_handle;
      shared_memory_->WriteRawSRVDescriptor(view_cpu_handle);
      view_cpu_handle.ptr += descriptor_size_view;
      view_gpu_handle.ptr += descriptor_size_view;
      gpu::d3d12::objects::CreateBufferRawUAV(device, view_cpu_handle, nullptr, 0);
      view_cpu_handle.ptr += descriptor_size_view;
      view_gpu_handle.ptr += descriptor_size_view;
      if (edram_rov_used) {
        render_target_cache_->WriteEDRAMUintPow2UAVDescriptor(view_cpu_handle, 2);
        view_cpu_handle.ptr += descriptor_size_view;
        view_gpu_handle.ptr += descriptor_size_view;
      }
      gpu_handle_shared_memory_uav_and_edram_ = view_gpu_handle;
      gpu::d3d12::objects::CreateBufferRawSRV(device, view_cpu_handle, nullptr, 0);
      view_cpu_handle.ptr += descriptor_size_view;
      view_gpu_handle.ptr += descriptor_size_view;
      shared_memory_->WriteRawUAVDescriptor(view_cpu_handle);
      view_cpu_handle.ptr += descriptor_size_view;
      view_gpu_handle.ptr += descriptor_size_view;
      if (edram_rov_used) {
        render_target_cache_->WriteEDRAMUintPow2UAVDescriptor(view_cpu_handle, 2);
        view_cpu_handle.ptr += descriptor_size_view;
        view_gpu_handle.ptr += descriptor_size_view;
      }
      current_graphics_root_up_to_date_ &= ~(1u << kRootParameterBindfulSharedMemoryAndEDRAM);
    }
    if (sampler_heap_index != gpu::d3d12::D3D12DescriptorHeapPool::kHeapIndexInvalid &&
        draw_sampler_bindful_heap_index_ != sampler_heap_index) {
      write_samplers_vertex = sampler_count_vertex != 0;
      write_samplers_pixel = sampler_count_pixel != 0;
      bindful_samplers_written_vertex_ = false;
      bindful_samplers_written_pixel_ = false;
    }

    if (write_textures_vertex) {
      REX_ASSERT(current_graphics_root_bindful_extras_.textures_vertex !=
                 RootBindfulExtraParameterIndices::kUnavailable);
      gpu_handle_textures_vertex_ = view_gpu_handle;
      for (size_t i = 0; i < texture_count_vertex; ++i) {
        texture_cache_->WriteActiveTextureBindfulSRV(textures_vertex[i], view_cpu_handle);
        view_cpu_handle.ptr += descriptor_size_view;
        view_gpu_handle.ptr += descriptor_size_view;
      }
      current_texture_layout_uid_vertex_ = texture_layout_uid_vertex;
      current_texture_srv_keys_vertex_.resize(
          std::max(current_texture_srv_keys_vertex_.size(), texture_count_vertex));
      texture_cache_->WriteActiveTextureSRVKeys(current_texture_srv_keys_vertex_.data(),
                                                textures_vertex.data(), texture_count_vertex);
      bindful_textures_written_vertex_ = true;
      current_graphics_root_up_to_date_ &=
          ~(1u << current_graphics_root_bindful_extras_.textures_vertex);
    }
    if (write_textures_pixel) {
      REX_ASSERT(current_graphics_root_bindful_extras_.textures_pixel !=
                 RootBindfulExtraParameterIndices::kUnavailable);
      gpu_handle_textures_pixel_ = view_gpu_handle;
      for (size_t i = 0; i < texture_count_pixel; ++i) {
        texture_cache_->WriteActiveTextureBindfulSRV((*textures_pixel)[i], view_cpu_handle);
        view_cpu_handle.ptr += descriptor_size_view;
        view_gpu_handle.ptr += descriptor_size_view;
      }
      current_texture_layout_uid_pixel_ = texture_layout_uid_pixel;
      current_texture_srv_keys_pixel_.resize(
          std::max(current_texture_srv_keys_pixel_.size(), texture_count_pixel));
      texture_cache_->WriteActiveTextureSRVKeys(current_texture_srv_keys_pixel_.data(),
                                                textures_pixel->data(), texture_count_pixel);
      bindful_textures_written_pixel_ = true;
      current_graphics_root_up_to_date_ &=
          ~(1u << current_graphics_root_bindful_extras_.textures_pixel);
    }
    if (write_samplers_vertex) {
      REX_ASSERT(current_graphics_root_bindful_extras_.samplers_vertex !=
                 RootBindfulExtraParameterIndices::kUnavailable);
      gpu_handle_samplers_vertex_ = sampler_gpu_handle;
      for (size_t i = 0; i < sampler_count_vertex; ++i) {
        texture_cache_->WriteSampler(current_samplers_vertex_[i], sampler_cpu_handle);
        sampler_cpu_handle.ptr += descriptor_size_sampler;
        sampler_gpu_handle.ptr += descriptor_size_sampler;
      }
      bindful_samplers_written_vertex_ = true;
      current_graphics_root_up_to_date_ &=
          ~(1u << current_graphics_root_bindful_extras_.samplers_vertex);
    }
    if (write_samplers_pixel) {
      REX_ASSERT(current_graphics_root_bindful_extras_.samplers_pixel !=
                 RootBindfulExtraParameterIndices::kUnavailable);
      gpu_handle_samplers_pixel_ = sampler_gpu_handle;
      for (size_t i = 0; i < sampler_count_pixel; ++i) {
        texture_cache_->WriteSampler(current_samplers_pixel_[i], sampler_cpu_handle);
        sampler_cpu_handle.ptr += descriptor_size_sampler;
        sampler_gpu_handle.ptr += descriptor_size_sampler;
      }
      bindful_samplers_written_pixel_ = true;
      current_graphics_root_up_to_date_ &=
          ~(1u << current_graphics_root_bindful_extras_.samplers_pixel);
    }

    draw_view_bindful_heap_index_ = view_heap_index;
    if (sampler_heap_index != gpu::d3d12::D3D12DescriptorHeapPool::kHeapIndexInvalid) {
      draw_sampler_bindful_heap_index_ = sampler_heap_index;
    }
  }

  if (!(current_graphics_root_up_to_date_ & (1u << root_parameter_fetch_constants))) {
    deferred_command_list_.D3DSetGraphicsRootConstantBufferView(root_parameter_fetch_constants,
                                                                cbuffer_binding_fetch_.address);
    current_graphics_root_up_to_date_ |= 1u << root_parameter_fetch_constants;
  }
  if (!(current_graphics_root_up_to_date_ & (1u << root_parameter_float_constants_vertex))) {
    deferred_command_list_.D3DSetGraphicsRootConstantBufferView(
        root_parameter_float_constants_vertex, cbuffer_binding_float_vertex_.address);
    current_graphics_root_up_to_date_ |= 1u << root_parameter_float_constants_vertex;
  }
  if (!(current_graphics_root_up_to_date_ & (1u << root_parameter_float_constants_pixel))) {
    deferred_command_list_.D3DSetGraphicsRootConstantBufferView(
        root_parameter_float_constants_pixel, cbuffer_binding_float_pixel_.address);
    current_graphics_root_up_to_date_ |= 1u << root_parameter_float_constants_pixel;
  }
  if (!(current_graphics_root_up_to_date_ & (1u << root_parameter_system_constants))) {
    deferred_command_list_.D3DSetGraphicsRootConstantBufferView(root_parameter_system_constants,
                                                                cbuffer_binding_system_.address);
    current_graphics_root_up_to_date_ |= 1u << root_parameter_system_constants;
  }
  if (!(current_graphics_root_up_to_date_ & (1u << root_parameter_bool_loop_constants))) {
    deferred_command_list_.D3DSetGraphicsRootConstantBufferView(root_parameter_bool_loop_constants,
                                                                cbuffer_binding_bool_loop_.address);
    current_graphics_root_up_to_date_ |= 1u << root_parameter_bool_loop_constants;
  }
  if (!(current_graphics_root_up_to_date_ &
        (1u << root_parameter_shared_memory_and_bindful_edram))) {
    REX_ASSERT(current_shared_memory_binding_is_uav_.has_value());
    D3D12_GPU_DESCRIPTOR_HANDLE gpu_handle_shared_memory_and_bindful_edram;
    if (bindless_resources_used_) {
      gpu_handle_shared_memory_and_bindful_edram = provider.OffsetViewDescriptor(
          view_bindless_heap_gpu_start_,
          static_cast<u32>(current_shared_memory_binding_is_uav_.value()
                               ? SystemBindlessView ::kNullRawSRVAndSharedMemoryRawUAVStart
                               : SystemBindlessView ::kSharedMemoryRawSRVAndNullRawUAVStart));
    } else {
      gpu_handle_shared_memory_and_bindful_edram = current_shared_memory_binding_is_uav_.value()
                                                       ? gpu_handle_shared_memory_uav_and_edram_
                                                       : gpu_handle_shared_memory_srv_and_edram_;
    }
    deferred_command_list_.D3DSetGraphicsRootDescriptorTable(
        root_parameter_shared_memory_and_bindful_edram, gpu_handle_shared_memory_and_bindful_edram);
    current_graphics_root_up_to_date_ |= 1u << root_parameter_shared_memory_and_bindful_edram;
  }
  if (bindless_resources_used_) {
    if (!(current_graphics_root_up_to_date_ &
          (1u << kRootParameterBindlessDescriptorIndicesPixel))) {
      deferred_command_list_.D3DSetGraphicsRootConstantBufferView(
          kRootParameterBindlessDescriptorIndicesPixel,
          cbuffer_binding_descriptor_indices_pixel_.address);
      current_graphics_root_up_to_date_ |= 1u << kRootParameterBindlessDescriptorIndicesPixel;
    }
    if (!(current_graphics_root_up_to_date_ &
          (1u << kRootParameterBindlessDescriptorIndicesVertex))) {
      deferred_command_list_.D3DSetGraphicsRootConstantBufferView(
          kRootParameterBindlessDescriptorIndicesVertex,
          cbuffer_binding_descriptor_indices_vertex_.address);
      current_graphics_root_up_to_date_ |= 1u << kRootParameterBindlessDescriptorIndicesVertex;
    }
    if (!(current_graphics_root_up_to_date_ & (1u << kRootParameterBindlessSamplerHeap))) {
      deferred_command_list_.D3DSetGraphicsRootDescriptorTable(kRootParameterBindlessSamplerHeap,
                                                               sampler_bindless_heap_gpu_start_);
      current_graphics_root_up_to_date_ |= 1u << kRootParameterBindlessSamplerHeap;
    }
    if (!(current_graphics_root_up_to_date_ & (1u << kRootParameterBindlessViewHeap))) {
      deferred_command_list_.D3DSetGraphicsRootDescriptorTable(kRootParameterBindlessViewHeap,
                                                               view_bindless_heap_gpu_start_);
      current_graphics_root_up_to_date_ |= 1u << kRootParameterBindlessViewHeap;
    }
  } else {
    u32 extra_index;
    extra_index = current_graphics_root_bindful_extras_.textures_pixel;
    if (extra_index != RootBindfulExtraParameterIndices::kUnavailable &&
        !(current_graphics_root_up_to_date_ & (1u << extra_index))) {
      deferred_command_list_.D3DSetGraphicsRootDescriptorTable(extra_index,
                                                               gpu_handle_textures_pixel_);
      current_graphics_root_up_to_date_ |= 1u << extra_index;
    }
    extra_index = current_graphics_root_bindful_extras_.samplers_pixel;
    if (extra_index != RootBindfulExtraParameterIndices::kUnavailable &&
        !(current_graphics_root_up_to_date_ & (1u << extra_index))) {
      deferred_command_list_.D3DSetGraphicsRootDescriptorTable(extra_index,
                                                               gpu_handle_samplers_pixel_);
      current_graphics_root_up_to_date_ |= 1u << extra_index;
    }
    extra_index = current_graphics_root_bindful_extras_.textures_vertex;
    if (extra_index != RootBindfulExtraParameterIndices::kUnavailable &&
        !(current_graphics_root_up_to_date_ & (1u << extra_index))) {
      deferred_command_list_.D3DSetGraphicsRootDescriptorTable(extra_index,
                                                               gpu_handle_textures_vertex_);
      current_graphics_root_up_to_date_ |= 1u << extra_index;
    }
    extra_index = current_graphics_root_bindful_extras_.samplers_vertex;
    if (extra_index != RootBindfulExtraParameterIndices::kUnavailable &&
        !(current_graphics_root_up_to_date_ & (1u << extra_index))) {
      deferred_command_list_.D3DSetGraphicsRootDescriptorTable(extra_index,
                                                               gpu_handle_samplers_vertex_);
      current_graphics_root_up_to_date_ |= 1u << extra_index;
    }
  }

  return true;
}

void D3D12CommandProcessor::EvictOldReadbackBuffers(
    std::unordered_map<u64, ReadbackBuffer>& buffer_map) const {
  if (buffer_map.empty()) {
    return;
  }
  const u64 eviction_frame_floor = (frame_current_ > kReadbackBufferEvictionAgeFrames)
                                       ? (frame_current_ - kReadbackBufferEvictionAgeFrames)
                                       : 0;
  for (auto it = buffer_map.begin(); it != buffer_map.end();) {
    ReadbackBuffer& readback = it->second;
    bool evict =
        buffer_map.size() > kMaxReadbackBuffers || readback.last_used_frame < eviction_frame_floor;
    if (!evict) {
      ++it;
      continue;
    }
    for (u32 i = 0; i < 2; ++i) {
      if (readback.buffers[i]) {
        if (readback.mapped_data[i]) {
          readback.buffers[i]->Unmap(0, nullptr);
        }
        readback.buffers[i]->Release();
      }
      readback.buffers[i] = nullptr;
      readback.mapped_data[i] = nullptr;
      readback.sizes[i] = 0;
      readback.submission_written[i] = 0;
      readback.written_size[i] = 0;
    }
    it = buffer_map.erase(it);
  }
}

ID3D12Resource* D3D12CommandProcessor::RequestReadbackBuffer(u32 size) {
  if (size == 0) {
    return nullptr;
  }
  size = rex::RoundUpPow2(size, kReadbackBufferSizeIncrement);
  if (size > readback_buffer_size_) {
    const gpu::d3d12::D3D12Provider& provider = GetD3D12Provider();
    ID3D12Device* device = provider.GetDevice();
    D3D12_RESOURCE_DESC buffer_desc;
    gpu::d3d12::objects::FillBufferResourceDesc(buffer_desc, size, D3D12_RESOURCE_FLAG_NONE);
    ID3D12Resource* buffer;
    if (FAILED(device->CreateCommittedResource(
            &gpu::d3d12::objects::kHeapPropertiesReadback, provider.GetHeapFlagCreateNotZeroed(),
            &buffer_desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&buffer)))) {
      REXGPU_FAIL(nullptr, "Failed to create a {} MB readback buffer", size >> 20);
    }
    if (readback_buffer_ != nullptr) {
      readback_buffer_->Release();
    }
    readback_buffer_ = buffer;
    readback_buffer_size_ = size;
  }
  return readback_buffer_;
}

bool D3D12CommandProcessor::InitializeOcclusionQueryResources() {
  active_occlusion_query_ = {};
  occlusion_query_cursor_ = 0;
  occlusion_query_resources_available_ = false;
  occlusion_query_heap_.Reset();
  occlusion_query_readback_.Reset();
  occlusion_query_readback_mapping_ = nullptr;

  ID3D12Device* device = GetD3D12Provider().GetDevice();
  if (!device) {
    return false;
  }

  D3D12_QUERY_HEAP_DESC heap_desc;
  heap_desc.Type = D3D12_QUERY_HEAP_TYPE_OCCLUSION;
  heap_desc.Count = kMaxOcclusionQueries;
  heap_desc.NodeMask = 0;
  if (FAILED(device->CreateQueryHeap(&heap_desc, IID_PPV_ARGS(&occlusion_query_heap_)))) {
    REXGPU_WARN(
        "D3D12CommandProcessor: Failed to create occlusion query heap, using fake sample counts");
    return false;
  }

  D3D12_RESOURCE_DESC buffer_desc;
  gpu::d3d12::objects::FillBufferResourceDesc(buffer_desc, sizeof(u64) * kMaxOcclusionQueries,
                                              D3D12_RESOURCE_FLAG_NONE);
  if (FAILED(device->CreateCommittedResource(&gpu::d3d12::objects::kHeapPropertiesReadback,
                                             GetD3D12Provider().GetHeapFlagCreateNotZeroed(),
                                             &buffer_desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                             IID_PPV_ARGS(&occlusion_query_readback_)))) {
    REXGPU_WARN(
        "D3D12CommandProcessor: Failed to allocate occlusion query readback buffer, using fake "
        "sample counts");
    occlusion_query_heap_.Reset();
    return false;
  }

  D3D12_RANGE read_range = {0, sizeof(u64) * kMaxOcclusionQueries};
  void* mapping = nullptr;
  if (FAILED(occlusion_query_readback_->Map(0, &read_range, &mapping))) {
    REXGPU_WARN(
        "D3D12CommandProcessor: Failed to map occlusion query readback buffer, using fake sample "
        "counts");
    occlusion_query_readback_.Reset();
    occlusion_query_heap_.Reset();
    return false;
  }

  occlusion_query_readback_mapping_ = reinterpret_cast<u64*>(mapping);
  occlusion_query_resources_available_ = true;
  return true;
}

void D3D12CommandProcessor::ShutdownOcclusionQueryResources() {
  DisableHostOcclusionQueries();

  if (occlusion_query_readback_ && occlusion_query_readback_mapping_) {
    occlusion_query_readback_->Unmap(0, nullptr);
  }
  occlusion_query_readback_mapping_ = nullptr;
  occlusion_query_readback_.Reset();
  occlusion_query_heap_.Reset();
}

void D3D12CommandProcessor::DisableHostOcclusionQueries() {
  if (active_occlusion_query_.valid && occlusion_query_heap_) {
    u32 host_index = active_occlusion_query_.host_index;
    // Clear before EndSubmission so its safety net does not issue a second EndQuery.
    active_occlusion_query_ = {};
    if (BeginSubmission(true)) {
      deferred_command_list_.D3DEndQuery(occlusion_query_heap_.Get(), D3D12_QUERY_TYPE_OCCLUSION,
                                         host_index);
      EndSubmission(false);
    }
  } else {
    active_occlusion_query_ = {};
  }
  occlusion_query_cursor_ = 0;
  occlusion_query_resources_available_ = false;
}

bool D3D12CommandProcessor::BeginGuestOcclusionQuery(u32 sample_count_address) {
  if (!GetXenosSettings().occlusion_query_enable.Get() || !occlusion_query_resources_available_) {
    return false;
  }
  if (active_occlusion_query_.valid) {
    REXGPU_WARN(
        "D3D12CommandProcessor: Occlusion query begin issued while another query is active");
    DisableHostOcclusionQueries();
    return false;
  }

  u32 host_index = 0;
  if (!AcquireOcclusionQueryIndex(host_index)) {
    return false;
  }
  if (!BeginSubmission(true)) {
    return false;
  }

  deferred_command_list_.D3DBeginQuery(occlusion_query_heap_.Get(), D3D12_QUERY_TYPE_OCCLUSION,
                                       host_index);
  active_occlusion_query_.sample_count_address = sample_count_address;
  active_occlusion_query_.host_index = host_index;
  active_occlusion_query_.valid = true;
  return true;
}

bool D3D12CommandProcessor::EndGuestOcclusionQuery(xenos::DepthSampleCounts* sample_counts) {
  if (!GetXenosSettings().occlusion_query_enable.Get() || !occlusion_query_resources_available_ ||
      !active_occlusion_query_.valid || !occlusion_query_heap_ || !occlusion_query_readback_) {
    return false;
  }

  u32 host_index = active_occlusion_query_.host_index;
  active_occlusion_query_ = {};

  if (!BeginSubmission(true)) {
    return false;
  }

  deferred_command_list_.D3DEndQuery(occlusion_query_heap_.Get(), D3D12_QUERY_TYPE_OCCLUSION,
                                     host_index);
  deferred_command_list_.D3DResolveQueryData(
      occlusion_query_heap_.Get(), D3D12_QUERY_TYPE_OCCLUSION, host_index, 1,
      occlusion_query_readback_.Get(), sizeof(u64) * host_index);

  if (!EndSubmission(false)) {
    return false;
  }

  u64 query_submission = submission_current_ ? submission_current_ - 1 : 0;
  CheckSubmissionFence(query_submission);
  if (submission_completed_ < query_submission) {
    return false;
  }
  if (!occlusion_query_readback_mapping_) {
    return false;
  }

  u64 samples = occlusion_query_readback_mapping_[host_index];
  samples = NormalizeOcclusionSamples(samples);
  WriteGuestOcclusionResult(sample_counts, samples);
  return true;
}

u64 D3D12CommandProcessor::NormalizeOcclusionSamples(u64 samples) const {
  if (samples == 0 || !texture_cache_) {
    return samples;
  }
  u64 scale_x = texture_cache_->GetDrawResolutionScaleX();
  u64 scale_y = texture_cache_->GetDrawResolutionScaleY();
  u64 scale = scale_x * scale_y;
  if (scale <= 1) {
    return samples;
  }
  return (samples + (scale >> 1)) / scale;
}

void D3D12CommandProcessor::WriteGuestOcclusionResult(xenos::DepthSampleCounts* sample_counts,
                                                      u64 samples) {
  if (!sample_counts) {
    return;
  }
  u32 clamped = samples > static_cast<u64>(UINT32_MAX) ? UINT32_MAX : static_cast<u32>(samples);
  WriteSampleCounts(*sample_counts, clamped);
}

void D3D12CommandProcessor::WriteGammaRampSRV(bool is_pwl,
                                              D3D12_CPU_DESCRIPTOR_HANDLE handle) const {
  ID3D12Device* device = GetD3D12Provider().GetDevice();
  D3D12_SHADER_RESOURCE_VIEW_DESC desc;
  desc.Format = DXGI_FORMAT_R10G10B10A2_UNORM;
  desc.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
  desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  desc.Buffer.StructureByteStride = 0;
  desc.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_NONE;
  if (is_pwl) {
    desc.Format = DXGI_FORMAT_R16G16_UINT;
    desc.Buffer.FirstElement = 256 * 4 / 4;
    desc.Buffer.NumElements = 128 * 3;
  } else {
    desc.Format = DXGI_FORMAT_R10G10B10A2_UNORM;
    desc.Buffer.FirstElement = 0;
    desc.Buffer.NumElements = 256;
  }
  device->CreateShaderResourceView(gamma_ramp_buffer_.Get(), &desc, handle);
}

}  // namespace rex::gpu::d3d12
