// Stretches a texture resolved from a scene pass drawn smaller (Super Resolution of a tiled scene)
// back to its whole size, so draws that sample it with their own, unsqueezed coordinates (water
// reflecting the scene through its projected position) find the whole image. Texel x of the
// result shows the squeezed source at r x + offset (in source pixels, from pixel edges), filtered
// bilinearly.
//
// Build: fxc /nologo /T cs_5_1 /E main /O3 /Vn kDlssUnshrinkCS
//            /Fh bytecode/d3d12_5_1/dlss_unshrink_cs.h dlss_unshrink_cs.hlsl

cbuffer constants : register(b0) {
  uint2 xe_size;     // texture size in pixels
  float2 xe_ratio;   // squeezed over whole
  float2 xe_offset;  // where the squeezed image starts, source pixels
};

Texture2D<float4> xe_source : register(t0);
RWTexture2D<float4> xe_dest : register(u0);

float4 Texel(int2 p) {
  return xe_source.Load(int3(clamp(p, int2(0, 0), int2(xe_size) - 1), 0));
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  if (any(id.xy >= xe_size)) {
    return;
  }
  float2 position = (float2(id.xy) + 0.5) * xe_ratio + xe_offset - 0.5;
  int2 base = int2(floor(position));
  float2 f = position - float2(base);
  float4 top = lerp(Texel(base), Texel(base + int2(1, 0)), f.x);
  float4 bottom = lerp(Texel(base + int2(0, 1)), Texel(base + int2(1, 1)), f.x);
  xe_dest[id.xy] = lerp(top, bottom, f.y);
}
