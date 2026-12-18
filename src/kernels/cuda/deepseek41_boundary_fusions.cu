// Validated 2026-10-21 operator candidates; preserve the existing BF16 boundaries.
#include "strata/kernels/q8_1_finite.hpp"
#include <cuda_runtime.h>
#include <atomic>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include "strata/models/deepseek41/kernels.hpp"
namespace strata::models::deepseek41 {
namespace boundary_detail {
__device__ float sum_block(float v) {
    __shared__ float sums[8];
    for (int delta = 16; delta; delta >>= 1) v += __shfl_down_sync(0xffffffff, v, delta);
    if ((threadIdx.x & 31) == 0) sums[threadIdx.x >> 5] = v;
    __syncthreads();
    v = threadIdx.x < 8 ? sums[threadIdx.x] : 0;
    if (threadIdx.x < 32) for (int delta = 16; delta; delta >>= 1) v += __shfl_down_sync(0xffffffff, v, delta);
    return v;
}
__device__ float sum_block_32w(float v) {
    __shared__ float sums[32];
    for (int delta = 16; delta; delta >>= 1) v += __shfl_down_sync(0xffffffff, v, delta);
    if ((threadIdx.x & 31) == 0) sums[threadIdx.x >> 5] = v;
    __syncthreads();
    v = threadIdx.x < 32 ? sums[threadIdx.x] : 0.f;
    if (threadIdx.x < 32) for (int delta = 16; delta; delta >>= 1) v += __shfl_down_sync(0xffffffff, v, delta);
    return v;
}
__device__ float sigmoid(float x) { return x >= 0 ? 1.f / (1.f + expf(-x)) : expf(x) / (1.f + expf(x)); }
int grid(int64_t n){return int((n+255)/256<65535?(n+255)/256:65535);}
__global__ void rms_fused_kernel(const float* x, const float* weight, float* out, int width, float eps) {
    const int token = blockIdx.x;
    float square = 0;
    for (int col = threadIdx.x; col < width; col += blockDim.x) { const float v = x[int64_t(token) * width + col]; square += v * v; }
    square = sum_block(square);
    __shared__ float inverse;
    if (threadIdx.x == 0) inverse = rsqrtf(square / width + eps);
    __syncthreads();
    for (int col = threadIdx.x; col < width; col += blockDim.x)
        out[int64_t(token) * width + col] = __bfloat162float(__float2bfloat16_rn(x[int64_t(token) * width + col] * inverse * (weight ? weight[col] : 1.f)));
}

__global__ void hc_pre_fused_kernel(const float* x, const float* pre, float* out, int hidden, int64_t n) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(gridDim.x) * blockDim.x) {
        const int token = i / hidden, d = i % hidden;
        float sum = 0; for (int j = 0; j < 4; ++j) sum += pre[token * 4 + j] * x[(int64_t(token) * 4 + j) * hidden + d];
        out[i] = __bfloat162float(__float2bfloat16_rn(sum));
    }
}

__global__ void hc_post_fused_kernel(const float* x, const float* branch, const float* post, const float* comb,
                              float* out, int hidden, int64_t n) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(gridDim.x) * blockDim.x) {
        const int token = i / hidden, d = i % hidden;
        float copies[4]; for (int j = 0; j < 4; ++j) copies[j] = x[(int64_t(token) * 4 + j) * hidden + d];
        for (int destination = 0; destination < 4; ++destination) {
            float value = post[token * 4 + destination] * branch[i];
            for (int source = 0; source < 4; ++source) value += comb[token * 16 + source * 4 + destination] * copies[source];
            out[(int64_t(token) * 4 + destination) * hidden + d] = __bfloat162float(__float2bfloat16_rn(value));
        }
    }
}

__global__ void swiglu_fused_kernel(const float* gate, const float* up, const float* weights, float* out, int width, int64_t n, float limit, bool round_inputs) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(gridDim.x) * blockDim.x) {
        float g = gate[i], u = up[i];
        if (round_inputs) {
            g = __bfloat162float(__float2bfloat16_rn(g));
            u = __bfloat162float(__float2bfloat16_rn(u));
        }
        if (limit > 0) { g = fminf(g, limit); u = fminf(fmaxf(u, -limit), limit); }
        out[i] = __bfloat162float(__float2bfloat16_rn(g * sigmoid(g) * u * (weights ? weights[i / width] : 1.f)));
    }
}

template<int count>
__device__ void sum_columns(float (&values)[count]) {
    __shared__ float partial[count][8];
    for(int delta=16;delta;delta>>=1){
        #pragma unroll
        for(int j=0;j<count;++j)values[j]+=__shfl_down_sync(0xffffffff,values[j],delta);
    }
    if((threadIdx.x&31)==0){
        #pragma unroll
        for(int j=0;j<count;++j)partial[j][threadIdx.x>>5]=values[j];
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<count;++j)values[j]=threadIdx.x<(blockDim.x+31)/32?partial[j][threadIdx.x]:0.f;
    if(threadIdx.x<32)for(int delta=16;delta;delta>>=1){
        #pragma unroll
        for(int j=0;j<count;++j)values[j]+=__shfl_down_sync(0xffffffff,values[j],delta);
    }
}
__global__ void engram_gate_reduce_kernel(float* h, const float* kv, const float* qw, const float* kw,
                                  const uint8_t* image, int width) {
    const int t = blockIdx.x / 4, c = blockIdx.x % 4;
    float* x = h + int64_t(t * 4 + c) * width;
    const float* key = kv + int64_t(t * 5 + c) * width;
    float hh = 0, kk = 0, dot = 0;
    for (int d = threadIdx.x; d < width; d += blockDim.x) {
        hh += x[d] * x[d]; kk += key[d] * key[d];
        const float q=x[d]*qw[c*width+d];
        dot += (kw?q*kw[c*width+d]:q)*key[d];
    }
    __shared__ float sums[3], gate;
    float triple[3]={hh,kk,dot};sum_columns(triple);
    hh=triple[0];kk=triple[1];dot=triple[2];
    if(!threadIdx.x){sums[0]=hh;sums[1]=kk;}
    if (!threadIdx.x) {
        dot *= rsqrtf(sums[0] / width + 1e-20f) * rsqrtf(sums[1] / width + 1e-20f) * rsqrtf(float(width));
        float input = sqrtf(fmaxf(fabsf(dot), 1e-6f)); if (dot < 0) input = -input;
        gate = image && image[t] ? 0.f : sigmoid(input);
    }
    __syncthreads();
    const float* value = kv + int64_t(t * 5 + 4) * width;
    for (int d = threadIdx.x; d < width; d += blockDim.x) x[d] = __bfloat162float(__float2bfloat16_rn(x[d] + gate * value[d]));
}
__global__ void hc_split_warp_kernel(const float* mixes,const float* scale,const float* base,float* pre,float* post,float* comb,int tokens,float eps,int iterations){
 const int token=(blockIdx.x*blockDim.x+threadIdx.x)/16,lane=threadIdx.x%16;
 const unsigned mask=__ballot_sync(0xffffffff,token<tokens);if(token>=tokens)return;
 const float* x=mixes+token*24;
 if(lane<4){pre[token*4+lane]=sigmoid(x[lane]*scale[0]+base[lane])+eps;post[token*4+lane]=2.f*sigmoid(x[4+lane]*scale[1]+base[4+lane]);}
 float v=x[8+lane]*scale[2]+base[8+lane];const int row=lane/4,col=lane%4;
 float maximum=-INFINITY;
 #pragma unroll
 for(int i=0;i<4;++i)maximum=fmaxf(maximum,__shfl_sync(mask,v,row*4+i,16));
 v=expf(v-maximum);float sum=0;
 #pragma unroll
 for(int i=0;i<4;++i)sum+=__shfl_sync(mask,v,row*4+i,16);
 v=v/sum+eps;
 for(int it=0;it<iterations;++it){
  if(it){sum=eps;
   #pragma unroll
   for(int i=0;i<4;++i)sum+=__shfl_sync(mask,v,row*4+i,16);
   v/=sum;
  }
  sum=eps;
  #pragma unroll
  for(int i=0;i<4;++i)sum+=__shfl_sync(mask,v,i*4+col,16);
  v/=sum;
 }
 comb[token*16+lane]=v;
}

// Same per-thread column chain, block tree and output expression as rms_fused_kernel; the
// row stays in registers (all loads in flight at once). In-place safe: each thread reads its
// own columns before the barrier and writes them after.
template<int W>
__global__ void __launch_bounds__(256) rms_resident_kernel(const float* x, const float* __restrict__ weight, float* out, float eps) {
    constexpr int P = W / 256;
    const int token = blockIdx.x;
    const float* xr = x + int64_t(token) * W + threadIdx.x;
    float v[P], wv[P];
#pragma unroll
    for (int i = 0; i < P; ++i) v[i] = xr[i * 256];
#pragma unroll
    for (int i = 0; i < P; ++i) wv[i] = weight ? __ldg(weight + threadIdx.x + i * 256) : 1.f;
    float square = 0;
#pragma unroll
    for (int i = 0; i < P; ++i) square += v[i] * v[i];
    square = sum_block(square);
    __shared__ float inverse;
    if (threadIdx.x == 0) inverse = rsqrtf(square / W + eps);
    __syncthreads();
    const float inv = inverse;
    float* o = out + int64_t(token) * W + threadIdx.x;
#pragma unroll
    for (int i = 0; i < P; ++i) o[i * 256] = __bfloat162float(__float2bfloat16_rn(v[i] * inv * wv[i]));
}
// rms_resident_kernel plus the Q8_1 quantization of its output: warp w at step i holds elements w*32 + 256 i .. +31,
// one Q8_1 block. native_quantize_q8_1 is compiled with --use_fast_math (this file is not), so its block expression is
// spelled out here in the same PTX: ftz abs/max/add butterflies, div.approx.ftz for d and x/d, roundf as
// cvt.rzi(add.rz.ftz(v, copysign(0.5, v))). Bitwise the same blocks (checked against the two-kernel sequence).
__device__ __forceinline__ float fm_add(float a, float b) { float r; asm("add.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float fm_max(float a, float b) { float r; asm("max.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float fm_abs(float a) { float r; asm("abs.ftz.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
__device__ __forceinline__ float fm_div(float a, float b) { float r; asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float fm_round(float v) {
    float t, r; const float half = copysignf(0.5f, v);
    asm("add.rz.ftz.f32 %0, %1, %2;" : "=f"(t) : "f"(v), "f"(half));
    asm("cvt.rzi.f32.f32 %0, %1;" : "=f"(r) : "f"(t));
    return r;
}
__device__ __forceinline__ void q8_block_store(float xi, int lane, uint8_t* block) {
    float amax = fm_abs(xi), sum = xi;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) amax = fm_max(amax, __shfl_xor_sync(0xffffffff, amax, offset, 32));
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) sum = fm_add(sum, __shfl_xor_sync(0xffffffff, sum, offset, 32));
    float d = fm_div(amax, 127.0f);
    d = fm_abs(d) > strata::kernels::kHalfMax ? copysignf(strata::kernels::kHalfMax, d) : d;
    int8_t q = 0;
    if (amax != 0.0f) {
        const float r = fm_round(fm_div(xi, d));
        q = int8_t(r > 127.0f ? 127.0f : r < -127.0f ? -127.0f : r);
    }
    block[4 + lane] = uint8_t(q);
    if (lane == 0) *reinterpret_cast<half2*>(block) = strata::kernels::q8_1_ds(d, sum);
}
template<int W>
__global__ void __launch_bounds__(256) rms_resident_q8_kernel(const float* x, const float* __restrict__ weight, float* out,
                                                              uint8_t* q8, float eps) {
    constexpr int P = W / 256;
    const int token = blockIdx.x;
    const float* xr = x + int64_t(token) * W + threadIdx.x;
    float v[P], wv[P];
#pragma unroll
    for (int i = 0; i < P; ++i) v[i] = xr[i * 256];
#pragma unroll
    for (int i = 0; i < P; ++i) wv[i] = weight ? __ldg(weight + threadIdx.x + i * 256) : 1.f;
    float square = 0;
#pragma unroll
    for (int i = 0; i < P; ++i) square += v[i] * v[i];
    square = sum_block(square);
    __shared__ float inverse;
    if (threadIdx.x == 0) inverse = rsqrtf(square / W + eps);
    __syncthreads();
    const float inv = inverse;
    float* o = out + int64_t(token) * W + threadIdx.x;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    uint8_t* row = q8 + int64_t(token) * (W / 32) * 36;
#pragma unroll
    for (int i = 0; i < P; ++i) {
        const float xi = __bfloat162float(__float2bfloat16_rn(v[i] * inv * wv[i]));
        o[i * 256] = xi;
        q8_block_store(xi, lane, row + (warp + 8 * i) * 36);
    }
}
// Fused hc_pre_bf16 + rms_resident_q8 for Decode (width=5120): bit-exact with hc_pre_bf16_gpu + rms_bf16_q8_gpu,
// eliminates intermediate work.x DRAM write+read and cuts 80 kernel launches/step.
template<int W>
__global__ void __launch_bounds__(256) hc_pre_rms_resident_q8_kernel(const float* __restrict__ h, const float* __restrict__ pre,
                                                                     const float* __restrict__ weight, float* __restrict__ out,
                                                                     uint8_t* __restrict__ q8, float eps) {
    constexpr int P = W / 256;
    const int token = blockIdx.x;
    const float p0 = pre[token * 4 + 0], p1 = pre[token * 4 + 1], p2 = pre[token * 4 + 2], p3 = pre[token * 4 + 3];
    const float* hb = h + int64_t(token) * 4 * W + threadIdx.x;
    float v[P], wv[P];
#pragma unroll
    for (int i = 0; i < P; ++i) {
        const int col = i * 256;
        float sum = 0.f;
        sum += p0 * hb[col];
        sum += p1 * hb[W + col];
        sum += p2 * hb[2 * W + col];
        sum += p3 * hb[3 * W + col];
        v[i] = __bfloat162float(__float2bfloat16_rn(sum));
    }
#pragma unroll
    for (int i = 0; i < P; ++i) wv[i] = weight ? __ldg(weight + threadIdx.x + i * 256) : 1.f;
    float square = 0.f;
#pragma unroll
    for (int i = 0; i < P; ++i) square += v[i] * v[i];
    square = sum_block(square);
    __shared__ float inverse;
    if (threadIdx.x == 0) inverse = rsqrtf(square / W + eps);
    __syncthreads();
    const float inv = inverse;
    float* o = out + int64_t(token) * W + threadIdx.x;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    uint8_t* row = q8 + int64_t(token) * (W / 32) * 36;
#pragma unroll
    for (int i = 0; i < P; ++i) {
        const float xi = __bfloat162float(__float2bfloat16_rn(v[i] * inv * wv[i]));
        o[i * 256] = xi;
        q8_block_store(xi, lane, row + (warp + 8 * i) * 36);
    }
}
// High-occupancy 1024-thread (32-warp) variant of hc_pre_rms_resident_q8 for Decode width=5120:
// 5 elements/thread (4x higher MLP, ~28 regs vs 64), exact 32-element Q8_1 block per warp.
template<int W>
__global__ void __launch_bounds__(1024, 1) hc_pre_rms_resident_q8_1024_kernel(
    const float* __restrict__ h, const float* __restrict__ pre, const float* __restrict__ weight,
    float* __restrict__ out, uint8_t* __restrict__ q8, float eps) {
    static_assert(W % 1024 == 0, "width must be multiple of 1024");
    constexpr int P = W / 1024;
    const int token = blockIdx.x;
    const float4 pv = __ldg(reinterpret_cast<const float4*>(pre + token * 4));
    const float* hb = h + int64_t(token) * 4 * W + threadIdx.x;
    float v[P], wv[P];
#pragma unroll
    for (int i = 0; i < P; ++i) {
        const int col = i * 1024;
        float sum = 0.f;
        sum += pv.x * __ldg(hb + col);
        sum += pv.y * __ldg(hb + W + col);
        sum += pv.z * __ldg(hb + 2 * W + col);
        sum += pv.w * __ldg(hb + 3 * W + col);
        v[i] = __bfloat162float(__float2bfloat16_rn(sum));
    }
#pragma unroll
    for (int i = 0; i < P; ++i) wv[i] = weight ? __ldg(weight + threadIdx.x + i * 1024) : 1.f;
    float square = 0.f;
#pragma unroll
    for (int i = 0; i < P; ++i) square += v[i] * v[i];
    square = sum_block_32w(square);
    __shared__ float inverse;
    if (threadIdx.x == 0) inverse = rsqrtf(square / W + eps);
    __syncthreads();
    const float inv = inverse;
    float* o = out + int64_t(token) * W + threadIdx.x;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    uint8_t* row = q8 + int64_t(token) * (W / 32) * 36;
#pragma unroll
    for (int i = 0; i < P; ++i) {
        const float xi = __bfloat162float(__float2bfloat16_rn(v[i] * inv * wv[i]));
        o[i * 1024] = xi;
        q8_block_store(xi, lane, row + (warp + 32 * i) * 36);
    }
}
// Fused Prefill hc_pre_hbf16 + rms_resident (width=5120) with optional BF16 copy (eliminates intermediate work.x
// DRAM write+read AND downstream bf_contig_vec4 conversion!). Uses 5x coalesced uint2 (4 BF16) reads & float4 stores.
template<int W>
__global__ void __launch_bounds__(256) hc_pre_rms_hbf16_kernel(
    const uint16_t* __restrict__ x_bf, const float* __restrict__ pre, const float* __restrict__ weight,
    float* __restrict__ out, uint16_t* __restrict__ out_bf, float eps) {
    static_assert(W % 1024 == 0, "width must be multiple of 1024");
    constexpr int P4 = W / 1024; // 5 float4s = 20 elements per thread
    const int token = blockIdx.x;
    const float4 pv = __ldg(reinterpret_cast<const float4*>(pre + int64_t(token) * 4));
    const uint2* h0 = reinterpret_cast<const uint2*>(x_bf + int64_t(token) * 4 * W) + threadIdx.x;
    constexpr int W4 = W >> 2;
    float4 v[P4];
    float square = 0.f;
#pragma unroll
    for (int i = 0; i < P4; ++i) {
        const int off = i * 256;
        const uint2 a0 = h0[off];
        const uint2 a1 = h0[W4 + off];
        const uint2 a2 = h0[2 * W4 + off];
        const uint2 a3 = h0[3 * W4 + off];
        float s0 = pv.x * __uint_as_float(a0.x << 16) + pv.y * __uint_as_float(a1.x << 16)
                 + pv.z * __uint_as_float(a2.x << 16) + pv.w * __uint_as_float(a3.x << 16);
        float s1 = pv.x * __uint_as_float(a0.x & 0xffff0000u) + pv.y * __uint_as_float(a1.x & 0xffff0000u)
                 + pv.z * __uint_as_float(a2.x & 0xffff0000u) + pv.w * __uint_as_float(a3.x & 0xffff0000u);
        float s2 = pv.x * __uint_as_float(a0.y << 16) + pv.y * __uint_as_float(a1.y << 16)
                 + pv.z * __uint_as_float(a2.y << 16) + pv.w * __uint_as_float(a3.y << 16);
        float s3 = pv.x * __uint_as_float(a0.y & 0xffff0000u) + pv.y * __uint_as_float(a1.y & 0xffff0000u)
                 + pv.z * __uint_as_float(a2.y & 0xffff0000u) + pv.w * __uint_as_float(a3.y & 0xffff0000u);
        const float2 r01 = __bfloat1622float2(__floats2bfloat162_rn(s0, s1));
        const float2 r23 = __bfloat1622float2(__floats2bfloat162_rn(s2, s3));
        v[i] = make_float4(r01.x, r01.y, r23.x, r23.y);
        square += r01.x * r01.x + r01.y * r01.y + r23.x * r23.x + r23.y * r23.y;
    }
    square = sum_block(square);
    __shared__ float inverse;
    if (threadIdx.x == 0) inverse = rsqrtf(square / W + eps);
    __syncthreads();
    const float inv = inverse;
    const float4* w4 = weight ? (reinterpret_cast<const float4*>(weight) + threadIdx.x) : nullptr;
    float4* o4 = reinterpret_cast<float4*>(out + int64_t(token) * W) + threadIdx.x;
    uint2* ob4 = out_bf ? (reinterpret_cast<uint2*>(out_bf + int64_t(token) * W) + threadIdx.x) : nullptr;
#pragma unroll
    for (int i = 0; i < P4; ++i) {
        const int off = i * 256;
        const float4 wv = w4 ? __ldg(w4 + off) : make_float4(1.f, 1.f, 1.f, 1.f);
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(v[i].x * inv * wv.x, v[i].y * inv * wv.y);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(v[i].z * inv * wv.z, v[i].w * inv * wv.w);
        const float2 f01 = __bfloat1622float2(b01), f23 = __bfloat1622float2(b23);
        o4[off] = make_float4(f01.x, f01.y, f23.x, f23.y);
        if (ob4) ob4[off] = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
    }
}
__global__ void hc_pre_hbf16_vec4_kernel(const uint16_t* __restrict__ x_bf, const float* __restrict__ pre,
                                         float* __restrict__ out, int hidden, int64_t n4) {
    const int h4 = hidden >> 2;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += int64_t(gridDim.x) * blockDim.x) {
        const int token = int(i / h4), d = int(i - int64_t(token) * h4) * 4;
        const float4 p = __ldg(reinterpret_cast<const float4*>(pre + int64_t(token) * 4));
        const float ps[4] = {p.x, p.y, p.z, p.w};
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        const uint16_t* base = x_bf + int64_t(token) * 4 * hidden + d;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint2 v = *reinterpret_cast<const uint2*>(base + int64_t(j) * hidden);
            s0 += ps[j] * __uint_as_float(v.x << 16);
            s1 += ps[j] * __uint_as_float(v.x & 0xffff0000u);
            s2 += ps[j] * __uint_as_float(v.y << 16);
            s3 += ps[j] * __uint_as_float(v.y & 0xffff0000u);
        }
        const float2 r01 = __bfloat1622float2(__floats2bfloat162_rn(s0, s1));
        const float2 r23 = __bfloat1622float2(__floats2bfloat162_rn(s2, s3));
        *reinterpret_cast<float4*>(out + i * 4) = make_float4(r01.x, r01.y, r23.x, r23.y);
    }
}
__global__ void hc_post_hbf16_vec4_kernel(const uint16_t* __restrict__ x_bf, const float* __restrict__ branch,
                                          const float* __restrict__ post, const float* __restrict__ comb,
                                          uint16_t* __restrict__ out_bf, int hidden, int64_t n4, bool round_branch) {
    const int h4 = hidden >> 2;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += int64_t(gridDim.x) * blockDim.x) {
        const int token = int(i / h4), d = int(i - int64_t(token) * h4) * 4;
        const uint16_t* base_in = x_bf + int64_t(token) * 4 * hidden + d;
        uint16_t* base_out = out_bf + int64_t(token) * 4 * hidden + d;
        float4 br = *reinterpret_cast<const float4*>(branch + i * 4);
        if (round_branch) {
            const float2 r01 = __bfloat1622float2(__floats2bfloat162_rn(br.x, br.y));
            const float2 r23 = __bfloat1622float2(__floats2bfloat162_rn(br.z, br.w));
            br = make_float4(r01.x, r01.y, r23.x, r23.y);
        }
        const float4 pv = __ldg(reinterpret_cast<const float4*>(post + int64_t(token) * 4));
        const float ps[4] = {pv.x, pv.y, pv.z, pv.w};
        const float* cm = comb + int64_t(token) * 16;
        float4 c[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint2 v = *reinterpret_cast<const uint2*>(base_in + int64_t(j) * hidden);
            c[j] = make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u),
                               __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
        }
#pragma unroll
        for (int dst = 0; dst < 4; ++dst) {
            const float p = ps[dst];
            float v0 = p * br.x, v1 = p * br.y, v2 = p * br.z, v3 = p * br.w;
#pragma unroll
            for (int src = 0; src < 4; ++src) {
                const float w = __ldg(cm + src * 4 + dst);
                v0 += w * c[src].x; v1 += w * c[src].y; v2 += w * c[src].z; v3 += w * c[src].w;
            }
            const __nv_bfloat162 r01 = __floats2bfloat162_rn(v0, v1);
            const __nv_bfloat162 r23 = __floats2bfloat162_rn(v2, v3);
            *reinterpret_cast<uint2*>(base_out + int64_t(dst) * hidden) = make_uint2(*reinterpret_cast<const uint32_t*>(&r01), *reinterpret_cast<const uint32_t*>(&r23));
        }
    }
}
__global__ void engram_gate_hbf16_reduce_kernel(uint16_t* __restrict__ h_bf, const float* __restrict__ kv,
                                                const float* __restrict__ qw, const float* __restrict__ kw,
                                                const uint8_t* __restrict__ image, int width) {
    const int t = blockIdx.x / 4, c = blockIdx.x % 4;
    uint16_t* x = h_bf + int64_t(t * 4 + c) * width;
    const float* key = kv + int64_t(t * 5 + c) * width;
    float hh = 0, kk = 0, dot = 0;
    for (int d = threadIdx.x; d < width; d += blockDim.x) {
        const float xv = __uint_as_float(uint32_t(x[d]) << 16);
        const float kv_d = key[d];
        hh += xv * xv; kk += kv_d * kv_d;
        const float q = xv * qw[c * width + d];
        dot += (kw ? q * kw[c * width + d] : q) * kv_d;
    }
    __shared__ float sums[3], gate;
    float triple[3] = {hh, kk, dot}; sum_columns(triple);
    hh = triple[0]; kk = triple[1]; dot = triple[2];
    if (!threadIdx.x) {
        sums[0] = hh; sums[1] = kk;
        dot *= rsqrtf(sums[0] / width + 1e-20f) * rsqrtf(sums[1] / width + 1e-20f) * rsqrtf(float(width));
        float input = sqrtf(fmaxf(fabsf(dot), 1e-6f)); if (dot < 0) input = -input;
        gate = image && image[t] ? 0.f : sigmoid(input);
    }
    __syncthreads();
    const float* value = kv + int64_t(t * 5 + 4) * width;
    for (int d = threadIdx.x; d < width; d += blockDim.x) {
        const float xv = __uint_as_float(uint32_t(x[d]) << 16);
        reinterpret_cast<__nv_bfloat16*>(x)[d] = __float2bfloat16_rn(xv + gate * value[d]);
    }
}
std::atomic<bool> rms_resident_enabled{true};
} // namespace boundary_detail
using namespace boundary_detail;
void rms_resident_set_enabled(bool value) { rms_resident_enabled.store(value); }
cudaError_t rms_bf16_gpu(const float* x, const float* w, float* out, int width, int tokens, float eps, cudaStream_t s) {
    if (width < 1 || tokens < 1 || eps <= 0) return cudaErrorInvalidValue;
    if (rms_resident_enabled.load()) {
        switch (width) {
            case 5120: rms_resident_kernel<5120><<<tokens,256,0,s>>>(x,w,out,eps); return cudaGetLastError();
            case 1280: rms_resident_kernel<1280><<<tokens,256,0,s>>>(x,w,out,eps); return cudaGetLastError();
            case 512: rms_resident_kernel<512><<<tokens,256,0,s>>>(x,w,out,eps); return cudaGetLastError();
            default: break;
        }
    }
    rms_fused_kernel<<<tokens,256,0,s>>>(x,w,out,width,eps); return cudaGetLastError();
}
cudaError_t rms_bf16_q8_gpu(const float* x, const float* w, float* out, void* q8, int width, int tokens, float eps, cudaStream_t s) {
    if (width < 1 || tokens < 1 || eps <= 0 || !q8 || !rms_resident_enabled.load()) return cudaErrorNotSupported;
    switch (width) {
        case 5120: rms_resident_q8_kernel<5120><<<tokens,256,0,s>>>(x,w,out,static_cast<uint8_t*>(q8),eps); return cudaGetLastError();
        case 1280: rms_resident_q8_kernel<1280><<<tokens,256,0,s>>>(x,w,out,static_cast<uint8_t*>(q8),eps); return cudaGetLastError();
        default: return cudaErrorNotSupported;
    }
}
cudaError_t hc_pre_rms_bf16_q8_gpu(const float* h, const float* pre, const float* w, float* out, void* q8, int width, int tokens, float eps, cudaStream_t s) {
    if (!h || !pre || !out || !q8 || width != 5120 || tokens < 1 || eps <= 0 || !rms_resident_enabled.load()) return cudaErrorNotSupported;
    static const bool use1024 = [] { const char* v = std::getenv("STRATA_DS41_HC_PRE_RMS_1024"); return !v || v[0] != '0'; }();
    if (use1024 && ((reinterpret_cast<uintptr_t>(pre) & 15) == 0))
        hc_pre_rms_resident_q8_1024_kernel<5120><<<tokens, 1024, 0, s>>>(h, pre, w, out, static_cast<uint8_t*>(q8), eps);
    else
        hc_pre_rms_resident_q8_kernel<5120><<<tokens, 256, 0, s>>>(h, pre, w, out, static_cast<uint8_t*>(q8), eps);
    return cudaGetLastError();
}
cudaError_t hc_pre_bf16_gpu(const float* x, const float* pre, float* out, int hidden, int tokens, cudaStream_t s) {
    if (hidden < 1 || tokens < 1) return cudaErrorInvalidValue;
    hc_pre_fused_kernel<<<grid(int64_t(hidden)*tokens),256,0,s>>>(x,pre,out,hidden,int64_t(hidden)*tokens); return cudaGetLastError();
}
cudaError_t hc_post_bf16_gpu(const float* x, const float* branch, const float* post, const float* comb, float* out,
                        int hidden, int tokens, cudaStream_t s) {
    if (hidden < 1 || tokens < 1) return cudaErrorInvalidValue;
    hc_post_fused_kernel<<<grid(int64_t(hidden)*tokens),256,0,s>>>(x,branch,post,comb,out,hidden,int64_t(hidden)*tokens); return cudaGetLastError();
}
cudaError_t swiglu_bf16_gpu(const float* g, const float* u, const float* w, float* out, int width, int tokens, float limit, cudaStream_t s) {
    if (width < 1 || tokens < 1) return cudaErrorInvalidValue;
    swiglu_fused_kernel<<<grid(int64_t(width)*tokens),256,0,s>>>(g,u,w,out,width,int64_t(width)*tokens,limit,false); return cudaGetLastError();
}
cudaError_t swiglu_bf16_round_inputs_gpu(const float* g, const float* u, const float* w, float* out, int width, int tokens, float limit, cudaStream_t s) {
    if (width < 1 || tokens < 1) return cudaErrorInvalidValue;
    swiglu_fused_kernel<<<grid(int64_t(width)*tokens),256,0,s>>>(g,u,w,out,width,int64_t(width)*tokens,limit,true); return cudaGetLastError();
}
cudaError_t engram_gate_bf16_gpu(float* h,const float* kv,const float* qw,const float* kw,const uint8_t* image,int n,int d,cudaStream_t stream){
 if(n<1||d<1)return cudaErrorInvalidValue;
 engram_gate_reduce_kernel<<<n*4,256,0,stream>>>(h,kv,qw,kw,image,d);return cudaGetLastError();
}
cudaError_t hc_split_warp_gpu(const float* x,const float* s,const float* b,float* p,float* q,float* c,int n,float e,int it,cudaStream_t stream){
 if(n<1||e<=0||it<1)return cudaErrorInvalidValue;
 hc_split_warp_kernel<<<(n+7)/8,128,0,stream>>>(x,s,b,p,q,c,n,e,it);return cudaGetLastError();
}
cudaError_t hc_pre_hbf16_gpu(const uint16_t* x_bf, const float* pre, float* out, int hidden, int tokens, cudaStream_t s) {
    if (!x_bf || !pre || !out || hidden < 4 || (hidden & 3) || tokens < 1) return cudaErrorInvalidValue;
    const int64_t n4 = int64_t(hidden >> 2) * tokens;
    hc_pre_hbf16_vec4_kernel<<<grid(n4), 256, 0, s>>>(x_bf, pre, out, hidden, n4);
    return cudaGetLastError();
}
cudaError_t hc_pre_rms_hbf16_gpu(const uint16_t* x_bf, const float* pre, const float* w, float* out, uint16_t* out_bf,
                                 int width, int tokens, float eps, cudaStream_t s) {
    if (!x_bf || !pre || !out || width != 5120 || tokens < 1 || eps <= 0 ||
        ((reinterpret_cast<uintptr_t>(x_bf) & 7) != 0) ||
        ((reinterpret_cast<uintptr_t>(out) & 15) != 0) ||
        (w && (reinterpret_cast<uintptr_t>(w) & 15) != 0) ||
        (out_bf && (reinterpret_cast<uintptr_t>(out_bf) & 7) != 0))
        return cudaErrorNotSupported;
    hc_pre_rms_hbf16_kernel<5120><<<tokens, 256, 0, s>>>(x_bf, pre, w, out, out_bf, eps);
    return cudaGetLastError();
}
cudaError_t hc_post_hbf16_gpu(const uint16_t* x_bf, const float* branch, const float* post, const float* comb,
                              uint16_t* out_bf, int hidden, int tokens, cudaStream_t s, bool round_branch) {
    if (!x_bf || !branch || !post || !comb || !out_bf || hidden < 4 || (hidden & 3) || tokens < 1) return cudaErrorInvalidValue;
    const int64_t n4 = int64_t(hidden >> 2) * tokens;
    hc_post_hbf16_vec4_kernel<<<grid(n4), 256, 0, s>>>(x_bf, branch, post, comb, out_bf, hidden, n4, round_branch);
    return cudaGetLastError();
}
cudaError_t engram_gate_hbf16_gpu(uint16_t* h_bf, const float* kv, const float* qw, const float* kw,
                                  const uint8_t* image, int n, int d, cudaStream_t stream) {
    if (!h_bf || !kv || !qw || n < 1 || d < 1) return cudaErrorInvalidValue;
    engram_gate_hbf16_reduce_kernel<<<n * 4, 256, 0, stream>>>(h_bf, kv, qw, kw, image, d);
    return cudaGetLastError();
}
} // namespace strata::models::deepseek41
