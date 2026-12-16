#include <atomic>
#include "../../models/deepseek41/runtime_kernels.hpp"
#include "strata/models/deepseek41/ops.hpp"
#include "deepseek41_rotary_shared.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>

namespace strata::models::deepseek41 {
namespace {
__device__ float embedding_value(const void* weights, int type, int64_t offset) {
    if(type==2){const auto* block=static_cast<const uint8_t*>(weights)+(offset/32)*18;
        return __half2float(*reinterpret_cast<const __half*>(block))*(int((block[2+offset%16]>>((offset%32)/16*4))&15)-8);}
    if(type==8){const auto* block=static_cast<const uint8_t*>(weights)+(offset/32)*34;
        return __half2float(*reinterpret_cast<const __half*>(block))*reinterpret_cast<const int8_t*>(block+2)[offset%32];}
    if(type==13){
        const auto* p=static_cast<const uint8_t*>(weights)+(offset/256)*176;const auto* scales=p+4;
        const int group=(offset%256)/32,lane=offset%32;
        const int scale=group<4?scales[group]&63:(scales[group+4]&15)|((scales[group-4]>>6)<<4);
        const int minimum=group<4?scales[group+4]&63:(scales[group+4]>>4)|((scales[group]>>6)<<4);
        const int code=((p[48+(group/2)*32+lane]>>((group&1)*4))&15)|(((p[16+lane]>>group)&1)<<4);
        return (__half2float(*reinterpret_cast<const __half*>(p))*scale)*code-
               __half2float(*reinterpret_cast<const __half*>(p+2))*minimum;
    }
    return type == 0 ? static_cast<const float*>(weights)[offset] :
        __bfloat162float(static_cast<const __nv_bfloat16*>(weights)[offset]);
}
__global__ void draft_markov_row_kernel(const void* weights,int type,const int* previous,const int* inverse,
                                       float* out,bool bf16,int* status) {
    const int id=*previous;
    const int row=id>=0&&id<129280?inverse[id]:-1;
    if(row<0){if(threadIdx.x==0)atomicExch(status,1);out[threadIdx.x]=0;return;}
    float x=embedding_value(weights,type,int64_t(row)*256+threadIdx.x);
    out[threadIdx.x]=bf16?__bfloat162float(__float2bfloat16_rn(x)):x;
}
__global__ void draft_penalty_counts_kernel(const int* history,int count,const int* inverse,int* counts) {
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=blockDim.x*gridDim.x){
        const int id=history[i];const int row=id>=0&&id<129280?inverse[id]:-1;
        if(row>=0)atomicAdd(counts+row,1);
    }
}
__global__ void draft_greedy_kernel(const float* head,const float* bias,const int* ids,const int* inverse,int vocab,
                                   const int* history,int history_size,int step,int* chain,int* counts,
                                   kernels::SamplerParams p,int* status) {
    __shared__ double values[256];__shared__ int tokens[256];
    double best=-INFINITY;int token=INT_MAX;
    for(int v=threadIdx.x;v<vocab;v+=blockDim.x){
        const float combined=__fadd_rn(head[v],bias[v]);
        if(isnan(combined)||combined==INFINITY)atomicExch(status,2);
        double value=combined;
        const int count=counts?counts[v]:0;
        if(count){
            value=value<=0?value*double(p.penalty_repeat):value/double(p.penalty_repeat);
            value-=double(__fadd_rn(__fmul_rn(float(count),p.penalty_freq),p.penalty_present));
        }
        if(value>best||(value==best&&ids[v]<token)){best=value;token=ids[v];}
    }
    values[threadIdx.x]=best;tokens[threadIdx.x]=token;__syncthreads();
    for(int width=128;width;width/=2){
        if(threadIdx.x<width){const int peer=threadIdx.x+width;
            if(values[peer]>values[threadIdx.x]||(values[peer]==values[threadIdx.x]&&tokens[peer]<tokens[threadIdx.x])){
                values[threadIdx.x]=values[peer];tokens[threadIdx.x]=tokens[peer];
            }
        }__syncthreads();
    }
    if(threadIdx.x==0){
        if(values[0]==-INFINITY||tokens[0]==INT_MAX){atomicExch(status,3);tokens[0]=ids[0];}
        const int selected=tokens[0];chain[step+1]=selected;
        if(counts){
            ++counts[inverse[selected]];
            const int remove=history_size+step-p.penalty_last_n;
            if(remove>=0){const int old=remove<history_size?history[remove]:chain[remove-history_size+1];
                const int row=old>=0&&old<129280?inverse[old]:-1;if(row>=0)--counts[row];}
        }
    }
}

// Fused draft step: Markov row -> Q8_0 markov_w2 gemv -> head+bias greedy selection. Each warp
// reproduces gemv_kernel's 256-thread order (one product per thread, sum_block tree) for its
// rows; the argmax uses draft_greedy_kernel's comparisons, which are order independent.
constexpr int kChainRows=4;
__device__ bool chain_better(double v,int t,double bv,int bt){return v>bv||(v==bv&&t<bt);}
template<bool BF>
__global__ void __launch_bounds__(256) draft_chain_kernel(const void* w1,int w1_type,const uint8_t* w2,const float* head,
    const int* ids,const int* input_inverse,const int* inverse,int vocab,const int* history,int history_size,int step,
    int* chain,int* counts,kernels::SamplerParams p,int* status,float* markov,float* bias,bool round,
    double* part_values,int* part_tokens,unsigned* counter){
    __shared__ float m[256];__shared__ double values[256];__shared__ int tokens[256];__shared__ bool last;
    {
        const int id=chain[step];const int row=id>=0&&id<129280?input_inverse[id]:-1;
        float x=0;
        if(row<0){if(threadIdx.x==0&&blockIdx.x==0)atomicExch(status,1);}
        else{x=embedding_value(w1,w1_type,int64_t(row)*256+threadIdx.x);if(round)x=__bfloat162float(__float2bfloat16_rn(x));}
        m[threadIdx.x]=x;if(blockIdx.x==0)markov[threadIdx.x]=x;
    }
    __syncthreads();
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    double best=-INFINITY;int token=INT_MAX;
    const int first=(blockIdx.x*8+warp)*kChainRows;
    #pragma unroll
    for(int r=0;r<kChainRows;++r){
        const int v=first+r;if(v>=vocab)break;
        float prod[8];
        #pragma unroll
        for(int w=0;w<8;++w){
            float weight;
            if constexpr(BF)weight=__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(w2)[int64_t(v)*256+lane+32*w]);
            else{const uint8_t* b=w2+int64_t(v)*272;weight=__half2float(*reinterpret_cast<const __half*>(b+w*34))*reinterpret_cast<const int8_t*>(b+w*34+2)[lane];}
            float sum=0;sum+=weight*m[lane+32*w];prod[w]=sum;
        }
        #pragma unroll
        for(int w=0;w<8;++w)for(int delta=16;delta;delta>>=1)prod[w]+=__shfl_down_sync(0xffffffff,prod[w],delta);
        float s=0;
        #pragma unroll
        for(int w=0;w<8;++w){const float t=__shfl_sync(0xffffffff,prod[w],0);if(lane==w)s=t;}
        for(int delta=16;delta;delta>>=1)s+=__shfl_down_sync(0xffffffff,s,delta);
        if(lane==0){
            bias[v]=s;
            const float combined=__fadd_rn(head[v],s);
            if(isnan(combined)||combined==INFINITY)atomicExch(status,2);
            double value=combined;
            const int count=counts?counts[v]:0;
            if(count){
                value=value<=0?value*double(p.penalty_repeat):value/double(p.penalty_repeat);
                value-=double(__fadd_rn(__fmul_rn(float(count),p.penalty_freq),p.penalty_present));
            }
            if(chain_better(value,ids[v],best,token)){best=value;token=ids[v];}
        }
    }
    if(lane==0){values[warp]=best;tokens[warp]=token;}
    __syncthreads();
    if(threadIdx.x==0){
        for(int w=1;w<8;++w)if(chain_better(values[w],tokens[w],best,token)){best=values[w];token=tokens[w];}
        part_values[blockIdx.x]=best;part_tokens[blockIdx.x]=token;
        __threadfence();
        last=atomicAdd(counter,1u)==gridDim.x-1;
    }
    __syncthreads();
    if(!last)return;
    __threadfence();
    best=-INFINITY;token=INT_MAX;
    for(int i=threadIdx.x;i<gridDim.x;i+=blockDim.x){
        const double v=static_cast<volatile double*>(part_values)[i];const int t=static_cast<volatile int*>(part_tokens)[i];
        if(chain_better(v,t,best,token)){best=v;token=t;}
    }
    values[threadIdx.x]=best;tokens[threadIdx.x]=token;__syncthreads();
    for(int width=128;width;width/=2){
        if(threadIdx.x<width){const int peer=threadIdx.x+width;
            if(chain_better(values[peer],tokens[peer],values[threadIdx.x],tokens[threadIdx.x])){values[threadIdx.x]=values[peer];tokens[threadIdx.x]=tokens[peer];}
        }__syncthreads();
    }
    if(threadIdx.x==0){
        *counter=0;
        if(values[0]==-INFINITY||tokens[0]==INT_MAX){atomicExch(status,3);tokens[0]=ids[0];}
        const int selected=tokens[0];chain[step+1]=selected;
        if(counts){
            ++counts[inverse[selected]];
            const int remove=history_size+step-p.penalty_last_n;
            if(remove>=0){const int old=remove<history_size?history[remove]:chain[remove-history_size+1];
                const int row=old>=0&&old<129280?inverse[old]:-1;if(row>=0)--counts[row];}
        }
    }
}
// draft_chain_kernel with one vocabulary row per thread: the thread forms the row's 256 products itself and replays
// the warp shfl_down trees (per 32-column segment, then over the eight segment sums padded with zeros) as the same
// float additions in registers, so bias[v] is bitwise equal without shuffles; the greedy selection is unchanged.
__device__ __forceinline__ float chain_tree32(float (&y)[32]){
    #pragma unroll
    for(int delta=16;delta;delta>>=1){
        #pragma unroll
        for(int i=0;i<delta;++i)y[i]+=y[i+delta];
    }
    return y[0];
}
template<bool BF>
__global__ void __launch_bounds__(256) draft_chain_lane_kernel(const void* w1,int w1_type,const uint8_t* w2,const float* head,
    const int* ids,const int* input_inverse,const int* inverse,int vocab,const int* history,int history_size,int step,
    int* chain,int* counts,kernels::SamplerParams p,int* status,float* markov,float* bias,bool round,
    double* part_values,int* part_tokens,unsigned* counter){
    __shared__ float m[256];__shared__ double values[256];__shared__ int tokens[256];__shared__ bool last;
    {
        const int id=chain[step];const int row=id>=0&&id<129280?input_inverse[id]:-1;
        float x=0;
        if(row<0){if(threadIdx.x==0&&blockIdx.x==0)atomicExch(status,1);}
        else{x=embedding_value(w1,w1_type,int64_t(row)*256+threadIdx.x);if(round)x=__bfloat162float(__float2bfloat16_rn(x));}
        m[threadIdx.x]=x;if(blockIdx.x==0)markov[threadIdx.x]=x;
    }
    __syncthreads();
    double best=-INFINITY;int token=INT_MAX;
    const int v=blockIdx.x*256+threadIdx.x;
    if(v<vocab){
        float y[32],partial[32];
        uint32_t row_words[BF?1:68];
        if constexpr(!BF){
            const uint4* r=reinterpret_cast<const uint4*>(w2+int64_t(v)*272);
            #pragma unroll
            for(int k=0;k<17;++k){const uint4 u=__ldg(r+k);row_words[4*k]=u.x;row_words[4*k+1]=u.y;row_words[4*k+2]=u.z;row_words[4*k+3]=u.w;}
        }
        #pragma unroll
        for(int w=0;w<8;++w){
            if constexpr(BF){
                const uint4* r=reinterpret_cast<const uint4*>(w2+int64_t(v)*512+w*64);
                #pragma unroll
                for(int k=0;k<4;++k){
                    const uint4 u=__ldg(r+k);const uint32_t q[4]={u.x,u.y,u.z,u.w};
                    #pragma unroll
                    for(int e=0;e<4;++e){
                        const int c=8*k+2*e;
                        float s0=0;s0+=__uint_as_float(q[e]<<16)*m[32*w+c];y[c]=s0;
                        float s1=0;s1+=__uint_as_float(q[e]&0xffff0000u)*m[32*w+c+1];y[c+1]=s1;
                    }
                }
            }else{
                // The row's 272 bytes as 68 words (16-byte loads); byte offsets are compile-time after unrolling.
                const int base=w*34;
                const uint32_t lo=row_words[base>>2]>>(8*(base&3)),hi=row_words[(base+1)>>2]>>(8*((base+1)&3));
                const float d=__half2float(__ushort_as_half(uint16_t((lo&255)|((hi&255)<<8))));
                #pragma unroll
                for(int c=0;c<32;++c){
                    const int k=base+2+c;
                    const float weight=d*int(int8_t(uint8_t(row_words[k>>2]>>(8*(k&3)))));
                    float s0=0;s0+=weight*m[32*w+c];y[c]=s0;
                }
            }
            partial[w]=chain_tree32(y);
        }
        #pragma unroll
        for(int w=8;w<32;++w)partial[w]=0.f;
        const float s=chain_tree32(partial);
        bias[v]=s;
        const float combined=__fadd_rn(head[v],s);
        if(isnan(combined)||combined==INFINITY)atomicExch(status,2);
        double value=combined;
        const int count=counts?counts[v]:0;
        if(count){
            value=value<=0?value*double(p.penalty_repeat):value/double(p.penalty_repeat);
            value-=double(__fadd_rn(__fmul_rn(float(count),p.penalty_freq),p.penalty_present));
        }
        best=value;token=ids[v];
    }
    values[threadIdx.x]=best;tokens[threadIdx.x]=token;__syncthreads();
    for(int width=128;width;width/=2){
        if(threadIdx.x<width){const int peer=threadIdx.x+width;
            if(chain_better(values[peer],tokens[peer],values[threadIdx.x],tokens[threadIdx.x])){values[threadIdx.x]=values[peer];tokens[threadIdx.x]=tokens[peer];}
        }__syncthreads();
    }
    if(threadIdx.x==0){
        part_values[blockIdx.x]=values[0];part_tokens[blockIdx.x]=tokens[0];
        __threadfence();
        last=atomicAdd(counter,1u)==gridDim.x-1;
    }
    __syncthreads();
    if(!last)return;
    __threadfence();
    best=-INFINITY;token=INT_MAX;
    for(int i=threadIdx.x;i<gridDim.x;i+=blockDim.x){
        const double pv=static_cast<volatile double*>(part_values)[i];const int t=static_cast<volatile int*>(part_tokens)[i];
        if(chain_better(pv,t,best,token)){best=pv;token=t;}
    }
    values[threadIdx.x]=best;tokens[threadIdx.x]=token;__syncthreads();
    for(int width=128;width;width/=2){
        if(threadIdx.x<width){const int peer=threadIdx.x+width;
            if(chain_better(values[peer],tokens[peer],values[threadIdx.x],tokens[threadIdx.x])){values[threadIdx.x]=values[peer];tokens[threadIdx.x]=tokens[peer];}
        }__syncthreads();
    }
    if(threadIdx.x==0){
        *counter=0;
        if(values[0]==-INFINITY||tokens[0]==INT_MAX){atomicExch(status,3);tokens[0]=ids[0];}
        const int selected=tokens[0];chain[step+1]=selected;
        if(counts){
            ++counts[inverse[selected]];
            const int remove=history_size+step-p.penalty_last_n;
            if(remove>=0){const int old=remove<history_size?history[remove]:chain[remove-history_size+1];
                const int row=old>=0&&old<129280?inverse[old]:-1;if(row>=0)--counts[row];}
        }
    }
}
std::atomic<bool> draft_chain_lane_enabled{true};
__global__ void init_kernel(const void* w, int type, const int* ids, const float* pixels,
                            const uint8_t* image, float* h, float* pre, int tokens) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < int64_t(tokens) * 20480; i += int64_t(gridDim.x) * blockDim.x) {
        const int t = i / 20480, d = i % 5120;
        h[i] = image && image[t] ? pixels[int64_t(t) * 5120 + d] : embedding_value(w,type,int64_t(ids[t]) * 5120 + d);
        if (i % 20480 < 4) pre[t * 4 + i % 20480] = i % 20480 == 0 ? 1.f : 0.f;
    }
}
__global__ void init_bf16_kernel(const void* w, int type, const int* ids, const float* pixels,
                                 const uint8_t* image, uint16_t* h_bf, float* pre, int tokens) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < int64_t(tokens) * 20480; i += int64_t(gridDim.x) * blockDim.x) {
        const int t = i / 20480, d = i % 5120;
        const float val = image && image[t] ? pixels[int64_t(t) * 5120 + d] : embedding_value(w, type, int64_t(ids[t]) * 5120 + d);
        reinterpret_cast<__nv_bfloat16*>(h_bf)[i] = __float2bfloat16_rn(val);
        if (i % 20480 < 4) pre[t * 4 + i % 20480] = i % 20480 == 0 ? 1.f : 0.f;
    }
}
__global__ void mean_kernel(const float* h, float* out, int64_t n) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(gridDim.x) * blockDim.x) {
        const int64_t base = (i / 5120) * 20480 + i % 5120;
        out[i] = (h[base] + h[base + 5120] + h[base + 10240] + h[base + 15360]) * .25f;
    }
}
__global__ void gather_kernel(const float* x, const int* rows, float* out, int width, int64_t n) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(gridDim.x) * blockDim.x)
        out[i] = x[int64_t(rows[i / width]) * width + i % width];
}
__global__ void scatter_kernel(const float* x, const int* slots, float* parts, int top, int64_t n) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(gridDim.x) * blockDim.x)
        parts[int64_t(slots[i / 5120]) * 5120 + i % 5120] = x[i];
}
__global__ void combine_kernel(const float* parts, const int* ids, const float* shared, float* out, int top, int64_t n) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(gridDim.x) * blockDim.x) {
        const int t = i / 5120, d = i % 5120;
        int order[6]; for (int k = 0; k < top; ++k) order[k] = k;
        for (int k = 1; k < top; ++k) for (int j = k; j && ids[t * top + order[j]] < ids[t * top + order[j - 1]]; --j) {
            const int a = order[j]; order[j] = order[j - 1]; order[j - 1] = a;
        }
        float sum = 0;
        for (int k = 0; k < top; ++k) sum += parts[(int64_t(t) * top + order[k]) * 5120 + d];
        out[i] = sum + shared[i];
    }
}
__global__ void combine_bf16_kernel(const uint16_t* __restrict__ parts, const int* __restrict__ ids,
                                    const float* __restrict__ shared, float* __restrict__ out, int top, bool round_bf16) {
    const int t = int(blockIdx.x);
    __shared__ int s_order[8];
    if (threadIdx.x == 0) {
        for (int k = 0; k < top; ++k) s_order[k] = k;
        for (int k = 1; k < top; ++k)
            for (int j = k; j && ids[t * top + s_order[j]] < ids[t * top + s_order[j - 1]]; --j) {
                const int a = s_order[j]; s_order[j] = s_order[j - 1]; s_order[j - 1] = a;
            }
    }
    __syncthreads();
    const int64_t base = int64_t(t) * 5120;
    for (int d = int(threadIdx.x) * 4; d < 5120; d += 256 * 4) {
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        for (int k = 0; k < top; ++k) {
            const uint2 v = *reinterpret_cast<const uint2*>(parts + (int64_t(t) * top + s_order[k]) * 5120 + d);
            const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
            const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
            s0 += f01.x; s1 += f01.y; s2 += f23.x; s3 += f23.y;
        }
        const float4 sh = *reinterpret_cast<const float4*>(shared + base + d);
        float4 res = {s0 + sh.x, s1 + sh.y, s2 + sh.z, s3 + sh.w};
        if (round_bf16) {
            res.x = __bfloat162float(__float2bfloat16_rn(res.x));
            res.y = __bfloat162float(__float2bfloat16_rn(res.y));
            res.z = __bfloat162float(__float2bfloat16_rn(res.z));
            res.w = __bfloat162float(__float2bfloat16_rn(res.w));
        }
        *reinterpret_cast<float4*>(out + base + d) = res;
    }
}
// Fused Layer-Major Dual-Chunk epilogue: combines BF16 routed parts + shared_out + hc_post_bf16 for BOTH
// chunks while simultaneously stashing Chunk 1's updated residual into h_bf16_lo/hi and writing Chunk 0's
// updated residual into work_h. Eliminates branch0/work.branch R/W and 2.6 GB/layer of work_h R/W; bit-exact.
__global__ void dual_combine_hc_post_swap_bf16_kernel(
    const uint16_t* __restrict__ parts0, const int* __restrict__ ids0, const float* __restrict__ shared0,
    const float* __restrict__ post0, const float* __restrict__ comb0, int n0,
    const uint16_t* __restrict__ parts1, const int* __restrict__ ids1, const float* __restrict__ shared1,
    const float* __restrict__ post1, const float* __restrict__ comb1, int n1,
    float* __restrict__ work_h, uint16_t* __restrict__ h_bf16_lo, uint16_t* __restrict__ h_bf16_hi,
    int split_tok, int top) {
    const int t = int(blockIdx.x), tid = int(threadIdx.x);
    __shared__ int s_ord0[8], s_ord1[8];
    __shared__ float s_post0[4], s_comb0[16], s_post1[4], s_comb1[16];
    if (tid == 0 && t < n0) {
        for (int k = 0; k < top; ++k) s_ord0[k] = k;
        for (int k = 1; k < top; ++k)
            for (int j = k; j && ids0[t * top + s_ord0[j]] < ids0[t * top + s_ord0[j - 1]]; --j) {
                const int a = s_ord0[j]; s_ord0[j] = s_ord0[j - 1]; s_ord0[j - 1] = a;
            }
    }
    if (tid == 1 && t < n1) {
        for (int k = 0; k < top; ++k) s_ord1[k] = k;
        for (int k = 1; k < top; ++k)
            for (int j = k; j && ids1[t * top + s_ord1[j]] < ids1[t * top + s_ord1[j - 1]]; --j) {
                const int a = s_ord1[j]; s_ord1[j] = s_ord1[j - 1]; s_ord1[j - 1] = a;
            }
    }
    if (tid < 4) {
        if (t < n0) s_post0[tid] = post0[t * 4 + tid];
        if (t < n1) s_post1[tid] = post1[t * 4 + tid];
    }
    if (tid < 16) {
        if (t < n0) s_comb0[tid] = comb0[t * 16 + tid];
        if (t < n1) s_comb1[tid] = comb1[t * 16 + tid];
    }
    __syncthreads();
    const bool has0 = t < n0, has1 = t < n1;
    float* hf = work_h + int64_t(t) * 20480;
    uint16_t* hbf = (t < split_tok) ? (h_bf16_lo + int64_t(t) * 20480) : (h_bf16_hi + int64_t(t - split_tok) * 20480);
    const int64_t base = int64_t(t) * 5120;
    for (int d = tid * 4; d < 5120; d += 256 * 4) {
        uint2 out1_bf[4];
        if (has1) {
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
            for (int k = 0; k < top; ++k) {
                const uint2 v = *reinterpret_cast<const uint2*>(parts1 + (int64_t(t) * top + s_ord1[k]) * 5120 + d);
                const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
                const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
                s0 += f01.x; s1 += f01.y; s2 += f23.x; s3 += f23.y;
            }
            const float4 sh = *reinterpret_cast<const float4*>(shared1 + base + d);
            const float b0 = __bfloat162float(__float2bfloat16_rn(s0 + sh.x));
            const float b1 = __bfloat162float(__float2bfloat16_rn(s1 + sh.y));
            const float b2 = __bfloat162float(__float2bfloat16_rn(s2 + sh.z));
            const float b3 = __bfloat162float(__float2bfloat16_rn(s3 + sh.w));
            float4 c1[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) c1[j] = *reinterpret_cast<const float4*>(hf + j * 5120 + d);
#pragma unroll
            for (int dst = 0; dst < 4; ++dst) {
                const float p = s_post1[dst];
                float v0 = p * b0, v1 = p * b1, v2 = p * b2, v3 = p * b3;
#pragma unroll
                for (int src = 0; src < 4; ++src) {
                    const float w = s_comb1[src * 4 + dst];
                    v0 += w * c1[src].x; v1 += w * c1[src].y; v2 += w * c1[src].z; v3 += w * c1[src].w;
                }
                const __nv_bfloat162 r01 = __floats2bfloat162_rn(v0, v1);
                const __nv_bfloat162 r23 = __floats2bfloat162_rn(v2, v3);
                out1_bf[dst] = make_uint2(*reinterpret_cast<const uint32_t*>(&r01), *reinterpret_cast<const uint32_t*>(&r23));
            }
        }
        float4 out0_f[4];
        if (has0) {
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
            for (int k = 0; k < top; ++k) {
                const uint2 v = *reinterpret_cast<const uint2*>(parts0 + (int64_t(t) * top + s_ord0[k]) * 5120 + d);
                const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
                const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
                s0 += f01.x; s1 += f01.y; s2 += f23.x; s3 += f23.y;
            }
            const float4 sh = *reinterpret_cast<const float4*>(shared0 + base + d);
            const float b0 = __bfloat162float(__float2bfloat16_rn(s0 + sh.x));
            const float b1 = __bfloat162float(__float2bfloat16_rn(s1 + sh.y));
            const float b2 = __bfloat162float(__float2bfloat16_rn(s2 + sh.z));
            const float b3 = __bfloat162float(__float2bfloat16_rn(s3 + sh.w));
            float4 c0[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint2 v = *reinterpret_cast<const uint2*>(hbf + j * 5120 + d);
                const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
                const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
                c0[j] = make_float4(f01.x, f01.y, f23.x, f23.y);
            }
#pragma unroll
            for (int dst = 0; dst < 4; ++dst) {
                const float p = s_post0[dst];
                float v0 = p * b0, v1 = p * b1, v2 = p * b2, v3 = p * b3;
#pragma unroll
                for (int src = 0; src < 4; ++src) {
                    const float w = s_comb0[src * 4 + dst];
                    v0 += w * c0[src].x; v1 += w * c0[src].y; v2 += w * c0[src].z; v3 += w * c0[src].w;
                }
                const float2 r01 = __bfloat1622float2(__floats2bfloat162_rn(v0, v1));
                const float2 r23 = __bfloat1622float2(__floats2bfloat162_rn(v2, v3));
                out0_f[dst] = make_float4(r01.x, r01.y, r23.x, r23.y);
            }
        }
        if (has1) {
#pragma unroll
            for (int dst = 0; dst < 4; ++dst) *reinterpret_cast<uint2*>(hbf + dst * 5120 + d) = out1_bf[dst];
        }
        if (has0) {
#pragma unroll
            for (int dst = 0; dst < 4; ++dst) *reinterpret_cast<float4*>(hf + dst * 5120 + d) = out0_f[dst];
        }
    }
}
// Dual-chunk BF16-resident epilogue: combines BF16 routed parts + shared + hc_post in-place on BOTH
// h0_bf16 and h1_bf16 with zero swap and zero local stack spill; bit-exact with FP32 BF16-rounded h.
__global__ void __launch_bounds__(256) dual_combine_hc_post_hbf16_kernel(
    const uint16_t* __restrict__ parts0, const int* __restrict__ ids0, const float* __restrict__ shared0,
    const float* __restrict__ post0, const float* __restrict__ comb0, int n0,
    const uint16_t* __restrict__ parts1, const int* __restrict__ ids1, const float* __restrict__ shared1,
    const float* __restrict__ post1, const float* __restrict__ comb1, int n1,
    uint16_t* __restrict__ h0_bf16, uint16_t* __restrict__ h1_bf16, int top) {
    const int t = int(blockIdx.x), tid = int(threadIdx.x);
    __shared__ int s_ord0[8], s_ord1[8];
    __shared__ float s_post0[4], s_comb0[16], s_post1[4], s_comb1[16];
    if (tid == 0 && t < n0) {
        for (int k = 0; k < top; ++k) s_ord0[k] = k;
        for (int k = 1; k < top; ++k)
            for (int j = k; j && ids0[t * top + s_ord0[j]] < ids0[t * top + s_ord0[j - 1]]; --j) {
                const int a = s_ord0[j]; s_ord0[j] = s_ord0[j - 1]; s_ord0[j - 1] = a;
            }
    }
    if (tid == 1 && t < n1) {
        for (int k = 0; k < top; ++k) s_ord1[k] = k;
        for (int k = 1; k < top; ++k)
            for (int j = k; j && ids1[t * top + s_ord1[j]] < ids1[t * top + s_ord1[j - 1]]; --j) {
                const int a = s_ord1[j]; s_ord1[j] = s_ord1[j - 1]; s_ord1[j - 1] = a;
            }
    }
    if (tid < 4) {
        if (t < n0) s_post0[tid] = post0[t * 4 + tid];
        if (t < n1) s_post1[tid] = post1[t * 4 + tid];
    }
    if (tid < 16) {
        if (t < n0) s_comb0[tid] = comb0[t * 16 + tid];
        if (t < n1) s_comb1[tid] = comb1[t * 16 + tid];
    }
    __syncthreads();
    const bool has0 = t < n0, has1 = t < n1;
    uint16_t* hb0 = h0_bf16 + int64_t(t) * 20480;
    uint16_t* hb1 = h1_bf16 + int64_t(t) * 20480;
    const int64_t base = int64_t(t) * 5120;
    auto update_chunk = [&](const uint16_t* parts, const int* s_ord, const float* shared,
                            const float* s_post, const float* s_comb, uint16_t* hb, int d) {
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        for (int k = 0; k < top; ++k) {
            const uint2 v = *reinterpret_cast<const uint2*>(parts + (int64_t(t) * top + s_ord[k]) * 5120 + d);
            s0 += __uint_as_float(v.x << 16); s1 += __uint_as_float(v.x & 0xffff0000u);
            s2 += __uint_as_float(v.y << 16); s3 += __uint_as_float(v.y & 0xffff0000u);
        }
        const float4 sh = *reinterpret_cast<const float4*>(shared + base + d);
        const float b0 = __bfloat162float(__float2bfloat16_rn(s0 + sh.x));
        const float b1 = __bfloat162float(__float2bfloat16_rn(s1 + sh.y));
        const float b2 = __bfloat162float(__float2bfloat16_rn(s2 + sh.z));
        const float b3 = __bfloat162float(__float2bfloat16_rn(s3 + sh.w));
        float4 c[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint2 v = *reinterpret_cast<const uint2*>(hb + j * 5120 + d);
            c[j] = make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u),
                               __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
        }
#pragma unroll
        for (int dst = 0; dst < 4; ++dst) {
            const float p = s_post[dst];
            float v0 = p * b0, v1 = p * b1, v2 = p * b2, v3 = p * b3;
#pragma unroll
            for (int src = 0; src < 4; ++src) {
                const float w = s_comb[src * 4 + dst];
                v0 += w * c[src].x; v1 += w * c[src].y; v2 += w * c[src].z; v3 += w * c[src].w;
            }
            const __nv_bfloat162 r01 = __floats2bfloat162_rn(v0, v1);
            const __nv_bfloat162 r23 = __floats2bfloat162_rn(v2, v3);
            *reinterpret_cast<uint2*>(hb + dst * 5120 + d) = make_uint2(*reinterpret_cast<const uint32_t*>(&r01), *reinterpret_cast<const uint32_t*>(&r23));
        }
    };
    for (int d = tid * 4; d < 5120; d += 256 * 4) {
        if (has0) update_chunk(parts0, s_ord0, shared0, s_post0, s_comb0, hb0, d);
        if (has1) update_chunk(parts1, s_ord1, shared1, s_post1, s_comb1, hb1, d);
    }
}
__global__ void pool_kernel(const float* kv, const float* scores, const float* previous,
                            const float* previous_score, float* out, int64_t n, bool odd) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(gridDim.x) * blockDim.x) {
        const int group = i / 512, d = i % 512, first = group * 2 - int(odd);
        const float a = first < 0 ? previous[d] : kv[first * 512 + d];
        const float ga = first < 0 ? previous_score[d] : scores[first * 512 + d];
        const float b = kv[(first + 1) * 512 + d], gb = scores[(first + 1) * 512 + d];
        const float maximum = fmaxf(ga,gb), wa = expf(ga - maximum), wb = expf(gb - maximum);
        out[i] = (a * wa + b * wb) / (wa + wb);
    }
}
__global__ void rotate_kernel(float* x, int heads, int dim, int tokens, int64_t start, int step,
                              STRATA_ROTARY_GRID_CONST RotaryFrequencies f, bool inverse) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < int64_t(tokens) * heads * 32; i += int64_t(gridDim.x) * blockDim.x) {
        const int token = i / (heads * 32), head = (i / 32) % heads, d = i % 32;
        const float angle = float(start + int64_t(token) * step) * f.value[d];
        float sine, cosine; sincosf(angle,&sine,&cosine); if (inverse) sine = -sine;
        float* p = x + (int64_t(token) * heads + head) * dim + dim - 64 + d * 2;
        const float a = p[0], b = p[1]; p[0] = a * cosine - b * sine; p[1] = a * sine + b * cosine;
    }
}
__global__ void slots_kernel(int64_t* slots, int tokens, int previous, int64_t* writes) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < tokens * 128; i += gridDim.x * blockDim.x) {
        const int t = i / 128, k = i % 128, end = previous + t + 1, begin = max(0,end - 128);
        slots[i] = begin + k < end ? begin + k : -1;
        if (writes && k == 0) writes[t] = previous + t;
    }
}
__global__ void bf_strided_kernel(const float* x,__nv_bfloat16* out,int cols,int64_t stride,int64_t n) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(gridDim.x) * blockDim.x)
        out[i] = __float2bfloat16_rn(x[(i / cols) * stride + i % cols]);
}
__global__ void bf_contig_vec4_kernel(const float4* __restrict__ x, uint2* __restrict__ out, int64_t n4) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += int64_t(gridDim.x) * blockDim.x) {
        const float4 v = x[i];
        const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
        out[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
    }
}
__global__ void bf_strided_vec4_kernel(const float4* __restrict__ x, uint2* __restrict__ out, int cols4, int64_t stride4, int64_t n4) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += int64_t(gridDim.x) * blockDim.x) {
        const int64_t row = i / cols4, col = i - row * cols4;
        const float4 v = x[row * stride4 + col];
        const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
        out[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
    }
}
__global__ void round_strided_kernel(float* x,int cols,int64_t stride,int64_t n) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(gridDim.x) * blockDim.x) {
        const int64_t offset = (i / cols) * stride + i % cols;
        x[offset] = __bfloat162float(__float2bfloat16_rn(x[offset]));
    }
}
int grid(int64_t n) { return static_cast<int>(std::min<int64_t>((n + 255) / 256,65535)); }
}
cudaError_t init_residual_gpu(const void* w,int type,const int* ids,const float* pixels,const uint8_t* image,
                             float* h,float* pre,int tokens,cudaStream_t s) {
    if ((type != 0 && type != 30 && type != 8 && type != 2 && type != 13) || tokens < 1) return cudaErrorInvalidValue;
    init_kernel<<<grid(int64_t(tokens)*20480),256,0,s>>>(w,type,ids,pixels,image,h,pre,tokens); return cudaGetLastError();
}
cudaError_t init_residual_bf16_gpu(const void* w,int type,const int* ids,const float* pixels,const uint8_t* image,
                                   uint16_t* h_bf,float* pre,int tokens,cudaStream_t s) {
    if ((type != 0 && type != 30 && type != 8 && type != 2 && type != 13) || tokens < 1) return cudaErrorInvalidValue;
    init_bf16_kernel<<<grid(int64_t(tokens)*20480),256,0,s>>>(w,type,ids,pixels,image,h_bf,pre,tokens); return cudaGetLastError();
}
cudaError_t draft_markov_row_gpu(const void* weights,int type,const int* previous,const int* inverse,
                                float* out,bool bf16,int* status,cudaStream_t stream) {
    if(!weights||!previous||!inverse||!out||!status||(type!=0&&type!=2&&type!=8&&type!=30))return cudaErrorInvalidValue;
    draft_markov_row_kernel<<<1,256,0,stream>>>(weights,type,previous,inverse,out,bf16,status);return cudaGetLastError();
}
cudaError_t draft_penalty_counts_gpu(const int* history,int count,const int* inverse,int* counts,cudaStream_t stream) {
    if(count<0||!inverse||!counts||(count&&!history))return cudaErrorInvalidValue;
    if(count)draft_penalty_counts_kernel<<<std::min(256,(count+255)/256),256,0,stream>>>(history,count,inverse,counts);
    return cudaGetLastError();
}
cudaError_t draft_greedy_gpu(const float* head,const float* bias,const int* ids,const int* inverse,int vocab,
                            const int* history,int history_size,int step,int* chain,int* counts,
                            const kernels::SamplerParams& sampling,int* status,cudaStream_t stream) {
    if(!head||!bias||!ids||!inverse||!chain||!status||vocab<1||vocab>129280||step<0||step>6||
       history_size<0||(history_size&&!history))return cudaErrorInvalidValue;
    draft_greedy_kernel<<<1,256,0,stream>>>(head,bias,ids,inverse,vocab,history,history_size,step,chain,counts,sampling,status);
    return cudaGetLastError();
}
cudaError_t draft_chain_gpu(const void* w1,int w1_type,const void* w2,int w2_type,const float* head,const int* ids,
                           const int* input_inverse,const int* inverse,int vocab,const int* history,int history_size,
                           int step,int* chain,int* counts,const kernels::SamplerParams& sampling,int* status,
                           float* markov,float* bias,bool round,double* part_values,int* part_tokens,unsigned* counter,
                           cudaStream_t stream) {
    const int blocks=(vocab+8*kChainRows-1)/(8*kChainRows);
    if(!w1||!w2||!head||!ids||!input_inverse||!inverse||!chain||!status||!markov||!bias||!part_values||!part_tokens||!counter||
       vocab<1||vocab>129280||blocks>kDraftChainBlocks||step<0||step>6||history_size<0||(history_size&&!history)||
       (w1_type!=0&&w1_type!=2&&w1_type!=8&&w1_type!=30)||(w2_type!=8&&w2_type!=30)||(reinterpret_cast<uintptr_t>(w2)&1))return cudaErrorInvalidValue;
    if(draft_chain_lane_enabled.load()&&!(reinterpret_cast<uintptr_t>(w2)&15)){
        (w2_type==30?draft_chain_lane_kernel<true>:draft_chain_lane_kernel<false>)<<<(vocab+255)/256,256,0,stream>>>(w1,w1_type,
            static_cast<const uint8_t*>(w2),head,ids,input_inverse,inverse,vocab,history,history_size,step,chain,counts,sampling,status,
            markov,bias,round,part_values,part_tokens,counter);
        return cudaGetLastError();
    }
    (w2_type==30?draft_chain_kernel<true>:draft_chain_kernel<false>)<<<blocks,256,0,stream>>>(w1,w1_type,static_cast<const uint8_t*>(w2),head,ids,input_inverse,inverse,vocab,
        history,history_size,step,chain,counts,sampling,status,markov,bias,round,part_values,part_tokens,counter);
    return cudaGetLastError();
}
void draft_chain_lane_set_enabled(bool enabled){draft_chain_lane_enabled.store(enabled);}
cudaError_t mean_residual_gpu(const float* h,float* out,int tokens,cudaStream_t s) {
    mean_kernel<<<grid(int64_t(tokens)*5120),256,0,s>>>(h,out,int64_t(tokens)*5120); return cudaGetLastError();
}
cudaError_t gather_rows_gpu(const float* x,const int* rows,float* out,int tokens,int width,cudaStream_t s) {
    gather_kernel<<<grid(int64_t(tokens)*width),256,0,s>>>(x,rows,out,width,int64_t(tokens)*width); return cudaGetLastError();
}
cudaError_t scatter_expert_gpu(const float* x,const int* slots,float* parts,int tokens,int top,cudaStream_t s) {
    scatter_kernel<<<grid(int64_t(tokens)*5120),256,0,s>>>(x,slots,parts,top,int64_t(tokens)*5120); return cudaGetLastError();
}
cudaError_t combine_experts_gpu(const float* parts,const int* ids,const float* shared,float* out,int tokens,int top,cudaStream_t s) {
    combine_kernel<<<grid(int64_t(tokens)*5120),256,0,s>>>(parts,ids,shared,out,top,int64_t(tokens)*5120); return cudaGetLastError();
}
cudaError_t combine_experts_bf16_gpu(const uint16_t* parts,const int* ids,const float* shared,float* out,int tokens,int top,bool round_bf16,cudaStream_t s) {
    if (tokens < 1 || top < 1 || top > 8) return cudaErrorInvalidValue;
    combine_bf16_kernel<<<tokens,256,0,s>>>(parts,ids,shared,out,top,round_bf16); return cudaGetLastError();
}
cudaError_t dual_combine_hc_post_swap_bf16_gpu(
    const uint16_t* parts0, const int* ids0, const float* shared0, const float* post0, const float* comb0, int n0,
    const uint16_t* parts1, const int* ids1, const float* shared1, const float* post1, const float* comb1, int n1,
    float* work_h, uint16_t* h_bf16_lo, uint16_t* h_bf16_hi, int split_tok, int top_k, cudaStream_t s) {
    const int nmax = n0 > n1 ? n0 : n1;
    if (nmax < 1 || top_k < 1 || top_k > 8) return cudaErrorInvalidValue;
    dual_combine_hc_post_swap_bf16_kernel<<<nmax, 256, 0, s>>>(
        parts0, ids0, shared0, post0, comb0, n0, parts1, ids1, shared1, post1, comb1, n1,
        work_h, h_bf16_lo, h_bf16_hi, split_tok, top_k);
    return cudaGetLastError();
}
cudaError_t dual_combine_hc_post_hbf16_gpu(
    const uint16_t* parts0, const int* ids0, const float* shared0, const float* post0, const float* comb0, int n0,
    const uint16_t* parts1, const int* ids1, const float* shared1, const float* post1, const float* comb1, int n1,
    uint16_t* h0_bf16, uint16_t* h1_bf16, int top_k, cudaStream_t s) {
    const int nmax = n0 > n1 ? n0 : n1;
    if (nmax < 1 || top_k < 1 || top_k > 8) return cudaErrorInvalidValue;
    dual_combine_hc_post_hbf16_kernel<<<nmax, 256, 0, s>>>(
        parts0, ids0, shared0, post0, comb0, n0, parts1, ids1, shared1, post1, comb1, n1,
        h0_bf16, h1_bf16, top_k);
    return cudaGetLastError();
}
cudaError_t pool_groups_gpu(const float* kv,const float* gate,const float* previous,const float* previous_gate,
                           float* out,int groups,bool odd,cudaStream_t s) {
    if (groups < 1) return cudaErrorInvalidValue;
    pool_kernel<<<grid(int64_t(groups)*512),256,0,s>>>(kv,gate,previous,previous_gate,out,int64_t(groups)*512,odd); return cudaGetLastError();
}
cudaError_t rotate_strided_gpu(float* x,int heads,int dim,int tokens,int64_t start,int step,const Geometry& g,
                              bool compressed,bool inverse,cudaStream_t s) {
    if (tokens < 1 || heads < 1 || dim < 64 || start < 0 || step < 1) return cudaErrorInvalidValue;
    if(rotary_detail::shared_shape(heads,dim,tokens))
        return rotary_detail::launch(x,heads,dim,tokens,start,step,rotary_frequencies(g,compressed),inverse,s);
    rotate_kernel<<<grid(int64_t(tokens)*heads*32),256,0,s>>>(x,heads,dim,tokens,start,step,rotary_frequencies(g,compressed),inverse); return cudaGetLastError();
}
cudaError_t window_slots_gpu(int64_t* slots,int tokens,int previous,cudaStream_t s,int64_t* writes) {
    if (tokens < 1 || previous < 0 || previous > 128) return cudaErrorInvalidValue;
    slots_kernel<<<grid(int64_t(tokens)*128),256,0,s>>>(slots,tokens,previous,writes); return cudaGetLastError();
}
cudaError_t to_bf16_strided_gpu(const float* x,uint16_t* out,int tokens,int cols,int64_t stride,cudaStream_t s) {
    if (tokens < 1 || cols < 1 || stride < cols) return cudaErrorInvalidValue;
    const bool aligned = ((reinterpret_cast<uintptr_t>(x) & 15) == 0) && ((reinterpret_cast<uintptr_t>(out) & 7) == 0);
    if (aligned && (cols & 3) == 0 && (stride & 3) == 0) {
        const int64_t n4 = int64_t(tokens) * (cols >> 2);
        if (stride == cols)
            bf_contig_vec4_kernel<<<grid(n4), 256, 0, s>>>(reinterpret_cast<const float4*>(x), reinterpret_cast<uint2*>(out), n4);
        else
            bf_strided_vec4_kernel<<<grid(n4), 256, 0, s>>>(reinterpret_cast<const float4*>(x), reinterpret_cast<uint2*>(out), cols >> 2, stride >> 2, n4);
        return cudaGetLastError();
    }
    bf_strided_kernel<<<grid(int64_t(tokens)*cols),256,0,s>>>(x,reinterpret_cast<__nv_bfloat16*>(out),cols,stride,int64_t(tokens)*cols);
    return cudaGetLastError();
}
cudaError_t round_bf16_strided_gpu(float* x,int tokens,int cols,int64_t stride,cudaStream_t s) {
    if (tokens < 1 || cols < 1 || stride < cols) return cudaErrorInvalidValue;
    round_strided_kernel<<<grid(int64_t(tokens)*cols),256,0,s>>>(x,cols,stride,int64_t(tokens)*cols);
    return cudaGetLastError();
}
namespace { std::atomic<bool> draft_chain_flag{true}; }
void draft_chain_set_enabled(bool value){draft_chain_flag.store(value);}
bool draft_chain_enabled(){return draft_chain_flag.load();}
} // namespace strata::models::deepseek41
