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
__device__ __forceinline__ uint64_t draft_double_radix_key(double v) {
    if (v == 0.0) v = 0.0;
    const uint64_t u = static_cast<uint64_t>(__double_as_longlong(v));
    return u ^ ((u & 0x8000000000000000ull) ? 0xffffffffffffffffull : 0x8000000000000000ull);
}
__device__ __forceinline__ double radix_key_to_double(uint64_t k) {
    const uint64_t u = k ^ ((k & 0x8000000000000000ull) ? 0x8000000000000000ull : 0xffffffffffffffffull);
    return __longlong_as_double(static_cast<long long>(u));
}
__device__ __forceinline__ bool key_better(uint64_t ka, int ia, uint64_t kb, int ib) {
    return ka > kb || (ka == kb && ia < ib);
}
template<int N>
__device__ __forceinline__ void bitonic_sort_u64(uint64_t* s_key, int* s_tok, int tid) {
    #pragma unroll
    for (int size = 2; size <= N; size <<= 1) {
        #pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int ixj = tid ^ stride;
            if (tid < N && ixj > tid) {
                const bool asc = ((tid & size) != 0);
                const uint64_t ka = s_key[tid], kb = s_key[ixj];
                const int ia = s_tok[tid], ib = s_tok[ixj];
                const bool b_better = key_better(kb, ib, ka, ia);
                if (asc ? !b_better : b_better) {
                    s_key[tid] = kb; s_tok[tid] = ib;
                    s_key[ixj] = ka; s_tok[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }
}
template<bool BF>
__global__ void __launch_bounds__(256) draft_chain_sample_stage1_kernel(
    const void* w1, int w1_type, const uint8_t* w2, const float* head,
    const int* ids, const int* input_inverse, int vocab, int step,
    DraftSampleOut* out, const int* counts, kernels::SamplerParams p,
    float* markov, float* bias, bool round, double* part_values, int* part_tokens) {
    __shared__ float m[256];
    __shared__ uint64_t s_key[256];
    __shared__ int s_tok[256];
    const int tid = int(threadIdx.x);
    {
        const int id = out->chain[step];
        const int row = (id >= 0 && id < 129280) ? input_inverse[id] : -1;
        float x = 0.0f;
        if (row < 0) { if (tid == 0 && blockIdx.x == 0) atomicExch(&out->status, 1); }
        else { x = embedding_value(w1, w1_type, int64_t(row) * 256 + tid); if (round) x = __bfloat162float(__float2bfloat16_rn(x)); }
        m[tid] = x;
        if (blockIdx.x == 0) markov[tid] = x;
    }
    __syncthreads();
    uint64_t key = 0ull;
    int token = INT_MAX;
    const int v = int(blockIdx.x) * 256 + tid;
    if (v < vocab) {
        float y[32], partial[32];
        uint32_t row_words[BF ? 1 : 68];
        if constexpr (!BF) {
            const uint4* r = reinterpret_cast<const uint4*>(w2 + int64_t(v) * 272);
            #pragma unroll
            for (int k = 0; k < 17; ++k) {
                const uint4 u = __ldg(r + k);
                row_words[4 * k] = u.x; row_words[4 * k + 1] = u.y;
                row_words[4 * k + 2] = u.z; row_words[4 * k + 3] = u.w;
            }
        }
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if constexpr (BF) {
                const uint4* r = reinterpret_cast<const uint4*>(w2 + int64_t(v) * 512 + w * 64);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint4 u = __ldg(r + k);
                    const uint32_t q[4] = {u.x, u.y, u.z, u.w};
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int c = 8 * k + 2 * e;
                        float s0 = 0; s0 += __uint_as_float(q[e] << 16) * m[32 * w + c]; y[c] = s0;
                        float s1 = 0; s1 += __uint_as_float(q[e] & 0xffff0000u) * m[32 * w + c + 1]; y[c + 1] = s1;
                    }
                }
            } else {
                const int base = w * 34;
                const uint32_t lo = row_words[base >> 2] >> (8 * (base & 3));
                const uint32_t hi = row_words[(base + 1) >> 2] >> (8 * ((base + 1) & 3));
                const float d = __half2float(__ushort_as_half(uint16_t((lo & 255) | ((hi & 255) << 8))));
                #pragma unroll
                for (int c = 0; c < 32; ++c) {
                    const int idx = base + 2 + c;
                    const float weight = d * int(int8_t(uint8_t(row_words[idx >> 2] >> (8 * (idx & 3)))));
                    float s0 = 0; s0 += weight * m[32 * w + c]; y[c] = s0;
                }
            }
            partial[w] = chain_tree32(y);
        }
        #pragma unroll
        for (int w = 8; w < 32; ++w) partial[w] = 0.0f;
        const float s = chain_tree32(partial);
        bias[v] = s;
        const float combined = __fadd_rn(head[v], s);
        double value = -INFINITY;
        if (isnan(combined) || combined == INFINITY) {
            atomicExch(&out->status, 2);
            value = -INFINITY;
        } else {
            value = double(combined);
            const int count = counts ? counts[v] : 0;
            if (count) {
                value = value <= 0.0 ? value * double(p.penalty_repeat) : value / double(p.penalty_repeat);
                value -= double(__fadd_rn(__fmul_rn(float(count), p.penalty_freq), p.penalty_present));
                if (isnan(value) || value == INFINITY) { atomicExch(&out->status, 2); value = -INFINITY; }
            }
        }
        key = draft_double_radix_key(value);
        token = ids[v];
    }
    s_key[tid] = key; s_tok[tid] = token;
    __syncthreads();
    bitonic_sort_u64<256>(s_key, s_tok, tid);
    const int k = min(vocab, (p.top_k <= 0 || p.top_k > 64) ? 64 : p.top_k);
    if (tid < k) {
        reinterpret_cast<uint64_t*>(part_values)[int64_t(blockIdx.x) * k + tid] = s_key[tid];
        part_tokens[int64_t(blockIdx.x) * k + tid] = s_tok[tid];
    }
}
__device__ __forceinline__ void warp_bitonic_merge32_kv(uint64_t& k, int& t, int lane, bool desc) {
    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const uint32_t klo = __shfl_xor_sync(0xffffffffu, uint32_t(k), stride);
        const uint32_t khi = __shfl_xor_sync(0xffffffffu, uint32_t(k >> 32), stride);
        const uint64_t ok = uint64_t(klo) | (uint64_t(khi) << 32);
        const int ot = __shfl_xor_sync(0xffffffffu, t, stride);
        const bool want_better = (((lane & stride) == 0) == desc);
        const bool o_better = key_better(ok, ot, k, t);
        if (want_better ? o_better : !o_better) { k = ok; t = ot; }
    }
}
__device__ __forceinline__ void warp_bitonic_sort32_kv(uint64_t& k, int& t, int lane, bool desc) {
    #pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool dir_desc = ((lane & size) == 0) ? desc : !desc;
        #pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const uint32_t klo = __shfl_xor_sync(0xffffffffu, uint32_t(k), stride);
            const uint32_t khi = __shfl_xor_sync(0xffffffffu, uint32_t(k >> 32), stride);
            const uint64_t ok = uint64_t(klo) | (uint64_t(khi) << 32);
            const int ot = __shfl_xor_sync(0xffffffffu, t, stride);
            const bool want_better = (((lane & stride) == 0) == dir_desc);
            const bool o_better = key_better(ok, ot, k, t);
            if (want_better ? o_better : !o_better) { k = ok; t = ot; }
        }
    }
}
__device__ __forceinline__ void warp_bitonic_merge32_kvb(uint64_t& k, int& t, int& b, int lane, bool desc) {
    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const uint32_t klo = __shfl_xor_sync(0xffffffffu, uint32_t(k), stride);
        const uint32_t khi = __shfl_xor_sync(0xffffffffu, uint32_t(k >> 32), stride);
        const uint64_t ok = uint64_t(klo) | (uint64_t(khi) << 32);
        const int ot = __shfl_xor_sync(0xffffffffu, t, stride);
        const int ob = __shfl_xor_sync(0xffffffffu, b, stride);
        const bool want_better = (((lane & stride) == 0) == desc);
        const bool o_better = key_better(ok, ot, k, t);
        if (want_better ? o_better : !o_better) { k = ok; t = ot; b = ob; }
    }
}
__device__ __forceinline__ void warp_bitonic_sort32_kvb(uint64_t& k, int& t, int& b, int lane, bool desc) {
    #pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool dir_desc = ((lane & size) == 0) ? desc : !desc;
        #pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const uint32_t klo = __shfl_xor_sync(0xffffffffu, uint32_t(k), stride);
            const uint32_t khi = __shfl_xor_sync(0xffffffffu, uint32_t(k >> 32), stride);
            const uint64_t ok = uint64_t(klo) | (uint64_t(khi) << 32);
            const int ot = __shfl_xor_sync(0xffffffffu, t, stride);
            const int ob = __shfl_xor_sync(0xffffffffu, b, stride);
            const bool want_better = (((lane & stride) == 0) == dir_desc);
            const bool o_better = key_better(ok, ot, k, t);
            if (want_better ? o_better : !o_better) { k = ok; t = ot; b = ob; }
        }
    }
}
__global__ void __launch_bounds__(256) draft_chain_sample_stage2_kernel(
    const double* __restrict__ part_values, const int* __restrict__ part_tokens,
    const int* __restrict__ ids, const int* __restrict__ inverse, int vocab,
    const int* __restrict__ history, int history_size, int64_t position, int step,
    DraftSampleOut* out, int* counts, kernels::SamplerParams p) {
    // SoA 32-bit SMEM eliminates 64-bit bank conflicts; warp-shuffle handles all strides <= 16.
    __shared__ uint32_t b0_khi[512];
    __shared__ uint32_t b0_klo[512];
    __shared__ int b0_tok[512];
    __shared__ int b0_blk[512];
    __shared__ uint32_t m_khi[64];
    __shared__ uint32_t m_klo[64];
    __shared__ int m_tok[64];
    __shared__ uint32_t h_khi[64];
    __shared__ uint32_t h_klo[64];
    __shared__ int h_tok[64];
    __shared__ double s_val[64];
    __shared__ double s_prob[64];
    __shared__ double s_sum;
    __shared__ uint32_t s_tk_hi, s_tk_lo;
    __shared__ int s_tt;
    __shared__ int s_keep;
    const uint64_t* part_keys = reinterpret_cast<const uint64_t*>(part_values);
    const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int B = (vocab + 255) / 256;
    const int k = min(vocab, (p.top_k <= 0 || p.top_k > 64) ? 64 : p.top_k);
    uint64_t ak = 0ull;
    int at = INT_MAX;
    if (B == 1) {
        if (tid < k) { ak = part_keys[tid]; at = part_tokens[tid]; }
    } else {
        // Step 1: Load 512 block-maxima in 2x256 passes; sort each 32-elem warp chunk in registers (0 barriers).
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = u * 256 + tid;
            uint64_t kk = 0ull; int tt = INT_MAX; int bb = -1;
            if (idx < B) { kk = part_keys[int64_t(idx) * k]; tt = part_tokens[int64_t(idx) * k]; bb = idx; }
            const bool desc32 = (((u * 8 + warp) & 1) == 0);
            warp_bitonic_sort32_kvb(kk, tt, bb, lane, desc32);
            b0_khi[idx] = uint32_t(kk >> 32);
            b0_klo[idx] = uint32_t(kk);
            b0_tok[idx] = tt;
            b0_blk[idx] = bb;
        }
        __syncthreads();
        // Step 2: Finish 512-element bitonic sort (size = 64..512); strides >= 32 in SoA SMEM, <= 16 in registers.
        #pragma unroll
        for (int size = 64; size <= 512; size <<= 1) {
            #pragma unroll
            for (int stride = size >> 1; stride >= 32; stride >>= 1) {
                const int a = 2 * tid - (tid & (stride - 1));
                const int b = a + stride;
                const bool asc = ((a & size) != 0);
                const uint64_t ka = uint64_t(b0_klo[a]) | (uint64_t(b0_khi[a]) << 32);
                const uint64_t kb = uint64_t(b0_klo[b]) | (uint64_t(b0_khi[b]) << 32);
                const int ia = b0_tok[a], ib = b0_tok[b];
                const bool b_better = key_better(kb, ib, ka, ia);
                if (asc ? !b_better : b_better) {
                    const int ba = b0_blk[a], bb = b0_blk[b];
                    b0_khi[a] = uint32_t(kb >> 32); b0_klo[a] = uint32_t(kb); b0_tok[a] = ib; b0_blk[a] = bb;
                    b0_khi[b] = uint32_t(ka >> 32); b0_klo[b] = uint32_t(ka); b0_tok[b] = ia; b0_blk[b] = ba;
                }
                __syncthreads();
            }
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int idx = u * 256 + tid;
                uint64_t kk = uint64_t(b0_klo[idx]) | (uint64_t(b0_khi[idx]) << 32);
                int tt = b0_tok[idx], bb = b0_blk[idx];
                const bool desc32 = ((idx & size) == 0);
                warp_bitonic_merge32_kvb(kk, tt, bb, lane, desc32);
                b0_khi[idx] = uint32_t(kk >> 32);
                b0_klo[idx] = uint32_t(kk);
                b0_tok[idx] = tt;
                b0_blk[idx] = bb;
            }
            __syncthreads();
        }
        // Step 3: Exact depth merge over top m = min(B, k) <= 64 blocks using register-held A[0..63] (desc)
        // + Bitonic Split H[t] = best(A[t], B_asc[t]) -> only 4 barriers per depth instead of 29.
        if (tid < k) {
            ak = uint64_t(b0_klo[tid]) | (uint64_t(b0_khi[tid]) << 32);
            at = b0_tok[tid];
        }
        const int m = min(B, k);
        for (int j = 1; j < k; ++j) {
            if (tid == k - 1) {
                s_tk_hi = uint32_t(ak >> 32);
                s_tk_lo = uint32_t(ak);
                s_tt = at;
            }
            __syncthreads();
            int beats = 0;
            uint64_t ck = 0ull; int ct = INT_MAX;
            if (tid < 64) {
                const uint64_t tk = uint64_t(s_tk_lo) | (uint64_t(s_tk_hi) << 32);
                const int tt = s_tt;
                if (tid < m) {
                    const int blk = b0_blk[tid];
                    ck = part_keys[int64_t(blk) * k + j];
                    ct = part_tokens[int64_t(blk) * k + j];
                    if (ct != INT_MAX && key_better(ck, ct, tk, tt)) beats = 1;
                }
            }
            if (!__syncthreads_or(beats)) break;
            // Sort B[0..63] ascending across warps 0 & 1: warp0 asc, warp1 desc -> stride-32 -> warp merge asc.
            if (tid < 64) {
                warp_bitonic_sort32_kv(ck, ct, lane, warp == 1);
                m_khi[tid] = uint32_t(ck >> 32);
                m_klo[tid] = uint32_t(ck);
                m_tok[tid] = ct;
            }
            __syncthreads();
            if (tid < 64) {
                const int o = tid ^ 32;
                const uint64_t ok = uint64_t(m_klo[o]) | (uint64_t(m_khi[o]) << 32);
                const int ot = m_tok[o];
                const bool o_better = key_better(ok, ot, ck, ct);
                const bool want_better = (tid >= 32);
                if (want_better ? o_better : !o_better) { ck = ok; ct = ot; }
                warp_bitonic_merge32_kv(ck, ct, lane, false);
                // Bitonic Split of [A_desc || B_asc]: H[t] = best(A[t], B[t]) is bitonic of length 64.
                if (key_better(ck, ct, ak, at)) { ak = ck; at = ct; }
                h_khi[tid] = uint32_t(ak >> 32);
                h_klo[tid] = uint32_t(ak);
                h_tok[tid] = at;
            }
            __syncthreads();
            if (tid < 64) {
                const int o = tid ^ 32;
                const uint64_t ok = uint64_t(h_klo[o]) | (uint64_t(h_khi[o]) << 32);
                const int ot = h_tok[o];
                const bool o_better = key_better(ok, ot, ak, at);
                const bool want_better = (tid < 32);
                if (want_better ? o_better : !o_better) { ak = ok; at = ot; }
                warp_bitonic_merge32_kv(ak, at, lane, true);
            }
        }
    }
    if (tid < k) {
        m_tok[tid] = at;
        s_val[tid] = (at == INT_MAX) ? -INFINITY : radix_key_to_double(ak);
    }
    __syncthreads();
    if (tid == 0) {
        if (s_val[0] == -INFINITY || m_tok[0] == INT_MAX) {
            atomicExch(&out->status, 3);
            m_tok[0] = ids[0];
            s_val[0] = 0.0;
        }
    }
    __syncthreads();
    const double v0 = s_val[0];
    double e0 = 0.0;
    if (tid < k) {
        e0 = exp(s_val[tid] - v0);
        s_prob[tid] = e0;
    }
    __syncthreads();
    if (tid == 0) {
        double sum = 0.0;
        for (int i = 0; i < k; ++i) sum += s_prob[i];
        s_sum = sum;
    }
    __syncthreads();
    // Parallelize the 64 FP64 divisions across 64 threads (SM120 has 1:64 FP64 rate!).
    if (tid < k) {
        s_prob[tid] = e0 / s_sum;
    }
    __syncthreads();
    if (tid == 0) {
        int keep = k;
        const int min_keep = p.min_keep > 1 ? p.min_keep : 1;
        if (p.top_p < 1.0f) {
            double cumulative = 0.0;
            keep = 0;
            while (keep < k) {
                cumulative += s_prob[keep++];
                if (cumulative >= double(p.top_p) && keep >= min_keep) break;
            }
        }
        if (p.min_p > 0.0f) {
            while (keep > min_keep && s_prob[keep - 1] < double(p.min_p) * s_prob[0]) --keep;
        }
        s_keep = keep;
    }
    __syncthreads();
    const int keep = s_keep;
    if (tid < keep) {
        s_prob[tid] = (p.temperature == 1.0f) ? e0 : exp((s_val[tid] - v0) / double(p.temperature));
    }
    __syncthreads();
    if (tid == 0) {
        double sum = 0.0;
        for (int i = 0; i < keep; ++i) sum += s_prob[i];
        s_sum = sum;
    }
    __syncthreads();
    int* step_ids = out->ids + step * 64;
    double* step_probs = out->probs + step * 64;
    float* step_qprobs = out->qprobs + step * 64;
    if (tid < keep) {
        const double pi = s_prob[tid] / s_sum;
        s_prob[tid] = pi;
        step_ids[tid] = m_tok[tid];
        step_probs[tid] = pi;
        step_qprobs[tid] = float(pi);
    }
    __syncthreads();
    if (tid == 0) {
        out->counts[step] = keep;
        const uint64_t ctr = (p.counter + uint64_t(position) + uint64_t(step + 1)) | (1ull << 61);
        uint32_t c0 = uint32_t(ctr), c1 = uint32_t(ctr >> 32);
        uint32_t c2 = uint32_t(p.seed), c3 = uint32_t(p.seed >> 32);
        #pragma unroll
        for (uint32_t r = 0; r < 10; ++r) {
            const uint64_t a = uint64_t(0x9E3779B9u) * c0;
            const uint64_t b = uint64_t(0xBB67AE85u) * c2;
            const uint32_t n0 = uint32_t(b >> 32) ^ c1 ^ r;
            const uint32_t n1 = uint32_t(b);
            const uint32_t n2 = uint32_t(a >> 32) ^ c3;
            const uint32_t n3 = uint32_t(a);
            c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        }
        const float u = float(c0 >> 8) * (1.0f / 16777216.0f);
        double cum = 0.0;
        int selected = m_tok[keep - 1];
        for (int i = 0; i < keep; ++i) {
            cum += s_prob[i];
            if (double(u) < cum) { selected = m_tok[i]; break; }
        }
        out->chain[step + 1] = selected;
        if (counts) {
            ++counts[inverse[selected]];
            const int remove = history_size + step - p.penalty_last_n;
            if (remove >= 0) {
                const int old = remove < history_size ? history[remove] : out->chain[remove - history_size + 1];
                const int row = (old >= 0 && old < 129280) ? inverse[old] : -1;
                if (row >= 0) --counts[row];
            }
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
// Fused Decode MoE epilogue: combine_experts + BF16 round + hc_post_bf16 in one vectorized float4 kernel.
// Eliminates 80 un-graphed launches/step and w.branch global memory R/W; bit-exact with separate kernels.
__global__ void __launch_bounds__(256) combine_hc_post_bf16_kernel(
    const float* __restrict__ parts, const int* __restrict__ ids, const float* __restrict__ shared,
    const float* __restrict__ post, const float* __restrict__ comb, float* __restrict__ h, int top) {
    const int t = int(blockIdx.x), blk = int(blockIdx.y), tid = int(threadIdx.x);
    __shared__ int s_ord[8];
    __shared__ float s_post[4], s_comb[16];
    if (tid == 0) {
        for (int k = 0; k < top; ++k) s_ord[k] = k;
        for (int k = 1; k < top; ++k)
            for (int j = k; j && ids[t * top + s_ord[j]] < ids[t * top + s_ord[j - 1]]; --j) {
                const int a = s_ord[j]; s_ord[j] = s_ord[j - 1]; s_ord[j - 1] = a;
            }
    }
    if (tid < 4) s_post[tid] = post[t * 4 + tid];
    if (tid < 16) s_comb[tid] = comb[t * 16 + tid];
    __syncthreads();
    const int d = (blk * 256 + tid) * 4;
    if (d >= 5120) return;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    for (int k = 0; k < top; ++k) {
        const float4 p = *reinterpret_cast<const float4*>(parts + (int64_t(t) * top + s_ord[k]) * 5120 + d);
        s0 += p.x; s1 += p.y; s2 += p.z; s3 += p.w;
    }
    const float4 sh = *reinterpret_cast<const float4*>(shared + int64_t(t) * 5120 + d);
    const float b0 = __bfloat162float(__float2bfloat16_rn(s0 + sh.x));
    const float b1 = __bfloat162float(__float2bfloat16_rn(s1 + sh.y));
    const float b2 = __bfloat162float(__float2bfloat16_rn(s2 + sh.z));
    const float b3 = __bfloat162float(__float2bfloat16_rn(s3 + sh.w));
    float* ht = h + int64_t(t) * 20480 + d;
    float4 c[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) c[j] = *reinterpret_cast<const float4*>(ht + j * 5120);
#pragma unroll
    for (int dst = 0; dst < 4; ++dst) {
        const float p = s_post[dst];
        float v0 = p * b0, v1 = p * b1, v2 = p * b2, v3 = p * b3;
#pragma unroll
        for (int src = 0; src < 4; ++src) {
            const float w = s_comb[src * 4 + dst];
            v0 += w * c[src].x; v1 += w * c[src].y; v2 += w * c[src].z; v3 += w * c[src].w;
        }
        const float2 r01 = __bfloat1622float2(__floats2bfloat162_rn(v0, v1));
        const float2 r23 = __bfloat1622float2(__floats2bfloat162_rn(v2, v3));
        *reinterpret_cast<float4*>(ht + dst * 5120) = make_float4(r01.x, r01.y, r23.x, r23.y);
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
cudaError_t draft_chain_sample_gpu(const void* w1,int w1_type,const void* w2,int w2_type,const float* head,const int* ids,
                                   const int* input_inverse,const int* inverse,int vocab,const int* history,int history_size,
                                   int64_t position,int step,DraftSampleOut* out,int* counts,const kernels::SamplerParams& sampling,
                                   float* markov,float* bias,bool round,double* part_values,int* part_tokens,unsigned* counter,
                                   cudaStream_t stream) {
    const int blocks = (vocab + 255) / 256;
    if(!w1||!w2||!head||!ids||!input_inverse||!inverse||!out||!markov||!bias||!part_values||!part_tokens||!counter||
       vocab<1||vocab>129280||blocks>kDraftSampleBlocks||step<0||step>6||history_size<0||(history_size&&!history)||
       sampling.greedy||sampling.temperature<=0.0f||
       (w1_type!=0&&w1_type!=2&&w1_type!=8&&w1_type!=13&&w1_type!=30)||(w2_type!=8&&w2_type!=30)||
       (reinterpret_cast<uintptr_t>(w2)&15))
        return cudaErrorInvalidValue;
    (w2_type==30?draft_chain_sample_stage1_kernel<true>:draft_chain_sample_stage1_kernel<false>)<<<blocks,256,0,stream>>>(
        w1,w1_type,static_cast<const uint8_t*>(w2),head,ids,input_inverse,vocab,step,out,counts,sampling,
        markov,bias,round,part_values,part_tokens);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    draft_chain_sample_stage2_kernel<<<1,256,0,stream>>>(
        part_values,part_tokens,ids,inverse,vocab,history,history_size,position,step,out,counts,sampling);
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
cudaError_t combine_hc_post_bf16_gpu(const float* parts,const int* ids,const float* shared,const float* post,
                                     const float* comb,float* h,int tokens,int top,cudaStream_t s) {
    if(!parts||!ids||!shared||!post||!comb||!h||tokens<1||top<1||top>6)return cudaErrorInvalidValue;
    combine_hc_post_bf16_kernel<<<dim3(tokens,5),256,0,s>>>(parts,ids,shared,post,comb,h,top);
    return cudaGetLastError();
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
