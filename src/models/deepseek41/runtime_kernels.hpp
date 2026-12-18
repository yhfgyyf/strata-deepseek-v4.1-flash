#pragma once
#include "strata/models/deepseek41/kernels.hpp"
#include "strata/kernels/sampler.hpp"

namespace strata::models::deepseek41 {
cudaError_t init_residual_gpu(const void* embeddings, int type, const int* ids, const float* image_values,
                             const uint8_t* image, float* residual, float* pre, int tokens, cudaStream_t stream);
cudaError_t init_residual_bf16_gpu(const void* embeddings, int type, const int* ids, const float* image_values,
                                   const uint8_t* image, uint16_t* residual_bf16, float* pre, int tokens, cudaStream_t stream);
cudaError_t mean_residual_gpu(const float* residual, float* mean, int tokens, cudaStream_t stream);
cudaError_t gather_rows_gpu(const float* input, const int* rows, float* output, int tokens, int width,
                          cudaStream_t stream);
cudaError_t scatter_expert_gpu(const float* input, const int* slots, float* parts, int tokens,
                             int top_k, cudaStream_t stream);
cudaError_t combine_experts_gpu(const float* parts, const int* ids, const float* shared, float* out,
                               int tokens, int top_k, cudaStream_t stream);
cudaError_t combine_hc_post_bf16_gpu(const float* parts, const int* ids, const float* shared,
                                     const float* post, const float* comb, float* h,
                                     int tokens, int top_k, cudaStream_t stream);
cudaError_t rope_pack_swa_gpu(const float* kv, uint8_t* swa_cache, int tokens, int slot_base, int64_t start,
                              const Geometry& g, bool compressed, cudaStream_t stream);
cudaError_t rope_pack_swa_devpos_gpu(const float* kv, uint8_t* swa_cache, int tokens, int slot_base,
                                     const int64_t* dev_pos, int64_t pos_offset, const Geometry& g,
                                     bool compressed, cudaStream_t stream);
cudaError_t draft_swa_ring_update_copy_devpos_gpu(const float* seed_kv, uint8_t* saved_ring, uint8_t* dst_cache,
                                                  int updates, const int64_t* dev_pos, const Geometry& g,
                                                  cudaStream_t stream);
cudaError_t combine_experts_bf16_gpu(const uint16_t* parts, const int* ids, const float* shared, float* out,
                                    int tokens, int top_k, bool round_bf16, cudaStream_t stream);
cudaError_t dual_combine_hc_post_swap_bf16_gpu(
    const uint16_t* parts0, const int* ids0, const float* shared0, const float* post0, const float* comb0, int n0,
    const uint16_t* parts1, const int* ids1, const float* shared1, const float* post1, const float* comb1, int n1,
    float* work_h, uint16_t* h_bf16_lo, uint16_t* h_bf16_hi, int split_tok, int top_k, cudaStream_t stream);
cudaError_t dual_combine_hc_post_hbf16_gpu(
    const uint16_t* parts0, const int* ids0, const float* shared0, const float* post0, const float* comb0, int n0,
    const uint16_t* parts1, const int* ids1, const float* shared1, const float* post1, const float* comb1, int n1,
    uint16_t* h0_bf16, uint16_t* h1_bf16, int top_k, cudaStream_t stream);
cudaError_t pool_groups_gpu(const float* kv, const float* gate, const float* previous_kv,
                           const float* previous_gate, float* out, int groups, bool starts_odd,
                           cudaStream_t stream);
cudaError_t rotate_strided_gpu(float* x, int heads, int head_dim, int tokens, int64_t start_position,
                              int position_step, const Geometry& g, bool compressed, bool inverse,
                              cudaStream_t stream);
// writes (optional): also stores the new rows' window slots previous..previous+tokens-1 (the SWA pack targets).
cudaError_t window_slots_gpu(int64_t* slots, int tokens, int previous, cudaStream_t stream, int64_t* writes = nullptr);
cudaError_t to_bf16_strided_gpu(const float* input,uint16_t* output,int tokens,int cols,int64_t stride,
                               cudaStream_t stream);
cudaError_t round_bf16_strided_gpu(float* values,int tokens,int cols,int64_t stride,cudaStream_t stream);
cudaError_t draft_markov_row_gpu(const void* weights,int type,const int* previous,const int* inverse,
                                float* out,bool bf16,int* status,cudaStream_t stream);
cudaError_t draft_penalty_counts_gpu(const int* history,int count,const int* inverse,int* counts,cudaStream_t stream);
cudaError_t draft_greedy_gpu(const float* head,const float* bias,const int* ids,const int* inverse,int vocab,
                            const int* history,int history_size,int step,int* chain,int* counts,
                            const kernels::SamplerParams& sampling,int* status,cudaStream_t stream);
// Fused Markov row + Q8_0/BF16 markov_w2 + greedy step (same results as the three kernels); counter starts at 0.
constexpr int kDraftChainBlocks=4096;
constexpr int kDraftSampleBlocks=512;
struct DraftSampleOut {
    int chain[8];
    int status;
    int counts[7];
    int ids[7 * 64];
    double probs[7 * 64];
    float qprobs[7 * 64];
};
void draft_chain_lane_set_enabled(bool enabled);
cudaError_t draft_chain_gpu(const void* w1,int w1_type,const void* w2,int w2_type,const float* head,const int* ids,
                           const int* input_inverse,const int* inverse,int vocab,const int* history,int history_size,
                           int step,int* chain,int* counts,const kernels::SamplerParams& sampling,int* status,
                           float* markov,float* bias,bool round,double* part_values,int* part_tokens,unsigned* counter,
                           cudaStream_t stream);
cudaError_t draft_chain_sample_gpu(const void* w1,int w1_type,const void* w2,int w2_type,const float* head,const int* ids,
                                   const int* input_inverse,const int* inverse,int vocab,const int* history,int history_size,
                                   int64_t position,int step,DraftSampleOut* out,int* counts,const kernels::SamplerParams& sampling,
                                   float* markov,float* bias,bool round,double* part_values,int* part_tokens,unsigned* counter,
                                   cudaStream_t stream);
void draft_chain_set_enabled(bool enabled);
bool draft_chain_enabled();
} // namespace strata::models::deepseek41
