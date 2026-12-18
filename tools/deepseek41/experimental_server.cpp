#include "strata/models/deepseek41/fused_moe.hpp"
#include "adaptive_test_access.hpp"
#include "strata/kernels/cpu/deepseek41_down.hpp"
#include "strata/models/deepseek41/mixed_expert.hpp"
#include "strata/models/deepseek41/kernels.hpp"
#include "strata/models/deepseek41/runtime.hpp"
#include "strata/models/deepseek41/indexer.hpp"
#include "strata/models/deepseek41/gsq_rco_1214_digests.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/artifact/gguf_split.hpp"
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#ifdef __linux__
#include <sched.h>
#endif

namespace d = strata::models::deepseek41;
namespace strata::models::deepseek41 { int serve(Runtime&, const RuntimeOptions&); }

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--help") {
            std::cout << "Usage: strata-deepseek41-experimental MODEL DRAFT VISION_OR_DASH PROOF PROFILE HEAT COSTS INPUT_VOCAB OUTPUT_VOCAB [HOT_BYTES|auto [GSQ_VISION_BIAS]]\n";
            return 0;
        }
        if (argc < 10 || argc > 12) throw std::invalid_argument("invalid experimental server arguments; use --help");
        const std::string model = argv[1];
        const auto shards = strata::gguf_split_paths(model).size();
        const bool iq = shards == 7 || shards == 4 || shards == 6;
        const std::string vision = std::string(argv[3]) == "-" ? "" : argv[3];
        d::RuntimeOptions o;
        o.integrity_file = argv[4];
        const bool is_1214 = model.find("1214") != std::string::npos || std::string(argv[2]).find("1214") != std::string::npos;
        o.draft_sha256 = is_1214 ? d::gsq_rco_1214_dspark_sha256 :
                         iq ? "6ba6ac1b331c540691a209e7fc97dec2a24e295acb1e755c84c7d24a4373927a" :
                              "9269e73cbd04c493d2510d3513da85429441949f6f10ed8130392ae0de2a949b";
        if (is_1214) o.vision_sha256 = d::gsq_rco_1214_vision_sha256;
        else if (iq) o.vision_sha256 = "9a1ef7c40d0d702c7ed8c5f863f60abae64091387ba3fce0ad19ce9beeda3bf9";
        o.draft_input_vocab = argv[8];
        o.draft_vocab = argv[9];
        o.dspark = true; o.context = 1048576; o.chunk = 8192; o.slots = 1;
        o.hot_front = iq ? 64ull << 30 : 72596914176ull; o.hot_back = 0; o.hot_auto = false;
        if (argc == 12) o.gsq_vision_bias = argv[11];
        if (argc >= 11) {
            const std::string value = argv[10];
            if (value == "auto") {
                o.hot_auto = true;
            } else {
                if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
                    throw std::invalid_argument("HOT_BYTES must be a positive integer or auto");
                o.hot_front = std::stoull(value);
                if (!o.hot_front) throw std::invalid_argument("HOT_BYTES must be positive");
            }
        }
        o.work = 6720ull << 20; o.state = 1024ull << 20; o.gpu_headroom = 700ull << 20;
        o.profile = argv[5];
        o.engram_cache = 8192ull << 20; o.migration_bytes = 3072ull << 20;
        o.ram_experts = (iq ? 160ull : 144ull) << 30; o.host_headroom = 16ull << 30;
        o.experts = d::ExpertMode::hybrid; o.adaptive_experts = true; o.adaptive_groups = true;
        if(const char* policy=std::getenv("STRATA_DS41_ADAPTIVE_POLICY")){
            const std::string name=policy;
            if(name!="legacy"&&name!="maya")throw std::invalid_argument("adaptive expert policy");
            o.adaptive_maya=name=="maya";
        }
        o.engram_pipeline = true; o.expert_bf16 = true; o.expert_direct_gemv = true;
        o.expert_pipeline = true; o.adaptive_layer_progress = true; o.pcie_frac = 1;
        if(const char* cpu=std::getenv("STRATA_DS41_DECODE_CPU_MISSES")){
            if(std::string(cpu)!="0"&&std::string(cpu)!="1")throw std::invalid_argument("CPU decode miss selection");
            o.decode_cpu_misses=std::string(cpu)=="1";
        }
        o.compact_logits = true; o.compact_workspace = true; o.dense_q8 = true; o.dense_q8_1 = true;
        o.expert_gu_mode = 2; o.decode_graph = true; o.decode_raw_cache = true;
        o.pinned_experts = true; o.prefill_expert_lookahead = true;
#ifdef __linux__
        o.huge_pinned_memory = true;
#else
        o.huge_pinned_memory = false;
#endif
        if(const char* peer=std::getenv("STRATA_DS41_PIPELINE_PEER")){
            const std::string value=peer;size_t used=0;o.pipeline_peer=std::stoi(value,&used);
            if(used!=value.size()||o.pipeline_peer< -1)throw std::invalid_argument("pipeline peer device");
        }
        if(const char* split=std::getenv("STRATA_DS41_PIPELINE_CONTIGUOUS")){
            if(std::string(split)!="0"&&std::string(split)!="1")throw std::invalid_argument("pipeline contiguous selection");
            o.pipeline_contiguous=std::string(split)=="1";
        }
        if(const char* ordinary=std::getenv("STRATA_DS41_NO_HUGE")){
            if(std::string(ordinary)!="0"&&std::string(ordinary)!="1")throw std::invalid_argument("ordinary page selection");
            o.huge_pinned_memory=std::string(ordinary)!="1";
        }
        if(const char* serial=std::getenv("STRATA_DS41_PIPELINE_SERIAL")){
            if(std::string(serial)!="0"&&std::string(serial)!="1")throw std::invalid_argument("pipeline serial control");
            o.pipeline_overlap=std::string(serial)!="1";
        }
        o.engram_continuous = true; o.parallel_router = true; o.engram_aio = true; o.trace = false;
        o.dspark_prefix_commit = true; o.dense_q8_batch = true; o.dspark_gpu_greedy = true;
        auto reuse_flag=[](const char* name){const char* v=std::getenv(name);if(!v)return false;
            if(std::string(v)!="0"&&std::string(v)!="1")throw std::invalid_argument(name);return v[0]=='1';};
        o.moe_input_reuse=reuse_flag("STRATA_DS41_MOE_INPUT_REUSE");
        o.shared_q8_reuse=reuse_flag("STRATA_DS41_SHARED_Q8_REUSE");
        o.sm89_grouped_moe=reuse_flag("STRATA_DS41_SM89_GROUPED_MOE");
        strata::models::deepseek41::hc_project_reuse_set_enabled(reuse_flag("STRATA_DS41_HC_PROJECT_REUSE"));
        o.dspark_incremental_kv = true; o.dspark_draft_tokens = 5; o.shared_q8_pair = true;
        if (const char* dt = std::getenv("STRATA_DS41_DRAFT_TOKENS")) {
            const int v = std::atoi(dt);
            if (v != 5 && v != 7) throw std::invalid_argument("STRATA_DS41_DRAFT_TOKENS must be 5 or 7");
            o.dspark_draft_tokens = v;
        }
        o.dspark_adaptive_verification = true; o.dspark_fused_moe = true;
        o.dspark_batch_projection = true; o.target_verify_batch = true;
        std::ifstream costs(argv[7]);
        double draft_cost = 0;
        if (!(costs >> draft_cost) || draft_cost <= 0) throw std::runtime_error("cost header");
        o.dspark_draft_cost_ms = draft_cost;
        for (double& value : o.dspark_verify_cost_ms)
            if (!(costs >> value) || value <= 0) throw std::runtime_error("verify costs");
        strata::kernels::cpu::deepseek41_down_fusion_set_enabled(true);
#ifdef _WIN32
        _putenv_s("STRATA_DS41_MAIN_MOE_FUSION", "2");
#else
        setenv("STRATA_DS41_MAIN_MOE_FUSION", "2", 1);
#endif
        d::scores_fast_set_enabled(true); d::expert_dequant_fast_set_enabled(true);
        d::expert_mixed_fast_set_enabled(iq);
        d::expert_mixed_short_set_enabled(iq);
        // Optional STRATA_DS41_OPT_MASK selects decode paths bit by bit (0x8000 tensor-core routed MoE,
        // 0x40000 tensor-core q_b, 0x1000000 Q5_K tensor cores for the shared-expert down projection and q_b,
        // 0x20000000 fused tensor-core prefill MoE; the other bits are bit-exact). STRATA_DS41_OPT_MASK2 selects the
        // second set (0x400 BF16 fused prefill MoE instead of int8, 0x800 int8 fused kernel v2, 0x1000 two-row draft Q8
        // projections, 0x2000 row-per-thread draft chain; the last three byte-identical).
        // Unset keeps the built-in defaults.
        if (const char* mask_text = std::getenv("STRATA_DS41_OPT_MASK")) {
            const unsigned m = unsigned(std::strtoul(mask_text, nullptr, 0));
            d::expert_grouped_set_enabled(m & 1u); strata::kernels::native_output_a_q5_set_enabled(m & 2u);
            d::pinned_logits_set_enabled(m & 4u); d::shared_early_all_set_enabled(m & 8u);
            d::q5_rows8_set_enabled(m & 16u); d::expert_grouped_bf16_inputs_set_enabled(m & 32u);
            d::rms_resident_set_enabled(m & 64u); d::hc_staged_set_enabled(m & 128u);
            d::draft_q8_warp_set_enabled(m & 256u); d::index_select_topk_set_enabled(m & 512u);
            strata::kernels::native_mmvq_two_warp_all_set_enabled(m & 1024u);
            d::draft_dedup_set_enabled(m & 0x800u); d::draft_chain_set_enabled(m & 0x1000u);
            d::draft_group_set_enabled(m & 0x2000u); d::projection_prefetch_set_enabled(m & 0x4000u);
            d::expert_grouped_mma_set_enabled(m & 0x8000u); d::rope_fused_set_enabled(m & 0x10000u);
            d::hc_split_fused_set_enabled(m & 0x20000u); strata::kernels::native_q5_mma_set_enabled(m & 0x40000u);
            d::helper_affinity_set_enabled(m & 0x80000u); d::adaptive_rotation_all_set_enabled(m & 0x100000u);
            d::adaptive_promote_set_enabled(m & 0x200000u); d::decode_lru_set_enabled(m & 0x400000u);
            d::expert_grouped_mma_wide_set_enabled(m & 0x800000u); strata::kernels::native_q5_mma_long_set_enabled(m & 0x1000000u);
            d::hc_project_tile_set_enabled(m & 0x2000000u); d::hc_lane_set_enabled(m & 0x10000000u);
            d::fused_moe_set_enabled(m & 0x20000000u); d::fused_moe_set_cold_first(m & 0x40000000u); d::engram_direct_set_enabled(m & 0x80000000u);
            if (m & 0x4000000u) o.moe_input_reuse = true;
            if (const char* m2 = std::getenv("STRATA_DS41_OPT_MASK2")) {
                const unsigned v2 = unsigned(std::strtoul(m2, nullptr, 0));
                d::expert_grouped_ws_set_enabled(v2 & 1u); strata::kernels::native_mmvq_q5_pair_set_enabled(v2 & 2u); d::draft_stage_set_enabled(v2 & 4u); strata::kernels::native_mmvq_round_fused_set_enabled(v2 & 8u);
                d::spec_prefetch_set_enabled(v2 & 16u); d::route_side_set_enabled(v2 & 32u); strata::kernels::native_mmvq_round2_set_enabled(v2 & 64u);
                d::x_q8_keep_set_enabled(v2 & 128u); d::rms_q8_fused_set_enabled(v2 & 256u); d::rope_shared_fused_set_enabled(v2 & 512u);
                d::fused_moe_set_bf16(v2 & 1024u); d::fused_moe_set_int8_v2(v2 & 2048u);
                d::draft_q8_rows_set_enabled(v2 & 4096u); d::draft_chain_lane_set_enabled(v2 & 8192u);
                std::cerr << "DeepSeek decode-opt mask2=0x" << std::hex << v2 << std::dec << '\n';
            }
            if (m & 0x8000000u) o.shared_q8_reuse = true;
            std::cerr << "DeepSeek decode-opt mask=0x" << std::hex << m << std::dec << '\n';
        }
        if (const char* t = std::getenv("STRATA_DS41_FUSED_MIN")) d::fused_moe_set_min_tokens(std::atoi(t));
        const bool lazy_vis = std::getenv("STRATA_DS41_LAZY_VISION") && std::getenv("STRATA_DS41_LAZY_VISION")[0] == '1';
        if (lazy_vis) {
            const uint64_t needed = d::Workspace::bytes_needed(o.chunk, o, false);
            const uint64_t quantum = 64ull << 20;
            o.work = (needed + quantum - 1) / quantum * quantum;
        }
        // Match the established experiment's process-owned runtime lifetime.
        auto* runtime = new d::Runtime(model, o,
            argv[2], vision);
        // Preserve C37 request placement after runtime workers exist.
#ifdef __linux__
        cpu_set_t allowed_cpus; CPU_ZERO(&allowed_cpus);
        if (sched_getaffinity(0, sizeof(allowed_cpus), &allowed_cpus) == 0 && CPU_ISSET(8, &allowed_cpus)) {
            cpu_set_t request_cpu; CPU_ZERO(&request_cpu); CPU_SET(8, &request_cpu);
            if (sched_setaffinity(0, sizeof(request_cpu), &request_cpu))
                throw std::runtime_error("pin request/control thread CPU8");
        }
#endif
        using Access = d::PrefetchBlockBenchmark;
        o.hot_front = Access::rt(*runtime).options.hot_front;
        const unsigned huge_minimum = o.huge_pinned_memory?d::block_huge_min_percent():0;
        auto& primary=Access::rt(*runtime);
        for(auto* device:{&primary,primary.peer.get()})if(device){
            d::DeviceScope selected(device->device);const auto& host=device->experts->host_memory_info();
            host.write(std::cerr);std::cerr<<'\n';
            const bool pages=o.huge_pinned_memory?
                ((std::string(host.mode)=="registered_2m_blocks"||std::string(host.mode)=="registered_blocks_mixed_pages")&&
                 d::host_huge_sufficient(host.huge_before,host.mapped,huge_minimum)&&d::host_huge_sufficient(host.huge_after,host.mapped,huge_minimum)):
                (std::string(host.mode)=="registered_ordinary_blocks"&&host.huge_before==0&&host.huge_after==0);
            if(!pages||host.registration_count!=40||host.required_huge_percent!=huge_minimum||!host.logical||
               device->experts->hot_pairs().empty()||device->experts->gpu_bytes()>device->options.hot_front)
                throw std::runtime_error("block-pinned memory/coverage/residency gate");
            Access::startup_heat(Access::cache(*device),argv[6],false);Access::aligned(Access::cache(*device),false);
        }
        runtime->write_ledger(std::cerr); std::cerr << '\n';
        size_t free = 0, total = 0; d::gpu_check(cudaMemGetInfo(&free, &total));
        if (free < (700ull << 20)) throw std::runtime_error("GPU free-memory guard");
        std::cerr << "Experimental service: context=1048576 chunk=8192 work_mib=6720 vision=" << (vision.empty() ? "off" : "F32")
                  << " vision_router=" << (!vision.empty() && shards != 4 ? "backbone" : Access::rt(*runtime).gsq_vision_bias ? "external_f32" : "off")
                  << " block_pinned=40 huge_min_percent="
                  << huge_minimum << " draft=5 adaptive=1 shared_pair=1 main_fusion=2 scores_fast=1 dq_fast=1 mixed_fast=" << iq
                  << " iq_short_batch=" << iq << " hot_bytes=" << o.hot_front << " hot_auto=" << o.hot_auto << " free=" << free << '\n';
        std::cerr << "C37 serve: request_cpu=8 shared_early_submit=" << o.shared_early_submit
                  << " route_compact_handoff=" << o.route_compact_handoff << '\n';
        const int result = d::serve(*runtime, o);
        std::cerr << "Experimental IPC finished code=" << result << std::endl;
        std::_Exit(result);
    } catch (const std::exception& error) {
        std::cerr << "Experimental service: " << error.what() << std::endl;
        return 1;
    }
}
