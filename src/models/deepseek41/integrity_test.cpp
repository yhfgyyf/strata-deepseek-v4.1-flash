#include "strata/models/deepseek41/integrity.hpp"
#include "strata/models/deepseek41/iq3xxs_digests.hpp"
#include "strata/models/deepseek41/q2k_xl_digests.hpp"
#include "strata/models/deepseek41/gsq_rco_1017_digests.hpp"
#include "strata/models/deepseek41/gsq_rco_1214_digests.hpp"
#include "strata/artifact/gguf_split.hpp"
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/stat.h>
#endif

namespace {
std::array<uint64_t, 5> test_stat(const std::filesystem::path& path) {
#ifdef _WIN32
    HANDLE h = CreateFileW(path.wstring().c_str(), FILE_READ_ATTRIBUTES,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("fixture stat");
    BY_HANDLE_FILE_INFORMATION info{};
    const BOOL ok = GetFileInformationByHandle(h, &info);
    CloseHandle(h);
    if (!ok) throw std::runtime_error("fixture stat");
    auto to_ns = [](FILETIME ft) -> uint64_t {
        const uint64_t raw = (uint64_t(ft.dwHighDateTime) << 32) | uint64_t(ft.dwLowDateTime);
        constexpr uint64_t epoch = 116444736000000000ULL;
        return raw >= epoch ? (raw - epoch) * 100ULL : 0ULL;
    };
    return {uint64_t(info.dwVolumeSerialNumber),
            (uint64_t(info.nFileIndexHigh) << 32) | uint64_t(info.nFileIndexLow),
            (uint64_t(info.nFileSizeHigh) << 32) | uint64_t(info.nFileSizeLow),
            to_ns(info.ftLastWriteTime), to_ns(info.ftCreationTime)};
#else
    struct stat s{};
    if (stat(path.c_str(), &s)) throw std::runtime_error("fixture stat");
#ifdef __APPLE__
    const auto modified = uint64_t(s.st_mtimespec.tv_sec) * 1000000000 + s.st_mtimespec.tv_nsec;
    const auto changed = uint64_t(s.st_ctimespec.tv_sec) * 1000000000 + s.st_ctimespec.tv_nsec;
#else
    const auto modified = uint64_t(s.st_mtim.tv_sec) * 1000000000 + s.st_mtim.tv_nsec;
    const auto changed = uint64_t(s.st_ctim.tv_sec) * 1000000000 + s.st_ctim.tv_nsec;
#endif
    return {uint64_t(s.st_dev), uint64_t(s.st_ino), uint64_t(s.st_size), modified, changed};
#endif
}
}

using strata::models::deepseek41::require_integrity;
int main() {
    try {
        const auto root=std::filesystem::temp_directory_path()/
            ("strata-ds41-proof-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directory(root);
        struct Cleanup { std::filesystem::path root; ~Cleanup(){std::filesystem::remove_all(root);} } cleanup{root};
        const auto weight=root/"weight",proof=root/"proof";
        std::ofstream(weight)<<"fixture";
        const auto s = test_stat(weight);
        auto write=[&](bool correct){
            std::ofstream out(proof);out<<"STRATA_DSV41_SHA256_V1\nmain "
                <<(correct?"11f46543370256ef616b6e458b6950e148625b5f8b7545173d124445d3393c53":"wrong")<<' '
                <<s[0]<<' '<<s[1]<<' '<<s[2]<<' '<<s[3]<<' '<<s[4]<<'\n';
        };
        auto refuses=[&](const std::string& kind){
            try{require_integrity(proof.string(),kind,weight.string());}
            catch(const std::exception&){return;}
            throw std::runtime_error("invalid proof was accepted");
        };
        refuses("main");write(false);refuses("main");write(true);
        // This tests trusted proof parsing/freshness. The tiny fixture is not an actual model hash claim.
        require_integrity(proof.string(),"main",weight.string());refuses("draft");
        std::ofstream(weight,std::ios::app)<<"changed";refuses("main");
        const auto first=(root/"fixture-00001-of-00007.gguf").string();
        const auto shards=strata::gguf_split_paths(first,false);
        for(const auto& path:shards)std::ofstream(path)<<"fixture";
        auto split_proof=[&](int count,int family_kind=0,bool mixed=false){
            std::ofstream out(proof);out<<"STRATA_DSV41_SHA256_V1\n";
            for(int i=0;i<count;++i){
                const auto q = test_stat(shards[i]);
                const char* h = (family_kind==2 && !(mixed&&i==3)) ? strata::models::deepseek41::gsq_rco_1214_uncensored_sha256[i] :
                                (family_kind==1 && !(mixed&&i==3)) ? strata::models::deepseek41::q2k_xl_sha256[i] :
                                strata::models::deepseek41::iq3xxs_sha256[i];
                out<<"main."<<i+1<<' '<<h<<' '<<q[0]<<' '<<q[1]<<' '<<q[2]<<' '<<q[3]<<' '<<q[4]<<'\n';
            }
        };
        auto split_refuses=[&]{
            try{require_integrity(proof.string(),"main",first);}
            catch(const std::exception&){return;}
            throw std::runtime_error("incomplete or stale split proof accepted");
        };
        split_proof(6);split_refuses();
        split_proof(7,0);require_integrity(proof.string(),"main",shards[3]);
        split_proof(7,1);require_integrity(proof.string(),"main",shards[3]);
        split_proof(7,2);require_integrity(proof.string(),"main",shards[3]);
        split_proof(7,1,true);split_refuses();
        split_proof(7,2,true);split_refuses();
        split_proof(7,1);
        std::ofstream(shards.back(),std::ios::app)<<"changed";split_refuses();
        split_proof(7,0);
        std::filesystem::remove(shards.back());split_refuses();
        const auto gsq_first=(root/"gsq-00001-of-00004.gguf").string();
        const auto gsq_shards=strata::gguf_split_paths(gsq_first,false);
        const auto engram=root/strata::models::deepseek41::gsq_rco_1017_engram_file;
        for(const auto& path:gsq_shards)std::ofstream(path)<<"fixture";
        std::ofstream(engram)<<"fixture";
        auto gsq_proof=[&](const std::string& fourth,bool wrong_first=false,bool duplicate=false){
            std::ofstream out(proof);out<<"STRATA_DSV41_SHA256_V1\n";
            for(size_t i=0;i<5;++i){
                const auto path=i<4?std::filesystem::path(gsq_shards[i]):engram;
                const auto q = test_stat(path);
                for(int copy=0;copy<(duplicate&&i==3?2:1);++copy)
                    out<<(i<4?"main."+std::to_string(i+1):"engram")<<' '
                        <<(i==3?fourth:i==0&&wrong_first?"wrong":strata::models::deepseek41::gsq_rco_1017_sha256[i])<<' '
                        <<q[0]<<' '<<q[1]<<' '<<q[2]<<' '<<q[3]<<' '<<q[4]<<'\n';
            }
        };
        auto gsq_refuses=[&]{
            try{require_integrity(proof.string(),"main",gsq_first);}
            catch(const std::exception&){return;}
            throw std::runtime_error("invalid GSQ proof accepted");
        };
        const std::string uncensored="18305a5afbf8087e1f88a9f2978cc74650357f482629d346349ed374cb7c8451";
        gsq_proof(strata::models::deepseek41::gsq_rco_1017_sha256[3]);
        require_integrity(proof.string(),"main",gsq_first);
        gsq_proof(uncensored);require_integrity(proof.string(),"main",gsq_shards[3]);
        gsq_proof("unknown");gsq_refuses();
        gsq_proof(uncensored,true);gsq_refuses();
        gsq_proof(uncensored,false,true);gsq_refuses();
        gsq_proof(uncensored);
        std::ofstream(gsq_shards.back(),std::ios::app)<<"changed";gsq_refuses();
        gsq_proof(uncensored);
        std::filesystem::remove(engram);gsq_refuses();
        const auto ple_first=(root/"gsq-00001-of-00006.gguf").string();
        const auto ple_shards=strata::gguf_split_paths(ple_first,false);
        for(const auto& path:ple_shards)std::ofstream(path)<<"fixture";
        auto ple_proof=[&](int count,bool wrong=false){
            std::ofstream out(proof);out<<"STRATA_DSV41_SHA256_V1\n";
            for(int i=0;i<count;++i){
                const auto q = test_stat(ple_shards[i]);
                out<<"main."<<i+1<<' '<<(wrong&&i==3?uncensored:strata::models::deepseek41::gsq_rco_1017_ple_sha256[i])<<' '
                    <<q[0]<<' '<<q[1]<<' '<<q[2]<<' '<<q[3]<<' '<<q[4]<<'\n';
            }
        };
        auto ple_refuses=[&]{
            try{require_integrity(proof.string(),"main",ple_first);}
            catch(const std::exception&){return;}
            throw std::runtime_error("invalid six-shard proof accepted");
        };
        ple_proof(6);require_integrity(proof.string(),"main",ple_first);
        ple_proof(5);ple_refuses();ple_proof(6,true);ple_refuses();
        ple_proof(6);std::ofstream(ple_shards.back(),std::ios::app)<<"changed";ple_refuses();
        std::cout<<"DeepSeek proof identity and refusal passed\n";return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
