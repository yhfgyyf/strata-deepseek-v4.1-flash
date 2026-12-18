#include "strata/models/deepseek41/integrity.hpp"
#include "strata/models/deepseek41/iq3xxs_digests.hpp"
#include "strata/models/deepseek41/q2k_xl_digests.hpp"
#include "strata/models/deepseek41/gsq_rco_1017_digests.hpp"
#include "strata/models/deepseek41/gsq_rco_1214_digests.hpp"
#include "strata/artifact/gguf_split.hpp"
#include <array>
#include <cstdint>
#include <fstream>
#include <filesystem>
#include <stdexcept>
#include <sstream>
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

namespace strata::models::deepseek41 {
namespace {
struct FileIdentity {
    std::array<uint64_t, 5> primary{};
    uint64_t alt_changed = 0;
    bool has_alt_changed = false;
};

#ifdef _WIN32
uint64_t filetime_to_unix_ns(uint64_t ft) {
    constexpr uint64_t epoch_diff = 116444736000000000ULL;
    return ft >= epoch_diff ? (ft - epoch_diff) * 100ULL : 0ULL;
}

FileIdentity stat_identity(const std::string& path) {
    if (path.empty()) throw std::runtime_error("DeepSeek weight file is missing or not regular: " + path);
    const auto wpath = std::filesystem::path(path).wstring();
    HANDLE h = CreateFileW(wpath.c_str(), FILE_READ_ATTRIBUTES,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE)
        throw std::runtime_error("DeepSeek weight file is not regular: " + path);
    BY_HANDLE_FILE_INFORMATION info{};
    const BOOL ok = GetFileInformationByHandle(h, &info);
    FILE_BASIC_INFO basic{};
    const BOOL ok_basic = GetFileInformationByHandleEx(h, FileBasicInfo, &basic, sizeof(basic));
    CloseHandle(h);
    if (!ok || (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY))
        throw std::runtime_error("DeepSeek weight file is not regular: " + path);
    const uint64_t ino = (uint64_t(info.nFileIndexHigh) << 32) | uint64_t(info.nFileIndexLow);
    const uint64_t size = (uint64_t(info.nFileSizeHigh) << 32) | uint64_t(info.nFileSizeLow);
    const uint64_t mtime = (uint64_t(info.ftLastWriteTime.dwHighDateTime) << 32) | uint64_t(info.ftLastWriteTime.dwLowDateTime);
    const uint64_t ctime = (uint64_t(info.ftCreationTime.dwHighDateTime) << 32) | uint64_t(info.ftCreationTime.dwLowDateTime);
    FileIdentity out;
    out.primary = {uint64_t(info.dwVolumeSerialNumber), ino, size,
                   filetime_to_unix_ns(mtime), filetime_to_unix_ns(ctime)};
    if (ok_basic && basic.ChangeTime.QuadPart > 0) {
        out.alt_changed = filetime_to_unix_ns(uint64_t(basic.ChangeTime.QuadPart));
        out.has_alt_changed = true;
    }
    return out;
}
#else
FileIdentity stat_identity(const std::string& path) {
    struct stat state{};
    if (path.empty() || stat(path.c_str(), &state) || !S_ISREG(state.st_mode))
        throw std::runtime_error("DeepSeek weight file is not regular");
#ifdef __APPLE__
    const uint64_t modified = uint64_t(state.st_mtimespec.tv_sec) * 1000000000 + state.st_mtimespec.tv_nsec;
    const uint64_t changed = uint64_t(state.st_ctimespec.tv_sec) * 1000000000 + state.st_ctimespec.tv_nsec;
#else
    const uint64_t modified = uint64_t(state.st_mtim.tv_sec) * 1000000000 + state.st_mtim.tv_nsec;
    const uint64_t changed = uint64_t(state.st_ctim.tv_sec) * 1000000000 + state.st_ctim.tv_nsec;
#endif
    FileIdentity out;
    out.primary = {uint64_t(state.st_dev), uint64_t(state.st_ino), uint64_t(state.st_size), modified, changed};
    return out;
}
#endif

bool identity_matches(const std::array<uint64_t, 5>& recorded, const FileIdentity& actual) {
    if (recorded == actual.primary) return true;
    if (actual.has_alt_changed) {
        auto alt = actual.primary;
        alt[4] = actual.alt_changed;
        if (recorded == alt) return true;
    }
    return false;
}

void require_file(const std::string& proof,const std::string& kind,const std::string& path,const std::string& expected,
                  const std::string& alternative = {}) {
    if (expected.empty() || path.empty() || proof.empty()) throw std::invalid_argument("DeepSeek full-hash proof is required");
    const FileIdentity actual = stat_identity(path);
    std::ifstream input(proof);
    std::string header;
    std::getline(input, header);
    if (!header.empty() && header.back() == '\r') header.pop_back();
    if (header != "STRATA_DSV41_SHA256_V1") throw std::runtime_error("DeepSeek full-hash proof header is missing");
    std::string name, hash;
    std::array<uint64_t, 5> identity{};
    bool found = false;
    while (input >> name >> hash >> identity[0] >> identity[1] >> identity[2] >> identity[3] >> identity[4]) {
        if (name != kind) continue;
        if (found || (hash != expected && hash != alternative) || !identity_matches(identity, actual))
            throw std::runtime_error("DeepSeek " + kind + " full-hash proof is stale or does not match the approved weights");
        found = true;
    }
    if (!input.eof() || !found) throw std::runtime_error("DeepSeek " + kind + " full-hash proof is missing or invalid");
}
}
void require_integrity(const std::string& proof, const std::string& kind, const std::string& path, const std::string& expected_override) {
    if (proof == "-" || proof == "none") {
        (void)stat_identity(path);
        return;
    }
    if (kind == "vision_bias") {
        require_file(proof, kind, path, gsq_vision_bias_sha256);
        return;
    }
    std::string expected = kind == "main" ? "11f46543370256ef616b6e458b6950e148625b5f8b7545173d124445d3393c53" :
        kind == "draft" ? "d5de12076cac2378cf8cdbf0853d8e0afb0a0cd06e6ef2829d0aceee69ff94a9" :
        kind == "vision" ? "bd8a7593fc3721fad8ef84689beeb65437cd7a75326f005d6f741521a872d09e" : "";
    if(!expected_override.empty()){
        if((kind!="draft"&&kind!="vision")||expected_override.size()!=64||expected_override.find_first_not_of("0123456789abcdef")!=std::string::npos)
            throw std::invalid_argument("DeepSeek sidecar digest must be lowercase SHA256");
        expected=expected_override;
    }
    if(kind=="main"){
        const auto shards=gguf_split_paths(path);
        if(shards.size()==gsq_rco_1017_ple_sha256.size()) {
            for(size_t i=0;i<shards.size();++i)
                require_file(proof,"main."+std::to_string(i+1),shards[i],gsq_rco_1017_ple_sha256[i]);
            return;
        }
        if(shards.size()==4) {
            for(size_t i=0;i<shards.size();++i)
                require_file(proof,"main."+std::to_string(i+1),shards[i],gsq_rco_1017_sha256[i],
                             i==3?gsq_rco_1017_uncensored_shard4_sha256:"");
            require_file(proof,"engram",(std::filesystem::path(path).parent_path()/gsq_rco_1017_engram_file).string(),gsq_rco_1017_sha256[4]);
            return;
        }
        if(shards.size()>1){
            if(shards.size()!=iq3xxs_sha256.size())throw std::invalid_argument("DeepSeek unapproved main shard count");
            // Both checkpoints have the same metadata-only first shard. Select a
            // complete approved family from shard two, then verify every member.
            const std::array<const char*,7>* family=nullptr;
            std::ifstream input(proof);std::string line;
            while(std::getline(input,line)){
                std::istringstream row(line);std::string name,hash;row>>name>>hash;
                if(name!="main.2")continue;
                if(family)throw std::runtime_error("DeepSeek duplicate main.2 proof");
                if(hash==iq3xxs_sha256[1])family=&iq3xxs_sha256;
                else if(hash==q2k_xl_sha256[1])family=&q2k_xl_sha256;
                else if(hash==gsq_rco_1214_uncensored_sha256[1])family=&gsq_rco_1214_uncensored_sha256;
                else throw std::runtime_error("DeepSeek unapproved main checkpoint family");
            }
            if(!family)throw std::runtime_error("DeepSeek main checkpoint family proof is missing");
            for(size_t i=0;i<shards.size();++i)
                require_file(proof,"main."+std::to_string(i+1),shards[i],(*family)[i]);
            return;
        }
    }
    require_file(proof,kind,path,expected);
}
} // namespace strata::models::deepseek41
