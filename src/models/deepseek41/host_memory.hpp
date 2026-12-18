#pragma once
#include "expert_host_layout.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <thread>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#ifdef __linux__
#include <sys/mman.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace strata::models::deepseek41 {
// These owners do not synchronize consumers. Pipelines must drain their streams
// and release source leases before destroying them, as with ordinary pinned RAM.
struct HostMemoryInfo {
    uint64_t logical=0,mapped=0,huge_before=0,huge_after=0,attempted_huge=0;
    uint64_t registration_count=0,largest_registration=0;
    double allocation_ms=0,registration_ms=0;
    unsigned required_huge_percent=100;
    const char* mode="ordinary";
    const char* fallback="none";
    void write(std::ostream& out)const {
        out<<"{\"logical_bytes\":"<<logical<<",\"mapped_bytes\":"<<mapped
           <<",\"huge_before_bytes\":"<<huge_before<<",\"huge_after_bytes\":"<<huge_after
           <<",\"attempted_huge_bytes\":"<<attempted_huge
           <<",\"registration_count\":"<<registration_count<<",\"largest_registration_bytes\":"<<largest_registration
           <<",\"allocation_ms\":"<<allocation_ms<<",\"registration_ms\":"<<registration_ms
           <<",\"required_huge_percent\":"<<required_huge_percent
           <<",\"mode\":\""<<mode<<"\",\"fallback\":\""<<fallback<<"\"}";
    }
};
inline unsigned block_huge_min_percent(){
    const char* value=std::getenv("STRATA_DS41_BLOCK_HUGE_MIN_PERCENT");
    if(!value || std::strcmp(value,"100")==0)return 100;
    if(std::strcmp(value,"98")==0)return 98;
    throw std::invalid_argument("DeepSeek block huge-page minimum must be 98 or 100");
}
inline bool host_huge_sufficient(uint64_t huge,uint64_t mapped,unsigned percent){
    if(!mapped || huge>mapped || (percent!=98&&percent!=100))return false;
    const auto required=(mapped/100)*percent+((mapped%100)*percent+99)/100;
    return huge>=required;
}
inline double host_elapsed(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
}
class HugeHostRegion {
public:
    static constexpr uint64_t page=expert_host_page;
    ~HugeHostRegion(){reset();}
    HugeHostRegion()=default;
    HugeHostRegion(const HugeHostRegion&)=delete;
    uint8_t* get()const{return data_;}
    uint64_t size()const{return bytes_;}
    void reset(){
#ifdef __linux__
        if(reservation_)munmap(reservation_,reserved_);
#elif defined(_WIN32)
        if(reservation_)VirtualFree(reservation_,0,MEM_RELEASE);
#endif
        reservation_=nullptr;data_=nullptr;reserved_=bytes_=0;
    }
    bool allocate(uint64_t count,HostMemoryInfo& info,unsigned minimum_percent=100){
        if(data_)throw std::logic_error("host region already allocated");
        const auto start=std::chrono::steady_clock::now();
        info.logical=count;info.required_huge_percent=minimum_percent;
        if(minimum_percent!=98&&minimum_percent!=100)throw std::invalid_argument("DeepSeek huge-page minimum");
        if(!count || count>SIZE_MAX-4*page){info.fallback="size";return false;}
#ifdef __linux__
        uint64_t pmd_size=0;
        std::ifstream policy("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size");policy>>pmd_size;
        if(pmd_size!=page){info.fallback="pmd_size";return false;}
        bytes_=(count+page-1)/page*page;reserved_=bytes_+3*page;
        void* address=mmap(nullptr,reserved_,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if(address==MAP_FAILED){reserved_=bytes_=0;info.fallback="mmap";return false;}
        reservation_=address;
        const auto base=reinterpret_cast<uintptr_t>(address);
        data_=reinterpret_cast<uint8_t*>((base+2*page-1)/page*page);
        if(mprotect(data_,bytes_,PROT_READ|PROT_WRITE) || madvise(data_,bytes_,MADV_HUGEPAGE)){
            info.fallback="madvise";reset();return false;
        }
        // Fault every byte before registration: advice/alignment alone is not proof.
        std::memset(data_,0,bytes_);
        info.mapped=bytes_;info.huge_before=huge_bytes();
        for(int attempt=0;attempt<4&&info.huge_before!=bytes_;++attempt){
            if(attempt)std::this_thread::sleep_for(std::chrono::milliseconds(100));
            const auto before=info.huge_before;
            const auto collapse_start=std::chrono::steady_clock::now();
            // Linux UAPI MADV_COLLAPSE=25 (available since 6.1); this host's
            // userspace headers predate it. Operate only on our unregistered VMA.
            constexpr int collapse_advice=25;
            const int status=madvise(data_,bytes_,collapse_advice);
            const int error=status?errno:0;
            info.huge_before=huge_bytes();
            std::cerr<<"DeepSeek host_memory collapse {\"bytes\":"<<bytes_
                <<",\"huge_before\":"<<before<<",\"huge_after\":"<<info.huge_before
                <<",\"attempt\":"<<attempt+1<<",\"status\":"<<status<<",\"errno\":"<<error
                <<",\"milliseconds\":"<<host_elapsed(collapse_start)<<"}\n";
            if(status&&error!=ENOMEM&&error!=EAGAIN)break;
        }
        info.allocation_ms=host_elapsed(start);
        if(!host_huge_sufficient(info.huge_before,bytes_,minimum_percent)){info.attempted_huge=info.huge_before;info.huge_before=0;info.fallback="incomplete_thp";reset();return false;}
        return true;
#else
        info.fallback="platform";return false;
#endif
    }
    bool allocate_ordinary(uint64_t count,HostMemoryInfo& info){
        if(data_)throw std::logic_error("host region already allocated");
        if(!count || count>SIZE_MAX-4*page)return false;
#ifdef __linux__
        const auto start=std::chrono::steady_clock::now();
        bytes_=(count+page-1)/page*page;reserved_=bytes_+3*page;
        reservation_=mmap(nullptr,reserved_,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if(reservation_==MAP_FAILED){reservation_=nullptr;reserved_=bytes_=0;return false;}
        const auto base=reinterpret_cast<uintptr_t>(reservation_);
        data_=reinterpret_cast<uint8_t*>((base+2*page-1)/page*page);
        if(mprotect(data_,bytes_,PROT_READ|PROT_WRITE)||madvise(data_,bytes_,MADV_NOHUGEPAGE)){reset();return false;}
        info.logical=count;info.mapped=bytes_;info.required_huge_percent=0;info.mode="ordinary_blocks";
        info.allocation_ms=host_elapsed(start);return true;
#elif defined(_WIN32)
        const auto start=std::chrono::steady_clock::now();
        bytes_=(count+page-1)/page*page;reserved_=bytes_+3*page;
        reservation_=VirtualAlloc(nullptr,reserved_,MEM_RESERVE,PAGE_NOACCESS);
        if(!reservation_){reserved_=bytes_=0;return false;}
        const auto base=reinterpret_cast<uintptr_t>(reservation_);
        data_=reinterpret_cast<uint8_t*>((base+2*page-1)/page*page);
        if(!VirtualAlloc(data_,bytes_,MEM_COMMIT,PAGE_READWRITE)){reset();return false;}
        info.logical=count;info.mapped=bytes_;info.required_huge_percent=0;info.mode="ordinary_blocks";
        info.allocation_ms=host_elapsed(start);return true;
#else
        return false;
#endif
    }
    uint64_t huge_bytes()const{
        if(!data_)return 0;
        std::ifstream input("/proc/self/smaps");std::string line;
        bool own=false;uint64_t total=0;uintptr_t mapped_end=0;
        const auto begin=reinterpret_cast<uintptr_t>(data_),end=begin+bytes_;
        while(std::getline(input,line)){
            uintptr_t lo=0,hi=0;char dash=0;
            std::istringstream header(line);
            if(header>>std::hex>>lo>>dash>>hi && dash=='-'){own=lo>=begin && hi<=end;mapped_end=hi;}
            if(own && line.rfind("AnonHugePages:",0)==0){
                uint64_t kib=0;std::istringstream value(line.substr(14));value>>kib;total+=kib*1024;
                // procfs generates smaps lazily. Do not walk unrelated, large
                // pinned mappings after the guarded region has been verified.
                if(mapped_end==end)return total;
            }
        }
        return total;
    }
private:
    void* reservation_=nullptr;
    uint8_t* data_=nullptr;
    uint64_t reserved_=0,bytes_=0;
};
struct HostRegistration {
    void* data;
    uint64_t bytes;
    HostRegistration(void* pointer,uint64_t count):data(pointer),bytes(count){
        const auto error=cudaHostRegister(data,bytes,cudaHostRegisterPortable);
        if(error!=cudaSuccess)throw std::runtime_error(std::string("DeepSeek host registration: ")+cudaGetErrorString(error));
        registered_=true;
    }
    ~HostRegistration(){if(registered_)cudaHostUnregister(data);}
    HostRegistration(const HostRegistration&)=delete;
    static std::unique_ptr<HostRegistration> attempt(void* pointer,uint64_t count){
        auto owner=std::unique_ptr<HostRegistration>(new HostRegistration(pointer,count,Unregistered{}));
        const auto error=cudaHostRegister(pointer,count,cudaHostRegisterPortable);
        if(error==cudaSuccess){owner->registered_=true;return owner;}
        if(error!=cudaErrorMemoryAllocation && error!=cudaErrorNotSupported && error!=cudaErrorInvalidValue)
            throw std::runtime_error(std::string("DeepSeek huge host registration: ")+cudaGetErrorString(error));
        cudaGetLastError();return nullptr;
    }
private:
    struct Unregistered{};
    HostRegistration(void* pointer,uint64_t count,Unregistered):data(pointer),bytes(count){}
    bool registered_=false;
};
inline bool register_huge(HugeHostRegion& region,std::vector<std::unique_ptr<HostRegistration>>& registrations,
                          uint64_t count,HostMemoryInfo& info,const std::vector<uint64_t>& boundaries={},unsigned minimum_percent=100){
    if(!boundaries.empty()){
        if(boundaries.size()<2 || boundaries.front()!=0 || boundaries.back()!=count)
            throw std::invalid_argument("DeepSeek host registration boundaries");
        for(size_t i=1;i<boundaries.size();++i)
            if(boundaries[i]<=boundaries[i-1] || boundaries[i]%HugeHostRegion::page)
                throw std::invalid_argument("DeepSeek host registration alignment");
    }
    if(!region.allocate(count,info,minimum_percent))return false;
    const auto start=std::chrono::steady_clock::now();
    std::vector<std::unique_ptr<HostRegistration>> pending;
    try{
        const auto spans=boundaries.empty()?std::vector<uint64_t>{0,region.size()}:boundaries;
        pending.reserve(spans.size()-1);
        for(size_t i=1;i<spans.size();++i){
            auto owner=HostRegistration::attempt(region.get()+spans[i-1],spans[i]-spans[i-1]);
            if(!owner)break;
            pending.push_back(std::move(owner));
        }
        info.registration_ms=host_elapsed(start);
        if(pending.size()==spans.size()-1){
            info.huge_after=region.huge_bytes();
            if(host_huge_sufficient(info.huge_after,region.size(),minimum_percent)){
                for(const auto& owner:pending)info.largest_registration=std::max(info.largest_registration,owner->bytes);
                info.registration_count=pending.size();
                registrations=std::move(pending);
                info.mode=info.huge_after==region.size()?(boundaries.empty()?"registered_2m":"registered_2m_blocks"):
                    (boundaries.empty()?"registered_mixed_pages":"registered_blocks_mixed_pages");return true;
            }
            info.fallback="post_register_thp";
        }else info.fallback="registration";
    }catch(...){pending.clear();region.reset();throw;}
    // Registration must be released before the backing mapping, including fallback.
    pending.clear();region.reset();info.attempted_huge=info.huge_before;info.huge_before=info.huge_after=0;return false;
}
class HostArena {
public:
    void allocate(uint64_t count,bool prefer_huge,const std::vector<uint64_t>& boundaries={}){
        if(get())throw std::logic_error("expert host arena already allocated");
        info.logical=count;
        if(prefer_huge){
            const auto minimum=boundaries.empty()?100:block_huge_min_percent();
            if(register_huge(huge_,registrations_,count,info,boundaries,minimum))return;
            if(!boundaries.empty()){
                std::cerr<<"DeepSeek host_memory rejected ";info.write(std::cerr);std::cerr<<'\n';
                throw std::runtime_error("DeepSeek block-pinned memory requires "+std::to_string(minimum)+"% huge-page registration");
            }
        }
        if(!prefer_huge&&!boundaries.empty()){
            if(boundaries.front()!=0||boundaries.back()!=count)throw std::invalid_argument("ordinary host block bounds");
            for(size_t i=1;i<boundaries.size();++i)
                if(boundaries[i]<=boundaries[i-1]||boundaries[i]%HugeHostRegion::page)throw std::invalid_argument("ordinary host block alignment");
            if(!huge_.allocate_ordinary(count,info))throw std::runtime_error("ordinary host block allocation");
            boundaries_=boundaries;return;
        }
        const auto start=std::chrono::steady_clock::now();
        heap_.reset(new uint8_t[count]);info.allocation_ms+=host_elapsed(start);
        info.mapped=count;info.mode="ordinary";
    }
    void register_if_needed(){
        if(!registrations_.empty())return;
        const auto start=std::chrono::steady_clock::now();
        const auto spans=boundaries_.empty()?std::vector<uint64_t>{0,info.logical}:boundaries_;
        for(size_t i=1;i<spans.size();++i){
            registrations_.push_back(std::make_unique<HostRegistration>(get()+spans[i-1],spans[i]-spans[i-1]));
            info.largest_registration=std::max(info.largest_registration,spans[i]-spans[i-1]);
        }
        info.registration_count=registrations_.size();
        info.registration_ms+=host_elapsed(start);info.mode=boundaries_.empty()?"registered_ordinary":"registered_ordinary_blocks";
    }
    uint8_t* get()const{return huge_.get()?huge_.get():heap_.get();}
    explicit operator bool()const{return get()!=nullptr;}
    bool pinned()const{return !registrations_.empty();}
    const HostMemoryInfo& memory_info()const{return info;}
private:
    HostMemoryInfo info;
    std::unique_ptr<uint8_t[]> heap_;
    HugeHostRegion huge_;
    std::vector<std::unique_ptr<HostRegistration>> registrations_;
    std::vector<uint64_t> boundaries_;
};
struct Pinned {
    uint8_t* data=nullptr;
    uint64_t bytes=0;
    bool pinned=true;
    std::unique_ptr<uint8_t[]> fallback;
    HostMemoryInfo info;
    explicit Pinned(uint64_t count,bool force_pageable=false,bool prefer_huge=false):bytes(count){
        info.logical=count;
        if(!force_pageable && prefer_huge && register_huge(huge_,registrations_,count,info)){
            data=huge_.get();return;
        }
        const auto start=std::chrono::steady_clock::now();
        const auto error=force_pageable?cudaErrorMemoryAllocation:cudaHostAlloc(reinterpret_cast<void**>(&data),count,cudaHostAllocDefault);
        if(error==cudaErrorMemoryAllocation){
            if(!force_pageable)cudaGetLastError();
            fallback.reset(new uint8_t[count]);data=fallback.get();pinned=false;info.mode="pageable";
            std::cerr<<"DeepSeek pageable staging fallback bytes="<<count<<'\n';
        }else if(error!=cudaSuccess)throw std::runtime_error(std::string("DeepSeek pinned allocation: ")+cudaGetErrorString(error));
        else info.mode="cuda_host_alloc";
        info.mapped=count;info.allocation_ms+=host_elapsed(start);
    }
    ~Pinned(){if(data && pinned && registrations_.empty())cudaFreeHost(data);}
    Pinned(const Pinned&)=delete;
private:
    HugeHostRegion huge_;
    std::vector<std::unique_ptr<HostRegistration>> registrations_;
};
}
