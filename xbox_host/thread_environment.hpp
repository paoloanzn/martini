#pragma once
#include "xbox_host/pe_image.hpp"

#include <atomic>
#include <chrono>
#include <functional>
#include <map>
#include <mutex>
#include <pthread.h>

namespace martini::xbox {
class Host;
// An AOT function can have a large native spill frame independent of RSP.
// This stack is reserved address space, not a second guest stack allocation.
class TranslatedWorker {
    pthread_t thread_{};
    static void* start(void* context);

  public:
    explicit TranslatedWorker(std::function<void()> run);
    TranslatedWorker(const TranslatedWorker&) = delete;
    TranslatedWorker& operator=(const TranslatedWorker&) = delete;
    ~TranslatedWorker();
};
class ThreadEnvironment {
    struct Thread {
        alignas(4096) std::array<uint8_t, 8192> teb{};
        std::array<uint64_t, 256> modules{};
        std::map<uint32_t, uint64_t> fiber;
        std::vector<std::vector<uint8_t>> storage;
        uint32_t apartments = 0;
        bool sta = false;
        uint64_t address() {
            return reinterpret_cast<uint64_t>(teb.data());
        }
    };

  public:
    ThreadEnvironment(Host& host, const Image& image);
    uint64_t counterTicks() const {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now() - start_)
            .count();
    }
    void addModule(const Image& image, std::span<uint8_t> memory);
    static void setError(uint32_t code);
    void finishThread();
    static Host& currentHost() {
        return active_->environment.host_;
    }
    // Restores both the guest and the previous stack bounds on a nested callback.
    class Activation {
      public:
        Activation(ThreadEnvironment& environment, std::span<uint64_t> stack);
        Activation(const Activation&) = delete;
        Activation& operator=(const Activation&) = delete;
        ~Activation();
        uint64_t address() const {
            return thread_.address();
        }
        ThreadEnvironment& environment;

      private:
        Thread& thread_;
        Activation* previous_;
        uint64_t top_, bottom_;
    };

  private:
    static thread_local Activation* active_;
    static uint32_t initializeApartment(uint64_t reserved, uint32_t mode);
    static void leaveApartment();
    static uint32_t apartmentType(uint32_t* type, uint32_t* qualifier);
    static uint32_t apartmentToken(uint64_t* out);
    void bindApartments();
    std::atomic_uint servers_{0};
    static uint32_t lastError();
    std::map<uint32_t, uint64_t> destructors_;
    static uint32_t flsAlloc(uint64_t callback);
    static uint32_t flsFree(uint32_t slot);
    static uint64_t flsGet(uint32_t slot);
    static uint32_t flsSet(uint32_t slot, uint64_t value);
    static uint32_t allocate();
    static uint32_t release(uint32_t slot);
    static uint32_t set(uint32_t slot, uint64_t value);
    static uint64_t get(uint32_t slot);
    static uint64_t elapsed();
    static uint32_t counter(uint64_t out);
    Thread& current();
    Host& host_;
    std::mutex lock_;
    uint64_t slots_ = 0;
    std::map<uint64_t, Thread> threads_;
    alignas(16) std::array<uint8_t, 4096> peb_{};
    struct Template {
        std::vector<uint8_t> data;
        uint32_t alignment;
    };
    std::vector<Template> templates_;
    void instantiate(Thread& thread, size_t index);
    const std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
};
} // namespace martini::xbox
