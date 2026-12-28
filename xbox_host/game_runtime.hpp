#pragma once
#include "xbox_host/game_saves.hpp"

#include <array>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <optional>

namespace martini::xbox {
class Host;
// A page slice shares ownership with the original physical allocation, even
// when the guest has already remapped the VA that exposed the slice.
struct PhysicalAllocation {
    std::shared_ptr<uint8_t> backing;
    size_t size;
};
std::optional<PhysicalAllocation> gpuAllocation(const std::shared_ptr<uint8_t>& backing);
class GameRuntime {
  public:
    GameRuntime(Host& host, const std::filesystem::path& title);
    void interruptQueues();
    void stopQueues();
    void mountStorage(uint64_t quota);
    using TextPrompt = std::optional<std::string> (*)(std::string_view, std::string_view,
                                                      std::string_view, uint32_t);
    void textPrompt(TextPrompt prompt) {
        prompt_ = prompt;
    }
    enum class Console : uint32_t { seriesS = 0x60, seriesX = 0x64 };
    void console(Console value) {
        console_ = value;
    }
    Console console() const {
        return console_;
    }
    static std::vector<std::string> relaunch(std::vector<std::string> options,
                                             const std::filesystem::path& current,
                                             std::string_view executable,
                                             std::string_view arguments);
    void storeId(std::string value) {
        storeId_ = std::move(value);
    }
    void titleId(uint32_t value) {
        titleId_ = value;
    }

  private:
    struct AsyncBlock {
        uint64_t queue, context, callback;
        uint64_t internal[4];
    };
    struct Area {
        uint64_t* table;
        GameRuntime* owner;
    };
    struct Slot {
        std::shared_ptr<GameSaves> store;
        std::string name;
    };
    struct Update {
        Slot slot;
        std::optional<std::string> display;
        SaveChanges changes;
    };
    enum class Operation {
        initialize,
        quota,
        read,
        submit,
        erase,
        profileCard,
        textEntry,
        prompt,
        port,
        networkInfo,
        user,
        localPrivilege,
        token,
        install,
        mount,
        productQuery,
        packageLicense,
        gameLicense,
        offline
    };
    struct Result {
        Operation op;
        SaveStatus status;
        std::vector<uint8_t> data;
    };
    static uint32_t query(const void* provider, const void* iid, uint64_t* out);
    static GameRuntime& current();
    uint32_t complete(AsyncBlock* block, Result result);
    uint32_t finish(AsyncBlock* block, Operation op, size_t size, uint8_t* out,
                    uint32_t* count = nullptr);
    std::optional<Slot> saveSlot(uint64_t handle);
    std::shared_ptr<GameSaves> saveProvider(uint64_t handle);
    void enumerationMethods();
    uint32_t reportSlots(uint64_t provider, const char* name, uint64_t context, uint64_t callback);
    uint32_t reportBlobs(uint64_t container, const char* prefix, uint64_t context,
                         uint64_t callback);
    void providerMethods();
    void readMethods();
    void writeMethods();
    void quotaMethods();
    void submitMethods();
    void asyncMethods();
    struct AsyncCall {
        uint64_t context, identity, provider;
        bool work, done = false;
    };
    using Call = std::shared_ptr<AsyncCall>;
    std::map<AsyncBlock*, Call> calls_;
    std::condition_variable published_;
    bool interrupted_ = false;
    uint32_t asyncSize(AsyncBlock*, uint64_t*);
    uint32_t asyncStatus(AsyncBlock*, bool);
    uint32_t begin(AsyncBlock*, uint64_t, uint64_t, uint64_t, bool = false);
    uint32_t schedule(AsyncBlock*, uint32_t);
    void cancel(AsyncBlock*);
    void publish(AsyncBlock*, uint32_t, size_t, Call expected = {});
    uint32_t result(AsyncBlock*, uint64_t, size_t, uint64_t, uint64_t*);
    uint32_t invoke(const Call&, uint32_t, AsyncBlock*, size_t = 0, uint64_t = 0);
    void providerMethodsAsync();
    Host& host_;
    std::filesystem::path title_;
    std::mutex lock_;
    std::array<uint64_t, 30> methods_{};
    std::array<uint64_t, 8> storageMethods_{};
    Area storageArea_{storageMethods_.data(), this};
    struct Space {
        uint64_t available, free, used, total;
    };
    Space space() const;
    char storageRoot_[4] = {0, ':', '\\', 0};
    uint64_t storageLimit_ = 0;
    bool mounted_ = false;
    void bindStorage();
    void bindSystem();
    void bindDisplay();
    void bindShell();
    void bindInvites();
    void bindUI();
    void bindDeletion();
    std::array<uint64_t, 6> shellMethods_{}, captureMethods_{};
    std::array<uint64_t, 5> inviteMethods_{};
    std::array<uint64_t, 4> eventMethods_{};
    TextPrompt prompt_ = nullptr;
    struct TextRequest {
        std::string title, description, initial;
        uint32_t limit;
        TextPrompt prompt;
        Result ask() const;
    };
    std::map<AsyncBlock*, std::shared_ptr<TextRequest>> dialogs_;
    uint32_t textEntry(AsyncBlock*, TextRequest);
    void endDialog(AsyncBlock*, const std::shared_ptr<TextRequest>&, Result);
    std::array<uint64_t, 20> uiMethods_{};
    Area shellArea_{shellMethods_.data(), this}, captureArea_{captureMethods_.data(), this},
        inviteArea_{inviteMethods_.data(), this}, eventArea_{eventMethods_.data(), this},
        uiArea_{uiMethods_.data(), this};
    void bindSpeech();
    void bindPackage();
    void bindStore();
    void bindOfflineStore();
    void bindStoreLicenses();
    uint32_t storeUnavailable(AsyncBlock* block);
    std::array<uint64_t, 77> storeMethods_{};
    Area storeArea_{storeMethods_.data(), this};
    std::string storeId_;
    void bindInstallation();
    void bindPackageEvents();
    bool ownsPackage(const char* id) const;
    std::once_flag installation_;
    uint64_t packageSize_ = 0;
    std::array<uint64_t, 40> packageMethods_{};
    Area packageArea_{packageMethods_.data(), this};
    std::array<uint64_t, 5> displayMethods_{};
    std::array<uint64_t, 4> featureMethods_{};
    std::array<uint64_t, 22> speechMethods_{};
    Area displayArea_{displayMethods_.data(), this}, featureArea_{featureMethods_.data(), this},
        speechArea_{speechMethods_.data(), this};
    void bindNetwork();
    class TaskQueues;
    std::shared_ptr<TaskQueues> queues_;
    std::array<uint64_t, 31> taskMethods_{};
    Area taskArea_{taskMethods_.data(), this};
    void bindTasks();
    struct Completion {
        AsyncBlock* block;
        uint64_t queue, callback;
    };
    bool prepare(AsyncBlock*, std::unique_lock<std::mutex>&);
    void postCompletion(Completion);
    void bindUser();
    void userServices();
    static uint32_t localUser(Area*, bool, uint64_t*);
    std::array<uint64_t, 35> userMethods_{};
    std::array<uint64_t, 4> tagMethods_{};
    std::array<uint64_t, 6> userDevices_{};
    Area userArea_{userMethods_.data(), this}, tagArea_{tagMethods_.data(), this},
        userDevicesArea_{userDevices_.data(), this};
    std::array<uint64_t, 18> networkMethods_{};
    Area networkArea_{networkMethods_.data(), this};
    using Guid = std::array<uint8_t, 16>;
    std::map<std::pair<Guid, Guid>, Area*> interfaces_;
    Console console_ = Console::seriesS;
    uint32_t titleId_ = 0;
    std::array<uint64_t, 6> systemMethods_{};
    std::array<uint64_t, 5> titleMethods_{};
    std::array<uint64_t, 4> infoMethods_{};
    Area systemArea_{systemMethods_.data(), this}, titleArea_{titleMethods_.data(), this},
        infoArea_{infoMethods_.data(), this};
    void bindQuota();
    Area saveArea_{methods_.data(), this};
    std::map<AsyncBlock*, Result> results_;
    uint64_t next_ = 1;
    std::map<uint64_t, std::shared_ptr<GameSaves>> providers_;
    std::map<uint64_t, Slot> slots_;
    std::map<uint64_t, Update> updates_;
};
} // namespace martini::xbox
