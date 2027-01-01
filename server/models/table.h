// table.h - the models the server offers and those that are loaded. A request asks for its model and waits until it is
// there; the table loads and unloads. One model is loaded at a time, or, with side_by_side, as many as the memory holds
// of those whose engines take turns on the GPU (turns.h; docs/kernel-interface.md, "The GPU").
#pragma once

#include <condition_variable>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "server/models/kernel_file.h"
#include "server/models/turns.h"

namespace nibbler::models {

// A model as the settings name it.
struct ModelSettings {
    std::string id;          // the name clients use; empty: the kernel's name for the model
    std::string folder;
    std::string kernel;      // this kernel, whatever others could load the folder too; empty: the first that can
    std::vector<std::pair<std::string, std::string>> options;   // the kernel's, by name or key
    bool keep = false;       // never unloaded to make room for another model
    int unload_after_s = 0;  // unloaded when it had no request for so many seconds; 0: never
};

enum class ModelState { unloaded, loading, loaded };

// A model at one moment, for the status routes.
struct ModelStatus {
    std::string id, folder;
    std::vector<std::pair<std::string, std::string>> options;   // what the settings say, not the defaults
    std::string kernel, kernel_version, kernel_commit;   // empty while no kernel is known that can load the folder
    ModelState state = ModelState::unloaded;
    std::string error;           // why the last load failed; empty: it did not
    bool is_default = false;
    int32_t context = 0;         // of the running start, or what a start would give; 0: unknown
    Need need;                   // the same
    double state_since = 0;      // seconds since 1970
    double load_seconds = 0;     // how long the last load took; 0: there was none
    int32_t running = 0;         // requests that have the model
    int32_t waiting = 0;         // requests that wait for it to be loaded
};

// What a server's models hold of the computer's memory.
struct Holding {
    std::map<std::string, HeldMemory, std::less<>> gpus;   // by the GPUs' maker; `ram` is 0 in them
    uint64_t ram = 0;                                      // system memory that no GPU maps
};

class Table {
public:
    struct Config {
        std::vector<ModelSettings> models;
        std::string default_model;        // its id; empty: the first
        std::string store;                // each model saves its conversations in a folder of its own in here; empty: none
        bool switch_on_request = true;    // a request for a model that is not loaded loads it
        bool side_by_side = false;        // a model is loaded beside the others where they fit
        uint64_t free_ram = 0;            // system memory that must stay free then
        bool display_may_sleep = false;   // also while a model works
        Holding freed;                    // held by a server that is gone before a model of this table is loaded
    };
    // A model of the table. It stays where it is for as long as the table lives.
    class Model;

    // Finds a kernel for every model and opens its front. A model for which that fails is in the table all the same,
    // with the reason; loading it tries again. `kernels` in the order in which they are asked. `host` must outlive the
    // table.
    Table(Config config, std::vector<std::shared_ptr<const KernelFile>> kernels, Host& host);
    // As close().
    ~Table();
    Table(const Table&) = delete;
    Table& operator=(const Table&) = delete;

    // Any thread, everything below.

    // Null for a name that is not in the table.
    Model* find(std::string_view id) const;
    Model& default_model() const;
    std::span<const std::shared_ptr<const KernelFile>> kernels() const { return kernels_; }
    // In the order of the settings.
    std::vector<ModelStatus> list() const;
    ModelStatus status(const Model&) const;
    // The loaded model, of several the one that was used last, or null. It may be another one the moment this returns.
    Model* loaded() const;

    // Measured now; takes some milliseconds.
    Holding held() const;

    // The model's text side. An error if the folder cannot be read.
    Result<std::shared_ptr<const Front>> front(Model&);

    // A model that stays loaded for as long as this object lives. For one request.
    class Lease {
    public:
        Lease(Lease&& other) noexcept : table_(std::exchange(other.table_, nullptr)), model_(other.model_) {}
        Lease& operator=(Lease&&) = delete;
        ~Lease();
        Engine& engine() const;
        const Need& need() const;                        // of this start

    private:
        friend class Table;
        Lease(Table* t, Model* m) : table_(t), model_(m) {}
        Table* table_;
        Model* model_;
    };
    // Waits until the model is loaded and it is this request's turn. `waiting` is called about ten times a second
    // while it waits; false ends it (the client has gone). `load`: whether a model that is not loaded may be loaded
    // for it; unset: as the settings say.
    //
    // While nobody waits for another model, requests for a loaded one are let in at once. As soon as somebody does, new
    // ones for the model that must make room queue behind. When its last request has let go, the model at the head of the
    // queue is loaded, and everybody who waits for it is let in. A model of which it is known beforehand that it cannot
    // be loaded does not push out a loaded one: those who want it are told at once.
    Result<Lease> acquire(Model&, std::optional<bool> load, const std::function<bool()>& waiting);

    // Loads a model, unloading another one, where there is no room beside it, when its requests are done. `wait`: returns when it is loaded or has
    // failed, else at once. A loaded model stays as it is.
    Result<> load(Model&, bool wait);
    // Unloads a model. Without `wait` it is refused while requests are running; with it, it waits for them. Called for
    // a model that others wait for, it ends their waiting. A model that is being loaded is unloaded right after.
    Result<> unload(Model&, bool wait);

    // Calls `use` with the engine if the model is loaded, and returns whether it was. The model stays loaded during the
    // call, which must be short and must not start requests.
    bool peek(const Model&, const std::function<void(Engine&, const Need&)>& use) const;

    // From now on nothing is loaded, and everybody who waits or comes is told that the server is stopping. Running
    // requests go on.
    void end_waiting();
    // The same, then waits for the running requests and unloads. The caller has made sure that they end.
    void close();

private:
    // Somebody who waits: for a turn, for a load or for an unload.
    struct Ticket {
        enum class Kind { request, load, unload } kind;
        Model* model;
        bool may_load = true;            // else it only waits for its turn with the loaded model
        bool checked = false;            // the model can take the place of a loaded one, as far as one can know
        uint64_t no_room = 0;            // changes_ when there was no room for it beside the loaded ones
        bool done = false;               // it has left the queue
        std::optional<Error> error;
    };

    void work();                                            // the thread that loads and unloads
    bool step(std::unique_lock<std::mutex>&);               // one thing of what there is to do; false: nothing now
    bool serve(std::unique_lock<std::mutex>&, const std::shared_ptr<Ticket>&);   // the same for the head of the queue
    Result<> know(Model&);                                  // finds the kernel, opens the front, plans; no lock held
    Result<> check(Model&);                                 // what can be known before a load; no lock held
    Result<bool> fits_beside(Model&);                       // the loaded ones; no lock held
    Result<> start(Model&);                                 // loads; no lock held
    void stop(std::unique_lock<std::mutex>&, Model&);       // unloads it
    Model* makes_room(const Model& for_whom) const;         // the one to unload; null: there is none that may be
    std::optional<double> idle_until() const;               // when a model has been idle for long enough, mono_ms()
    void let_in(Model&);                                    // everybody who waits for the loaded model
    void turn_away(Model&, const Error&);                   // everybody who waits for it
    void failed(Model&, const std::string& why);            // it could not be loaded
    void finish(const std::shared_ptr<Ticket>&);            // it leaves the queue
    std::shared_ptr<Ticket> queue(Ticket::Kind, Model&, bool may_load = true);
    bool open_to_requests(const Model&) const;              // a new request need not queue
    Error not_loaded(const Model&) const;                   // why a request that may not load it is refused
    ModelStatus describe(const Model&) const;
    void set_state(Model&, ModelState);

    const Config config_;
    const std::vector<std::shared_ptr<const KernelFile>> kernels_;
    Host& host_;
    std::vector<std::unique_ptr<Model>> models_;
    TurnGate gate_;                                         // outlives the engines

    mutable std::mutex mu_;                                 // guards everything below and the models' changing parts
    mutable std::condition_variable changed_;               // for those who wait
    std::condition_variable wake_;                          // for the worker
    std::list<std::shared_ptr<Ticket>> tickets_;            // the head is served next
    Model* leaves_ = nullptr;                               // it must make room, or is asked to go: no new requests
    uint64_t changes_ = 1;                                  // counts loads and unloads
    bool quit_ = false;
    std::thread thread_;
};

}  // namespace nibbler::models
