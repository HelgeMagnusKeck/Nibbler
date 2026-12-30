// kernel_file.h - a kernel file, loaded: the server's half of the border (sdk/api/border.h). What a KernelFile gives out
// are the classes of sdk/api/kernel.h, so the rest of the server never sees that a kernel is another file.
#pragma once

#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "sdk/api/kernel.h"

namespace nibbler::models {

// A loaded kernel. It stays loaded as long as this object or anything made with it lives, so the order in which they
// are destroyed does not matter. Every function may be called from any thread.
class KernelFile {
public:
    // Loads a file and checks that it is a kernel of this interface version. The error is a sentence that says what
    // does not match. `host` must outlive everything made with the kernel.
    static Result<std::unique_ptr<KernelFile>> load(const std::filesystem::path& file, Host& host);
    ~KernelFile();
    KernelFile(const KernelFile&) = delete;
    KernelFile& operator=(const KernelFile&) = delete;

    std::string_view name() const;
    std::string_view version() const;
    std::string_view commit() const;
    std::string_view gpu() const;   // the maker of the GPUs it runs on; empty: it uses none
    std::span<const Option> options() const;

    // Starts the GPU for this kernel. A kernel without one has nothing to start.
    Result<> start_gpu() const;
    // What is free, once the GPU is started; nothing where the kernel does not know.
    std::optional<Memory> memory() const;
    // The same for what is held.
    std::optional<Gpu::Held> held() const;

    // As the functions of nibbler::Kernel.
    Result<Model> probe(std::string_view folder) const;
    Result<std::unique_ptr<Front>> front(const Start&) const;
    Result<Need> plan(const Start&) const;
    // `start.front` must come from front() of this kernel, with the same folder and options.
    Result<std::unique_ptr<Engine>> open(const Start&) const;

    struct Library;   // the file and its table

private:
    KernelFile() = default;
    std::shared_ptr<const Library> library_;
};

// The kernel files of a folder: <folder>/<name>/kernel.dll (kernel.so on Linux), sorted by name.
std::vector<std::filesystem::path> kernel_files(const std::filesystem::path& folder);

}  // namespace nibbler::models
