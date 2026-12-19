// tools/accord-worker/acrd_expert_mmap.hpp
//
// MIT License.
// Cross-platform RAII read-only file-backed page-aligned slab manager for
// Accord Expert Fabric workers (`--mmap-slabs`).
//
// Lifecycle:
//   1. `compute_layout()` computes 64-byte aligned tensor offsets and
//      page-aligned total file size with strict overflow checks.
//   2. `create_for_write()` creates and pre-sizes the backing file (zero-filled
//      deterministically by the OS, zero anonymous RAM staging).
//   3. `write_at()` streams individual expert slices directly to the backing file.
//   4. `finish_and_map_readonly()` closes the write descriptor and maps the file
//      read-only (`PROT_READ` / `PAGE_READONLY`) at OS page alignment (16 KB on
//      iOS/Apple Silicon, 4 KB+ elsewhere).
//   5. `close_and_unlink()` (and RAII destructor) unmaps and deletes the file.
//      Callers MUST free any `ggml_backend_buffer_t` wrapping `mapped_ptr()`
//      (after `ggml_backend_synchronize`) BEFORE `close_and_unlink()`.

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <system_error>
#include <utility>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace accord_expert_worker {

struct MmapSlabLayout {
    size_t gate_off = 0u;
    size_t gate_total = 0u;
    size_t up_off = 0u;
    size_t up_total = 0u;
    size_t down_off = 0u;
    size_t down_total = 0u;
    size_t max_tensor_bytes = 0u;
    size_t total_bytes = 0u;
    size_t page_size = 0u;
    bool valid = false;
};

class MmapLayerSlabFile {
public:
    static constexpr size_t kMinPageSize = 4096u;
    static constexpr size_t kTensorAlign = 64u;

    MmapLayerSlabFile() noexcept = default;
    ~MmapLayerSlabFile() noexcept { close_and_unlink(); }

    MmapLayerSlabFile(const MmapLayerSlabFile&) = delete;
    MmapLayerSlabFile& operator=(const MmapLayerSlabFile&) = delete;

    MmapLayerSlabFile(MmapLayerSlabFile&& other) noexcept
        : file_path_(std::move(other.file_path_)),
          total_bytes_(other.total_bytes_),
          page_size_(other.page_size_),
          mapped_ptr_(other.mapped_ptr_)
#if defined(_WIN32)
          , file_handle_(other.file_handle_),
          mapping_handle_(other.mapping_handle_)
#else
          , write_fd_(other.write_fd_)
#endif
    {
        other.file_path_.clear();
        other.total_bytes_ = 0u;
        other.page_size_ = 0u;
        other.mapped_ptr_ = nullptr;
#if defined(_WIN32)
        other.file_handle_ = INVALID_HANDLE_VALUE;
        other.mapping_handle_ = nullptr;
#else
        other.write_fd_ = -1;
#endif
    }

    MmapLayerSlabFile& operator=(MmapLayerSlabFile&& other) noexcept {
        if (this != &other) {
            close_and_unlink();
            file_path_ = std::move(other.file_path_);
            total_bytes_ = other.total_bytes_;
            page_size_ = other.page_size_;
            mapped_ptr_ = other.mapped_ptr_;
#if defined(_WIN32)
            file_handle_ = other.file_handle_;
            mapping_handle_ = other.mapping_handle_;
#else
            write_fd_ = other.write_fd_;
#endif
            other.file_path_.clear();
            other.total_bytes_ = 0u;
            other.page_size_ = 0u;
            other.mapped_ptr_ = nullptr;
#if defined(_WIN32)
            other.file_handle_ = INVALID_HANDLE_VALUE;
            other.mapping_handle_ = nullptr;
#else
            other.write_fd_ = -1;
#endif
        }
        return *this;
    }

    static size_t query_os_page_size() noexcept {
        size_t ps = kMinPageSize;
#if defined(_WIN32)
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        if (si.dwPageSize >= kMinPageSize) {
            ps = static_cast<size_t>(si.dwPageSize);
        }
#else
        const long raw = ::sysconf(_SC_PAGESIZE);
        if (raw >= static_cast<long>(kMinPageSize)) {
            ps = static_cast<size_t>(raw);
        }
#endif
        if (ps < kMinPageSize || (ps & (ps - 1u)) != 0u) {
            return kMinPageSize;
        }
        return ps;
    }

    static unsigned long current_pid() noexcept {
#if defined(_WIN32)
        return static_cast<unsigned long>(GetCurrentProcessId());
#else
        return static_cast<unsigned long>(::getpid());
#endif
    }

    static MmapSlabLayout compute_layout(
        uint32_t n_slots,
        uint32_t gate_bytes,
        uint32_t up_bytes,
        uint32_t down_bytes,
        size_t page_size = 0u) noexcept {
        MmapSlabLayout out{};
        const size_t ps = (page_size == 0u) ? query_os_page_size() : page_size;
        if (ps < kMinPageSize || (ps & (ps - 1u)) != 0u) {
            return out;
        }
        if (n_slots == 0u || gate_bytes == 0u || down_bytes == 0u) {
            return out;
        }

        size_t gate_total = 0u;
        size_t up_total = 0u;
        size_t down_total = 0u;
        if (!checked_mul(static_cast<size_t>(n_slots), static_cast<size_t>(gate_bytes), gate_total)) {
            return out;
        }
        if (up_bytes > 0u) {
            if (!checked_mul(static_cast<size_t>(n_slots), static_cast<size_t>(up_bytes), up_total)) {
                return out;
            }
        }
        if (!checked_mul(static_cast<size_t>(n_slots), static_cast<size_t>(down_bytes), down_total)) {
            return out;
        }

        const size_t gate_off = 0u;
        size_t up_off = 0u;
        size_t down_off = 0u;

        if (up_bytes == 0u) {
            if (!checked_align_up(gate_total, kTensorAlign, down_off)) {
                return out;
            }
        } else {
            if (!checked_align_up(gate_total, kTensorAlign, up_off)) {
                return out;
            }
            size_t up_end = 0u;
            if (!checked_add(up_off, up_total, up_end)) {
                return out;
            }
            if (!checked_align_up(up_end, kTensorAlign, down_off)) {
                return out;
            }
        }

        size_t raw_end = 0u;
        if (!checked_add(down_off, down_total, raw_end)) {
            return out;
        }
        size_t total_bytes = 0u;
        if (!checked_align_up(raw_end, ps, total_bytes)) {
            return out;
        }
        if (total_bytes == 0u || (total_bytes % ps) != 0u) {
            return out;
        }
        // Ensure file offset fits signed 64-bit file positioning APIs.
        if (static_cast<uint64_t>(total_bytes) > static_cast<uint64_t>((std::numeric_limits<int64_t>::max)())) {
            return out;
        }

        out.gate_off = gate_off;
        out.gate_total = gate_total;
        out.up_off = up_off;
        out.up_total = up_total;
        out.down_off = down_off;
        out.down_total = down_total;
        out.max_tensor_bytes = (std::max)(gate_total, (std::max)(up_total, down_total));
        out.total_bytes = total_bytes;
        out.page_size = ps;
        out.valid = true;
        return out;
    }

    bool create_for_write(
        const std::filesystem::path& dir,
        const std::string& file_name,
        size_t total_bytes,
        std::string& err) noexcept {
        close_and_unlink();
        err.clear();

        if (dir.empty() || file_name.empty()) {
            err = "mmap slab directory or file name is empty";
            return false;
        }
        if (file_name == "." || file_name == ".." ||
            file_name.find('/') != std::string::npos || file_name.find('\\') != std::string::npos) {
            err = "mmap slab file name must be a plain filename without path separators";
            return false;
        }
        const size_t ps = query_os_page_size();
        if (total_bytes == 0u || (total_bytes % ps) != 0u ||
            static_cast<uint64_t>(total_bytes) > static_cast<uint64_t>((std::numeric_limits<int64_t>::max)())) {
            err = "mmap slab total_bytes must be a positive multiple of OS page size";
            return false;
        }

        try {
            std::error_code ec;
            std::filesystem::create_directories(dir, ec);
            if (ec) {
                err = "failed to create mmap slab directory: " + ec.message();
                return false;
            }
            const std::filesystem::path target = dir / file_name;

#if defined(_WIN32)
            const std::wstring target_w = target.wstring();
            HANDLE h = CreateFileW(
                target_w.c_str(),
                GENERIC_READ | GENERIC_WRITE,
                0,
                nullptr,
                CREATE_ALWAYS,
                FILE_ATTRIBUTE_TEMPORARY,
                nullptr);
            if (h == INVALID_HANDLE_VALUE) {
                err = "CreateFileW failed (error=" + std::to_string(static_cast<unsigned long>(GetLastError())) + ")";
                return false;
            }
            LARGE_INTEGER li{};
            li.QuadPart = static_cast<LONGLONG>(total_bytes);
            if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN) || !SetEndOfFile(h)) {
                const unsigned long gle = static_cast<unsigned long>(GetLastError());
                CloseHandle(h);
                DeleteFileW(target_w.c_str());
                err = "SetEndOfFile failed (error=" + std::to_string(gle) + ")";
                return false;
            }
            file_handle_ = h;
#else
            const std::string target_s = target.string();
            int fd = -1;
            do {
                fd = ::open(target_s.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, S_IRUSR | S_IWUSR);
            } while (fd < 0 && errno == EINTR);
            if (fd < 0) {
                err = std::string("open(O_RDWR|O_CREAT|O_TRUNC|O_NOFOLLOW) failed: ") + std::strerror(errno);
                return false;
            }
            int trc = -1;
            do {
                trc = ::ftruncate(fd, static_cast<off_t>(total_bytes));
            } while (trc != 0 && errno == EINTR);
            if (trc != 0) {
                const int saved_err = errno;
                ::close(fd);
                ::unlink(target_s.c_str());
                err = std::string("ftruncate failed: ") + std::strerror(saved_err);
                return false;
            }
            write_fd_ = fd;
#endif
            file_path_ = target;
            total_bytes_ = total_bytes;
            page_size_ = ps;
            return true;
        } catch (const std::exception& e) {
            close_and_unlink();
            err = std::string("mmap slab create exception: ") + e.what();
            return false;
        } catch (...) {
            close_and_unlink();
            err = "mmap slab create unknown exception";
            return false;
        }
    }

    bool write_at(size_t offset, const void* data, size_t len, std::string& err) noexcept {
        err.clear();
        if (!is_open_for_write()) {
            err = "mmap slab file is not open for write";
            return false;
        }
        if (offset > total_bytes_ || len > total_bytes_ - offset) {
            err = "mmap slab write_at out of bounds";
            return false;
        }
        if (len == 0u) {
            return true;
        }
        if (data == nullptr) {
            err = "mmap slab write_at received null data pointer";
            return false;
        }

        const uint8_t* src = static_cast<const uint8_t*>(data);
        size_t written_total = 0u;
#if defined(_WIN32)
        LARGE_INTEGER li{};
        li.QuadPart = static_cast<LONGLONG>(offset);
        if (!SetFilePointerEx(file_handle_, li, nullptr, FILE_BEGIN)) {
            err = "SetFilePointerEx failed (error=" + std::to_string(static_cast<unsigned long>(GetLastError())) + ")";
            return false;
        }
        constexpr size_t kMaxWinWriteChunk = size_t{ 1u } << 30;  // 1 GiB (< DWORD max)
        while (written_total < len) {
            const DWORD chunk = static_cast<DWORD>((std::min)(len - written_total, kMaxWinWriteChunk));
            DWORD nw = 0u;
            if (!WriteFile(file_handle_, src + written_total, chunk, &nw, nullptr) || nw == 0u) {
                err = "WriteFile failed (error=" + std::to_string(static_cast<unsigned long>(GetLastError())) + ")";
                return false;
            }
            written_total += static_cast<size_t>(nw);
        }
#else
        constexpr size_t kMaxPosixWriteChunk = size_t{ 1u } << 30;  // 1 GiB (< SSIZE_MAX on 32/64-bit)
        while (written_total < len) {
            const size_t chunk = (std::min)(len - written_total, kMaxPosixWriteChunk);
            const ssize_t nw = ::pwrite(
                write_fd_,
                src + written_total,
                chunk,
                static_cast<off_t>(offset + written_total));
            if (nw < 0) {
                if (errno == EINTR) {
                    continue;
                }
                err = std::string("pwrite failed: ") + std::strerror(errno);
                return false;
            }
            if (nw == 0) {
                err = "pwrite returned 0 bytes written";
                return false;
            }
            written_total += static_cast<size_t>(nw);
        }
#endif
        return true;
    }

    bool finish_and_map_readonly(std::string& err) noexcept {
        err.clear();
        if (!is_open_for_write()) {
            err = "mmap slab file is not open for write";
            return false;
        }
        if (total_bytes_ == 0u || page_size_ < kMinPageSize || (total_bytes_ % page_size_) != 0u) {
            err = "mmap slab file has invalid size or page alignment";
            return false;
        }

        try {
#if defined(_WIN32)
            if (!CloseHandle(file_handle_)) {
                const unsigned long gle = static_cast<unsigned long>(GetLastError());
                file_handle_ = INVALID_HANDLE_VALUE;
                err = "CloseHandle(write) failed (error=" + std::to_string(gle) + ")";
                return false;
            }
            file_handle_ = INVALID_HANDLE_VALUE;

            const std::wstring target_w = file_path_.wstring();
            HANDLE ro_h = CreateFileW(
                target_w.c_str(),
                GENERIC_READ,
                FILE_SHARE_READ,
                nullptr,
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL,
                nullptr);
            if (ro_h == INVALID_HANDLE_VALUE) {
                err = "CreateFileW(read-only) failed (error=" +
                      std::to_string(static_cast<unsigned long>(GetLastError())) + ")";
                return false;
            }

            const uint64_t sz64 = static_cast<uint64_t>(total_bytes_);
            const DWORD hi = static_cast<DWORD>(sz64 >> 32);
            const DWORD lo = static_cast<DWORD>(sz64 & 0xffffffffull);
            HANDLE mh = CreateFileMappingW(ro_h, nullptr, PAGE_READONLY, hi, lo, nullptr);
            const unsigned long map_err = mh ? 0ul : static_cast<unsigned long>(GetLastError());
            CloseHandle(ro_h);
            if (mh == nullptr) {
                err = "CreateFileMappingW(PAGE_READONLY) failed (error=" + std::to_string(map_err) + ")";
                return false;
            }

            void* p = MapViewOfFile(mh, FILE_MAP_READ, 0u, 0u, total_bytes_);
            if (p == nullptr) {
                const unsigned long view_err = static_cast<unsigned long>(GetLastError());
                CloseHandle(mh);
                err = "MapViewOfFile(FILE_MAP_READ) failed (error=" + std::to_string(view_err) + ")";
                return false;
            }

            if ((reinterpret_cast<uintptr_t>(p) % page_size_) != 0u) {
                UnmapViewOfFile(p);
                CloseHandle(mh);
                err = "MapViewOfFile pointer is not OS page-aligned";
                return false;
            }

            mapping_handle_ = mh;
            mapped_ptr_ = p;
            return true;
#else
            const int close_rc = ::close(write_fd_);
            const int close_err = (close_rc != 0) ? errno : 0;
            write_fd_ = -1;
            if (close_rc != 0 && close_err != EINTR) {
                err = std::string("close(write_fd) failed: ") + std::strerror(close_err);
                return false;
            }

            const std::string target_s = file_path_.string();
            int ro_fd = -1;
            do {
                ro_fd = ::open(target_s.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
            } while (ro_fd < 0 && errno == EINTR);
            if (ro_fd < 0) {
                err = std::string("open(O_RDONLY|O_NOFOLLOW) failed: ") + std::strerror(errno);
                return false;
            }

            struct stat st{};
            if (::fstat(ro_fd, &st) != 0 || !S_ISREG(st.st_mode) ||
                st.st_size < 0 || static_cast<uint64_t>(st.st_size) != static_cast<uint64_t>(total_bytes_)) {
                ::close(ro_fd);
                err = "mmap slab fstat verification failed";
                return false;
            }

            void* p = ::mmap(nullptr, total_bytes_, PROT_READ, MAP_PRIVATE, ro_fd, 0);
            const int mmap_err = (p == MAP_FAILED) ? errno : 0;
            ::close(ro_fd);
            if (p == MAP_FAILED || p == nullptr) {
                err = std::string("mmap(PROT_READ|MAP_PRIVATE) failed: ") + std::strerror(mmap_err);
                return false;
            }

            if ((reinterpret_cast<uintptr_t>(p) % page_size_) != 0u) {
                ::munmap(p, total_bytes_);
                err = "mmap pointer is not OS page-aligned";
                return false;
            }

#if defined(MADV_WILLNEED)
            // Hint the OS pager to fault/read-ahead the read-only slab immediately upon
            // activation so the first Metal/CPU eval does not stall on cold page faults.
            (void) ::madvise(p, total_bytes_, MADV_WILLNEED);
#endif

            mapped_ptr_ = p;
            return true;
#endif
        } catch (const std::exception& e) {
            err = std::string("finish_and_map_readonly exception: ") + e.what();
            return false;
        } catch (...) {
            err = "finish_and_map_readonly unknown exception";
            return false;
        }
    }

    void close_and_unlink() noexcept {
#if defined(_WIN32)
        if (mapped_ptr_ != nullptr) {
            (void) UnmapViewOfFile(mapped_ptr_);
            mapped_ptr_ = nullptr;
        }
        if (mapping_handle_ != nullptr) {
            (void) CloseHandle(mapping_handle_);
            mapping_handle_ = nullptr;
        }
        if (file_handle_ != INVALID_HANDLE_VALUE) {
            (void) CloseHandle(file_handle_);
            file_handle_ = INVALID_HANDLE_VALUE;
        }
#else
        if (mapped_ptr_ != nullptr) {
            (void) ::munmap(mapped_ptr_, total_bytes_);
            mapped_ptr_ = nullptr;
        }
        if (write_fd_ >= 0) {
            (void) ::close(write_fd_);
            write_fd_ = -1;
        }
#endif
        if (!file_path_.empty()) {
            try {
                std::error_code ec;
                std::filesystem::remove(file_path_, ec);
            } catch (...) {
            }
            file_path_.clear();
        }
        total_bytes_ = 0u;
        page_size_ = 0u;
    }

    bool is_open_for_write() const noexcept {
#if defined(_WIN32)
        return file_handle_ != INVALID_HANDLE_VALUE && mapped_ptr_ == nullptr;
#else
        return write_fd_ >= 0 && mapped_ptr_ == nullptr;
#endif
    }

    bool is_mapped() const noexcept { return mapped_ptr_ != nullptr; }
    void* mapped_ptr() const noexcept { return mapped_ptr_; }
    size_t total_bytes() const noexcept { return total_bytes_; }
    size_t page_size() const noexcept { return page_size_; }
    const std::filesystem::path& file_path() const noexcept { return file_path_; }

private:
    static bool checked_mul(size_t a, size_t b, size_t& out) noexcept {
        if (a != 0u && b > (std::numeric_limits<size_t>::max)() / a) {
            return false;
        }
        out = a * b;
        return true;
    }

    static bool checked_add(size_t a, size_t b, size_t& out) noexcept {
        if (b > (std::numeric_limits<size_t>::max)() - a) {
            return false;
        }
        out = a + b;
        return true;
    }

    static bool checked_align_up(size_t v, size_t align, size_t& out) noexcept {
        if (align == 0u || (align & (align - 1u)) != 0u) {
            return false;
        }
        const size_t rem = v & (align - 1u);
        if (rem == 0u) {
            out = v;
            return true;
        }
        const size_t pad = align - rem;
        return checked_add(v, pad, out);
    }

    std::filesystem::path file_path_;
    size_t total_bytes_ = 0u;
    size_t page_size_ = 0u;
    void* mapped_ptr_ = nullptr;
#if defined(_WIN32)
    HANDLE file_handle_ = INVALID_HANDLE_VALUE;
    HANDLE mapping_handle_ = nullptr;
#else
    int write_fd_ = -1;
#endif
};

}  // namespace accord_expert_worker
