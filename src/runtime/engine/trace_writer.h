#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <utility>

namespace ninfer::runtime {

// Non-blocking, bounded background JSONL writer with size-based file rotation.
// Designed for always-on high-resolution telemetry (per-chunk prefill, per-round decode,
// KV spill/restore, admission) with zero I/O or flush jitter on the inference worker thread.
class AsyncJsonlWriter {
public:
    AsyncJsonlWriter() = default;
    ~AsyncJsonlWriter() { close(); }

    AsyncJsonlWriter(const AsyncJsonlWriter&)            = delete;
    AsyncJsonlWriter& operator=(const AsyncJsonlWriter&) = delete;

    bool open(std::string path, std::uint64_t max_file_bytes, int max_files,
              std::size_t max_queue = 8192) {
        close();
        if (path.empty() || max_file_bytes == 0 || max_files < 1) { return false; }
        std::FILE* fp = std::fopen(path.c_str(), "ab");
        if (!fp) { return false; }
        static constexpr std::size_t kBufBytes = 64ULL * 1024ULL;
        std::setvbuf(fp, nullptr, _IOFBF, kBufBytes);
        std::fseek(fp, 0, SEEK_END);
        const long pos = std::ftell(fp);

        path_           = std::move(path);
        max_file_bytes_ = max_file_bytes;
        max_files_      = max_files;
        max_queue_      = max_queue;
        fp_             = fp;
        bytes_          = pos > 0 ? static_cast<std::uint64_t>(pos) : 0ULL;
        stop_           = false;
        dropped_.store(0, std::memory_order_relaxed);
        active_.store(true, std::memory_order_release);
        thread_ = std::thread([this] { run(); });
        return true;
    }

    void close() noexcept {
        if (!active_.exchange(false, std::memory_order_acq_rel)) { return; }
        {
            std::lock_guard lock(mutex_);
            stop_ = true;
        }
        cv_.notify_one();
        if (thread_.joinable()) { thread_.join(); }
        if (fp_) {
            std::fflush(fp_);
            std::fclose(fp_);
            fp_ = nullptr;
        }
    }

    [[nodiscard]] bool enabled() const noexcept {
        return active_.load(std::memory_order_acquire);
    }

    [[nodiscard]] std::uint64_t dropped() const noexcept {
        return dropped_.load(std::memory_order_relaxed);
    }

    void write(std::string line) noexcept {
        if (!active_.load(std::memory_order_relaxed) || line.empty()) { return; }
        try {
            bool notify = false;
            {
                std::lock_guard lock(mutex_);
                if (queue_.size() >= max_queue_) {
                    dropped_.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
                notify = queue_.empty();
                queue_.push_back(std::move(line));
            }
            if (notify) { cv_.notify_one(); }
        } catch (...) { dropped_.fetch_add(1, std::memory_order_relaxed); }
    }

    void write(const char* data, std::size_t len) noexcept {
        if (!active_.load(std::memory_order_relaxed) || !data || len == 0) { return; }
        try {
            write(std::string(data, len));
        } catch (...) { dropped_.fetch_add(1, std::memory_order_relaxed); }
    }

private:
    void rotate() noexcept {
        if (!fp_) { return; }
        std::fflush(fp_);
        std::fclose(fp_);
        fp_ = nullptr;
        try {
            for (int i = max_files_ - 2; i >= 1; --i) {
                std::rename((path_ + "." + std::to_string(i)).c_str(),
                            (path_ + "." + std::to_string(i + 1)).c_str());
            }
            if (max_files_ >= 2) { std::rename(path_.c_str(), (path_ + ".1").c_str()); }
            fp_ = std::fopen(path_.c_str(), "ab");
            if (fp_) {
                static constexpr std::size_t kBufBytes = 64ULL * 1024ULL;
                std::setvbuf(fp_, nullptr, _IOFBF, kBufBytes);
            }
            bytes_ = 0;
        } catch (...) { fp_ = nullptr; }
    }

    void run() noexcept {
        using Clock   = std::chrono::steady_clock;
        auto last_flu = Clock::now();
        std::deque<std::string> batch;
        for (;;) {
            {
                std::unique_lock lock(mutex_);
                cv_.wait_for(lock, std::chrono::milliseconds(500),
                             [this] { return stop_ || !queue_.empty(); });
                if (queue_.empty() && stop_) { break; }
                batch.swap(queue_);
            }
            bool wrote = false;
            for (const std::string& line : batch) {
                if (!fp_) { break; }
                std::fwrite(line.data(), 1, line.size(), fp_);
                bytes_ += static_cast<std::uint64_t>(line.size());
                wrote = true;
                if (bytes_ >= max_file_bytes_) { rotate(); }
            }
            batch.clear();
            const auto now = Clock::now();
            if (fp_ && (wrote || now - last_flu >= std::chrono::seconds(1))) {
                if (now - last_flu >= std::chrono::seconds(1)) {
                    std::fflush(fp_);
                    last_flu = now;
                }
            }
        }
        if (fp_) { std::fflush(fp_); }
    }

    std::string path_;
    std::uint64_t max_file_bytes_ = 512ULL * 1024ULL * 1024ULL;
    int max_files_                = 8;
    std::size_t max_queue_        = 8192;
    std::FILE* fp_                = nullptr;
    std::uint64_t bytes_          = 0;

    std::atomic<bool> active_{false};
    std::atomic<std::uint64_t> dropped_{0};
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<std::string> queue_;
    bool stop_ = false;
    std::thread thread_;
};

// Privacy-safe 64-bit FNV-1a prefix checkpoint hashes (no prompt text leaked) so an offline
// trace simulator can reconstruct exact shared-prefix trees and LPM clustering.
inline std::string format_prefix_hashes(std::span<const std::int32_t> tokens) {
    if (tokens.empty()) { return "[]"; }
    static constexpr std::size_t kCheckpoints[] = {256, 1024, 4096, 16384, 65536, 262144};
    std::string out;
    out.reserve(128);
    out.push_back('[');
    std::uint64_t h  = 14695981039346656037ULL;
    std::size_t idx  = 0;
    bool first       = true;
    const auto emit  = [&](std::uint64_t val) {
        char buf[20];
        const int n = std::snprintf(buf, sizeof(buf), "%s\"%016llx\"", first ? "" : ",",
                                    static_cast<unsigned long long>(val));
        if (n > 0) { out.append(buf, static_cast<std::size_t>(n)); }
        first = false;
    };
    const std::size_t n = tokens.size();
    for (std::size_t cp : kCheckpoints) {
        const std::size_t target = cp < n ? cp : n;
        for (; idx < target; ++idx) {
            const auto t = static_cast<std::uint32_t>(tokens[idx]);
            h ^= (t & 0xFFU);
            h *= 1099511628211ULL;
            h ^= ((t >> 8) & 0xFFU);
            h *= 1099511628211ULL;
            h ^= ((t >> 16) & 0xFFU);
            h *= 1099511628211ULL;
            h ^= ((t >> 24) & 0xFFU);
            h *= 1099511628211ULL;
        }
        emit(h);
        if (cp >= n) { break; }
    }
    out.push_back(']');
    return out;
}

} // namespace ninfer::runtime
