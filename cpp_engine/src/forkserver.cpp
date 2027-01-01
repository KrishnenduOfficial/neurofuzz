#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "neurofuzz_ffi.h"

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

extern "C" {
extern uint8_t g_current_bitmap[65536];
extern uint8_t g_global_bitmap[65536];
extern uint8_t* g_active_bitmap;
void nf_classify_bitmap(uint8_t* bitmap);
int nf_target_fuzz_one(const uint8_t* data, size_t len);
}

#if defined(NEUROFUZZ_SANITIZER_ASAN)
extern "C" const char* __asan_default_options(void) {
    return "detect_leaks=0:abort_on_error=1:symbolize=1:handle_segv=1:handle_abort=1:allocator_may_return_null=1";
}
#endif

#if defined(NEUROFUZZ_SANITIZER_UBSAN)
extern "C" const char* __ubsan_default_options(void) {
    return "print_stacktrace=1:halt_on_error=1:abort_on_error=1";
}
#endif

namespace {

constexpr size_t kBitmapSize = 65536;
constexpr size_t kMaxInputBytes = 65536;
constexpr size_t kMaxCrashLogBytes = 8192;
constexpr uint32_t kSanitizerGraceMs = 2500;
constexpr uint32_t kMaxPersistentExecs = 10000;
constexpr uint32_t kWorkerQuitSentinel = 0xFFFFFFFFu;
constexpr uint32_t kErrDrainStride = 128;

constexpr uint8_t kZygCmdSpawn = 'S';
constexpr uint8_t kZygCmdReapSpawn = 'R';
constexpr uint8_t kZygCmdKillSpawn = 'K';
constexpr uint8_t kZygCmdQuit = 'Q';

struct NfShmRegion {
    alignas(32) uint8_t current_bitmap[kBitmapSize];
    alignas(32) uint8_t input_buf[kMaxInputBytes];
};

struct ForkserverState {
    NfShmRegion* shm = nullptr;
    pid_t zygote_pid = -1;
    int zygote_sock = -1;
    int work_cmd_wr = -1;
    int work_rsp_rd = -1;
    int work_err_rd = -1;
    uint32_t timeout_ms = 100;
    uint64_t exec_counter = 0;
    bool active = false;
};

ForkserverState g_fs;
char g_last_crash_log[kMaxCrashLogBytes] = {};

void close_fd(int& fd) noexcept {
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
}

void set_nonblocking(int fd) noexcept {
    const int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags >= 0) {
        (void)::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    }
}

bool write_exact(int fd, const void* buf, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < len) {
        const ssize_t n = ::write(fd, p + done, len - done);
        if (n > 0) {
            done += static_cast<size_t>(n);
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

bool read_exact(int fd, void* buf, size_t len) noexcept {
    auto* p = static_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < len) {
        const ssize_t n = ::read(fd, p + done, len - done);
        if (n > 0) {
            done += static_cast<size_t>(n);
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

int64_t monotonic_ms() noexcept {
    struct timespec ts {};
    ::clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000LL + static_cast<int64_t>(ts.tv_nsec / 1000000LL);
}

// Returns 1 on ready, 0 on timeout, -1 on error.
int poll_readable(int fd, uint32_t timeout_ms) noexcept {
    const int64_t deadline = (timeout_ms > 0) ? (monotonic_ms() + static_cast<int64_t>(timeout_ms)) : 0;
    while (true) {
        int wait_ms = -1;
        if (timeout_ms > 0) {
            const int64_t rem = deadline - monotonic_ms();
            if (rem <= 0) {
                return 0;
            }
            wait_ms = static_cast<int>(std::min<int64_t>(rem, 60000));
        }
        struct pollfd pfd {};
        pfd.fd = fd;
        pfd.events = POLLIN;
        const int rc = ::poll(&pfd, 1, wait_ms);
        if (rc < 0 && errno == EINTR) {
            continue;
        }
        return rc;
    }
}

bool send_reply_and_fds(int sock, int32_t wstatus, const int fds[3]) noexcept {
    struct iovec iov {};
    iov.iov_base = &wstatus;
    iov.iov_len = sizeof(wstatus);

    alignas(struct cmsghdr) char cbuf[CMSG_SPACE(sizeof(int) * 3)] = {};
    struct msghdr msg {};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cbuf;
    msg.msg_controllen = sizeof(cbuf);

    struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_RIGHTS;
    cmsg->cmsg_len = CMSG_LEN(sizeof(int) * 3);
    std::memcpy(CMSG_DATA(cmsg), fds, sizeof(int) * 3);

    while (true) {
        const ssize_t n = ::sendmsg(sock, &msg, MSG_NOSIGNAL);
        if (n == static_cast<ssize_t>(sizeof(wstatus))) {
            return true;
        }
        if (n < 0 && errno == EINTR) {
            continue;
        }
        return false;
    }
}

bool recv_reply_and_fds(int sock, int32_t& out_wstatus, int out_fds[3]) noexcept {
    out_wstatus = 0;
    out_fds[0] = out_fds[1] = out_fds[2] = -1;

    struct iovec iov {};
    iov.iov_base = &out_wstatus;
    iov.iov_len = sizeof(out_wstatus);

    alignas(struct cmsghdr) char cbuf[CMSG_SPACE(sizeof(int) * 3)] = {};
    struct msghdr msg {};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cbuf;
    msg.msg_controllen = sizeof(cbuf);

    while (true) {
        const ssize_t n = ::recvmsg(sock, &msg, 0);
        if (n == static_cast<ssize_t>(sizeof(out_wstatus))) {
            break;
        }
        if (n < 0 && errno == EINTR) {
            continue;
        }
        return false;
    }

    for (struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg); cmsg != nullptr; cmsg = CMSG_NXTHDR(&msg, cmsg)) {
        if (cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS &&
            cmsg->cmsg_len >= CMSG_LEN(sizeof(int) * 3)) {
            std::memcpy(out_fds, CMSG_DATA(cmsg), sizeof(int) * 3);
            return true;
        }
    }
    return false;
}

void drain_fd_discard(int fd) noexcept {
    if (fd < 0) {
        return;
    }
    char tmp[1024];
    while (true) {
        const ssize_t n = ::read(fd, tmp, sizeof(tmp));
        if (n <= 0) {
            break;
        }
    }
}

size_t append_fd_to_buf(int fd, char* out, size_t existing_len, size_t max_len) noexcept {
    if (fd < 0 || out == nullptr || max_len == 0) {
        return existing_len;
    }
    size_t total = std::min(existing_len, max_len - 1);
    while (total + 1 < max_len) {
        const ssize_t n = ::read(fd, out + total, max_len - 1 - total);
        if (n > 0) {
            total += static_cast<size_t>(n);
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    out[total] = '\0';
    if (total + 1 >= max_len) {
        drain_fd_discard(fd);
    }
    return total;
}

bool looks_like_sanitizer_output(const char* log) noexcept {
    if (log == nullptr || log[0] == '\0') {
        return false;
    }
    return std::strstr(log, "AddressSanitizer") != nullptr ||
           std::strstr(log, "UndefinedBehaviorSanitizer") != nullptr ||
           std::strstr(log, "ERROR:") != nullptr ||
           std::strstr(log, "runtime error:") != nullptr ||
           std::strstr(log, "SUMMARY:") != nullptr;
}

uint64_t fnv1a_byte(uint64_t h, uint8_t b) noexcept {
    h ^= b;
    h *= 1099511628211ULL;
    return h;
}

bool is_hex_digit(char c) noexcept {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

bool is_digit(char c) noexcept {
    return c >= '0' && c <= '9';
}

// Hashes a crash line while stripping PID markers (==12345==), ASLR hex addresses (0x7f...),
// and optionally decimal operands so identical bugs deduplicate across inputs and worker respawns.
uint64_t hash_normalized_line(
    uint64_t h,
    const char* line,
    size_t len,
    bool normalize_decimals = false
) noexcept {
    size_t i = 0;
    while (i < len) {
        if (i + 2 < len && line[i] == '=' && line[i + 1] == '=') {
            size_t j = i + 2;
            while (j < len && is_digit(line[j])) {
                ++j;
            }
            if (j > i + 2 && j + 1 < len && line[j] == '=' && line[j + 1] == '=') {
                i = j + 2;
                continue;
            }
        }
        if (i + 2 < len && line[i] == '0' && (line[i + 1] == 'x' || line[i + 1] == 'X') &&
            is_hex_digit(line[i + 2])) {
            h = fnv1a_byte(h, 'X');
            i += 2;
            while (i < len && is_hex_digit(line[i])) {
                ++i;
            }
            continue;
        }
        if (normalize_decimals && is_digit(line[i])) {
            h = fnv1a_byte(h, 'D');
            while (i < len && is_digit(line[i])) {
                ++i;
            }
            continue;
        }
        h = fnv1a_byte(h, static_cast<uint8_t>(line[i]));
        ++i;
    }
    return fnv1a_byte(h, '\n');
}

uint64_t compute_forkserver_crash_hash(int sig, const char* log, size_t log_len, const uint8_t* bitmap) noexcept {
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_byte(h, static_cast<uint8_t>(sig & 0xFF));

    bool used_sanitizer_sig = false;
    int frame_count = 0;
    size_t pos = 0;
    while (pos < log_len) {
        size_t end = pos;
        while (end < log_len && log[end] != '\n') {
            ++end;
        }
        const char* line = log + pos;
        const size_t line_len = end - pos;

        const bool is_error_line =
            (std::strstr(line, "ERROR:") != nullptr && static_cast<size_t>(std::strstr(line, "ERROR:") - line) < line_len) ||
            (std::strstr(line, "runtime error:") != nullptr && static_cast<size_t>(std::strstr(line, "runtime error:") - line) < line_len);
        const bool is_frame_line =
            (frame_count < 3) &&
            ((std::strstr(line, "    #0 ") != nullptr && static_cast<size_t>(std::strstr(line, "    #0 ") - line) < line_len) ||
             (std::strstr(line, "    #1 ") != nullptr && static_cast<size_t>(std::strstr(line, "    #1 ") - line) < line_len) ||
             (std::strstr(line, "    #2 ") != nullptr && static_cast<size_t>(std::strstr(line, "    #2 ") - line) < line_len));

        if (is_error_line) {
            const char* rt = std::strstr(line, "runtime error:");
            if (rt != nullptr && static_cast<size_t>(rt - line) < line_len) {
                // Keep file:line:col exact, but normalize input-dependent decimal operands in the message.
                const size_t prefix_len = std::min(line_len, static_cast<size_t>(rt - line) + 14u);
                h = hash_normalized_line(h, line, prefix_len, false);
                h = hash_normalized_line(h, line + prefix_len, line_len - prefix_len, true);
            } else {
                h = hash_normalized_line(h, line, line_len, false);
            }
            used_sanitizer_sig = true;
        } else if (is_frame_line) {
            h = hash_normalized_line(h, line, line_len);
            ++frame_count;
            used_sanitizer_sig = true;
        }

        pos = (end < log_len) ? (end + 1) : log_len;
    }

    if (!used_sanitizer_sig && bitmap != nullptr) {
        for (size_t i = 0; i < kBitmapSize; ++i) {
            if (bitmap[i] != 0) {
                h = fnv1a_byte(h, static_cast<uint8_t>(i & 0xFF));
                h = fnv1a_byte(h, static_cast<uint8_t>((i >> 8) & 0xFF));
                h = fnv1a_byte(h, bitmap[i]);
            }
        }
    }

    return (h == 0) ? 1ULL : h;
}

[[noreturn]] void worker_main(NfShmRegion* shm, int cmd_rd, int rsp_wr, int err_wr) noexcept {
    ::prctl(PR_SET_PDEATHSIG, SIGKILL);

    const int devnull = ::open("/dev/null", O_WRONLY);
    if (devnull >= 0) {
        (void)::dup2(devnull, STDOUT_FILENO);
        ::close(devnull);
    }
    (void)::dup2(err_wr, STDERR_FILENO);
    ::close(err_wr);

    g_active_bitmap = shm->current_bitmap;

    for (uint32_t iter = 0; iter < kMaxPersistentExecs; ++iter) {
        uint32_t input_len = 0;
        if (!read_exact(cmd_rd, &input_len, sizeof(input_len))) {
            ::_exit(0);
        }
        if (input_len == kWorkerQuitSentinel) {
            ::_exit(0);
        }

        const size_t safe_len = std::min<size_t>(input_len, kMaxInputBytes);
        std::memset(shm->current_bitmap, 0, kBitmapSize);

        const uint64_t t0 = nf_read_rdtscp();
        if (safe_len > 0) {
            nf_target_fuzz_one(shm->input_buf, safe_len);
        }
        const uint64_t t1 = nf_read_rdtscp();
        const uint64_t cycles = (t1 >= t0) ? (t1 - t0) : 0;

        if (!write_exact(rsp_wr, &cycles, sizeof(cycles))) {
            ::_exit(0);
        }
    }

    ::_exit(0);
}

pid_t spawn_worker(NfShmRegion* shm, int zyg_sock, int out_parent_fds[3]) noexcept {
    int cmd_pipe[2] = {-1, -1};
    int rsp_pipe[2] = {-1, -1};
    int err_pipe[2] = {-1, -1};

    if (::pipe(cmd_pipe) != 0 || ::pipe(rsp_pipe) != 0 || ::pipe(err_pipe) != 0) {
        close_fd(cmd_pipe[0]); close_fd(cmd_pipe[1]);
        close_fd(rsp_pipe[0]); close_fd(rsp_pipe[1]);
        close_fd(err_pipe[0]); close_fd(err_pipe[1]);
        return -1;
    }

    set_nonblocking(err_pipe[0]);
    set_nonblocking(err_pipe[1]);

    const pid_t pid = ::fork();
    if (pid < 0) {
        close_fd(cmd_pipe[0]); close_fd(cmd_pipe[1]);
        close_fd(rsp_pipe[0]); close_fd(rsp_pipe[1]);
        close_fd(err_pipe[0]); close_fd(err_pipe[1]);
        return -1;
    }

    if (pid == 0) {
        // Worker child: close unused ends and zygote socket, then enter persistent loop.
        ::close(zyg_sock);
        ::close(cmd_pipe[1]);
        ::close(rsp_pipe[0]);
        ::close(err_pipe[0]);
        worker_main(shm, cmd_pipe[0], rsp_pipe[1], err_pipe[1]);
    }

    // Zygote: close worker-only ends; return parent ends to send over SCM_RIGHTS.
    ::close(cmd_pipe[0]);
    ::close(rsp_pipe[1]);
    ::close(err_pipe[1]);

    out_parent_fds[0] = cmd_pipe[1]; // parent writes commands
    out_parent_fds[1] = rsp_pipe[0]; // parent reads responses
    out_parent_fds[2] = err_pipe[0]; // parent reads stderr/sanitizer logs
    return pid;
}

int32_t reap_worker(pid_t& worker_pid, bool force_kill) noexcept {
    int32_t wstatus = 0;
    if (worker_pid <= 0) {
        return 0;
    }
    if (force_kill) {
        (void)::kill(worker_pid, SIGKILL);
    }
    while (true) {
        const pid_t r = ::waitpid(worker_pid, &wstatus, 0);
        if (r < 0 && errno == EINTR) {
            continue;
        }
        break;
    }
    worker_pid = -1;
    return wstatus;
}

[[noreturn]] void zygote_main(int sock, NfShmRegion* shm) noexcept {
    ::prctl(PR_SET_PDEATHSIG, SIGKILL);
    std::signal(SIGPIPE, SIG_IGN);

    pid_t worker_pid = -1;
    uint8_t cmd = 0;

    while (read_exact(sock, &cmd, 1)) {
        if (cmd == kZygCmdQuit) {
            (void)reap_worker(worker_pid, true);
            ::_exit(0);
        }

        int32_t wstatus = 0;
        if (cmd == kZygCmdReapSpawn) {
            wstatus = reap_worker(worker_pid, false);
        } else if (cmd == kZygCmdKillSpawn) {
            wstatus = reap_worker(worker_pid, true);
        } else if (cmd != kZygCmdSpawn) {
            ::_exit(1);
        }

        int parent_fds[3] = {-1, -1, -1};
        worker_pid = spawn_worker(shm, sock, parent_fds);
        if (worker_pid < 0) {
            ::_exit(1);
        }

        const bool sent = send_reply_and_fds(sock, wstatus, parent_fds);
        ::close(parent_fds[0]);
        ::close(parent_fds[1]);
        ::close(parent_fds[2]);
        if (!sent) {
            (void)reap_worker(worker_pid, true);
            ::_exit(1);
        }
    }

    (void)reap_worker(worker_pid, true);
    ::_exit(0);
}

bool request_worker_transition(
    uint8_t cmd,
    int32_t& out_wstatus,
    char* captured_log,
    size_t log_cap,
    size_t existing_log_len = 0
) noexcept {
    // Close write command & response pipes first so a live worker exits cleanly if needed.
    close_fd(g_fs.work_cmd_wr);
    close_fd(g_fs.work_rsp_rd);
    int old_err_rd = g_fs.work_err_rd;
    g_fs.work_err_rd = -1;

    if (!write_exact(g_fs.zygote_sock, &cmd, 1)) {
        close_fd(old_err_rd);
        return false;
    }

    int new_fds[3] = {-1, -1, -1};
    if (!recv_reply_and_fds(g_fs.zygote_sock, out_wstatus, new_fds)) {
        close_fd(old_err_rd);
        return false;
    }

    // Worker has been reaped by Zygote, so all ASan/UBSan stderr writes are now flushed in old_err_rd.
    if (captured_log != nullptr && log_cap > 0) {
        (void)append_fd_to_buf(old_err_rd, captured_log, existing_log_len, log_cap);
    }
    close_fd(old_err_rd);

    g_fs.work_cmd_wr = new_fds[0];
    g_fs.work_rsp_rd = new_fds[1];
    g_fs.work_err_rd = new_fds[2];
    set_nonblocking(g_fs.work_err_rd);
    return true;
}

} // namespace

extern "C" {

int32_t nf_forkserver_init(uint32_t timeout_ms) {
    if (g_fs.active) {
        // Cleanly tear down any prior forkserver session before re-initializing.
        extern void nf_forkserver_shutdown(void);
        nf_forkserver_shutdown();
    }

    std::memset(g_current_bitmap, 0, kBitmapSize);
    std::memset(g_global_bitmap, 0, kBitmapSize);
    g_last_crash_log[0] = '\0';

    void* mem = ::mmap(
        nullptr,
        sizeof(NfShmRegion),
        PROT_READ | PROT_WRITE,
        MAP_SHARED | MAP_ANONYMOUS,
        -1,
        0
    );
    if (mem == MAP_FAILED) {
        return -1;
    }
    std::memset(mem, 0, sizeof(NfShmRegion));

    int sv[2] = {-1, -1};
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) {
        ::munmap(mem, sizeof(NfShmRegion));
        return -1;
    }

    std::signal(SIGPIPE, SIG_IGN);

    const pid_t zpid = ::fork();
    if (zpid < 0) {
        ::close(sv[0]);
        ::close(sv[1]);
        ::munmap(mem, sizeof(NfShmRegion));
        return -1;
    }

    if (zpid == 0) {
        ::close(sv[0]);
        zygote_main(sv[1], static_cast<NfShmRegion*>(mem));
    }

    ::close(sv[1]);
    g_fs.shm = static_cast<NfShmRegion*>(mem);
    g_fs.zygote_pid = zpid;
    g_fs.zygote_sock = sv[0];
    g_fs.timeout_ms = timeout_ms;
    g_fs.exec_counter = 0;

    int32_t ignored_status = 0;
    if (!request_worker_transition(kZygCmdSpawn, ignored_status, nullptr, 0)) {
        extern void nf_forkserver_shutdown(void);
        g_fs.active = true;
        nf_forkserver_shutdown();
        return -1;
    }

    g_fs.active = true;
    return 0;
}

void nf_forkserver_shutdown(void) {
    if (!g_fs.active && g_fs.shm == nullptr && g_fs.zygote_pid < 0) {
        return;
    }

    if (g_fs.work_cmd_wr >= 0) {
        const uint32_t quit = kWorkerQuitSentinel;
        (void)write_exact(g_fs.work_cmd_wr, &quit, sizeof(quit));
    }
    close_fd(g_fs.work_cmd_wr);
    close_fd(g_fs.work_rsp_rd);
    close_fd(g_fs.work_err_rd);

    if (g_fs.zygote_sock >= 0) {
        const uint8_t q = kZygCmdQuit;
        (void)write_exact(g_fs.zygote_sock, &q, 1);
        close_fd(g_fs.zygote_sock);
    }

    if (g_fs.zygote_pid > 0) {
        int status = 0;
        while (::waitpid(g_fs.zygote_pid, &status, 0) < 0 && errno == EINTR) {}
        g_fs.zygote_pid = -1;
    }

    if (g_fs.shm != nullptr) {
        ::munmap(g_fs.shm, sizeof(NfShmRegion));
        g_fs.shm = nullptr;
    }

    g_active_bitmap = g_current_bitmap;
    g_fs.active = false;
}

NfExecResult nf_forkserver_run_one(const uint8_t* data, size_t len) {
    NfExecResult res {};
    g_last_crash_log[0] = '\0';

    if (!g_fs.active || g_fs.shm == nullptr) {
        return res;
    }

    const uint32_t safe_len =
        (data != nullptr && len > 0) ? static_cast<uint32_t>(std::min(len, kMaxInputBytes)) : 0u;
    if (safe_len > 0) {
        std::memcpy(g_fs.shm->input_buf, data, safe_len);
    }

    // Retry at most once when a worker cleanly exits after hitting kMaxPersistentExecs.
    for (int attempt = 0; attempt < 2; ++attempt) {
        const bool wrote = write_exact(g_fs.work_cmd_wr, &safe_len, sizeof(safe_len));
        if (wrote) {
            const int prc = poll_readable(g_fs.work_rsp_rd, g_fs.timeout_ms);
            if (prc == 0) {
                // Check whether the worker already emitted ASan/UBSan output and is just symbolizing.
                const size_t pre_len = append_fd_to_buf(
                    g_fs.work_err_rd, g_last_crash_log, 0, sizeof(g_last_crash_log));
                if (pre_len > 0 && looks_like_sanitizer_output(g_last_crash_log)) {
                    const int grace = poll_readable(g_fs.work_rsp_rd, kSanitizerGraceMs);
                    int32_t wstatus = 0;
                    const uint8_t zcmd = (grace > 0) ? kZygCmdReapSpawn : kZygCmdKillSpawn;
                    if (!request_worker_transition(
                            zcmd, wstatus, g_last_crash_log, sizeof(g_last_crash_log), pre_len)) {
                        return res;
                    }
                    int sig = SIGABRT;
                    if (WIFSIGNALED(wstatus)) {
                        sig = WTERMSIG(wstatus);
                    }
                    const size_t log_len = std::strlen(g_last_crash_log);
                    res.crashed = 1;
                    res.crash_signal =
                        (sig > 0) ? static_cast<uint16_t>(sig) : static_cast<uint16_t>(SIGABRT);
                    res.crash_hash = compute_forkserver_crash_hash(
                        sig, g_last_crash_log, log_len, g_fs.shm->current_bitmap);

                    nf_classify_bitmap(g_fs.shm->current_bitmap);
                    const uint32_t new_edges =
                        nf_bitmap_diff_avx2(g_global_bitmap, g_fs.shm->current_bitmap);
                    res.new_edge_count = new_edges;
                    res.new_edge_found = (new_edges > 0) ? 1 : 0;
                    return res;
                }

                // Genuine timeout: kill and respawn worker, do NOT log as a crash.
                g_last_crash_log[0] = '\0';
                int32_t ignored_wstatus = 0;
                (void)request_worker_transition(kZygCmdKillSpawn, ignored_wstatus, nullptr, 0);
                return res;
            }
            if (prc > 0) {
                uint64_t cycles = 0;
                if (read_exact(g_fs.work_rsp_rd, &cycles, sizeof(cycles))) {
                    res.exec_cycles = cycles;
                    ++g_fs.exec_counter;
                    if ((g_fs.exec_counter % kErrDrainStride) == 0) {
                        drain_fd_discard(g_fs.work_err_rd);
                    }
                    nf_classify_bitmap(g_fs.shm->current_bitmap);
                    const uint32_t new_edges =
                        nf_bitmap_diff_avx2(g_global_bitmap, g_fs.shm->current_bitmap);
                    res.new_edge_count = new_edges;
                    res.new_edge_found = (new_edges > 0) ? 1 : 0;
                    return res;
                }
            }
        }

        // Worker closed pipe or died: reap, capture stderr/ASan log, and respawn fresh worker.
        int32_t wstatus = 0;
        if (!request_worker_transition(
                kZygCmdReapSpawn, wstatus, g_last_crash_log, sizeof(g_last_crash_log))) {
            return res;
        }

        const bool clean_recycle = WIFEXITED(wstatus) && (WEXITSTATUS(wstatus) == 0);
        if (clean_recycle && attempt == 0) {
            g_last_crash_log[0] = '\0';
            continue;
        }

        if (!clean_recycle) {
            int sig = SIGABRT;
            if (WIFSIGNALED(wstatus)) {
                sig = WTERMSIG(wstatus);
            }
            const size_t log_len = std::strlen(g_last_crash_log);
            res.crashed = 1;
            res.crash_signal = (sig > 0) ? static_cast<uint16_t>(sig) : static_cast<uint16_t>(SIGABRT);
            res.crash_hash = compute_forkserver_crash_hash(
                sig, g_last_crash_log, log_len, g_fs.shm->current_bitmap);

            nf_classify_bitmap(g_fs.shm->current_bitmap);
            const uint32_t new_edges =
                nf_bitmap_diff_avx2(g_global_bitmap, g_fs.shm->current_bitmap);
            res.new_edge_count = new_edges;
            res.new_edge_found = (new_edges > 0) ? 1 : 0;
        }
        return res;
    }

    return res;
}

const uint8_t* nf_forkserver_current_bitmap(void) {
    return (g_fs.active && g_fs.shm != nullptr) ? g_fs.shm->current_bitmap : g_current_bitmap;
}

const char* nf_forkserver_last_crash_log(void) {
    return g_last_crash_log;
}

} // extern "C"
