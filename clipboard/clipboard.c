#define _GNU_SOURCE
#include "clipboard.h"

#include <errno.h>
#include <fcntl.h>
#include <gio/gio.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

static gint64 last_transfer;
static bool observing;

bool clipboard_observing(void) { return observing; }

void clipboard_transferred(void) {
    if (observing) last_transfer = now_ms();
}

enum paste_result clipboard_transaction(const struct clipboard_backend *b, const char *text,
                                        bool (*shortcut)(void)) {
    bool published[SELECTION_COUNT] = {false};
    enum paste_result result = SNAPSHOT_FAILED;
    if (!b) return result;
    if (!b->focus(true)) goto release;
    for (int i = 0; i < SELECTION_COUNT; i++)
        if (!b->capture(i)) goto release;

    result = PASTE_FAILED;
    for (int i = 0; i < SELECTION_COUNT; i++) {
        published[i] = true;
        enum publication state = b->publish(i, text);
        if (state == PUBLISH_ERROR) goto rollback;
        published[i] = state == PUBLISHED;
    }
    if (!b->focus(false)) goto rollback;
    b->dispatch(0);
    for (int i = 0; i < SELECTION_COUNT; i++)
        if (published[i] && !b->owned(i)) goto rollback;
    last_transfer = 0;
    gint64 deadline = now_ms() + 2000;
    observing = true;
    if (shortcut()) {
        while (!last_transfer && now_ms() < deadline)
            b->dispatch((int)MAX(0, deadline - now_ms()));
        if (last_transfer) {
            /* Allow clients which request the same paste in several formats. */
            gint64 finish = MIN(deadline + 250, last_transfer + 250);
            while (now_ms() < finish) b->dispatch((int)MAX(0, finish - now_ms()));
            result = PASTE_SENT;
        } else {
            result = PASTE_UNCONFIRMED;
        }
    }
rollback:
    observing = false;
    if ((published[CLIPBOARD] && b->owned(CLIPBOARD)) || (published[PRIMARY] && b->owned(PRIMARY))) {
        if (!b->focus(true)) {
            result = RESTORE_FAILED;
        } else {
            for (int i = 0; i < SELECTION_COUNT; i++) {
                if (published[i] && b->owned(i) && !b->restore(i)) result = RESTORE_FAILED;
            }
        }
    }
release:
    if (!b->focus(false)) return RESTORE_FAILED;
    return result;
}

/* X11 needs a live process to answer future selection requests. In the
 * user service, setsid() alone does not escape the unit's shutdown cgroup.
 * Give only this already-exec'd owner a scope tied to the desktop session. */
static void retain_owner(void) {
    if (!g_getenv("GIGADICTATOR_SERVICE")) return;
    g_autoptr(GError) error = NULL;
    g_autoptr(GDBusConnection) bus = g_bus_get_sync(G_BUS_TYPE_SESSION,NULL,&error);
    if (bus) {
        g_autofree char *unit = g_strdup_printf("gigadictator-clipboard-%d.scope",getpid());
        GVariantBuilder props;
        g_variant_builder_init(&props,G_VARIANT_TYPE("a(sv)"));
        guint32 pid = getpid();
        g_variant_builder_add(&props,"(sv)","PIDs",
            g_variant_new_fixed_array(G_VARIANT_TYPE_UINT32,&pid,1,sizeof pid));
        const char *session[] = {"graphical-session.target",NULL};
        g_variant_builder_add(&props,"(sv)","PartOf",g_variant_new_strv(session,-1));
        g_autoptr(GVariant) reply = g_dbus_connection_call_sync(bus,
            "org.freedesktop.systemd1","/org/freedesktop/systemd1",
            "org.freedesktop.systemd1.Manager","StartTransientUnit",
            g_variant_new("(ssa(sv)a(sa(sv)))",unit,"fail",&props,NULL),
            G_VARIANT_TYPE("(o)"),G_DBUS_CALL_FLAGS_NONE,1000,NULL,&error);
        if (reply) return;
    }
    g_printerr("Clipboard may expire on service restart: %s\n",error->message);
}

int clipboard_helper(bool paste) {
    signal(SIGPIPE, SIG_IGN);
    struct paste_options options;
    if (paste && recv(STDIN_FILENO,&options,sizeof options,MSG_WAITALL) != sizeof options)
        return 1;
    GString *text = g_string_new(NULL);
    char block[4096];
    ssize_t n;
    while ((n = read(STDIN_FILENO, block, sizeof(block))) > 0)
        g_string_append_len(text, block, n);
    if (n < 0 || !text->len) return 1;

    const struct clipboard_backend *desktop = x11_clipboard(paste ? &options : NULL);
    unsigned char result = paste ? clipboard_transaction(desktop, text->str, x11_shortcut)
                                 : (desktop && x11_copy(text->str) ? PASTE_SENT : PASTE_FAILED);
    if (result == PASTE_FAILED && x11_busy()) result = PASTE_BUSY;
    if (desktop && (desktop->owned(CLIPBOARD) || desktop->owned(PRIMARY)))
        retain_owner();
    /* Keep serving the restored selection even if the caller has exited. */
    ssize_t reported;
    do { reported = write(STDOUT_FILENO, &result, 1); }
    while (reported < 0 && errno == EINTR);
    close(STDIN_FILENO);
    close(STDOUT_FILENO);
    /* Selection data is served on demand. Keep it available after reporting back. */
    while (desktop && (desktop->owned(CLIPBOARD) || desktop->owned(PRIMARY)))
        desktop->dispatch(-1);
    /* A receiver can still be reading an incremental transfer after a new copy. */
    gint64 finish = now_ms() + 2000;
    while (desktop && desktop->pending() && now_ms() < finish) desktop->dispatch(25);
    g_string_free(text, true);
    return reported == 1 ? 0 : 1;
}

enum paste_result deliver(const char *text, const struct paste_options *options) {
    int channel[2];
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, channel)) return PASTE_FAILED;
    pid_t child = fork();
    if (child == 0) {
        close(channel[0]);
        /* The long-lived selection owner must survive terminal Ctrl+C. */
        if (setsid() < 0) _exit(1);
        /* The selection owner can outlive the request. Reparent it to the session
         * reaper without changing SIGCHLD handling for other subprocesses. */
        pid_t owner = fork();
        if (owner < 0) _exit(1);
        if (owner > 0) _exit(0);
        if (dup2(channel[1], STDIN_FILENO) < 0 || dup2(channel[1], STDOUT_FILENO) < 0)
            _exit(1);
        close_range(3, ~0U, 0);
        execl("/proc/self/exe", "gigadictator", "--clipboard-helper",
              options ? "paste" : "copy", (char *)NULL);
        _exit(1);
    }
    close(channel[1]);
    if (child >= 0) {
        while (waitpid(child, NULL, 0) < 0 && errno == EINTR) {}
        if (options && send(channel[0],options,sizeof *options,MSG_NOSIGNAL) != sizeof *options) {
            close(channel[0]);
            return PASTE_FAILED;
        }
        size_t left = strlen(text);
        while (left) {
            ssize_t n = send(channel[0], text, left, MSG_NOSIGNAL);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            text += n;
            left -= n;
        }
        shutdown(channel[0], SHUT_WR);
        unsigned char result;
        ssize_t n;
        do { n = read(channel[0], &result, 1); } while (n < 0 && errno == EINTR);
        close(channel[0]);
        return !left && n == 1 && result <= PASTE_BUSY ? result : PASTE_FAILED;
    }
    close(channel[0]);
    return PASTE_FAILED;
}
