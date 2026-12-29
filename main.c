#define _GNU_SOURCE
#include "audio.h"
#include "clipboard/clipboard.h"
#include "speech.h"
#include <X11/XKBlib.h>
#include <alsa/asoundlib.h>
#include <gio/gio.h>
#include <poll.h>
#include <signal.h>
#include <stdatomic.h>
#include <string.h>
#include <unistd.h>
#include <sys/resource.h>

enum action { COPY, PASTE };
struct hotkey {
    char *name;
    KeyCode code;
    unsigned mods;
};
static struct {
    struct hotkey keys[2];
    struct paste_options paste;
    char *path;
    int threads, max_duration;
    bool notify;
} cfg = {.threads=6, .max_duration=300, .notify=true};

static bool config(void) {
    g_autofree char *path = g_build_filename(g_get_user_config_dir(), "gigadictator", "config", NULL);
    g_autofree char *body = NULL;
    g_autoptr(GError) error = NULL;
    cfg.keys[COPY].name = g_strdup("F1");
    cfg.keys[PASTE].name = g_strdup("shift+F1");
    cfg.path = g_build_filename(g_get_user_data_dir(), "gigadictator", "gigaam-v4-rnnt.gigaam", NULL);
    if (!g_file_get_contents(path, &body, NULL, &error)) {
        if (g_error_matches(error, G_FILE_ERROR, G_FILE_ERROR_NOENT)) return true;
        g_printerr("Cannot read %s\n", path);
        return false;
    }
    g_auto(GStrv) lines = g_strsplit(body, "\n", -1);
    for (int i=0; lines[i]; ++i) {
        char *k = g_strstrip(lines[i]);
        if (!*k || *k == '#') continue;
        char *v = strchr(k, '=');
        if (!v) goto invalid;
        *v++ = 0;
        g_strstrip(k);
        g_strstrip(v);
        if (!*v) goto invalid;
        char **dest = NULL;
        if (!strcmp(k,"speech2text_key")) dest = &cfg.keys[COPY].name;
        else if (!strcmp(k,"speech2text_paste_key")) dest = &cfg.keys[PASTE].name;
        else if (!strcmp(k,"model_path") && g_path_is_absolute(v)) dest = &cfg.path;
        else if (!strcmp(k,"paste_selection")) {
            if (!strcmp(v,"auto")) cfg.paste.selection = AUTO;
            else if (!strcmp(v,"clipboard")) cfg.paste.selection = CLIPBOARD_ONLY;
            else if (!strcmp(v,"both")) cfg.paste.selection = BOTH;
            else goto invalid;
        }
        else if (!strcmp(k,"notify") && (!strcmp(v,"true") || !strcmp(v,"false")))
            cfg.notify = !strcmp(v,"true");
        else if (!strcmp(k,"threads") || !strcmp(k,"max_duration")) {
            bool threads = !strcmp(k,"threads");
            guint64 n;
            if (!g_ascii_string_to_unsigned(v,10,threads?1:10,threads?64:300,&n,NULL)) goto invalid;
            if (threads) cfg.threads = n;
            else cfg.max_duration = n;
        } else goto invalid;
        if (dest) { g_free(*dest); *dest = g_strdup(v); }
        continue;
invalid:
        g_printerr("Invalid configuration at %s:%d\n",path,i+1);
        return false;
    }
    return true;
}

static bool resolve(Display *d, struct hotkey *h) {
    g_auto(GStrv) parts = g_strsplit(h->name, "+", -1);
    int i=0;
    for (; parts[i+1]; i++) {
        const char *mod = parts[i];
        if (!g_ascii_strcasecmp(mod,"ctrl") || !g_ascii_strcasecmp(mod,"control")) h->mods |= ControlMask;
        else if (!g_ascii_strcasecmp(mod,"shift")) h->mods |= ShiftMask;
        else if (!g_ascii_strcasecmp(mod,"alt")) h->mods |= Mod1Mask;
        else if (!g_ascii_strcasecmp(mod,"super")) h->mods |= Mod4Mask;
        else return false;
    }
    KeySym sym = XStringToKeysym(parts[i]);
    h->code = sym == NoSymbol ? 0 : XKeysymToKeycode(d,sym);
    return h->code != 0;
}

static bool grab_failed;
static int grab_error(Display *d, XErrorEvent *e) {
    (void)d; (void)e;
    grab_failed = true;
    return 0;
}

static bool grab(Display *d) {
    XkbSetDetectableAutoRepeat(d, True, NULL);
    unsigned locks[] = {0,LockMask,Mod2Mask,LockMask|Mod2Mask};
    for (int i=0; i<2; ++i) {
        struct hotkey *h = &cfg.keys[i];
        if (!resolve(d,h) || (i && h->code == cfg.keys[0].code && h->mods == cfg.keys[0].mods)) {
            g_printerr("Invalid or duplicate X11 hotkey: %s\n",h->name);
            return false;
        }
        XErrorHandler prev = XSetErrorHandler(grab_error);
        cfg.paste.keys[i] = h->code;
        for (size_t j=0; j<G_N_ELEMENTS(locks); ++j)
            XGrabKey(d,h->code,h->mods|locks[j],DefaultRootWindow(d),False,GrabModeAsync,GrabModeAsync);
        XSync(d,False);
        XSetErrorHandler(prev);
        if (grab_failed) {
            g_printerr("%s already grabbed. Stop the other shortcut owner or edit your config.\n",h->name);
            return false;
        }
    }
    return true;
}

static GDBusConnection *bus;
static void notice(const char *message) {
    g_printerr("%s\n",message);
    if (!bus) return;
    g_dbus_connection_call(bus,"org.freedesktop.Notifications","/org/freedesktop/Notifications",
        "org.freedesktop.Notifications","Notify",
        g_variant_new("(susssasa{sv}i)","GigaDictator",0u,"audio-input-microphone",
                      "GigaDictator",message,NULL,NULL,2500),
        NULL,G_DBUS_CALL_FLAGS_NONE,1000,NULL,NULL,NULL);
}

// Only the producer writes PCM. Published prefixes are immutable. The worker
// frees the entire job after the event loop joins capture and marks it done.
struct job {
    enum action action;
    GMutex lock;
    GCond update;
    atomic_bool stop;
    bool done, failed;
    size_t count;
    int16_t pcm[];
};
#define QUEUE_LIMIT 8
static GAsyncQueue *jobs;
static struct job shutdown_job, recover_job;
static atomic_uint pending;
static atomic_bool exiting;
static GMutex keyboard;
static GCond released;
static bool capturing;
static volatile sig_atomic_t quit, recover;

static void handle(int sig) {
    if (sig == SIGUSR1) recover = 1;
    else quit = 1;
}

static gpointer capture(gpointer data) {
    struct job *j = data;
    snd_pcm_t *pcm = NULL;
    int err = snd_pcm_open(&pcm,"default",SND_PCM_STREAM_CAPTURE,SND_PCM_NONBLOCK);
    if (err < 0) goto failed;
    err = snd_pcm_set_params(pcm,SND_PCM_FORMAT_S16_LE,SND_PCM_ACCESS_RW_INTERLEAVED,
                             1,SAMPLE_RATE,1,80000);
    if (err < 0) goto failed;
    size_t cap = cfg.max_duration * SAMPLE_RATE;
    size_t pos = 0;
    bool warned = false;
    while (!j->stop && pos < cap) {
        snd_pcm_sframes_t n = snd_pcm_readi(pcm,j->pcm + pos,MIN(cap-pos,320));
        if (n == -EAGAIN || n == 0) {
            err = snd_pcm_wait(pcm,20);
            if (err >= 0) continue;
        } else if (n < 0) err = (int)n;
        else {
            pos += n;
            g_mutex_lock(&j->lock);
            j->count = pos;
            g_cond_signal(&j->update);
            g_mutex_unlock(&j->lock);
            if (!warned && pos >= cap - 10*SAMPLE_RATE) {
                notice("Recording limit approaching");
                warned = true;
            }
            continue;
        }
        err = snd_pcm_recover(pcm,err,1);
        if (err < 0) goto failed;
    }
    snd_pcm_close(pcm);
    if (pos == cap) notice("Recording reached capture limit");
    return NULL;
failed:
    if (pcm) snd_pcm_close(pcm);
    j->failed = true;
    g_printerr("ALSA: %s\n",snd_strerror(err));
    notice("Microphone unavailable");
    return NULL;
}

static void finish(struct job *j, GThread *thread) {
    j->stop = true;
    g_thread_join(thread);
    g_mutex_lock(&j->lock);
    j->done = true;
    g_cond_signal(&j->update);
    g_mutex_unlock(&j->lock);
}

static bool send_text(const char *text, enum action action) {
    // Format once per delivery, including recovery of the original transcript.
    size_t len = strlen(text);
    while (len && text[len-1] == ' ') --len;
    if (!len) return true;
    g_autoptr(GString) output = g_string_new_len(text,len);
    g_string_append_c(output,' ');

    enum paste_result result;
    do {
        if (action == PASTE) {
            // A passive XGrabKey becomes a keyboard grab for the whole hold.
            // Leave the current result at the head of the FIFO until release.
            g_mutex_lock(&keyboard);
            while (capturing && !exiting) g_cond_wait(&released,&keyboard);
            g_mutex_unlock(&keyboard);
            if (exiting) return true;
        }
        result = deliver(output->str,action == PASTE ? &cfg.paste : NULL);
        // A new shortcut may have arrived during the snapshot. Retry only
        // when the helper sent no keys and rolled back successfully.
        if (result == PASTE_BUSY) g_usleep(20000);
    } while (result == PASTE_BUSY);
    if (result == PASTE_SENT) {
        if (action == COPY) notice("Copied to clipboard");
        else g_printerr("paste complete\n");
        return true;
    }
    const char *reason = result == SNAPSHOT_FAILED ? "Cannot preserve clipboard" :
                         result == RESTORE_FAILED ? "Cannot restore clipboard" :
                         result == PASTE_UNCONFIRMED ? "Paste unconfirmed" : "Delivery failed";
    g_autofree char *msg = g_strdup_printf("%s. Send SIGUSR1 to copy the result.",reason);
    notice(msg);
    return false;
}

static const char *transcribe(struct speech *s, struct job *j) {
    struct detector detector = {0};
    size_t seen = 0, fed = 0;
    bool speaking = false, ok = true;
    speech_reset(s);
    for (;;) {
        g_mutex_lock(&j->lock);
        while (!j->done && j->count == seen) g_cond_wait(&j->update,&j->lock);
        seen = j->count;
        bool done = j->done;
        g_mutex_unlock(&j->lock);
        if (!exiting && ok) {
            speaking = speaking || detect(&detector,j->pcm,seen);
            if (speaking && seen > fed) {
                ok = speech_feed(s,j->pcm+fed,seen-fed);
                fed = seen;
            }
        }
        if (done) break;
    }
    if (j->failed || exiting) return NULL;
    if (!speaking) {
        notice("Recording canceled. No speech detected.");
        return NULL;
    }
    const char *text = ok ? speech_finish(s) : NULL;
    if (!text) notice("Local recognition failed");
    else if (!*text) notice("No text recognized");
    return text;
}

static gpointer worker(gpointer data) {
    struct speech *s = data;
    g_autofree char *saved = NULL;
    for (;;) {
        struct job *j = g_async_queue_pop(jobs);
        if (j == &shutdown_job) break;
        if (j == &recover_job) {
            if (!saved) notice("No pending result");
            else if (!exiting && send_text(saved,COPY)) g_clear_pointer(&saved,g_free);
            continue;
        }
        const char *text = transcribe(s,j);
        if (!exiting && text && *text && !send_text(text,j->action)) {
            g_free(saved);
            saved = g_strdup(text);
        }
        g_cond_clear(&j->update);
        g_mutex_clear(&j->lock);
        g_free(j);
        pending--;
    }
    return NULL;
}

static void events(Display *d) {
    struct job *active = NULL;
    GThread *thread = NULL;
    bool held[256] = {false};
    struct pollfd fd = {.fd=ConnectionNumber(d),.events=POLLIN};
    while (!quit) {
        if (recover) {
            recover = 0;
            g_async_queue_push(jobs,&recover_job);
        }
        if (!XPending(d) && poll(&fd,1,100) <= 0) continue;
        while (!quit && XPending(d)) {
            XEvent ev;
            XNextEvent(d,&ev);
            if (ev.type != KeyPress && ev.type != KeyRelease) continue;
            KeyCode code = ev.xkey.keycode;
            if (ev.type == KeyRelease) {
                held[code] = false;
                if (active && code == cfg.keys[active->action].code) {
                    finish(active,thread);
                    active = NULL;
                    g_mutex_lock(&keyboard);
                    capturing = false;
                    g_cond_signal(&released);
                    g_mutex_unlock(&keyboard);
                }
                continue;
            }
            if (held[code] || active) continue;
            held[code] = true;
            unsigned mods = ev.xkey.state & ~(LockMask|Mod2Mask);
            for (int i=0; i<2; ++i) {
                if (code != cfg.keys[i].code || mods != cfg.keys[i].mods) continue;
                if (pending >= QUEUE_LIMIT) {
                    notice("Recording queue full");
                    break;
                }
                active = g_try_malloc0(sizeof *active + cfg.max_duration*SAMPLE_RATE*sizeof(int16_t));
                if (!active) { notice("Out of memory"); break; }
                active->action = i;
                g_mutex_lock(&keyboard);
                capturing = true;
                g_mutex_unlock(&keyboard);
                g_mutex_init(&active->lock);
                g_cond_init(&active->update);
                atomic_init(&active->stop,false);
                pending++;
                thread = g_thread_new("capture",capture,active);
                g_async_queue_push(jobs,active);
                notice("Recording...");
                break;
            }
        }
    }
    exiting = true;
    g_mutex_lock(&keyboard);
    g_cond_signal(&released);
    g_mutex_unlock(&keyboard);
    if (active) finish(active,thread);
}

int main(int argc, char **argv) {
    struct rlimit limit = {0,0};
    setrlimit(RLIMIT_CORE,&limit);
    if (argc == 3 && !strcmp(argv[1],"--clipboard-helper"))
        return clipboard_helper(!strcmp(argv[2],"paste"));
    if (argc != 1) { g_printerr("Usage: gigadictator\n"); return 2; }
    if (!config()) return 1;
    if (!g_strcmp0(g_getenv("XDG_SESSION_TYPE"),"wayland")) {
        g_printerr("GigaDictator requires an X11 session\n");
        return 1;
    }
    Display *d = XOpenDisplay(NULL);
    if (!d) { g_printerr("Cannot open X11 display\n"); return 1; }
    if (!grab(d)) { XCloseDisplay(d); return 1; }
    signal(SIGINT,handle);
    signal(SIGTERM,handle);
    signal(SIGUSR1,handle);
    g_printerr("Loading local model...\n");
    struct speech *s = speech_open(cfg.path,cfg.threads);
    if (!s) { XCloseDisplay(d); return 1; }
    if (cfg.notify) bus = g_bus_get_sync(G_BUS_TYPE_SESSION,NULL,NULL);
    jobs = g_async_queue_new();
    GThread *consumer = g_thread_new("recognition",worker,s);
    XSync(d,True);
    g_printerr("ready (X11) copy=%s paste=%s\n",cfg.keys[0].name,cfg.keys[1].name);
    events(d);
    XCloseDisplay(d);
    g_async_queue_push(jobs,&shutdown_job);
    g_thread_join(consumer);
    g_async_queue_unref(jobs);
    speech_close(s);
    g_clear_object(&bus);
    g_free(cfg.keys[0].name);
    g_free(cfg.keys[1].name);
    g_free(cfg.path);
    return 0;
}
