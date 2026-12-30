#include "clipboard.h"

#include <X11/Intrinsic.h>
#include <X11/Shell.h>
#include <X11/StringDefs.h>
#include <X11/Xatom.h>
#include <X11/Xutil.h>
#include <X11/extensions/XTest.h>
#include <X11/extensions/XRes.h>
#include <X11/keysym.h>
#include <poll.h>
#include <string.h>
#include <sys/types.h>

struct format {
    Atom target, type;
    unsigned long count;
    int bits;
    void *bytes;
};

struct offer {
    GArray *formats;
    GArray *targets;
    Time timestamp;
};

static struct {
    Atom selection;
    Window original_owner;
    struct offer original, temporary, *current;
} slots[SELECTION_COUNT];
static Display *display;
static Widget window;
static XtAppContext app;
static Time capture_time;
static gint64 capture_started_ms;
static size_t saved_bytes;
static Atom targets, timestamp, multiple, utf8_string;
static unsigned active_requests;
static const struct paste_options *paste;
static Window recipient;
static XResClient client;
static pid_t recipient_pid;
static bool keep_primary, busy, gnome_terminal;
static bool recipient_read[SELECTION_COUNT];
static unsigned text_reads[SELECTION_COUNT];
static bool pending(void) { return active_requests != 0; }
bool x11_busy(void) { return busy; }

// Toolkits often request data through a hidden window on the same X connection.
// Never guess a client mask. Without XRes only an exact window match counts.
static bool recipient_window(Window id) {
    if (recipient == None || recipient == PointerRoot || id == None) return false;
    return id == recipient || (client.resource_base &&
           (id & ~client.resource_mask) == client.resource_base);
}

static pid_t window_pid(Window id) {
    XResClientIdSpec spec = {id, XRES_CLIENT_ID_PID_MASK};
    XResClientIdValue *ids = NULL;
    long count = 0;
    if (XResQueryClientIds(display,1,&spec,&count,&ids) != Success) return -1;
    pid_t pid = count == 1 ? XResGetClientPid(ids) : -1;
    if (ids) XResClientIdsDestroy(count,ids);
    return pid;
}

// Alacritty reads PRIMARY through a separate X connection. Use the server's
// local PID for delivery only. The PRIMARY ownership policy stays per connection.
static bool recipient_requestor(Window id) {
    return recipient_window(id) ||
           (id != None && recipient_pid > 0 && window_pid(id) == recipient_pid);
}

static void identify_recipient(void) {
    int revert, event, error, count;
    XGetInputFocus(display,&recipient,&revert);
    if (recipient == None || recipient == PointerRoot) return;
    XClassHint hint = {0};
    if (XGetClassHint(display,recipient,&hint)) {
        gnome_terminal = !g_strcmp0(hint.res_class,"Gnome-terminal");
        XFree(hint.res_name);
        XFree(hint.res_class);
    }
    XResClient *clients = NULL;
    if (!XResQueryExtension(display,&event,&error) ||
        !XResQueryClients(display,&count,&clients)) return;
    for (int i=0; i<count; ++i) {
        if ((recipient & ~clients[i].resource_mask) == clients[i].resource_base) {
            client = clients[i];
            break;
        }
    }
    XFree(clients);
    int major, minor;
    if (XResQueryVersion(display,&major,&minor) &&
        (major > 1 || (major == 1 && minor >= 2)))
        recipient_pid = window_pid(recipient);
}

static void dispatch(int timeout) {
    /* Xt also dispatches the toolkit's INCR transfers and selection timeouts. */
    if (!XtAppPending(app)) {
        struct pollfd fd = { ConnectionNumber(display), POLLIN, 0 };
        poll(&fd, 1, timeout < 0 ? -1 : MIN(timeout, 25));
    }
    while (XtAppPending(app)) XtAppProcessEvent(app, XtIMAll);
}

static Time server_time(void) {
    Atom property = XInternAtom(display, "_GIGADICTATOR_TIME", False);
    XChangeProperty(display, XtWindow(window), property, XA_INTEGER, 8,
                    PropModeReplace, NULL, 0);
    XEvent event;
    do {
        XWindowEvent(display, XtWindow(window), PropertyChangeMask, &event);
    } while (event.xproperty.atom != property);
    return event.xproperty.time;
}

struct reply {
    struct format value;
    GByteArray *bytes;
    size_t limit;
    bool ready;
    const char *error;
};

/* Only an explicit refusal can be skipped for a redundant text format. */
static const char conversion_declined[] = "owner declined conversion";

static void received(Widget w, XtPointer data, Atom *selection, Atom *type,
                     XtPointer bytes, unsigned long *count, int *bits) {
    (void)w; (void)selection;
    struct reply *r = data;
    if (*type == None || *type == XT_CONVERT_FAIL) {
        if (!r->error)
            r->error = *type == None ? conversion_declined : "Xt aborted the selection transfer";
    } else if (!r->error) {
        /* Xlib stores 32-bit properties in native longs, including on LP64. */
        size_t unit = *bits == 32 ? sizeof(long) : *bits == 16 ? 2 : 1;
        if (*bits != 8 && *bits != 16 && *bits != 32)
            r->error = "invalid property format";
        else if (r->value.type && (r->value.type != *type || r->value.bits != *bits))
            r->error = "property type or format changed during transfer";
        else if (*count > (r->limit - r->bytes->len) / unit)
            r->error = "transfer exceeds snapshot limit";
        else if (*count) {
            g_byte_array_append(r->bytes, bytes, *count * unit);
            r->value.count += *count;
        }
        r->value.type = *type;
        r->value.bits = *bits;
        r->ready = *count == 0;
    }
    XtFree(bytes);
}

static const char *read_target(Atom selection, Atom target, struct format *value) {
    /* A late incremental callback can arrive after a timeout. A failed snapshot
     * ends this helper before it can take ownership of either selection. */
    struct reply *r = g_new0(struct reply, 1);
    r->bytes = g_byte_array_new();
    r->limit = target == targets ? 4096 * sizeof(Atom) : SNAPSHOT_LIMIT - saved_bytes;
    XtGetSelectionValueIncremental(window, selection, target, received, r, capture_time);
    gint64 deadline = now_ms() + 5000;
    while (!r->ready && !r->error && now_ms() < deadline) dispatch(25);
    if (r->error == conversion_declined) {
        /* A refused conversion is terminal. The helper can continue capturing other targets. */
        g_byte_array_unref(r->bytes);
        g_free(r);
        return conversion_declined;
    }
    if (r->error) return r->error;
    if (!r->ready) return "timed out after 5 seconds";
    *value = r->value;
    value->target = target;
    value->bytes = g_byte_array_free(r->bytes, false);
    g_free(r);
    return NULL;
}

static void init_offer(struct offer *offer) {
    offer->formats = g_array_new(false, false, sizeof(struct format));
    offer->targets = g_array_new(false, false, sizeof(Atom));
    g_array_append_val(offer->targets, targets);
    g_array_append_val(offer->targets, timestamp);
    g_array_append_val(offer->targets, multiple);
}

static bool contains_name(const char *name, const char *const names[]) {
    for (size_t i = 0; names[i]; i++)
        if (!strcmp(name, names[i])) return true;
    return false;
}

static void add_format(struct offer *offer, struct format value) {
    g_array_append_val(offer->targets, value.target);
    g_array_append_val(offer->formats, value);
}

static bool snapshot_failed(enum selection index, const char *target, const char *reason) {
    /* Atom names come from other applications. Keep each journal entry bounded and on one line. */
    char short_name[128];
    g_strlcpy(short_name, target, sizeof(short_name));
    g_autofree char *name = g_strescape(short_name, NULL);
    g_printerr("gigadictator: X11 clipboard snapshot failed: selection=%s target=\"%s\" "
               "owner=0x%lx current_owner=0x%lx saved_bytes=%zu elapsed_ms=%" G_GINT64_FORMAT
               " reason=%s\n",
               index == PRIMARY ? "PRIMARY" : "CLIPBOARD", name, slots[index].original_owner,
               XGetSelectionOwner(display, slots[index].selection), saved_bytes,
               now_ms() - capture_started_ms, reason);
    return false;
}

static bool is_utf8_text(const char *name) {
    return !strcmp(name, "UTF8_STRING") || !g_ascii_strcasecmp(name, "text/plain;charset=utf-8");
}

static const char *save_target(enum selection index, Atom target, const char *name,
                               bool *has_image, bool *has_utf8) {
    struct format value;
    const char *error = read_target(slots[index].selection, target, &value);
    if (error) return error;
    if (value.type == XA_PIXMAP || value.type == XA_DRAWABLE ||
        value.type == XA_BITMAP || value.type == XA_WINDOW || value.type == XA_COLORMAP) {
        g_free(value.bytes);
        return "owner returned a live X11 resource";
    }
    size_t unit = value.bits == 32 ? sizeof(long) : value.bits == 16 ? 2 : 1;
    saved_bytes += value.count * unit;
    add_format(&slots[index].original, value);
    *has_image |= g_str_has_prefix(name, "image/") && value.bits == 8 && value.count > 0;
    if (!*has_utf8 && is_utf8_text(name) && value.bits == 8 &&
        (value.type == target || value.type == utf8_string) && value.count &&
        g_utf8_validate(value.bytes, value.count, NULL))
        *has_utf8 = true;
    return NULL;
}

static bool capture(enum selection index) {
    capture_started_ms = now_ms();
    Atom sel = slots[index].selection;
    Window owner = XGetSelectionOwner(display, sel);
    // GTK entries lose their selection if we take PRIMARY. GNOME Terminal
    // instead reads PRIMARY on Shift+Insert, even for its own selection.
    if (index == PRIMARY) {
        keep_primary = paste->selection == CLIPBOARD_ONLY ||
                       (paste->selection == AUTO && !gnome_terminal && recipient_window(owner));
        if (keep_primary) return true;
    }
    slots[index].original_owner = owner;
    if (owner == None) return true;

    struct format list;
    const char *error = read_target(sel, targets, &list);
    if (error) return snapshot_failed(index, "TARGETS", error);
    g_autofree Atom *atoms = list.bytes;
    if (list.type != XA_ATOM || list.bits != 32 || !list.count || list.count > 4096) {
        char reason[128];
        g_snprintf(reason, sizeof(reason), "invalid format list (type=%lu bits=%d count=%lu)",
                   list.type, list.bits, list.count);
        return snapshot_failed(index, "TARGETS", reason);
    }

    struct offer *offer = &slots[index].original;
    init_offer(offer);
    const char *const protocol[] = {"TARGETS", "TIMESTAMP", "MULTIPLE", "SAVE_TARGETS",
        "DELETE", "INSERT_SELECTION", "INSERT_PROPERTY", "LENGTH", "LIST_LENGTH", NULL};
    const char *const resource[] = {"DRAWABLE", "WINDOW",
        "COLORMAP", "application/vnd.portal.files", "application/vnd.portal.filetransfer", NULL};
    const char *image_handle = NULL;
    bool has_image = false;
    bool has_utf8 = false;
    g_autofree char *declined_utf8 = NULL;
    for (unsigned long i = 0; i < list.count; i++) {
        Atom target = atoms[i];
        char *name = XGetAtomName(display, target);
        if (!name) return snapshot_failed(index, "TARGETS", "could not resolve a target atom");
        if (contains_name(name, resource)) {
            error = "target depends on a live resource";
        } else if (target == XA_PIXMAP || target == XA_BITMAP) {
            /* A server-side handle needs an encoded image to restore. */
            image_handle = target == XA_PIXMAP ? "PIXMAP" : "BITMAP";
        } else if (!contains_name(name, protocol)) {
            error = save_target(index, target, name, &has_image, &has_utf8);
            if (error == conversion_declined && is_utf8_text(name)) {
                /* Some owners advertise several UTF-8 names but only serve one.
                 * Check for a readable equivalent after trying all targets. */
                if (!declined_utf8) declined_utf8 = g_strdup(name);
                error = NULL;
            }
        }
        if (error) snapshot_failed(index, name, error);
        XFree(name);
        if (error) return false;
    }
    if (declined_utf8 && !has_utf8)
        return snapshot_failed(index, declined_utf8, "owner declined conversion and no readable UTF-8 text was saved");
    if (image_handle && !has_image)
        return snapshot_failed(index, image_handle, "no encoded image available");
    if (!offer->formats->len)
        return snapshot_failed(index, "TARGETS", "owner offered no restorable formats");
    if (XGetSelectionOwner(display, sel) != owner)
        return snapshot_failed(index, "TARGETS", "selection owner changed during capture");
    return true;
}

static enum selection slot(Atom atom) {
    return atom == XA_PRIMARY ? PRIMARY : CLIPBOARD;
}

static Boolean lookup(Widget w, Atom *sel, Atom *target, Atom *type, XtPointer *bytes,
                       unsigned long *count, int *bits) {
    (void)w;
    struct offer *offer = slots[slot(*sel)].current;
    if (!offer) return False;
    if (*target == targets) {
        *type = XA_ATOM; *bits = 32;
        *count = offer->targets->len; *bytes = offer->targets->data;
        return True;
    }
    if (*target == timestamp) {
        *type = XA_INTEGER; *bits = 32;
        *count = 1; *bytes = &offer->timestamp;
        return True;
    }
    for (guint i = 0; i < offer->formats->len; i++) {
        struct format *f = &g_array_index(offer->formats, struct format, i);
        if (f->target != *target) continue;
        *type = f->type; *bits = f->bits; *count = f->count; *bytes = f->bytes;
        return True;
    }
    return False;
}

// VTE can destroy its request window without deleting the property, so Xt
// never calls done() in time. For a direct transfer, the server's matching
// write event confirms the entire text was placed on the recipient window.
static XtEventDispatchProc dispatch_property;
static Window direct_window;
static Atom direct_property;
static unsigned long direct_serial;

static Boolean property_event(XEvent *event) {
    XPropertyEvent *p = &event->xproperty;
    if (direct_window && p->window == direct_window && p->atom == direct_property &&
        !p->send_event && p->state == PropertyNewValue && p->serial >= direct_serial) {
        direct_window = None;
        clipboard_transferred();
    }
    return dispatch_property(event);
}

static Boolean convert(Widget w, Atom *sel, Atom *target, Atom *type, XtPointer *bytes,
                       unsigned long *count, int *bits) {
    Boolean found = lookup(w, sel, target, type, bytes, count, bits);
    if (found) {
        int i = slot(*sel);
        active_requests++;
        if (slots[i].current == &slots[i].temporary && *target != targets &&
            *target != timestamp && *target != multiple) {
            text_reads[i]++;
            XSelectionRequestEvent *request = XtGetSelectionRequest(w,*sel,NULL);
            if (clipboard_observing() && request && recipient_requestor(request->requestor)) {
                recipient_read[i] = true;
                // Stay below even the minimum X11 request size (16 KiB)
                // including overhead. INCR and MULTIPLE still require done().
                if (gnome_terminal && request->target == *target && request->property &&
                    *bits == 8 && *count <= 15 * 1024) {
                    direct_window = request->requestor;
                    direct_property = request->property;
                    direct_serial = NextRequest(display);
                }
            }
        }
    }
    return found;
}

static void done(Widget w, Atom *sel, Atom *target) {
    (void)w;
    int i = slot(*sel);
    if (active_requests) active_requests--;
    if (slots[i].current == &slots[i].temporary && *target != targets &&
        *target != timestamp && *target != multiple) {
        /* Xt's atomic completion callback carries no requestor ID. Wait for
         * all concurrent text transfers on this selection before confirming. */
        if (text_reads[i] && !--text_reads[i] && recipient_read[i]) {
            recipient_read[i] = false;
            clipboard_transferred();
        }
    }
}

static bool owned(enum selection i) {
    return XGetSelectionOwner(display, slots[i].selection) == XtWindow(window);
}

static bool claim(enum selection i, struct offer *offer, Window expected, Time time) {
    Atom sel = slots[i].selection;
    bool ok = false;
    /* Compare and replace while the X server serializes ownership changes. */
    XGrabServer(display);
    if (XGetSelectionOwner(display, sel) == expected) {
        if (!offer->formats) {
            XtDisownSelection(window, sel, time);
            ok = XGetSelectionOwner(display, sel) == None;
        } else {
            offer->timestamp = time;
            ok = XtOwnSelection(window, sel, time, convert, NULL, done) && owned(i);
        }
        if (ok) slots[i].current = offer;
    }
    XUngrabServer(display);
    XFlush(display);
    return ok;
}

static enum publication publish(enum selection i, const char *text) {
    if (i == PRIMARY && keep_primary) return SELECTION_UNAVAILABLE;
    struct offer *offer = &slots[i].temporary;
    init_offer(offer);
    const char *names[] = {"UTF8_STRING", "text/plain;charset=utf-8", "text/plain"};
    for (size_t n = 0; n < G_N_ELEMENTS(names); n++) {
        Atom atom = XInternAtom(display, names[n], False);
        add_format(offer, (struct format){atom, atom, strlen(text), 8, (void *)text});
    }
    add_format(offer, (struct format){XInternAtom(display, "TEXT", False), utf8_string,
                                      strlen(text), 8, (void *)text});
    gsize len;
    char *latin = g_convert(text, -1, "ISO-8859-1", "UTF-8", NULL, &len, NULL);
    if (latin) add_format(offer, (struct format){XA_STRING, XA_STRING, len, 8, latin});
    return claim(i, offer, slots[i].original_owner, capture_time) ? PUBLISHED : PUBLISH_ERROR;
}

static bool restore(enum selection i) {
    Time time = server_time();
    return claim(i, &slots[i].original, XtWindow(window), time) || !owned(i);
}

static bool focus(bool acquire) {
    if (acquire && !capture_time) capture_time = server_time();
    return true;
}

const struct clipboard_backend *x11_clipboard(const struct paste_options *options) {
    static const struct clipboard_backend backend = {focus, capture, publish, owned, restore, dispatch, pending};
    XtToolkitInitialize();
    app = XtCreateApplicationContext();
    int argc = 1;
    char *argv[] = {"gigadictator", NULL};
    display = XtOpenDisplay(app, NULL, "gigadictator", "GigaDictator", NULL, 0, &argc, argv);
    if (!display) {
        g_printerr("gigadictator: X11 clipboard snapshot failed: could not open display\n");
        return NULL;
    }
    window = XtVaAppCreateShell("gigadictator", "GigaDictator", applicationShellWidgetClass, display,
                                XtNwidth, 1, XtNheight, 1, XtNmappedWhenManaged, False, NULL);
    XtRealizeWidget(window);
    XWindowAttributes attr;
    XGetWindowAttributes(display, XtWindow(window), &attr);
    XSelectInput(display, XtWindow(window), attr.your_event_mask | PropertyChangeMask);
    XtAppSetSelectionTimeout(app, 5000);
    slots[CLIPBOARD].selection = XInternAtom(display, "CLIPBOARD", False);
    slots[PRIMARY].selection = XA_PRIMARY;
    targets = XInternAtom(display, "TARGETS", False);
    timestamp = XInternAtom(display, "TIMESTAMP", False);
    multiple = XInternAtom(display, "MULTIPLE", False);
    utf8_string = XInternAtom(display, "UTF8_STRING", False);
    paste = options;
    if (paste) identify_recipient();
    if (gnome_terminal)
        dispatch_property = XtSetEventDispatcher(display, PropertyNotify, property_event);
    return &backend;
}


bool x11_copy(const char *text) {
    focus(true);
    for (int i = 0; i < SELECTION_COUNT; ++i) {
        slots[i].original_owner = XGetSelectionOwner(display, slots[i].selection);
        if (publish(i, text) != PUBLISHED) return false;
    }
    return true;
}

bool x11_shortcut(void) {
    int ev, err, major, minor;
    if (!XTestQueryExtension(display, &ev, &err, &major, &minor)) return false;
    KeyCode shift = XKeysymToKeycode(display, XK_Shift_L);
    KeyCode insert = XKeysymToKeycode(display, XK_Insert);
    if (!shift || !insert) return false;

    // A modifier can still be held when the activation key is released.
    char keys[32];
    Window focused;
    int revert;
    XGetInputFocus(display,&focused,&revert);
    if (focused != recipient) return false;
    XQueryKeymap(display, keys);
    for (size_t i=0; i<G_N_ELEMENTS(paste->keys); ++i) {
        KeyCode code = paste->keys[i];
        if (keys[code/8] & (1 << (code%8))) {
            busy = true;
            return false;
        }
    }
    KeySym mods[] = {XK_Shift_L, XK_Shift_R, XK_Control_L, XK_Control_R,
                     XK_Alt_L, XK_Alt_R, XK_Super_L, XK_Super_R};
    KeyCode held[G_N_ELEMENTS(mods)];
    size_t n = 0;
    for (size_t i = 0; i < G_N_ELEMENTS(mods); i++) {
        KeyCode k = XKeysymToKeycode(display, mods[i]);
        if (k && (keys[k/8] & (1 << (k%8)))) held[n++] = k;
    }
    for (size_t i = 0; i < n; ++i) XTestFakeKeyEvent(display, held[i], False, 0);
    XTestFakeKeyEvent(display, shift, True, 0);
    XTestFakeKeyEvent(display, insert, True, 0);
    XTestFakeKeyEvent(display, insert, False, 0);
    XTestFakeKeyEvent(display, shift, False, 0);
    for (size_t i = 0; i < n; ++i) XTestFakeKeyEvent(display, held[i], True, 0);
    XFlush(display);
    return true;
}
