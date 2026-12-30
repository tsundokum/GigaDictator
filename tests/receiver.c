// A separate focused X client. Only a real Shift+Insert causes a read.
#include <X11/Xlib.h>
#include <X11/Xatom.h>
#include <X11/keysym.h>
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
int main(int argc, char **argv) {
    assert(argc == 1 || (argc == 2 && !strcmp(argv[1],"--separate")));
    Display *d = XOpenDisplay(NULL);
    assert(d);
    Window w = XCreateSimpleWindow(d, DefaultRootWindow(d), 0,0,100,100,0,0,0);
    // Alacritty opens the selection request window on its own connection.
    Display *reader = argc == 2 ? XOpenDisplay(NULL) : d;
    assert(reader);
    Window requestor = reader == d ? w :
        XCreateSimpleWindow(reader, DefaultRootWindow(reader), 0,0,1,1,0,0,0);
    Atom utf8 = XInternAtom(d, "UTF8_STRING", False);
    XSelectInput(d, w, KeyPressMask);
    XMapWindow(d, w);
    XSetInputFocus(d, w, RevertToParent, CurrentTime);
    XSync(d, False);
    puts("ready");
    fflush(stdout);
    for (;;) {
        XEvent e;
        XNextEvent(d,&e);
        if (e.type == KeyPress && XLookupKeysym(&e.xkey,0) == XK_Insert &&
            (e.xkey.state & ShiftMask)) {
            XConvertSelection(reader,XA_PRIMARY,utf8,utf8,requestor,CurrentTime);
            if (reader != d) {
                do XNextEvent(reader,&e); while (e.type != SelectionNotify);
            }
        }
        if (e.type != SelectionNotify) continue;
        Atom type;
        int format;
        unsigned long size, after;
        unsigned char *bytes = NULL;
        assert(e.xselection.property == utf8);
        assert(XGetWindowProperty(reader,requestor,utf8,0,65536,True,utf8,&type,&format,&size,
                                  &after,&bytes) == Success);
        assert(type == utf8 && format == 8 && !after);
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC,&ts);
        printf("%ld %s\n",ts.tv_sec*1000000L+ts.tv_nsec/1000,bytes);
        fflush(stdout);
        XFree(bytes);
    }
}
