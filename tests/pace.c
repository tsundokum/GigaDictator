#include <X11/Xlib.h>
#include <X11/keysym.h>
#include <X11/extensions/XTest.h>
#include <assert.h>
#include <fcntl.h>
#include <stdio.h>
#include <time.h>
#include <unistd.h>

static long micros(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC,&ts);
    return ts.tv_sec*1000000L + ts.tv_nsec/1000;
}

int main(int argc, char **argv) {
    assert(argc == 2);
    char data[64000] = {0};
    assert(fread(data,1,sizeof data,stdin) > 0);
    Display *d = XOpenDisplay(NULL);
    assert(d);
    KeyCode shift = XKeysymToKeycode(d,XK_Shift_L), key = XKeysymToKeycode(d,XK_F1);
    XTestFakeKeyEvent(d,shift,True,0);
    XTestFakeKeyEvent(d,key,True,0);
    XFlush(d);
    int fd = open(argv[1],O_WRONLY);
    assert(fd >= 0);
    long start = micros();
    for (int i=0; i<300; ++i) {
        long remaining = start + (i+1)*20000L - micros();
        if (remaining > 0) usleep(remaining);
        assert(write(fd,data+(i%100)*640,640) == 640);
    }
    long release = micros();
    XTestFakeKeyEvent(d,key,False,0);
    XTestFakeKeyEvent(d,shift,False,0);
    XSync(d,False);
    close(fd);
    XCloseDisplay(d);
    printf("%ld\n",release);
}
