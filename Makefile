-include local.mk
CC ?= cc
CFLAGS ?= -O2 -g
CFLAGS += -std=gnu11 -Wall -Wextra -MMD -MP
PKGS = alsa gio-2.0 x11
CPPFLAGS += -I. -Ivendor/gigaam $(shell pkg-config --cflags $(PKGS))
LDLIBS += $(shell pkg-config --libs $(PKGS)) -lXt -lXtst -lXRes -lm -pthread
MODEL ?= fp16
DATA = $(or $(XDG_DATA_HOME),$(HOME)/.local/share)/gigadictator
WEIGHTS = $(DATA)/gigaam-v4-rnnt$(if $(filter int8,$(MODEL)),-int8).gigaam
CONFIG = $(or $(XDG_CONFIG_HOME),$(HOME)/.config)
LIB = $(patsubst %.c,.build/%.o,$(wildcard vendor/gigaam/*.c))
CLIP = .build/clipboard/clipboard.o .build/clipboard/x11.o
CORE = .build/main.o .build/audio.o $(CLIP)
DAEMON = gigadictator
CHECK = .build/recognition
TSTT = .deps/tstt-25a4f6602c93e3d04a7bf45077aecb45f444cc42
TSTT_LIB = $(TSTT)/build/libtstt.a
ifeq ($(MODEL),parakeet)
DAEMON = gigadictator-parakeet
CHECK = .build/recognition-parakeet
WEIGHTS = $(DATA)/parakeet-tdt-0.6b-v3.q8.tstt
endif
all: $(DAEMON)
gigadictator: $(CORE) .build/speech.o $(LIB)
gigadictator-parakeet: $(CORE) .build/parakeet.o $(TSTT_LIB)
gigadictator gigadictator-parakeet:
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@
.build/parakeet.o: CPPFLAGS += -I$(TSTT)/src
.build/parakeet.o: | $(TSTT_LIB)
$(TSTT_LIB):
	@echo "Missing tstt library. Run 'make parakeet' first." >&2; exit 1
.build/vendor/gigaam/%.o: CFLAGS += -O3 -mavx2 -mf16c -mfma
.build/%.o: %.c
	@mkdir -p $(@D)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@
.build/recognition: .build/tests/recognition.o .build/speech.o $(LIB)
.build/recognition-parakeet: .build/tests/recognition.o .build/parakeet.o $(TSTT_LIB)
.build/audio: .build/tests/audio.o .build/audio.o
.build/clipboard-test: .build/tests/test_clipboard.o $(CLIP)
.build/recognition .build/recognition-parakeet .build/audio .build/clipboard-test:
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@
model:
	sh scripts/model.sh $(MODEL)
parakeet:
	sh scripts/tstt.sh $(TSTT)
	$(MAKE) -C $(TSTT) COHERE_DEF= WHISPER_DEF= build/libtstt.a
	$(MAKE) MODEL=parakeet model all
clean:
	rm -rf .build gigadictator gigadictator-parakeet
.PHONY: all clean model parakeet
-include $(wildcard .build/*.d .build/*/*.d .build/vendor/gigaam/*.d)

.build/fake: $(CORE) .build/tests/fake.o
.build/owner: .build/tests/x11_selection_owner.o
.build/receiver: .build/tests/receiver.o
.build/fake .build/owner .build/receiver:
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@
.build/gap: .build/tests/gap.o
.build/pace: .build/tests/pace.o
.build/offline: .build/tests/offline.o
.build/gap .build/pace .build/offline:
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@

install: $(DAEMON)
	install -Dm755 $(DAEMON) "$(HOME)/.local/bin/gigadictator"
	install -Dm644 gigadictator.service "$(CONFIG)/systemd/user/gigadictator.service"
uninstall:
	rm -f "$(HOME)/.local/bin/gigadictator" "$(CONFIG)/systemd/user/gigadictator.service"
XTEST = ISOLATED_X11=1 xvfb-run -a dbus-run-session --config-file=tests/bus.conf -- bash
DESKTOP = .build/gap .build/owner .build/receiver .build/offline
test: $(DAEMON) .build/audio .build/clipboard-test
	.build/audio
	.build/clipboard-test
	+sh tests/config.sh $(DAEMON)
test-x11: .build/fake $(DESKTOP)
	$(XTEST) tests/desktop.sh .build/fake
test-model: $(CHECK) .build/offline
	sh tests/model.sh "$(WEIGHTS)" $(CHECK)
test-offline: $(DAEMON) $(DESKTOP)
	$(XTEST) tests/desktop.sh $(DAEMON) privacy "$(WEIGHTS)"
bench: test-model $(DAEMON) .build/pace .build/receiver
	$(XTEST) tests/latency.sh "$(WEIGHTS)" $(DAEMON)
acceptance:
	+sh tests/acceptance.sh
.PHONY: install uninstall test test-x11 test-model test-offline bench acceptance

red-proof: .build/clipboard-test
	sh tests/red.sh
.PHONY: red-proof

test-service: $(DAEMON) .build/offline .build/receiver
	ISOLATED_X11=1 xvfb-run -a bash tests/service.sh "$(WEIGHTS)" $(DAEMON)
.PHONY: test-service
