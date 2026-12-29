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
ASR = .build/speech.o $(LIB)
all: gigadictator
gigadictator: $(CORE) $(ASR)
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@
.build/vendor/gigaam/%.o: CFLAGS += -O3 -mavx2 -mf16c -mfma
.build/%.o: %.c
	@mkdir -p $(@D)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@
.build/recognition: .build/tests/recognition.o $(ASR)
.build/audio: .build/tests/audio.o .build/audio.o
.build/clipboard-test: .build/tests/test_clipboard.o $(CLIP)
.build/recognition .build/audio .build/clipboard-test:
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@
model:
	sh scripts/model.sh $(MODEL)
clean:
	rm -rf .build gigadictator
.PHONY: all clean model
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

install: gigadictator
	install -Dm755 gigadictator "$(HOME)/.local/bin/gigadictator"
	install -Dm644 gigadictator.service "$(CONFIG)/systemd/user/gigadictator.service"
uninstall:
	rm -f "$(HOME)/.local/bin/gigadictator" "$(CONFIG)/systemd/user/gigadictator.service"
XTEST = ISOLATED_X11=1 xvfb-run -a dbus-run-session --config-file=tests/bus.conf -- bash
DESKTOP = .build/gap .build/owner .build/receiver .build/offline
test: gigadictator .build/audio .build/clipboard-test
	.build/audio
	.build/clipboard-test
	+sh tests/config.sh
test-x11: .build/fake $(DESKTOP)
	$(XTEST) tests/desktop.sh .build/fake
test-model: .build/recognition .build/offline
	sh tests/model.sh "$(WEIGHTS)"
test-offline: gigadictator $(DESKTOP)
	$(XTEST) tests/desktop.sh gigadictator privacy "$(WEIGHTS)"
bench: test-model gigadictator .build/pace .build/receiver
	$(XTEST) tests/latency.sh "$(WEIGHTS)"
acceptance:
	+sh tests/acceptance.sh
.PHONY: install uninstall test test-x11 test-model test-offline bench acceptance

red-proof: .build/clipboard-test
	sh tests/red.sh
.PHONY: red-proof

test-service: gigadictator .build/offline .build/receiver
	ISOLATED_X11=1 xvfb-run -a bash tests/service.sh "$(WEIGHTS)"
.PHONY: test-service
