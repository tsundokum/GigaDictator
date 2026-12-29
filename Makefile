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
ASR = .build/speech.o .build/decoder_gigaam.o $(LIB)
WHISPER_SRC = .deps/whisper.cpp-1.9.6
WHISPER_LIBS = $(addprefix .deps/whisper-cpu/lib/lib,whisper.a ggml.a ggml-cpu.a ggml-base.a)
WHISPER_ASR = .build/speech.o .build/decoder_whisper.o $(WHISPER_LIBS)
ifeq ($(MODEL),whisper)
DAEMON = gigadictator-whisper
CHECK = .build/recognition-whisper
ENGINE = Whisper
WEIGHTS = $(DATA)/ggml-small-q5_1.bin
RED_ARGS = "$(WEIGHTS)" $(WHISPER_SRC) $(WHISPER_LIBS)
else
DAEMON = gigadictator
CHECK = .build/recognition
ENGINE = GigaAM-v4
endif
all: $(DAEMON)
gigadictator: $(CORE) $(ASR)
gigadictator-whisper: $(CORE) $(WHISPER_ASR)
.build/recognition-whisper: .build/tests/recognition.o $(WHISPER_ASR)
.build/decoder_whisper.o: CPPFLAGS += -I$(WHISPER_SRC)/include -I$(WHISPER_SRC)/ggml/include
.build/decoder_whisper.o: | $(WHISPER_LIBS)
$(WHISPER_LIBS):
	@echo "Missing whisper.cpp libraries. Run 'make whisper' first." >&2; exit 1
gigadictator-whisper .build/recognition-whisper: LDLIBS += -lstdc++
gigadictator gigadictator-whisper .build/recognition-whisper:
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
whisper:
	sh scripts/whisper.sh
	$(MAKE) MODEL=whisper model all
clean:
	rm -rf .build gigadictator gigadictator-whisper
.PHONY: all clean model whisper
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
	sh tests/model.sh "$(WEIGHTS)" $(ENGINE) $(CHECK)
test-offline: $(DAEMON) $(DESKTOP)
	$(XTEST) tests/desktop.sh $(DAEMON) privacy "$(WEIGHTS)" $(ENGINE)
bench: test-model $(DAEMON) .build/pace .build/receiver
	$(XTEST) tests/latency.sh "$(WEIGHTS)" $(DAEMON)
acceptance:
	+sh tests/acceptance.sh
.PHONY: install uninstall test test-x11 test-model test-offline bench acceptance

red-proof: .build/clipboard-test $(if $(RED_ARGS),$(CHECK) .build/offline)
	sh tests/red.sh $(RED_ARGS)
.PHONY: red-proof

test-service: $(DAEMON) .build/offline .build/receiver
	ISOLATED_X11=1 xvfb-run -a bash tests/service.sh "$(WEIGHTS)" $(DAEMON)
.PHONY: test-service
