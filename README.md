# GigaDictator

GigaDictator is an open-source voice dictation app for Linux X11 desktops.
Hold a shortcut, speak Russian or English, then release to copy the text or
paste it into the focused application.

GigaDictator is written in C and runs on your CPU. Choose the default
[GigaAM-v4 RNN-T](https://huggingface.co/ai-sage/GigaAM-v4) build or
[Whisper Small](#whisper-on-cpu). After setup, dictation works offline.
Audio stays on your machine. The application code is [MIT-licensed](LICENSE).

| Hold | On release |
|---|---|
| F1 | Copy to CLIPBOARD and PRIMARY |
| Shift+F1 | Paste into the focused application with Shift+Insert, then restore the previous selections |

Each dictation ends with one space so you can continue without touching
the space bar. Both shortcuts preserve the spoken language.

## Quick start

You need Linux x86-64 with AVX2, FMA and F16C, an X11 session, an ALSA
default microphone and the XTEST extension for paste. No GPU, Python
environment, API key or separate inference server is required.

### Build and run on Ubuntu 24.04

Install the build tools, clone the repository and download the default
FP16 model (489 MB). If you already have a checkout, run the last three
commands from its root.

```sh
sudo apt install git build-essential pkg-config libasound2-dev libx11-dev libxt-dev libxtst-dev libxres-dev libglib2.0-dev curl
git clone https://github.com/tsundokum/GigaDictator.git
cd GigaDictator
make -j
make model
./gigadictator
```

Wait for `ready (X11)`, then focus a text editor. Hold **Shift+F1**, say
“Hello world” and release F1. The text should appear at the cursor. For
clipboard-only dictation, hold **F1** instead and paste manually. You can
release Shift before F1.

Press **Ctrl+C** in the launching terminal to stop GigaDictator. On later
runs, start it with `./gigadictator` from the repository. If another program
already owns a shortcut, stop it or [choose different keys](#settings).

### Whisper on CPU

With the Ubuntu build dependencies above and CMake, run these commands
from the repository root. You can skip the GigaAM model download.

```sh
sudo apt install cmake
make whisper
./gigadictator-whisper
```

`make whisper` verifies the source archive for
[whisper.cpp v1.9.6](https://github.com/ggml-org/whisper.cpp/releases/tag/v1.9.6),
builds the CPU libraries locally and downloads the multilingual
[Small Q5_1 weights](https://huggingface.co/ggerganov/whisper.cpp/blob/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-small-q5_1.bin).
The C11 adapter calls the library's C API in process. The library itself
uses C and C++. The build and runtime need neither Python nor CUDA.
Rebuild the app offline with `make MODEL=whisper`.

Both executables use the same config and shortcuts. Run only one at a
time. If GigaDictator is running as a service, use
`systemctl --user stop gigadictator.service` before trying Whisper.
Wait for `Whisper CPU ready` and `ready (X11)`. Exit with Ctrl+C.
Start the previous service again with `systemctl --user start gigadictator.service`.
To install Whisper as the service executable, use `make MODEL=whisper install`
in the startup instructions below. Plain `make install` selects GigaAM.

Each speech segment is transcribed in Russian or English. Whisper compares
the two language probabilities using up to the first second of the segment.
Very short phrases or a language change mid-sentence can confuse detection.
The model stays in memory between recordings. A short pause lets the worker
start decoding while you still hold the key. If speech resumes, it discards
the provisional result and decodes the complete segment. Releasing the key
immediately after speaking can take longer than releasing after a pause.

### Optional startup at login

Stop the foreground instance first. From the repository root, install
GigaDictator for your user and enable its systemd service.

```sh
make install
systemctl --user daemon-reload
systemctl --user enable --now gigadictator.service
systemctl --user status gigadictator.service
```

Installation copies the binary to `~/.local/bin/gigadictator` and the unit
to `~/.config/systemd/user/gigadictator.service` (or under
`$XDG_CONFIG_HOME/systemd/user`). Existing settings are preserved.
To stop the service for this session, run `systemctl --user stop gigadictator.service`.

## Settings

Defaults are built in. For overrides, copy [config.example](config.example)
to `~/.config/gigadictator/config` (or `$XDG_CONFIG_HOME/gigadictator/config`).
Use one `key = value` per line. Blank lines and lines starting with # are ignored.
Restart the foreground process after editing, or run
`systemctl --user restart gigadictator.service` if you use the service.

| Setting | Default | Values |
|---|---|---|
| `speech2text_key` | `F1` | X11 keysym with optional modifiers |
| `speech2text_paste_key` | `shift+F1` | X11 keysym with optional modifiers |
| `paste_selection` | `auto` | `auto`, `clipboard` or `both` |
| `notify` | `true` | `true` or `false` for desktop notifications |
| `max_duration` | `300` | 10–300 seconds |
| `threads` | `6` | 1–64 CPU threads including the caller |
| `model_path` | GigaAM FP16 or Whisper Small Q5_1, depending on executable | Absolute path to the selected engine's verified weights |

Use `xev` to find the keysym on your keyboard. Combine it with `shift+`,
`ctrl+`, `alt+` or `super+`. The key name is case sensitive.
For existing Dictator users, copy only the two shortcut settings, notification
preference and duration if needed. Cloud settings are unsupported.

In `auto` mode, paste normally leaves PRIMARY alone when the focused X11
client owns it. This lets GTK replace selected text. GNOME Terminal
(`WM_CLASS` of `Gnome-terminal`) reads PRIMARY on Shift+Insert even when
it owns the selection. GigaDictator temporarily offers the phrase on both
selections in that terminal and whenever another client owns PRIMARY.
Restoring the selection data does not restore the visual highlight.

Choose `clipboard` to always leave PRIMARY alone. Choose `both` for other
terminals that read their own selection on Shift+Insert. This can clear
a text selection in an editor. F1 always copies to both selections.

### Models

The default data directory is `~/.local/share/gigadictator`, or
`$XDG_DATA_HOME/gigadictator`. Both GigaAM variants use the same streaming engine,
640 ms of context and the formatted output head.

| Command | File | Size |
|---|---|---|
| `make model` | `gigaam-v4-rnnt.gigaam` | 489 MB |
| `make model MODEL=int8` | `gigaam-v4-rnnt-int8.gigaam` | 287 MB |
| `make model MODEL=whisper` | `ggml-small-q5_1.bin` | 190 MB |

Leave `model_path` unset to switch between the executables without editing
the config. An explicit path must match the executable.
Downloading INT8 leaves the default unchanged. Set `model_path` to the full
path of the INT8 file to select it. For offline setup, transfer the verified
file to the target machine. Both the downloader and the daemon check SHA-256.
Missing or damaged files cause a startup error. Repeat the appropriate
download command to repair them.

FP16 was faster on the development i5-12600K. INT8 saves disk and working
memory. Accuracy can differ even on short phrases. For example, an earlier
synthetic Russian sample at 145 words/minute caused an INT8 word substitution.
Try both on representative speech and benchmark on your CPU.

## Recording and recovery

ALSA delivers 16 kHz mono PCM. The worker checks for at least 150 ms of
audio and 60 ms of sustained signal relative to background. This filter can
reject quiet voices or admit steady noise. The recognizer measures signal
power in 20 ms frames and adjusts the pause threshold for low background
noise. Half a second of quiet frames ends a segment. Its text is held until release. A long
utterance is delivered once. Recording stops at the configured limit. Release
the key to finish. Up to eight jobs can be outstanding including capture.
An additional press is refused before the microphone opens.

Queued pastes wait until the recording shortcut is released. Paste takes a
snapshot of the selections it will change, including restorable rich formats.
It waits up to two seconds for the focused X11 client to read the text,
allows another 250 ms for additional formats and restores only selections
still owned by GigaDictator. A newer user copy wins. XRes identifies
requests from other windows on the focused X connection. Without the XRes
server extension only the exact focused window confirms a transfer.
Background reads from other clients cannot confirm delivery. For short
GNOME Terminal requests (up to 15 KiB), the X server's confirmation that
it wrote the text to the requesting window is enough. The terminal may
destroy that window without deleting the property first. Larger transfers
still wait for normal Xt completion. X11 cannot prove an editor inserted
the text.
Successful paste is silent. A snapshot over 128 MiB or a live resource such
as a portal token prevents automatic paste.

If delivery fails, check the editor first to avoid a duplicate. Recover the
most recent failed result by explicitly replacing the clipboard with it.

```sh
systemctl --user kill --kill-whom=main --signal=SIGUSR1 gigadictator.service
journalctl --user -u gigadictator.service -n 30
```

For a foreground instance, send SIGUSR1 to the daemon PID. Recovery is
available until successful recovery, another failed delivery or shutdown.
Pending audio is discarded at exit. GigaDictator keeps speech data in memory
and omits transcripts from logs. As with other X11 clipboard tools, other
clients, clipboard managers and the receiving application may read or retain
text. Keep focus on the intended destination until paste completes.

An X11 helper keeps serving copied or restored data after Ctrl+C until the
selections change hands or the X session ends. The supplied user service
places the helper in a separate systemd scope to survive service restarts.
If systemd refuses to create the scope, the helper logs a warning and the
selections may disappear on restart.

If the service cannot open the display, confirm you are using X11 and that
the user service manager has the session's DISPLAY and XAUTHORITY. If the
microphone is unavailable, check the default capture source with `arecord`.
For diagnostics and contribution guidelines see [TESTING.md](TESTING.md).

## Uninstall

```sh
systemctl --user disable --now gigadictator.service
make uninstall
systemctl --user daemon-reload
```

The config and weights are retained. To reclaim space, remove the downloaded
`.gigaam` files and `ggml-small-q5_1.bin` from the data directory.

## Credits and license

Based on [Dictator](https://github.com/tsundokum/dictator/tree/f69375baf3814a6227ae621377a2b8bfbfd635c6).
Application code is available under [MIT](LICENSE). The vendored
[GigaAM-v4-c](https://huggingface.co/eschmidbauer/GigaAM-v4-c) runtime and
separately downloaded weights have their own [notices](vendor/gigaam/NOTICE)
and [model license](vendor/gigaam/LICENSE.model).
The optional Whisper build uses [whisper.cpp](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/LICENSE)
and [OpenAI Whisper weights](https://github.com/openai/whisper/blob/main/LICENSE),
both under the MIT license.
