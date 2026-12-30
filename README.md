# GigaDictator

GigaDictator is an open-source voice dictation app for Linux X11 desktops.
Hold a shortcut, speak Russian or English, then release to copy the text or
paste it into the focused application.

The app is written in C and runs [GigaAM-v4 RNN-T](https://huggingface.co/ai-sage/GigaAM-v4)
by default or [Parakeet v3](#parakeet-v3-on-cpu) on your CPU.
After a one-time model download, dictation works
offline. Audio stays on your machine. The application code is [MIT-licensed](LICENSE).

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

### Parakeet v3 on CPU

`make -j parakeet` downloads and verifies the pinned tstt source and the
INT8 weights. It builds the C library and `./gigadictator-parakeet`.
Run that executable for foreground use. Both builds share the config and
hotkeys. Leave `model_path` unset to use each build's default weights.

To switch an existing user service after building Parakeet, run

```sh
make MODEL=parakeet install
systemctl --user restart gigadictator.service
```

The startup log should show `Parakeet v3 INT8 CPU ready`. For later offline
builds use `make MODEL=parakeet`. To switch back with GigaAM weights already
cached, run `make install` and restart the same service.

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
| `model_path` | GigaAM FP16 or Parakeet v3 INT8 | Absolute path to verified weights for the installed build |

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
| `make model MODEL=parakeet` | `parakeet-tdt-0.6b-v3.q8.tstt` | 646 MB |

Downloading GigaAM INT8 leaves the default unchanged. Set `model_path` to the full
path of the INT8 file to select it. For offline setup, transfer the verified
file to the target machine. Both the downloader and the daemon check SHA-256.
Missing or damaged files cause a startup error. Repeat the appropriate
download command to repair them.

GigaAM FP16 was faster on the development i5-12600K. GigaAM INT8 saves disk and working
memory. Accuracy can differ even on short phrases. For example, an earlier
synthetic Russian sample at 145 words/minute caused an INT8 word substitution.
Try both on representative speech and benchmark on your CPU.

## Recording and recovery

ALSA delivers 16 kHz mono PCM. The worker checks for at least 150 ms of
audio and 60 ms of sustained signal relative to background. This filter can
reject quiet voices or admit steady noise. The recognizer measures signal
power in 20 ms frames and adjusts the pause threshold for low background
noise. A pause ends a segment after two seconds with GigaAM or half a
second with Parakeet. Parakeet decodes each segment at a pause or on
release, so long uninterrupted speech can take longer to finish.
Both builds hold the text until release. A long
utterance is delivered once. Recording stops at the configured limit. Release
the key to finish. Up to eight jobs can be outstanding including capture.
An additional press is refused before the microphone opens.

Queued pastes wait until the recording shortcut is released. Paste takes a
snapshot of the selections it will change, including restorable rich formats.
It waits up to two seconds for the focused X11 client to read the text,
allows another 250 ms for additional formats and restores only selections
still owned by GigaDictator. A newer user copy wins. XRes identifies
requests from other windows on the focused X connection. With XRes 1.2
or later, a separate connection can also confirm delivery when the server
reports the same local process ID for both windows. Alacritty reads PRIMARY
this way. Without XRes only the exact focused window confirms a transfer.
Background reads from other processes cannot confirm delivery. For short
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
`.gigaam` and `.tstt` files from the data directory.

## Credits and license

Based on [Dictator](https://github.com/tsundokum/dictator/tree/f69375baf3814a6227ae621377a2b8bfbfd635c6).
Application code is available under [MIT](LICENSE). The vendored
[GigaAM-v4-c](https://huggingface.co/eschmidbauer/GigaAM-v4-c) runtime and
separately downloaded weights have their own [notices](vendor/gigaam/NOTICE)
and [model license](vendor/gigaam/LICENSE.model).

The Parakeet build uses SPE Labs' [tstt](https://github.com/spelabs-ai/tstt)
under the [MIT license](https://github.com/spelabs-ai/tstt/blob/25a4f6602c93e3d04a7bf45077aecb45f444cc42/LICENSE).
The [INT8 conversion by jiangzhuo9357](https://huggingface.co/jiangzhuo9357/parakeet-tdt-0.6b-v3-tstt-q8)
of [NVIDIA Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)
is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
