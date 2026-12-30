# Accepting GigaDictator

The specification below is the contract. Agree on the observable outcome with
the maintainer before implementing a change. Describe the starting state,
action, affected applications, deadline, and what must stay unchanged. Give
each rule and scenario a stable ID. One scenario can protect several rules.

## Acceptance examples

| Scenario | Rules | Given | When | Then | Check |
|---|---|---|---|---|---|
| S01 | CFG-01 COPY-01 | No configuration, another X client owns the selections | Dictate with F1 | An independent reader gets the complete text from CLIPBOARD and PRIMARY only after release | test-x11 test-offline |
| S02 | PASTE-01 PASTE-02 | An editor already has focus, CLIPBOARD holds binary data and PRIMARY holds different text | Dictate with Shift+F1 | The editor receives the phrase once and both original selections are restored byte for byte | test-x11 test-offline |
| S03 | CFG-02 CFG-03 | A private config maps two extra keys | Reinstall, then dictate with those keys | The file survives, copy and paste use the chosen keys | test test-x11 |
| S04 | REC-01 | The clipboard holds a known string | Tap for under 150 ms, record silence, or make a single click | No phrase is submitted and the original string remains after cancellation. Quiet sustained speech passes | test test-x11 |
| S05 | REC-02 ASR-02 | One model is ready | Dictate across 30 seconds, then dictate again | One complete result per utterance, no repeated boundary or stale prefix, one model load | test-model |
| S06 | ASR-01 | The model is cached | Speak Russian and English without selecting a language | Formatted words match the independent fixture transcripts | test-model |
| S07 | PASTE-03 | A paste is pending | Another client takes CLIPBOARD during transfer | Its newer copy survives, PRIMARY is restored | test red-proof |
| S08 | QUEUE-01 | Delivery is blocked | Release eight recordings and try a ninth | The ninth is refused before capture. Original actions occur once each in FIFO order | test-x11 |
| S09 | PRIV-01 | Internet access is blocked | Dictate a distinctive phrase | Text reaches the target. No audio or text in logs, new files or IP traffic | test-offline |
| S10 | PERF-01 | Warm CPU, no backlog, ordinary small selections | Release after six seconds of speech | On i5-12600K median below 150 ms and p95 below 250 ms until receipt | bench |
| S11 | PASTE-02 | An owner offers a non-restorable resource | Attempt paste then explicitly recover | No destructive paste, failure reported, SIGUSR1 copies the retained result | test-x11 test-offline |
| S12 | CFG-02 ASR-01 | Key already grabbed or model missing or damaged | Start the daemon | Clear diagnostic and failure before recording | test-x11 test-model |
| S13 | PASTE-01 PASTE-02 | The editor is busy and a background client reads the clipboard | The editor asks for PRIMARY after 500 ms | It receives the dictation and both original selections return. Background reads alone leave SIGUSR1 recovery available | test-x11 test-offline |
| S14 | REC-02 ASR-02 | Two phrases separated by 3 s of silence or low noise | Release F1 | A single copy contains both phrases in order | test-model test-offline |
| S15 | QUEUE-01 PASTE-01 | The first result becomes ready during the second hotkey hold | Release the second key | Both pastes reach the focused window exactly once in order | test-x11 |
| S16 | PASTE-01 PASTE-02 | A GTK entry owns a selected word | Dictate a replacement | The field contains only the replacement. A separate PRIMARY reader also works | test-x11 |
| S17 | PASTE-02 | A foreground daemon has restored two different selections | Interrupt its entire terminal group | Both selections remain readable until replaced and the owner then exits | test-x11 test-offline |
| S18 | TEXT-01 | The cursor stays in the same field | Dictate twice without typing a separator | There is exactly one space between the phrases and one trailing ASCII space. Copy and SIGUSR1 recovery include the same trailing space | test-x11 test-offline |
| S19 | PASTE-01 PASTE-02 TEXT-01 | GNOME Terminal owns PRIMARY with ORIGINAL selected | Dictate with Shift+F1 in the same auto mode as S16 | The program in the terminal reads only the dictated text with one trailing space. Both previous selections are readable afterwards | test-x11 |
| S20 | PASTE-01 QUEUE-01 TEXT-01 | GNOME Terminal has no selection | Dictate again as soon as the first phrase arrives | Both phrases arrive once in order within one second of the second release. Both deliveries are confirmed and SIGUSR1 finds no pending result | test-x11 |
| S21 | CFG-03 INSTALL-01 | A user has a private GigaDictator config | Install twice, then uninstall | The gigadictator.service unit launches the installed gigadictator binary. Uninstall removes both files and preserves the config | test |
| S27 | ASR-05 ASR-01 PRIV-01 INSTALL-01 | Parakeet v3 INT8 and GigaAM are cached | Install the Parakeet build and dictate offline without a model override | Only the verified Parakeet model loads, once. Russian and English fixtures match S06. Shift+F1 delivers “Сегодня хорошая погода.” and a space to the focused reader. The config and previous selections survive | test test-model test-offline |
| S28 | ASR-05 REC-02 TEXT-01 | The Parakeet microphone fixture repeats a Russian sentence three times with a short pause after each | Release Shift+F1 after six seconds | All three sentences arrive in order with one space after each, including the last | test-model bench |
| S29 | PASTE-01 PASTE-02 TEXT-01 | A focused terminal reads PRIMARY on a second X11 connection in the same local process, as Alacritty does | Dictate with Shift+F1 | The terminal receives the phrase once with its trailing space. Delivery is confirmed within two seconds, both selections return and SIGUSR1 finds no pending result. A different process reading alone still fails confirmation in S13 | test-x11 test-offline |

## Working agreement

1. Add the scenario and its check first. Expected answers come from the user
   example or an independently transcribed fixture. Observe the receiving
   program. A success message alone cannot prove paste.
2. Run the check before the change. Inspect the failure. Missing infrastructure,
   a compiler error or an absent test leaves the result unknown.
3. Implement the smallest change and rerun. For critical rules introduce a
   plausible fault in a disposable build, observe the exact failed assertion,
   restore and rerun. Keep the evidence with the change.
4. Compare expected and executed checks. Block release on failed, missing,
   skipped or unrun required checks. The maintainer resolves disputed
   expectations and documents any accepted gaps. Update rules and examples
   together. Reproduce regressions as failing examples before fixing them.
5. Record commit, local changes, machine, model checksum, inputs, commands,
   observed results, failures and omissions. Never attach private dictation.

## Run locally

Use Linux x86-64 with AVX2, F16C and FMA. On Ubuntu 24.04 prepare a clean checkout with

```sh
sudo apt install build-essential pkg-config libasound2-dev libglib2.0-dev libx11-dev libxt-dev libxtst-dev libxres-dev curl xvfb xauth xdotool xclip dbus-daemon libglib2.0-bin strace zenity gnome-terminal procps util-linux
make -j
make model
make acceptance
```

For Parakeet run `make -j parakeet` once, then `make MODEL=parakeet acceptance`.
The Parakeet run includes S27 and S28 (ASR-05) alongside all common
scenarios. Other builds run the common scenarios only. Only explicit setup
downloads need Internet access. The build and tests use
C, shell and system tools. The desktop tests start a private Xvfb display and
D-Bus session. Keep the Xvfb wrapper in place to avoid sending keys to a live
desktop. No microphone or systemd activation is needed.

| Command | Observations |
|---|---|
| `make test` | Signal thresholds, clipboard races, refusals, transfer timeout, isolated install and uninstall |
| `make test-x11` | Test recognizer with a controllable gate, XTest receiver, GTK entry, GNOME Terminal, concurrent clipboard reads, private ALSA file source, saturation and terminal interrupt |
| `make test-model` | Real CPU inference, exact synthetic phrases, one load, 31 s leading silence, a 29 s pause and 3 s quiet or noisy gaps between phrases, missing and damaged files |
| `make test-offline` | Production executable, blocked IPv4/IPv6 sockets, file-open trace, logs and receipt of real recognized text |
| `make red-proof` | Disposable clipboard fault must fail the restoration count assertion. The unmodified build must pass |
| `make bench` | Startup, fixture throughput and correctness, idle CPU, RSS and release-to-receipt times |
| `make acceptance` | All six checks. Allow about three minutes. No network downloads or installation in the real home directory |

For S14, run `make test-model test-offline` with each model. The two inputs
use the same Russian fixture twice with 48,000 intervening samples, either
all zero or deterministic noise from −32 to +32. Check the complete text in
both the recognition API and CLIPBOARD. Keep S04's quiet speech check.

S27 checks the first offline launch without a model override and later
launches with an explicit path. The pinned model's SHA-256 is
`256c88e09d236303e0c757c0bd62872e0d9d977bac828cae49b0ae3ff9ea9a99`.
For S28 check the entire six-second transcript in both `test-model` and
the focused reader in `bench`. To challenge this check, change the pause
threshold in a disposable copy of `parakeet.c` from half a second to two
seconds. This merges all three sentences into one decoding window.
The test must reject the changed words, then pass on the intact build.

On 2026-12-30, Linux x86-64, i5-12600K, six threads, `0949ac8` plus
the Parakeet changes, the original recognizer rejected the verified
Parakeet file with `Unexpected model checksum`. The disposable S28 build
returned “поглода” three times. The restored build passed `make MODEL=parakeet
test-model`, all six targets in `make MODEL=parakeet acceptance` and the
isolated `make MODEL=parakeet test-service`. With three padded sentences
the median was 6.20 ms and p95 was 17.09 ms over 20 deliveries. For a
separate immediate-release diagnostic, feed the first 70 periods of
`ru.pcm` through the benchmark FIFO. The focused reader received the
exact short sentence in five trials with a 43.2 ms median. These runs
used synthetic audio and Xvfb. Live microphone accuracy remains untested.

S19 and S20 use Ubuntu's `/usr/libexec/gnome-terminal-server` and
`gnome-terminal.real` on a private D-Bus session with service activation
disabled. The terminal runs `cat` in raw mode and the test compares the
bytes it receives, including the final space. S19 double-clicks the first
word and verifies that PRIMARY contains `ORIGINAL`. If the window theme
changes the text position, check that precondition before diagnosing a
paste failure. S20 checks two quick pastes without a selection. Keep S13
and S16 in the same run to check unrelated readers and GTK replacement.

S29 uses `.build/receiver --separate` on Xvfb with XRes 1.2. The focused
window gets Shift+Insert, then a hidden window on a second connection
requests PRIMARY. Check the received bytes before checking the daemon log.
In a disposable build, restrict `convert` to `recipient_window` again.
S29 must fail with `text received but paste unconfirmed`. In a second
build, accept any positive requestor PID. S13 then restores too early and
the delayed reader gets `separate` instead of the dictated phrase.

On 2026-12-30, Linux x86-64, i5-12600K, six threads, `0949ac8` with the
local Parakeet and S29 changes, both faults produced these failures.
The intact build passed all six targets in `make acceptance`, a separate
`make test-x11 test-service` and `make test-model test-offline` for both
`MODEL=int8` and `MODEL=parakeet`.
With GigaAM-v4 FP16 (SHA-256
`a5376cd78124f01cb578939db07444cc4d912219dbce3e4b73e466678816e18c`),
Alacritty 0.17.0 running raw `cat` on Xvfb received two exact pastes of
the ALSA `ru.pcm` fixture before and after the fix. Only the fixed build
confirmed both. Repeating with `ORIGINAL` selected also restored both
selections. The live SSH session and microphone were outside this test.

For an additional S17 check, run `make test-service` from a session with
a running systemd user manager, session bus and access to the user journal.
This optional test uses the real user manager to restart a temporary unit
on Xvfb with fixture audio. It reads both original selections before and
after restart and removes the temporary unit. It leaves installed services
alone. A missing user manager leaves service restart behavior unverified.

To check quantized weights, run `make model MODEL=int8` once and pass
`MODEL=int8` to the test target. Use `make clean` when changing compiler flags.
The full run writes `.build/acceptance.txt` with the scenario map, environment
and verdict per target. Read `.build/<target>.log` for output. PASS means
the target exited successfully. FAILED commands are reported as FAIL.
MISSING means the target or mapping is absent. SKIPPED is triggered by an
explicit `SKIP ` line. UNRUN indicates an unfinished run. Every non-pass
blocks acceptance. Treat incomplete input data as missing evidence.
A green command does not establish that its assertions still cover its rules.
Review both the scenario and its observation when editing checks.

### Challenge a passing result

Run `make red-proof`. The temporary implementation still reports success but
omits both restores. The required error is `restores == 2` with actual zero.
The script removes its temporary files and tests the unmodified implementation.
For a new rule, record an equally specific fault and observation. For example,
replace text delivery with a success log and verify that the independent
receiver check fails. In a disposable checkout remove the red-proof target
to verify that acceptance reports MISSING and returns a failure.

### Performance and limits

The X11 benchmark injects three copies of a short Russian phrase, padded to
two seconds each. A FIFO feeds ALSA in 20 ms periods at real time. The start
is the monotonic timestamp immediately before the XTest key release. The end
is the same clock in a separate focused client after reading PRIMARY following
Shift+Insert. Wait for restoration before the next attempt. Report median and
nearest-rank p95 of 20 completed samples. The 250 ms grace period for extra
paste requests happens after delivery. For a quick diagnostic use
`RUNS=2 make bench`. Full acceptance always requests 20. Timings on other
hardware and different X clients are measurements to review separately.
The phrase checks are regression tests, not population word error rates.

### Manual release rehearsal

On a real X11 session with the old shortcut owner stopped, try a tap, silence,
quiet speech, normal speech and a recording longer than 30 s. Try both languages,
names, negations, numbers and code switching. Check for omissions at long pauses.
Look for the right text in an already focused editor, then paste the old
clipboard and middle-click selection. Copy something new while dictating.
Try a locked key, a missing microphone and a missing model. Confirm notification
behavior with notify enabled and disabled, including silent successful paste.
Inspect logs for private content using only harmless test phrases. Check the
first request after 30 seconds of idle time and note sustained CPU or RSS growth
during repeated use. Try the workflow with a new user and note hesitation
separately from functional failures. Record untested devices and client apps.
