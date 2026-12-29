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
| S12 | CFG-02 ASR-01 | Key already grabbed or model missing or damaged | Start the daemon | Clear diagnostic and failure before recording. For missing or damaged Whisper weights, show `make model MODEL=whisper` | test-x11 test-model |
| S13 | PASTE-01 PASTE-02 | The editor is busy and a background client reads the clipboard | The editor asks for PRIMARY after 500 ms | It receives the dictation and both original selections return. Background reads alone leave SIGUSR1 recovery available | test-x11 test-offline |
| S14 | REC-02 ASR-02 | Two phrases separated by 3 s of silence or low noise | Release F1 | A single copy contains both phrases in order | test-model test-offline |
| S15 | QUEUE-01 PASTE-01 | The first result becomes ready during the second hotkey hold | Release the second key | Both pastes reach the focused window exactly once in order | test-x11 |
| S16 | PASTE-01 PASTE-02 | A GTK entry owns a selected word | Dictate a replacement | The field contains only the replacement. A separate PRIMARY reader also works | test-x11 |
| S17 | PASTE-02 | A foreground daemon has restored two different selections | Interrupt its entire terminal group | Both selections remain readable until replaced and the owner then exits | test-x11 test-offline |
| S18 | TEXT-01 | The cursor stays in the same field | Dictate twice without typing a separator | There is exactly one space between the phrases and one trailing ASCII space. Copy and SIGUSR1 recovery include the same trailing space | test-x11 test-offline |
| S19 | PASTE-01 PASTE-02 TEXT-01 | GNOME Terminal owns PRIMARY with ORIGINAL selected | Dictate with Shift+F1 in the same auto mode as S16 | The program in the terminal reads only the dictated text with one trailing space. Both previous selections are readable afterwards | test-x11 |
| S20 | PASTE-01 QUEUE-01 TEXT-01 | GNOME Terminal has no selection | Dictate again as soon as the first phrase arrives | Both phrases arrive once in order within one second of the second release. Both deliveries are confirmed and SIGUSR1 finds no pending result | test-x11 |
| S21 | CFG-03 INSTALL-01 | A user has a private GigaDictator config | Install twice, then uninstall | The gigadictator.service unit launches the installed gigadictator binary. Uninstall removes both files and preserves the config | test |
| S22 | ASR-03 ASR-01 PRIV-01 TEXT-01 | The Whisper CPU build and verified multilingual weights are local, IP sockets are blocked | Dictate the Russian and English fixtures, then use F1 and Shift+F1 with the Russian fixture | One Whisper load per process, original languages, no transcript in logs. After release both selections or the focused client receive “Сегодня хорошая погода.” once with one trailing space. Paste restores the selections | test-model test-offline |
| S23 | ASR-03 REC-02 TEXT-01 | The microphone plays three copies of the Russian phrase, each padded to two seconds | Release Shift+F1 after six seconds | The focused client receives all three sentences in order, each followed by one space | test-model bench |
| S24 | ASR-03 REC-02 | A speaker hesitates for 240 ms before “погода” | Finish the sentence and release | The result includes the last word once, even if the decoder already recognized the prefix | test-model red-proof |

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

For S22–S24 with Whisper, install CMake in addition to the packages above.
The first command below fetches and verifies the source for whisper.cpp and
the multilingual Small Q5_1 weights, builds the CPU libraries locally and
links the C11 application. The external library requires a C++ compiler.

```sh
make whisper
make MODEL=whisper acceptance
```

Only explicit setup downloads need Internet access. Run acceptance separately
for each engine. The report covers the selected model only. A GigaAM run
leaves S22 and the Whisper fault in S24 unverified. The desktop tests start
a private Xvfb display and D-Bus session. Keep the Xvfb wrapper in place to
avoid sending keys to a live desktop. No microphone or systemd activation
is needed.

| Command | Observations |
|---|---|
| `make test` | Signal thresholds, clipboard races, refusals, transfer timeout, isolated install and uninstall |
| `make test-x11` | Test recognizer with a controllable gate, XTest receiver, GTK entry, GNOME Terminal, concurrent clipboard reads, private ALSA file source, saturation and terminal interrupt |
| `make test-model` | Real CPU inference, exact synthetic phrases, one load, 31 s leading silence, a 29 s pause and 3 s quiet or noisy gaps between phrases, missing and damaged files |
| `make test-offline` | Production executable, blocked IPv4/IPv6 sockets, file-open trace, logs and receipt of real recognized text |
| `make red-proof` | Disposable clipboard fault must fail the restoration count assertion. With `MODEL=whisper`, stale partial text must also fail S24. The unmodified builds must pass |
| `make bench` | Startup, fixture throughput and correctness, idle CPU, RSS and release-to-receipt times |
| `make acceptance` | All six checks. Allow about three minutes for GigaAM and five for Whisper. No network downloads or installation in the real home directory |

For S14, run `make test-model test-offline` with each model. The two inputs
use the same Russian fixture twice with 48,000 intervening samples, either
all zero or deterministic noise from −32 to +32. Check the complete text in
both the recognition API and CLIPBOARD. Keep S04's quiet speech check.

For S22, `make MODEL=whisper test-model test-offline` checks both synthetic
transcripts, one load per process, startup via the default model location and
the explicit path, and delivery under the socket filter. The open trace must
show the verified weights and no GPU devices, GPU runtime or Python library.
The Whisper model SHA-256 is
`ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb`.

For S23, compare all three sentences from the six-second benchmark input
both at the recognition API and in the focused X11 reader. For S24, insert
3,840 zero samples at sample 16,000 of `ru.pcm` before its final word.
`make MODEL=whisper red-proof` removes invalidation of the partial result
in a temporary decoder. This must fail the `resumed` assertion. In the
initial fault run it returned “Сегодня хорошая!” and lost “погода”.
The intact build must return “Сегодня хорошая погода.” exactly.

S19 and S20 use Ubuntu's `/usr/libexec/gnome-terminal-server` and
`gnome-terminal.real` on a private D-Bus session with service activation
disabled. The terminal runs `cat` in raw mode and the test compares the
bytes it receives, including the final space. S19 double-clicks the first
word and verifies that PRIMARY contains `ORIGINAL`. If the window theme
changes the text position, check that precondition before diagnosing a
paste failure. S20 checks two quick pastes without a selection. Keep S13
and S16 in the same run to check unrelated readers and GTK replacement.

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

### Whisper CPU evidence

On the i5-12600K with six threads, Linux x86-64, base commit `4908a38`
plus the Whisper adapter and pause changes, the original recognizer rejected
the verified Small Q5_1 file with `Unexpected model checksum`. Before
splitting at half-second pauses, Whisper returned just one sentence for
S23. Before overlapping decoding with capture, a two-run diagnostic measured
896 ms median. With whisper.cpp v1.9.6 and the weights above,
`make MODEL=whisper acceptance` passed all six targets. S10 measured
104 ms median and 122 ms p95 across 20 deliveries with the padded input.

For a separate immediate-release measurement, feed only the first 70
20 ms periods of `ru.pcm` to the paced ALSA fixture and check one complete
sentence with its trailing space. The first delivery took 1.54 s and the
next four took 0.52–0.61 s. Both measurements use synthetic audio and Xvfb.
Live microphone quality and the optional service restart were untested.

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
