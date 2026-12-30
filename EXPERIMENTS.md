# Dictation experiments

## 2026-12-29 to 2026-12-30 · CPU latency after key release

We tried Whisper Small Q5_1 and the full Whisper large-v3 FP16 with
whisper.cpp v1.9.6. Both took too long to paste when the speaker released
the key immediately after speaking. We returned to streaming GigaAM-v4
RNN-T FP16 in `9b5598c`, which restores the exact tree of `4908a38`.

| Model | Code tested | Median | Range over five trials |
|---|---|---:|---:|
| GigaAM-v4 FP16 | `4908a38` | 78 ms | 46–85 ms |
| Whisper Small Q5_1 | `5bbf3de` | 607 ms | 519–1,540 ms |
| Whisper large-v3 FP16 | `5bbf3de` with local large-v3 changes | 2,810 ms | 2,722–2,940 ms |

### What we timed

On Linux x86-64 with an i5-12600K and six CPU threads, we sent the first
70 periods of [ru.pcm](tests/fixtures/ru.pcm) through an ALSA FIFO at
20 ms per period. We released Shift+F1 at 1.4 seconds. A separate X11
client on Xvfb had to receive “Сегодня хорошая погода.” followed by one
space. We measured from key release to receipt with the model already
loaded. The Whisper measurements come from the December 29 runs.

The pause at the end of a recording matters. With three sentences padded
to two seconds each, Whisper Small could begin decoding before release.
Its median in that six-second benchmark was 104 ms across 20 trials.
That benchmark missed the delay we saw when releasing immediately.

### Rollback checks

Before the switch, the installed program reported Whisper and failed the
GigaAM startup check. After installation, the X11 client received the
exact short sentence in five more offline trials. Median latency was
90 ms. All runs used synthetic speech. Live microphone quality and
delivery to other desktop applications remain untested.

All six targets in `make acceptance` at the restored revision passed,
as did the isolated `make test-service` and the separate INT8 run of
`make MODEL=int8 test-model test-offline`. The six-second FP16 benchmark (S10)
measured 42.87 ms median and 93.00 ms p95 over 20 trials. That revision
checks for “Сегодня” in the received text.

**Known limitation.** We also ran the stricter checks from `5bbf3de`
separately. GigaAM kept the final word after a 240 ms hesitation (S24).
It failed the three-repeat check (S23) in both the recognition API and
the focused X11 client. We expected three copies of “Сегодня хорошая
погода.” Both returned “Сегодня хорошая погода сегодня хорошая погода
сыграна.” The S10 timing therefore covers delivery of an inaccurate
transcript for this input.

### Reproduction notes

Use the isolated Xvfb and ALSA setup in [TESTING.md](TESTING.md). For
the short diagnostic, set the loop limit in a disposable copy of
[the pacing helper](tests/pace.c) to 70 periods and check the entire sentence in the
receiver. The ordinary `make bench` measures the six-second case.

| Model | Verified SHA-256 |
|---|---|
| GigaAM-v4 FP16 | `a5376cd78124f01cb578939db07444cc4d912219dbce3e4b73e466678816e18c` |
| Whisper Small Q5_1 | `ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb` |
| Whisper large-v3 FP16 | `64d182b440b98d5203c4f9bd541544d84c605196c4f7b845dfa11fb23594d1e2` |
