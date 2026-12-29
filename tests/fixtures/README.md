These are short synthetic speech fixtures made for this repository.
Each file is mono signed 16-bit little-endian PCM at 16 kHz without a header.
The independent expected phrases are in tests/recognition.c.
Reproduction with Ubuntu 24.04 eSpeak NG and FFmpeg is optional.

```sh
espeak-ng -v ru -s 160 --stdout 'Сегодня хорошая погода.' | ffmpeg -i pipe:0 -ar 16000 -ac 1 -f s16le ru.pcm
espeak-ng -v en-us -s 145 --stdout 'Hello world.' | ffmpeg -i pipe:0 -ar 16000 -ac 1 -f s16le en.pcm
```

Regenerating the files can change the waveform on other versions. Neither
tool is used in builds or tests. Do not adjust the expected words to match
a recognizer's output.
