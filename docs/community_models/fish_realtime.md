# Fish Audio Realtime1-Mini

Native audio.cpp support for [Fish Realtime](https://github.com/fishaudio/fish-realtime)
is in development.

- [Thinker](https://huggingface.co/fishaudio/realtime1-mini-thinker) takes speech as input and generates text replies or tool calls.
- [Automatic Turn Detection (ATD)](https://huggingface.co/fishaudio/realtime1-mini-atd) uses the caller's audio and the assistant's playback state to detect turn changes every 320 ms.

Spoken replies require a separate text-to-speech model.
