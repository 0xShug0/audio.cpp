# GigaEdge TTS port notices

The files under src/community_models/gigaedge_tts/sdk and
include/engine/community_models/gigaedge_tts/sdk are the text stage of the "vits" TTS backend of the GigaEdge SDK
(https://github.com/salute-developers/giga-edge-sdk, commit 2b6ffad3c4f07be7a1447f267c1e12009698c6eb,
giga_edge/modules/tts/.../backends/vits), used under its MIT license below. Changes: include paths and namespaces,
an #include <algorithm> in latin.cpp, JSON through engine::io::json, the text models opened through the package
reader (ggml graphs instead of ONNX Runtime sessions), an observer of the homograph decisions in the Stresser
(SetHomographLog, for diagnostics), and shim.h/shim.cpp, which are new.

MIT License

Copyright (c) 2026 Giga

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
