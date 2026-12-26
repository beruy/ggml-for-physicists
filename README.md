# ggml for Physicists

An independent course on the work of Georgi Gerganov — **ggml**, **llama.cpp** and **whisper.cpp** — explained through the lens of a computational physicist.

Tensors, memory layout, quantization and inference are introduced with analogies from scientific computing: Fortran arrays, HPC memory management, Quantum ESPRESSO workflows and batch job scripts.

> **Note:** This is an independent learning project. It is not affiliated with, endorsed by, or maintained by ggml-org, Hugging Face or Georgi Gerganov. For the official projects, see [github.com/ggml-org](https://github.com/ggml-org).

## Status

🚧 Work in progress. Lessons are written in Turkish first ([`tr/`](tr/)); English versions are in [`en/`](en/).

## Syllabus

| # | Topic | What you will learn |
|---|---|---|
| 0 | Introduction | What ggml is for; ggml in materials science, astronomy and high-energy physics |
| 1 | Who is Georgi Gerganov? | whisper.cpp → llama.cpp → ggml.ai → Hugging Face; the "close to the metal, no dependencies" philosophy |
| 2 | Inside ggml | Context, tensors (`ne` / `nb`), computation graphs, backends |
| 3 | Quantization | Q4_0, K-quants, block scaling; quantization noise (Δ²/12) |
| 4 | The GGUF format | File layout, metadata, tensor table, mmap |
| 5 | Inside llama.cpp | Tokenization, KV cache, sampling |
| 6 | Hands-on | Building and running `llama-cli` and `llama-server` on a GPU and on an Android tablet |
| 7 | whisper.cpp | Audio as a log-mel spectrogram (short-time Fourier transform); local speech-to-text for talks, lectures and subtitles |
| 8 | Ecosystem and contributing | Ollama, LM Studio, editor plugins, the PR process |

## Repository layout

```
ggml-for-physicists/
├── README.md
├── LICENSE           # MIT — applies to code
├── LICENSE-CONTENT   # CC BY 4.0 — applies to lesson text
├── en/               # English lessons
├── tr/               # Turkish lessons (Türkçe dersler)
└── code/             # Example programs
```

## License

- Code (everything under `code/`): [MIT](LICENSE)
- Lesson text (everything under `en/` and `tr/`): [CC BY 4.0](LICENSE-CONTENT)

ggml, llama.cpp and whisper.cpp are MIT-licensed projects by Georgi Gerganov and the ggml-org contributors.
