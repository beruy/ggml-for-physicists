# Lesson 1 — Who is Georgi Gerganov?

## Timeline

- **2022 — whisper.cpp:** A C/C++ implementation of OpenAI's Whisper speech recognition model; it predates llama.cpp.
- **March 2023 — llama.cpp:** Started about a week after Meta's LLaMA model leaked. Written in plain C/C++, it runs directly on the processor. The goal: to run a huge language model on an ordinary MacBook with 4-bit quantization.
- **June 2023 — ggml.ai:** Founded in Sofia, Bulgaria; pre-seed investors Nat Friedman and Daniel Gross.
- **20 February 2026 — Hugging Face:** Gerganov, Xuan-Son Nguyen and Aleksander Grygier joined Hugging Face full-time. The projects remain open source under the MIT license.
- **2026 — The 1.0 releases:** llama.cpp reached 1.0; Nvidia, AMD, Qualcomm, Arm, IBM and Intel provide hardware for its test servers. ggml 1.0 followed in November 2026: old APIs were cleaned up, and FP8 support and YaRN long-context settings were added.

## Philosophy: "Close to the metal, no dependencies"

Instead of relying on large frameworks (PyTorch, the CUDA toolchain), Gerganov writes everything from scratch in C code that compiles into a standalone program. The result: the same code can run on a Mac, an Android phone, a Raspberry Pi and in the browser. Popular tools such as Ollama and LM Studio also use llama.cpp under the hood.

The project is a community effort, but its founder still carries much of the weight: as of January 2026, Gerganov had made the most commits.

**An analogy for physicists:** Imagine building Quantum ESPRESSO not from an "all-in-one" package but with only BLAS and kernels you wrote yourself. Setting it up is more work, but you know what happens line by line, and you can move the code to any machine. That is the spirit of llama.cpp.

## Gains and costs

- **Gains:** Portability, low memory and start-up cost, a single executable, control over every byte.
- **Costs:** There are no ready-made automatic differentiation or training tools. Every new model architecture is rewritten by hand, so support for new models can lag. Kernels are written separately for each piece of hardware. One of the goals of joining Hugging Face is to improve compatibility between the transformers and ggml ecosystems.

## Check yourself

Why did Gerganov choose plain C over a large Python framework? Name one thing he gained and one thing he lost.

## References

- Simon Willison, "ggml.ai joins Hugging Face to ensure the long-term progress of Local AI" (20 February 2026): https://simonwillison.net/2026/Feb/20/ggmlai-joins-hugging-face/
- DeepLearning.AI, The Batch, "llama.cpp Makes It Official": https://www.deeplearning.ai/the-batch/llama-cpp-makes-it-official/
- awesomeagents.ai, "llama.cpp Creator Joins Hugging Face": https://awesomeagents.ai/news/ggml-llama-cpp-joins-hugging-face/
- wikidocs.net, "ggml v1.0.0" (November 2026): https://wikidocs.net/blog/@jaehong/37128/
