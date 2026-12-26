# Lesson 0 — Introduction: What is ggml, and why should a physicist care?

## What was ggml built for?

ggml is a tensor library written in C for running machine learning models locally, on ordinary hardware, with few resources. The project page lists its core features:

- **No dependencies:** It relies on no third-party libraries.
- **Fixed memory:** It allocates no new memory at run time (the context concept from Lesson 2).
- **Integer quantization:** It compresses weights to 2–8 bits (Lesson 3).
- **Broad hardware support:** From CPUs to a range of GPUs and even the browser.
- **Automatic differentiation and optimization:** It includes the ADAM and L-BFGS optimizers. L-BFGS is the memory-friendly relative of the BFGS method that Quantum ESPRESSO uses for geometry optimization.

ggml's best-known applications are **llama.cpp** for language models and **whisper.cpp** for speech-to-text. But the library is not limited to language models. For scientific users, for example, the ggmlR package, which gives R access to ggml, is published on CRAN.

## ggml in physics and materials science

In this survey we found ggml entering research by three different routes.

### 1. As a numerical engine: mlip.cpp

[mlip.cpp](https://github.com/peterspackman/mlip.cpp) is a standalone C++ implementation of machine-learned interatomic potentials (MLIPs) built on ggml. It currently computes energies, forces and stresses with the PET/uPET models from the pet-mad project. Models are converted to the GGUF format. Since forces are derivatives of the energy, backpropagation is needed; the project uses a modified ggml that adds backpropagation for the CONCAT and CLAMP operations. It offers Python (ASE), C, C++ and **Fortran** interfaces. The project is still pre-alpha and has no published paper.

This example matters because it shows that ggml's tensor and graph machinery can serve atomistic simulation, too.

### 2. Literature mining with local language models

- **Materials science:** [Ning 2026](https://doi.org/10.1039/D5DD00482A) compared five tools on extracting band-gap values from 200 papers. The local models (Llama2:13b, Llama3.1:70b, Qwen2.5:14b) were run in GGUF format. The local Llama3.1:70b setup gave the highest precision (53%), and a setup running Qwen2.5:14b gave the highest F-score (27%). Recall, however, stayed low for every method. The paper does not state which runtime or quantization level was used.
- [Xiang 2025](https://doi.org/10.1002/mgea.88) (not read in full): The authors mined the literature on on-surface reactions with a local model and report performance close to GPT-4o.
- [Sayeed 2025](https://doi.org/10.26434/chemrxiv-2025-l296q) (not read in full; non-peer-reviewed preprint), **KnowMat**: It runs Llama 3.1 (8B) and Llama 3.2 (3B) through Ollama to extract composition and processing conditions on ordinary hardware.
- **Astronomy:** [de Haan 2025](https://doi.org/10.1038/s41598-025-97131-y) (not read in full) introduces AstroSage-8B, an 8-billion-parameter model trained on the astronomy literature. Its developers publish GGUF versions themselves, so the model can run directly with llama.cpp on a laptop.
- For an overview: [Yang 2026](https://doi.org/10.1039/D5DD00499C) (not read in full), a review of open-source language models in materials science.

### 3. High-energy physics: the same idea, different tools

In this survey we found no study in high-energy physics (HEP) that uses ggml directly. But ggml's core idea, **computing at low precision**, is being studied in HEP as well:

- [Krause 2026](https://doi.org/10.21468/SciPostPhys.20.2.038) (**BitHEP**) tested BitNet networks, whose weights take only the values {−1, 0, +1}, on three HEP tasks:
  - **Quark–gluon tagging:** Accuracy dropped from 0.839 to 0.834; the loss is small.
  - **SMEFT parameter estimation (regression):** Performance fell markedly as more layers were quantized.
  - **Detector simulation (generation):** The outcome depended on which part of the network was quantized.

  The authors still ran the matrix multiplications in 32/64-bit floating point, because current GPUs do not support these low precisions efficiently. For CPU kernels they cite Microsoft's bitnet.cpp, which is itself built on llama.cpp. So for low-bit networks in HEP, the road to efficient CPU inference again runs through the ggml ecosystem.
- The [ML-HEQUPP white paper](https://arxiv.org/abs/2602.22248) (not read in full) discusses real-time machine learning inference close to the detector, for the data rates of future particle physics experiments. The tools there are different (FPGAs, ASICs), but the philosophy is the same: compute as close to the hardware, and with as few resources, as possible.

## The approach of this course

This course explains ggml through the eyes of a computational physicist. Concepts are compared with familiar examples from scientific computing: the memory layout of Fortran arrays, memory management in HPC, ADC quantization noise, Quantum ESPRESSO workflows and batch job scripts.

For the list of lessons, see the repository [README](../README.md).

## Check yourself

1. Why would ggml's "no memory allocation at run time" property help you in a long molecular dynamics simulation?
2. In the BitHEP results, low precision did well in classification but poorly in regression. Why do you think that is? (Hint: think of the Δ²/12 noise from Lesson 3.)

## References

- ggml repository: https://github.com/ggml-org/ggml
- mlip.cpp: https://github.com/peterspackman/mlip.cpp
- ggmlR (CRAN): https://github.com/Zabis13/ggmlR
- bitnet.cpp: https://github.com/microsoft/BitNet
- AstroSage-8B GGUF: https://huggingface.co/AstroMLab/AstroSage-8B-GGUF
- Ning, W., Li, M., Reimers, J. R., Kobayashi, R. (2026). *Digital Discovery.* https://doi.org/10.1039/D5DD00482A
- Xiang, J. et al. (2025). *Materials Genome Engineering Advances.* https://doi.org/10.1002/mgea.88
- Sayeed, Clark, Sparks (2025). *ChemRxiv* (preprint). https://doi.org/10.26434/chemrxiv-2025-l296q
- de Haan, T., Ting, Y.-S., Ghosal, T. et al. (2025). *Scientific Reports* 15, 13751. https://doi.org/10.1038/s41598-025-97131-y
- Yang, F., Chen, W., Evans, J. D. (2026). *Digital Discovery.* https://doi.org/10.1039/D5DD00499C
- Krause, C., Wang, D., Winterhalder, R. (2026). *SciPost Physics* 20, 038. https://doi.org/10.21468/SciPostPhys.20.2.038
- Gonski, J., Ott, J. et al. (2026). ML-HEQUPP white paper. https://arxiv.org/abs/2602.22248

> The note "(not read in full)" means that only the source's abstract was relied on. Remove it once you have read and checked the source.
