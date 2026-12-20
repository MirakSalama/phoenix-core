# Publication notes

This is the Phoenix Core 1.0 source snapshot. The Phase 6 measurements remain available as historical evidence. Its offline policy tests and report can run independently of the AMD driver. The release workflow does not package model weights, installers, device binaries or a complete copy of any other application.

## Ternary Bonsai source

The selected files in experiments 219–226 include the registered model readers, resident programs and kernel source. Experiments 032 and 050 supply common GGUF and attention code. Keep the Phoenix AI and Phoenix Core folders adjacent. The BionicData directory sits alongside their parent directory. The packer DLL and compiled device programs are excluded. Locally rebuilt native code must be independently verified before updating a build-specific hash. The public tree includes neither the private test environment nor an installer.

Model weights belong to their respective publishers. See the [PrismML model collection](https://huggingface.co/prism-ml) for checkpoints and terms. The Bionic adapter source and staging instructions live in [the runtime repository](https://github.com/MirakSalama/phoenix-xdna1-runtime/tree/main/bonsai).

## Reproducing results

- The four phase6 directories in Phoenix Core/qa contain the control and policy measurements from a fixed six-task workload. The numerical results come from the original hardware runs. The report script reads those records without accessing a device.
- Terminal and repair checks use synthetic tasks. A short addition exercise had one visible unit test and 81 held-out input pairs. The two worker roles shared one resident model in sequence. The published event fixture summarizes the test output to remove local paths.
- Phase 5.1 and Phase 6 hardware checks require the development environment. Installation-specific raw logs, benchmark intermediates and private session databases remain local. Starting a new run writes separate results. Hardware checks are excluded from hosted CI.
- The Phoenix AI dist subtree contains the Python sources referenced by the model bindings. It does not contain a portable installation. Phoenix AI/experiments contains a selected dependency set. For the complete experiment history consult [XDNA First Gen Is Alive](https://github.com/MirakSalama/xdna-first-gen-is-alive).

## Attribution

The Phoenix AI integration code is from [Phoenix AI](https://github.com/MirakSalama/Phoenix-AI). Its existing [license](Phoenix%20AI/LICENSE) is preserved with the reused material. The XDNA 1 chat and dictation work in the reused Phoenix AI material builds on [Abhiram Jayasankar’s Ryzen AI NPU Lab](https://github.com/AbhiramJayasankar/ryzenai-npu-lab/tree/a9531b87b770fd3142164b61254fb6f74fed2d22). Its [upstream MIT notice](Phoenix%20AI/LICENSES/ryzenai-npu-lab.txt) remains with the reused material. The [Phoenix AI reference index](https://github.com/MirakSalama/Phoenix-AI/blob/main/REFERENCES.md) records additional upstream projects, libraries, models, and research references. Model, AMD toolchain and external runtime terms remain with their respective providers. This preview makes no new license grant for other material.

The development target is AMD XDNA 1 on Windows, tested locally on a Ryzen 5 8645HS. This is an independent project.
