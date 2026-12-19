# Publication notes

This is the Phase 6 development source snapshot. Its offline policy tests and report can run independently of the AMD driver. The release workflow does not package model weights, installers, device binaries or a complete copy of any other application.

## Reproducing results

- The four phase6 directories in Phoenix Core/qa contain the control and policy measurements from a fixed six-task workload. The numerical results come from the original hardware runs. The report script reads those records without accessing a device.
- Terminal and repair checks use synthetic tasks. A short addition exercise had one visible unit test and 81 held-out input pairs. The two worker roles shared one resident model in sequence. The published event fixture summarizes the test output to remove local paths.
- Phase 5.1 and Phase 6 hardware checks require the development environment. Installation-specific raw logs, benchmark intermediates and private session databases remain local. Starting a new run writes separate results. Hardware checks are excluded from hosted CI.
- The Phoenix AI dist subtree contains the Python sources referenced by the model bindings. It does not contain a portable installation. Phoenix AI/experiments contains a selected dependency set. For the complete experiment history consult [XDNA First Gen Is Alive](https://github.com/MirakSalama/xdna-first-gen-is-alive).

## Attribution

The Phoenix AI integration code is from [Phoenix AI](https://github.com/MirakSalama/Phoenix-AI). Its existing [license](Phoenix%20AI/LICENSE) is preserved with the reused material. Third-party notices are retained alongside the sources. Model, AMD toolchain and external runtime terms remain with their respective providers. This preview makes no new license grant for other material.

The development target is AMD XDNA 1 on Windows, tested locally on a Ryzen 5 8645HS. This is an independent project.
