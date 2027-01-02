# Liquid inference on Windows XDNA 1 • research update

Phoenix Core's published Rust v1.1.0 source package remains scoped to Qwen2.5 0.5B Instruct Q4_K_M. These results come from three separate development workers on one Ryzen 5 8645HS in Performance mode. They are not additional supported profiles in that release.

Experiment 260 brought streaming and exact prompt reuse to the small Liquid desktop worker. Later tests combined shorter history reads with lossless storage and interleaved dot products on the two smaller models. The 1.7B path reduced indexing overhead on the existing INT8 route.

| Model | Radio story | Kite story |
|---|---:|---:|
| LFM2.5 230M Q4_K_M | 105.65 | 106.54 |
| LFM2.5 350M | 68.31 | 69.25 |
| LFM3 1.7B INT8, raw stream | 18.48 | 18.76 |

Rates are visible token intervals per second in one loaded conversation, measured from first to last pipe text. Each cell is the median of two runs with reversed order. Stories reached the 128 and 96 token caps. Model computation ran on XDNA1, with the host preparing data, managing the session and delivering text. The comparison checked generated IDs and delivered text. It does not establish accuracy on new tasks. Startup and time to first text are excluded. Phoenix Blood, in the configurations tested, started faster on all six cases.

## Does sharing weights help four chats?

In a four-chat study, adjacent columns shared compact vocabulary weights. All four replies matched their individual controls. Throughput including prompts rose from 44.50 to 50.39 tokens/s combined. Running the same replies one after another through the loaded Rust 230M worker achieved 64.21 tokens/s on summed request time. A separate four-lane body changed two answers and was rejected. Both split configurations ran the rest of the network separately for each conversation. The single-chat worker remains the better choice for this workload.

## Credits

Credit to the Phoenix Core and Phoenix AI contributors, Liquid AI, GGML, AMD/Xilinx XRT and MLIR-AIE/IRON, LLVM-AIE/Peano and the Phoenix Blood comparison project. See [component terms and attribution](../PUBLICATION.md). No models or compiled artifacts accompany this research.
