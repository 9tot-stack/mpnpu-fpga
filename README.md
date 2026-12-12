# mpnpu: a small AI chip that reads handwritten digits

[![CI](https://github.com/9tot-stack/mpnpu-fpga/actions/workflows/ci.yml/badge.svg)](https://github.com/9tot-stack/mpnpu-fpga/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/live%20demo-draw%20a%20digit-2f6fdb)](https://9tot-stack.github.io/mpnpu-fpga/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

**[Try the live demo →](https://9tot-stack.github.io/mpnpu-fpga/)**

- Draw a number from 0 to 9 in your browser.
- Watch it go through the same steps the chip uses, one step at a time.
- The browser does the exact same math as the chip, bit for bit.
- Got a Tang Nano 9K board plugged in? The page can send your drawing to it.
- That part uses Web Serial (a way for a web page to talk to a USB device). It works in Chrome or Edge.

<p align="center"><a href="https://9tot-stack.github.io/mpnpu-fpga/"><img src="docs/demo.png" alt="Live demo: a hand-drawn 7 passes through two 1-bit conv layers and an INT8 dense layer, and the FPGA model predicts 7" width="85%"></a></p>

## What you can check yourself

Every number in this README comes from a file in this repository or from a test you can run.

- **The bitstream and the Gowin reports.** [`gowin/reports/`](gowin/reports/) has the `.fs` file I load on the board, plus the unedited synthesis, place-and-route, timing and power reports from Gowin EDA.
- **The simulations.** The CI badge above runs `make test` on every push: 522 random dot products through the matrix unit, then 64 full images sent over the simulated UART and compared bit for bit with the Python golden model.
- **A longer run.** [`docs/sim_top_300.log`](docs/sim_top_300.log) is the 300-image simulation: 0 mismatches.
- **The browser demo.** It runs the same integer model, and CI checks it against the RTL test vectors.
- **How I made it, and what went wrong.** See [Design notes](#design-notes-decisions-and-bugs).
- Board video (it's actually run!):https://packaged-media.redd.it/jxekgjj2qf5i1/pb/m2-res_480p.mp4?m=DASHPlaylist.mpd&var=sgpssan&v=1&e=1797058800&s=7c365210b212a05ce99a31953945ec7cf362d329
---

## 1. What is this?

It a small AI helper chip on a small FPGA board. It looks at a handwritten digit and says which number it is.

Some words first:

- **FPGA** (a small chip you can reprogram to become any circuit you design).
- **My board** is the **Sipeed Tang Nano 9K**. Its FPGA is a Gowin GW1NR-9.
- **NPU** (Neural Processing Unit: a chip part made just for running AI).
- **Neural network** (a program that learned from many examples).
- **MNIST** (a famous set of handwritten digit pictures used to train and test AI).

How it works:

1. Your PC sends a 28 × 28 black-and-white picture of a digit.
2. The FPGA does all the work.
3. The FPGA sends back the answer, for example "7".

- The PC does no AI work at all.
- There is no GPU (graphics card) and no AI software running on the PC.
- The PC talks to the board through UART (a simple way to send bytes one bit at a time, over the USB cable).

**The main idea:** the chip can switch between two "modes" for each step.

- **1-bit mode:** every number is just +1 or −1. Very small and very fast.
- **8-bit mode (INT8):** every number is a small whole number stored in 8 bits. More exact, but bigger.
- A setting called `precision_mode` picks the mode. 0 means 1-bit, 1 means 8-bit.
- A config file says which mode each step uses. The chip reads it and switches by itself.

**Inspired by Google's Coral NPU.**

- My idea came from [Google's Coral NPU](https://github.com/google-coral/coralnpu) (Apache-2.0).
- But I did not put a Coral chip design on my FPGA. See [How it relates to Coral NPU](#how-it-relates-to-coral-npu) below.

---

## 2. What can it do?

- It reads handwritten digits 0 to 9.
- On the real board, it got **96.4%** right. That is 964 out of 1000 test pictures.
- It shows the answer on the board's LEDs (little lights).

### The LEDs

- LED0 to LED3 show the digit in binary (a number written with only 0s and 1s).
- A lit LED means 1. An off LED means 0. LED0 is the smallest bit.
- LED4 and LED5 always stay off.

| Digit | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| LED3 | ○ | ○ | ○ | ○ | ○ | ○ | ○ | ○ | ● | ● |
| LED2 | ○ | ○ | ○ | ○ | ● | ● | ● | ● | ○ | ○ |
| LED1 | ○ | ○ | ● | ● | ○ | ○ | ● | ● | ○ | ○ |
| LED0 | ○ | ● | ○ | ● | ○ | ● | ○ | ● | ○ | ● |

### The steps inside

Each step is called a **layer**. The picture goes through 3 layers:

```
28x28 binary image (bit=1 -> +1)
  conv3x3  1 -> 16   1-bit weights  -> BN+sign folded into a threshold -> maxpool2   13x13x16   [mode 0]
  conv3x3 16 -> 64   1-bit weights  -> threshold                       -> maxpool2    5x5x64    [mode 0]
  per-channel counts of +1 in four overlapping 3x3 regions of the 5x5 map (0..9) -> 256 int8    [mode 0 -> 1]
  dense   256 -> 10  8-bit weights  -> +bias -> argmax                                          [mode 1]
```

What that means:

- **Layer 1 (conv1, 1-bit mode):** looks at tiny 3 × 3 patches of the picture. It finds 16 kinds of simple shapes, such as edges.
- **Layer 2 (conv2, 1-bit mode):** looks for 64 kinds of bigger shapes, such as curves and corners.
- **Counting:** for each of the 64 shapes, it counts how often it shows up in 4 overlapping corners of the picture. That gives 256 numbers, each from 0 to 9.
- **Layer 3 (dense, 8-bit mode):** mixes the 256 numbers into 10 scores, one per digit. The highest score wins.

More words, explained:

- **conv** (convolution: sliding a small stencil over the picture to spot a shape).
- **weights** (the numbers the AI learned during training).
- **maxpool** (shrinking the picture by keeping only the strongest spot in each 2 × 2 square).
- **threshold** (a cut-off line: above it means "yes", below means "no").
- **dense** (every input connects to every output).
- **argmax** (pick the digit with the biggest score).

### Small tricks that keep it exact

- Max-pool on 1-bit numbers is just OR (if any of the 4 spots is "yes", the answer is "yes").
- A math step called BN+sign (BatchNorm and sign: adjusting and then rounding to +1 or −1) becomes one whole-number cut-off per channel.
- That cut-off works on the XNOR match count (how many bits match between the picture and the weights).
- If BatchNorm flips a channel upside down, I just flip that channel's weight bits.
- Both tricks are exact. No answers change because of them.
- My whole-number model and the normal decimal model agree on 99.99% of test pictures.
- The tiny difference comes from decimal rounding when two scores tie exactly.

### Why the counting step looks like this

- My first try counted each shape once for the whole picture. That gave 64 numbers.
- It got stuck at 88.7% accuracy.
- Then I counted in 4 overlapping corners instead. Now the AI knows roughly *where* things are.
- That reached 96.65%. It only cost 2.5 KB of extra 8-bit weights.
- That is why layer 3 has 256 inputs.

### The matrix unit

The matrix unit lives in `rtl/matrix_unit.sv`. It is the main part of the project. It does all the multiplying and adding.

- Every clock tick (one step of the chip's clock), it takes in 64 bits of picture and 64 bits of weights.
- One tick of input is called a **beat**.
- A long sum is just many beats in a row.
- The signal `in_first` clears the total. The signal `in_last` says "give me the answer". It sets `out_valid` with the result.
- The answer comes out 3 ticks later.

| `precision_mode` | Lanes per beat | How it does the math | Result |
|---|---|---|---|
| 0 | 64 x 1-bit | `popcount(~(a ^ w))`, LUTs only | number of matching lanes; the signed +-1 dot is `2*matches - K`, which the consumer folds into its threshold |
| 1 | 8 x int8 | 8 signed 8x8 multipliers + adder tree (maps to 8 `MULT9X9`) | signed sum of products |

Simple version:

- **Lane** (one slot that handles one number).
- **Mode 0:** 64 lanes of 1-bit. It checks how many bits match, then counts them. Counting set bits is called **popcount**.
- It uses only **LUTs** (look-up tables: the tiny logic blocks an FPGA is built from).
- **Mode 1:** 8 lanes of 8-bit numbers. It multiplies 8 pairs and adds them up with an adder tree (a pyramid of adders).
- It uses the chip's multipliers (`MULT9X9`).
- **Dot product** (multiply pairs of numbers, then add them all up).

Two safety rules:

- The mode that is not in use gets all-zero inputs. So it stays quiet and wastes no energy.
- The mode can only change when the matrix unit is empty.
- The sequencer (the controller that runs the layers in order) waits for a layer to finish before it switches.

### The layer table: the config file

- `sw/model_config.json` lists the layers and their mode.
- `sw/train_export.py` reads it and writes `rtl/mem/layers.hex`.
- That file has one 64-bit descriptor (a short record of settings) for each layer:

```
[0] mode   [1] src_sel   [2] pix16   [3] sink_cnt   [8:4] in_w   [12:9] pout_w   [16:13] pout_h
[23:17] out_c   [29:24] nchunk   [39:30] wbase   [47:40] tbase   [48] last
```

- For each layer, the sequencer copies the descriptor's mode into `precision_mode <= descriptor.mode`.
- So to change a layer's mode, you edit the config and export again. No chip redesign needed.
- Right now the sequencer knows two kinds of layer: `conv3x3_pool2` (1-bit) and `dense` (8-bit).
- Other mixes, for example an 8-bit conv, are rejected with a clear error message.
- The weights, cut-offs and layer table are baked into the bitstream (the file that programs the FPGA).
- This happens through `$readmemh` (a command that loads numbers from a file).
- There is no way to load a new model while the chip is running.

### Memory: how it saves space

- 1-bit weights are packed 32 into each 32-bit word.
- 8-bit weights are packed 4 into each word.
- Each beat reads two 32-bit memory banks at the same time.
- **BSRAM** (Block RAM: the chip's built-in memory boxes).

| | all INT8 | mixed (this design) |
|---|---|---|
| conv1 16x9 | 144 B | 18 B |
| conv2 64x144 | 9,216 B | 1,152 B |
| dense 256x10 | 2,560 B | 2,560 B |
| **total, packed** | **11,920 B** | **3,730 B (-68.7%)** |
| **total, as stored** (conv2 rows padded 144 -> 192 bits to align to 64-bit beats) | | **4,224 B (-64.6%)** |

- Add 80 B of cut-offs (thresholds) and 40 B of biases (small extra numbers added to each score).
- The whole model is about 4.3 KB.
- The board has about 58.5 KB of BSRAM, so it fits easily.
- Careful: the "468K" in the chip's spec means 468 Kbit (**bits**), not bytes.
- That is 26 BSRAM blocks of 18 Kbit each. About 58.5 KB, not 468 KB.
- The saving is real, but only in bits here.
- The design still uses 6 BSRAM blocks: 4 for weights and 2 for in-between results.
- That is because memory blocks can only be used whole, not in parts.

### Picture of the whole design

<p align="center">
  <a href="docs/architecture.svg"><img src="docs/architecture.svg" alt="mpnpu architecture: UART in, layer sequencer, switchable matrix unit (1-bit XNOR+popcount / INT8 MAC), post-processing, UART out" width="100%"></a>
</p>

<sub>Click the diagram to open it full size. A PNG copy is in <a href="docs/architecture.png">docs/architecture.png</a>.</sub>

---

## 3. How fast is it?

**Quick results:**

| | |
|---|---|
| MNIST accuracy on the board | **96.4%** (964/1000 test images) |
| Thinking time on the chip | **1.63 ms** per image (43,934 cycles at 27 MHz) |
| Full trip, PC → board → PC, over USB-UART | **12.3 ms** average, 13.0 ms slowest (1000 images) |
| Weight memory compared with all-8-bit | **−68.7%** (3.7 KB instead of 11.9 KB, packed) |
| How much of the FPGA it uses (Gowin place and route) | **38%** logic, 4 DSP, 6 BSRAM; 57.0 MHz top speed, timing met at 27 MHz ([reports](gowin/reports/)) |
| Chip simulation vs my Python golden model | **0 mismatches** on 300 images; 64 of them re-checked by CI on every push |

Words:

- **ms** (millisecond: one thousandth of a second).
- **cycles** (clock ticks). The chip ticks 27 million times a second (27 MHz).
- **DSP** (special multiplier blocks inside the FPGA).
- **CI** (Continuous Integration: a GitHub service that re-runs my tests every time I change code).

### How much of the chip it uses

Real numbers from Gowin EDA V1.9.11.03 Education (the official tool for this chip: synthesis + place-and-route, GW1NR-9C). The unedited reports and the bitstream are in [`gowin/reports/`](gowin/reports/):

| Resource | Used | Available |
|---|---|---|
| Logic (LUT/ALU/MUX) | 3,249 (38%) | 8,640 |
| Registers | 1,757 (27%) | 6,693 |
| BSRAM | 6 (2 SDPB + 4 pROM) | 26 |
| DSP | 4 `MULTADDALU18X18` | 20 |
| Fmax (27 MHz constraint) | 57.0 MHz, 0 violations | |

- **Synthesis** (turning my code into a circuit).
- **Place and route** (deciding where each part sits on the chip and wiring it up).
- **Registers** (tiny 1-bit memory cells).
- **Fmax** (the fastest clock speed the design can safely run at).

I also tried free open-source tools (Yosys 0.71 `synth_gowin`). They guessed bigger numbers than Gowin did: 69% vs 38% logic, and 8 `MULT9X9` vs 4 `MULTADDALU18X18`. Keep this table only as a reference for the open-source way:

| Resource | Used | Available |
|---|---|---|
| LUT4 cells + ALU (carry) cells | 4,555 + 1,421 = ~5,976 (≈69%, an upper bound: LUT1/ALU can share slices) | 8,640 |
| Flip-flops | 1,988 | 6,480 |
| DSP `MULT9X9` | 8 | 20 18x18 (40 9x9) |
| BSRAM | 6 (4 `SPX9`, 2 `DPX9B`) | 26 |

- **The design needs the DSP blocks to fit.**
- Without them (`make synth-nodsp`), it needs about 9,400 cells. The chip only has 8,640.
- The matrix unit alone, with multipliers built from LUTs, runs at **51 MHz** with the open-source tool nextpnr-gowin.
- It was 27.6 MHz before I added a middle pipeline register (an extra storage step that splits a long job into two shorter ones).
- The open-source tools could not place the full design. This nextpnr-gowin build cannot place `MULT9X9` or `SPX9` on GW1N-9C.
- A real 27 MHz timing report needs Gowin EDA.

### Compared with a Google Coral USB Accelerator

| | This design (Tang Nano 9K @ 27 MHz) | Coral USB Accelerator |
|---|---|---|
| Peak compute | 3.46 GOPS 1-bit, 0.43 GOPS INT8 (counting 1 MAC = 2 ops) | 4 TOPS INT8 (datasheet) |
| Real speed on this MNIST network | 1.26 GOPS: 1.02 M MACs in 1.63 ms | not benchmarked here |
| Number size | 1-bit and INT8, switchable per layer | INT8 only |
| Power | **not measured** (target < 0.5 W) | ~2 W at peak (2 TOPS/W, datasheet) |
| Connection | UART over the on-board USB bridge | USB 3.0 |
| Design | open RTL, re-synthesizable | closed ASIC |

- **GOPS** (billions of math operations per second). **TOPS** is trillions.
- **MAC** (multiply-and-add, one step of a dot product).
- **RTL** (the code that describes the circuit). **ASIC** (a fixed chip you cannot change).
- Mine is about 1,000x (1-bit) to 9,000x (8-bit) slower than Google's Edge TPU at peak.
- It is not trying to win on speed.
- What it wins on: you can open it, change it, and see and pick the mode per layer.
- There is room to improve. Layer 1 uses only 9 of its 64 lanes. Layer 2 uses 144 of 192.

### Where the time goes for one picture

| UART baud | upload (99 B) | compute | reply (4 B) | total |
|---|---|---|---|---|
| 115,200 (default) | 8.59 ms | 1.63 ms | 0.35 ms | ~10.6 ms |
| 1,000,000 | 0.99 ms | 1.63 ms | 0.04 ms | ~2.7 ms |

- **Baud** (how many bits per second the cable sends).
- `make sim-top` measures the compute column. The other columns are just math.
- Most of the time is spent sending the picture, not computing.
- The default `CPB` in `rtl/mpnpu_top.sv` is 234. That gives 115,200 baud at 27 MHz.
- Faster speeds depend on what the board's USB-UART bridge accepts.
- For 1 Mbaud, set `CPB = 27` and pass `--baud` to the PC script.
- I have not tried that on the real board. All my board tests used 115,200 baud.

---

## 4. How can I try it?

### Easiest: the browser demo

**[Open the live demo →](https://9tot-stack.github.io/mpnpu-fpga/)** No install needed.

### On your computer

Install the tools:

```bash
pip install torch brevitas numpy pyserial          # training + host
apt install iverilog verilator                      # or any SystemVerilog simulator
pip install yowasp-yosys                            # optional: resource estimate
```

Then run:

```bash
make train        # ~8 min on 2 CPU cores: trains, folds BN, writes rtl/mem/*.hex and tb/vectors/*.hex
make test         # unit test + MMIO test + full UART-level inference vs golden model
make synth        # Yosys resource estimate for the Tang Nano 9K
make web          # regenerate docs/model.js for the browser demo after retraining
make web-check    # JavaScript demo model vs RTL test vectors (needs Node.js 18+)
```

What each one does:

- `make train` teaches the AI. It takes about 8 minutes on 2 CPU cores.
- `make test` runs the chip in a simulator (software that copies how the chip behaves) and checks every answer.
- `make synth` guesses how much of the FPGA the design needs.
- `make web` updates the browser demo after you retrain.
- `make web-check` checks the browser demo against the chip's answers. It needs Node.js 18+.

Good to know:

- `make test` and `make web-check` run in [GitHub Actions](.github/workflows/ci.yml) on every push.
- The simulations load the weight files from `rtl/mem/`, starting from the folder you are in.
- So run `make` from the project's main folder.
- Or pass `-DMEM_DIR=\"/path/to/rtl/mem/\"` to iverilog.
- Put the MNIST files in `data/` (`train-images-idx3-ubyte.gz`, etc.).

### On the real board

1. Open the `gowin/` folder and read `gowin/README.md`.
2. Build the design and program the board.
3. Then run:

```bash
python3 sw/host_client.py --port /dev/ttyUSB1 --probe
python3 sw/host_client.py --port /dev/ttyUSB1 --mnist data/t10k-images-idx3-ubyte.gz \
                          --labels data/t10k-labels-idx1-ubyte.gz -n 200
```

- The first command asks the board "are you there?".
- The second sends 200 test pictures and counts how many it gets right.

How the PC and board talk (the protocol, or "rules of the conversation"):

- Send `0xA5` + 98 bytes. That is the picture.
- Pixel *i* is bit *i*%8 of byte *i*/8, row by row. A pixel is "on" if it is 128 or brighter.
- The board answers `0x5A, class, cycles_lo, cycles_hi`. Class is the digit. Cycles is how long it thought.
- Send `0xA4` and the board answers `NPU1`. This checks that the board is there.

### What is in each folder

```
rtl/matrix_unit.sv      switchable 1-bit / INT8 matrix unit (the core of the project)
rtl/mpnpu_core.sv       layer sequencer, window gather, pooling, counters, argmax
rtl/mem.sv              BSRAM-style RAM / ROM
rtl/uart.sv, mpnpu_top.sv   UART protocol and Tang Nano 9K top level
rtl/mem/*.hex           generated: weights, thresholds, bias, layer table
sw/train_export.py      Brevitas training, BN folding, packing, export
sw/golden.py            bit-exact integer reference, decoded from the packed memories
sw/host_client.py       PC client
sw/model_config.json    per-layer precision config
tb/                     testbenches and generated test vectors
gowin/                  .cst, .sdc, hand-written .gprj and notes
gowin/reports/          Gowin synthesis, place-and-route, timing and power reports + the bitstream (.fs)
coral_adapter/          memory-mapped wrapper + Coral SoC integration notes
docs/model_report.json  accuracy, sizes, thresholds
docs/index.html         live browser demo (GitHub Pages), with Web Serial support for the real board
docs/mpnpu.js           JavaScript port of the bit-exact golden model used by the demo
docs/model.js           generated by sw/export_web.py: the same memory images the RTL loads
sw/web_check.mjs        checks docs/mpnpu.js against the RTL test vectors
.github/workflows/      CI: RTL simulations and the demo-model check
```

- `rtl/` is the chip design. `sw/` is the PC software. `tb/` is the tests.
- **Golden model** (`sw/golden.py`): my Python reference model. The chip must match it exactly.
- **Testbench** (a test program that runs the simulated chip and checks its answers).

---

## 5. What is proven and what is not?

Here is what I checked, and how.

- **Verified** means I checked it.
- **Measured** means I timed or counted it.
- **Not measured / Not implemented** means it is not done yet.

| Claim | Status | How |
|---|---|---|
| Matrix unit is correct in both modes, incl. mode switching | **Verified (simulation)** | `tb/tb_matrix_unit.sv`: 522 randomized dot products + corner values |
| Full inference is bit-exact vs a Python golden model | **Verified (simulation)**: 300 test images, 0 mismatches (log: `docs/sim_top_300.log`) | `tb/tb_top.sv`: real UART protocol; checks class, all 256 intermediate counts, winning logit per image. `make sim-top` runs 64 images; 300 via `-Ptb_top.NV=300` after `train_export.py --skip-train --n-vectors 300` |
| MNIST accuracy | **Measured**: 96.65% on the full 10,000-image test set | integer golden model (`sw/golden.py`), agrees with the float model on 99.99% of images |
| Compute latency | **Measured in simulation**: 43,934 cycles = **1.63 ms @ 27 MHz** | cycle counter in the core |
| MNIST accuracy on the board | **Measured on hardware**: 964/1000 = 96.4% (first 1000 test images; 99/100 on the first 100) | `sw/host_client.py` over UART; consistent with the 96.65% golden-model figure |
| End-to-end latency < 20 ms | **Measured on hardware** @ 115200 baud: mean 12.3 ms, max 13.0 ms over 1000 images (one earlier 100-image run had a 19.4 ms outlier, likely host/USB jitter); ~2.7 ms @ 1 Mbaud is arithmetic only | `sw/host_client.py` round trip incl. Windows USB serial; on-chip compute reads back as 43,934 cycles |
| Weight storage reduction ≥ 60% | **Met**: 68.7% (packed) / 64.6% (as stored) smaller than all-INT8 | `docs/model_report.json` |
| Fits the GW1NR-9 | **Verified (Gowin EDA V1.9.11.03 Education)**: 38% logic, 4 DSP, 6 BSRAM | [`gowin/reports/mpnpu.rpt.txt`](gowin/reports/mpnpu.rpt.txt); bitstream in [`gowin/reports/mpnpu.fs`](gowin/reports/mpnpu.fs) |
| Timing at 27 MHz for the full design | **Verified (Gowin P&R report)**: Fmax 57.0 MHz, 0 setup / 0 hold violations, worst setup slack +19.5 ns | [`gowin/reports/mpnpu_timing.html`](gowin/reports/mpnpu_timing.html) |
| Runs on a real board | **Verified**: Tang Nano 9K, programmed via SRAM, UART probe and MNIST test pass | see measured rows above |
| Power < 0.5 W | **Not measured**. Gowin's estimate is 33 mW, but that is a tool estimate | no power meter used; estimate in [`gowin/reports/mpnpu.power.html`](gowin/reports/mpnpu.power.html) |
| On-device learning | **Not implemented** | see [Problems and what is next](#6-what-are-the-problems-and-what-is-next) |

In simple words:

- Done: The matrix unit works in both modes. I tested 522 random sums plus tricky edge cases.
- Done: The simulated chip matched my Python golden model on 300 pictures with 0 mistakes.
  - It checks the digit, all 256 middle counts, and the winning score for every picture.
- Done: My golden model gets 96.65% on all 10,000 test pictures.
- Done: The real board got 96.4% on the first 1000 pictures. On the first 100 it got 99.
  - That matches the 96.65% from the golden model.
- Done: One full trip took 12.3 ms on average and 13.0 ms at worst.
  - One earlier test of 100 pictures had one slow trip of 19.4 ms. It was probably a delay on the PC or USB side.
  - The ~2.7 ms at 1 Mbaud is only calculated, not measured.
- Done: Weights use 68.7% less space (64.6% as actually stored).
- Done: It fits on the chip and meets timing at 27 MHz. Worst slack is +19.5 ns (spare time on the slowest path).
- Done: It really runs on a real Tang Nano 9K board.
- Not done: Power use is **not measured**. I had no power meter.
- Not done: Learning on the chip is **not built yet**.

---

## 6. What are the problems and what is next?

Things that are not done or not perfect yet:

- **Power is not measured.**
- **Speeds above 115,200 baud were not tried on the board.**
- **The chip cannot learn by itself yet.**
  - The weights sit in read-only memory, filled from the bitstream.
  - A small version could fine-tune (re-train a little) only layer 3, using a perceptron-style update (a simple rule that adjusts the weights after a wrong answer).
  - That needs three things:
    - a way to write to the weight memory,
    - a small update FSM (finite state machine: a step-by-step controller),
    - and a new UART command to send a labelled picture.
  - Layer 3's 8-bit weights and 32-bit totals already have the right shape for this.
  - Training the 1-bit layers on the chip is not realistic in 58 KB.
- **The input picture is only black and white** (cut at 128).
  - Grey shades are lost. That costs some accuracy compared with an 8-bit-input model.
- **The sequencer only supports one order:** conv, then conv, then dense.
  - Other network shapes need bigger descriptors and a smarter FSM.
- **Layer 1 wastes most of its 64 lanes.**
  - Packing several patches into one beat would use the matrix unit better.

## Design notes: decisions and bugs

### Decisions, and why

- **1-bit for the conv layers, 8-bit for the dense layer.** In an all-8-bit model, conv2 alone is 9,216 of the 11,920 bytes of weights (77%). Making the conv layers 1-bit removes most of the memory. The dense layer is only 2,560 bytes, so keeping it 8-bit costs little.
- **Counting in 4 regions instead of 1.** One count per channel stopped at 88.7%. Four overlapping regions reached 96.65%, for 2.5 KB more weights. (Details in [section 2](#why-the-counting-step-looks-like-this).)
- **Folding BatchNorm into one threshold per channel.** The chip never does a multiply or a decimal number for BatchNorm. It compares the XNOR match count with one whole number. This is exact, so the chip and the Python model give the same answers.
- **An extra pipeline register in the matrix unit.** The popcount tree and the adder tree were the slowest path. A register in the middle of the tree splits it in two. That took the matrix unit from 27.6 MHz to 51 MHz (open-source tools, multipliers in LUTs).
- **The mode only changes when the matrix unit is empty.** The sequencer waits for a layer to finish before it switches, so a 1-bit result can never be mixed into an 8-bit sum.

### Bugs found and fixed

- **Digits 8 and 9 looked like 0 and 1 on the LEDs.** The LEDs showed only the low 3 bits of the answer. The 4th bit went nowhere, and one LED showed "busy", which is lit for 1.6 ms, too short to see. Now LED0 to LED3 show all 4 bits, and the testbench checks the LEDs against the answer for every image. ([c78aafc](https://github.com/9tot-stack/mpnpu-fpga/commit/c78aafc2fea8e7ad2be9efef95361b95cb5e0877), [efa2fd3](https://github.com/9tot-stack/mpnpu-fpga/commit/efa2fd395bee33dec6fd520d063a1132b78a0c18))
- **A failing test still counted as a pass.** Each simulation was piped into `tail`, so `make` saw the exit code of `tail`, which is always success, even when the testbench printed `FAIL`. Now each test's output is saved and `make` fails unless the testbench prints `PASS`. ([7d816bf](https://github.com/9tot-stack/mpnpu-fpga/commit/7d816bf5141104e80a98ef05a26c62c938b75362))
- **The simulations did not run on anyone else's computer.** The path to the weight files was hard-coded to my Windows folder (`K:/FPGA/...`). It is now `rtl/mem/`, relative to the project folder, and Gowin can override it with a macro. ([4236153](https://github.com/9tot-stack/mpnpu-fpga/commit/4236153e8a06f01345f80f21798155a39a759979), [7d816bf](https://github.com/9tot-stack/mpnpu-fpga/commit/7d816bf5141104e80a98ef05a26c62c938b75362))
- **The open-source resource estimate was almost double the real one.** Yosys said 69% of the logic and 8 multipliers. Gowin's own tools placed it in 38% and 4 DSP blocks. The table in [section 3](#how-much-of-the-chip-it-uses) uses the Gowin numbers and keeps Yosys only as a reference.

---

## How it relates to Coral NPU

I read the Coral NPU code to decide how to build on it. Here is what I found:

- `CoreMini` is a big processor core (a 4-wide superscalar RV32IMF core).
  - "Superscalar" means it can run up to 4 instructions at the same time.
  - It has 4 ALUs (math units), an FPU (a unit for decimal-number math), a retirement buffer (a part that puts finished instructions back in order), and large multi-port register files (fast storage boxes many parts can use at once).
- Its default TCMs (fast private memories: 8 KB + 32 KB = 320 Kbit) would use 68% of my chip's BSRAM alone.
- It is much bigger than 8,640 LUT4s. That is my estimate. I did not synthesize it.
- Its FPGA setup targets Lattice Nexus and Vivado, not Gowin.
- Its only matrix engine is the experimental Zvt / VME unit in `hdl/verilog/rvv/design/Zvt/`.
  - It sits behind a full RVV vector backend (a big extra unit for working on lists of numbers).

So what did I do?

- I did **not** put a Coral core on the FPGA.
- My matrix unit works on its own.
- It also comes as a memory-mapped peripheral (`coral_adapter/mpnpu_mmio.sv`).
  - That means a Coral core could control it by reading and writing special memory addresses over its SoC bus (the chip's main data connection).
- How to connect it, and why it is not a drop-in swap for the Zvt lane, is in [`coral_adapter/README.md`](coral_adapter/README.md).
- The adapter is tested on its own only. It has not been built into a Coral SoC (system-on-chip).
- No Coral code is copied into this project.

---

## 7. License

Apache License 2.0, see [`LICENSE`](LICENSE).
