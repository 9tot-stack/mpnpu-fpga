# Gowin build reports and bitstream

These are the unedited output files from my latest Gowin EDA build of this repository's RTL, copied from
my Gowin project folder (`gowin/impl/`, which git ignores).

- **Tool:** Gowin EDA V1.9.11.03 Education
- **Part:** GW1NR-LV9QN88PC6/I5 (Tang Nano 9K), device version C
- **Built:** 4 Dec 2026, 05:54 (UTC+8)
- **Source:** the RTL and `rtl/mem/*.hex` as of commit `efa2fd3` (they have not changed since). The only difference was the `MEM_DIR`
  default, which pointed at my local folder (`K:/FPGA/P1/mpnpu/rtl/mem/`) instead of `rtl/mem/`.

| File | What it is |
|---|---|
| `mpnpu.fs` | The bitstream. Load it with Gowin Programmer (SRAM or embedded flash) to run the design without building it. SHA-256 `0fb44fe49467b9b2b55b8a00d3cfcda5e821462b395cf49fee23139e2ed7a299` |
| `mpnpu.rpt.txt` / `mpnpu.rpt.html` | Place-and-route report: resource usage |
| `mpnpu_timing.html`, `mpnpu.timing_paths` | Timing report: Fmax, slack, the 25 worst paths |
| `mpnpu.power.html` | Gowin's power **estimate** (not a measurement) |
| `mpnpu_syn.rpt.html`, `mpnpu_syn_resource.html` | Synthesis report and per-module resource table |
| `mpnpu_syn.log`, `mpnpu_pnr.log` | Tool logs |

Key numbers from these files:

| | Value | Where |
|---|---|---|
| Logic | 3,249 / 8,640 (38%) | `mpnpu.rpt.txt`, Resource Usage Summary |
| Registers | 1,757 / 6,693 (27%) | same |
| BSRAM | 6 / 26 | same |
| DSP | 4 / 10 | same |
| Fmax (27 MHz constraint) | 56.97 MHz | `mpnpu_timing.html`, Max Frequency Summary |
| Worst setup slack / hold slack | +19.48 ns / +0.708 ns, 0 failing endpoints | `mpnpu_timing.html`, Path Slacks Table |
| Estimated power | 33.1 mW (25.2 mW static + 8.0 mW dynamic) | `mpnpu.power.html` |
