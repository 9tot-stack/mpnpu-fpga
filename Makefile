# SPDX-License-Identifier: Apache-2.0
# Run from the project root (the $readmemh paths are relative to it).
RTL  = rtl/mem.sv rtl/matrix_unit.sv rtl/uart.sv rtl/mpnpu_core.sv rtl/mpnpu_top.sv
PY  ?= python3

.PHONY: all train test sim-unit sim-mmio sim-top synth synth-nodsp web web-check clean
all: test

build:
	mkdir -p build

train:                     ## train + fold + export weights/thresholds/layer table + test vectors (~8 min on 2 CPU cores)
	$(PY) -W ignore sw/train_export.py --epochs 24 --lr 2e-3 --logit-scale 10 --bs 128

sim-unit: | build          ## randomised check of the 1-bit / INT8 matrix unit
	iverilog -g2012 -o build/tb_mu rtl/matrix_unit.sv tb/tb_matrix_unit.sv && vvp build/tb_mu | tee build/sim-unit.log | tail -3 && grep -qx PASS build/sim-unit.log

sim-mmio: | build          ## Coral-style register wrapper
	iverilog -g2012 -o build/tb_mmio rtl/matrix_unit.sv coral_adapter/mpnpu_mmio.sv tb/tb_mmio.sv && vvp build/tb_mmio | tee build/sim-mmio.log | tail -3 && grep -qx PASS build/sim-mmio.log

sim-top: | build           ## full UART->inference->UART run, bit-exact against sw/golden.py (about 1 min)
	iverilog -g2012 -o build/tb_top $(RTL) tb/tb_top.sv && vvp build/tb_top | tee build/sim-top.log | tail -8 && grep -qx PASS build/sim-top.log

test: sim-unit sim-mmio sim-top

synth: | build             ## Yosys synth_gowin (infers MULT9X9 DSPs + BSRAM) -> resource report in build/yosys.log
	yowasp-yosys -q -l build/yosys.log -p "read_verilog -sv $(RTL); synth_gowin -top mpnpu_top -json build/mpnpu.json; stat"
	@grep -E "^ +[0-9]+ +(MULT9X9|SPX9|DPX9B|ALU|LUT[1-4]|DFF)" build/yosys.log | tail -12

synth-nodsp: | build       ## same, multipliers in LUTs
	yowasp-yosys -q -l build/yosys_nodsp.log -p "read_verilog -sv $(RTL); synth_gowin -nodsp -top mpnpu_top -json build/mpnpu_nodsp.json; stat"

web:                       ## regenerate docs/model.js (weights for the browser demo) from rtl/mem/*.hex
	$(PY) sw/export_web.py

web-check:                 ## JavaScript port of the golden model must match the RTL test vectors bit for bit
	node sw/web_check.mjs

# NOTE: the open-source nextpnr-gowin build tested here cannot place the DSP (MULT9X9) or the SPX9
# BSRAM primitives on GW1N-9C, so a bitstream is produced with the Gowin EDA project in gowin/.
clean:
	rm -f build/*.json build/tb_* build/*.log
