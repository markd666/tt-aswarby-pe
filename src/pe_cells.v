/*
 * Storage helpers: clock gate, latch write pulse and resettable latch bank.
 * LibreLane defines SCL_<library>; anything else gets the behavioural versions.
 *
 * Copyright (c) 2026 Mark Shilton
 * SPDX-License-Identifier: Apache-2.0
 */

`default_nettype none

// gclk is high for the first half of the clock after a cycle in which en is 1.
module pe_icg (
    input  wire clk,
    input  wire en,
    output wire gclk
);
`ifdef SCL_sg13cmos5l_stdcell
  (* keep *) sg13cmos5l_lgcp_1 u_icg (.CLK(clk), .GATE(en), .GCLK(gclk));
`else
  reg en_l;
  /* verilator lint_off LATCH */
  always @* if (!clk) en_l = en;
  /* verilator lint_on LATCH */
  assign gclk = clk & en_l;
`endif
endmodule

// g is high for the second half of a clock in which on = sel = 1. `on` must come
// from registers clocked by clk, so it can only move while clk is high and the
// output is held low; sel must be stable whenever `on` is set.
module pe_pulse (
    input  wire clk,
    input  wire on,
    input  wire sel,
    output wire g
);
`ifdef SCL_sg13cmos5l_stdcell
  (* keep *) sg13cmos5l_nor3_1 u_p (.A(clk), .B(~on), .C(~sel), .Y(g));
`else
  assign g = ~(clk | ~on | ~sel);
`endif
endmodule

// Transparent while g is high. The cell resets to 0, so bits that default to 1
// are stored inverted.
module pe_latch #(
    parameter W = 8,
    parameter [W-1:0] INIT = {W{1'b0}}
) (
    input  wire         g,
    input  wire         rst_n,
    input  wire [W-1:0] d,
    output wire [W-1:0] q
);
`ifdef SCL_sg13cmos5l_stdcell
  // Named cells, so that src/pe.sdc can find them.
  wire [W-1:0] s;
  genvar i;
  generate for (i = 0; i < W; i = i + 1) begin : b
    (* keep *) sg13cmos5l_dlhrq_1 u_l (.D(d[i] ^ INIT[i]), .GATE(g), .RESET_B(rst_n), .Q(s[i]));
  end endgenerate
`else
  reg [W-1:0] s;
  /* verilator lint_off LATCH */
  always @*
    if (!rst_n) s = {W{1'b0}};
    else if (g) s = d ^ INIT;
  /* verilator lint_on LATCH */
`endif
  assign q = s ^ INIT;
endmodule

// One named driver per bit, for the SRAM's widely spaced data pins: the resizer
// otherwise leaves their edges slower than the macro's library covers.
module pe_drive #(
    parameter W = 8
) (
    input  wire [W-1:0] a,
    output wire [W-1:0] x
);
`ifdef SCL_sg13cmos5l_stdcell
  genvar i;
  generate for (i = 0; i < W; i = i + 1) begin : b
    (* keep *) sg13cmos5l_buf_4 u_b (.A(a[i]), .X(x[i]));
  end endgenerate
`else
  assign x = a;
`endif
endmodule

// Ripple adder, one cell row per bit. Chained adders that shift by one bit overlap
// their carries, so each costs about one bit of delay.
module pe_add #(
    parameter W = 35
) (
    input  wire [W-1:0] a,
    input  wire [W-1:0] b,
    output wire [W-1:0] s
);
  wire [W:0] c;
  assign c[0] = 1'b0;
  genvar i;
  generate for (i = 0; i < W; i = i + 1) begin : fa
    wire p = a[i] ^ b[i];
    assign s[i]   = p ^ c[i];
    assign c[i+1] = p ? c[i] : b[i];
  end endgenerate
  wire _unused = c[W];
endmodule
