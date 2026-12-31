/*
 * pe_cfg - eleven config bytes, loaded in order by LOAD_CFG.
 * Byte layout: GoldenPe.cfg_bytes() in model/pe_golden.py. Any other command
 * returns the write pointer to byte 0.
 *
 * Copyright (c) 2026 Mark Shilton
 * SPDX-License-Identifier: Apache-2.0
 */

`default_nettype none

module pe_cfg (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        en,
    input  wire        is_cfg,
    input  wire [7:0]  data,
    output reg  [15:0] m0,
    output reg  [4:0]  n,
    output reg         act,
    output reg  [7:0]  zp, qmin, qmax, q3, q6,
    output reg  [15:0] mhs,
    output reg  [4:0]  nhs
);
  reg [3:0] ptr;
  always @(posedge clk or negedge rst_n)
    if (!rst_n) begin
      ptr <= 4'd0;
      m0 <= 16'h4000; n <= 5'd0; act <= 1'b0; zp <= 8'd0;
      qmin <= 8'h80; qmax <= 8'h7F; q3 <= 8'd0; q6 <= 8'd0;
      mhs <= 16'h4000; nhs <= 5'd0;
    end else if (en) begin
      ptr <= (is_cfg && ptr != 4'd10) ? ptr + 4'd1 : 4'd0;
      if (is_cfg)
        case (ptr)
          4'd0:  m0[7:0]   <= data;
          4'd1:  m0[15:8]  <= data;
          4'd2:  {act, n}  <= data[5:0];
          4'd3:  zp        <= data;
          4'd4:  qmin      <= data;
          4'd5:  qmax      <= data;
          4'd6:  q3        <= data;
          4'd7:  q6        <= data;
          4'd8:  mhs[7:0]  <= data;
          4'd9:  mhs[15:8] <= data;
          default: nhs     <= data[4:0];
        endcase
    end
endmodule
