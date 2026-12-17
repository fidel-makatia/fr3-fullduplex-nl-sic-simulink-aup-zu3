`timescale 1ns / 1ps
// =============================================================================
// Module : ibfd_axis_dma_top
// Project: 6G FR3 (8.40 GHz) In-Band Full-Duplex 240-DSP 7th-Order GaN PA
//          Generalized Memory-Polynomial (GMP-56) Digital SIC (`II = 1`)
// Target : Real Digital AUP-ZU3 (AMD Zynq UltraScale+ XCZU3EG-2SFVC784E)
//
// In-Band 2,062-Beat Frame Format on `s_axis` (128 bits = 8 x int16 Q2.13/beat):
//   - Beats 0..13     (  14 beats): 56 complex GMP weights (4 complex/beat)
//   - Beats 14..2061  (2048 beats): 4,096 dual-sample payload beats
//                     {yi1, yr1, xi1, xr1, yi0, yr0, xi0, xr0} unpacked at II=1!
//
// Output Frame Format on `m_axis` (128 bits = 8 x int16 Q2.13/beat):
//   - 1,024 beats (4 cancelled complex full-duplex samples/beat = 4,096 samples
//     = 8,192 int16 words), `m_axis_tlast` on beat 1023, IEEE 802.3 CRC-32.
// =============================================================================

module ibfd_axis_dma_top #(
    parameter integer C_S_AXI_ADDR_WIDTH = 8,
    parameter integer C_S_AXI_DATA_WIDTH = 32
)(
    input  wire                          aclk,
    input  wire                          aresetn,

    input  wire [127:0]                  s_axis_tdata,
    input  wire [15:0]                   s_axis_tkeep,
    input  wire                          s_axis_tvalid,
    output wire                          s_axis_tready,
    input  wire                          s_axis_tlast,

    output wire [127:0]                  m_axis_tdata,
    output wire [15:0]                   m_axis_tkeep,
    output wire                          m_axis_tvalid,
    input  wire                          m_axis_tready,
    output wire                          m_axis_tlast,

    input  wire [C_S_AXI_ADDR_WIDTH-1:0] S_AXI_AWADDR,
    input  wire                          S_AXI_AWVALID,
    output reg                           S_AXI_AWREADY,
    input  wire [C_S_AXI_DATA_WIDTH-1:0] S_AXI_WDATA,
    input  wire [3:0]                    S_AXI_WSTRB,
    input  wire                          S_AXI_WVALID,
    output reg                           S_AXI_WREADY,
    output wire [1:0]                    S_AXI_BRESP,
    output reg                           S_AXI_BVALID,
    input  wire                          S_AXI_BREADY,
    input  wire [C_S_AXI_ADDR_WIDTH-1:0] S_AXI_ARADDR,
    input  wire                          S_AXI_ARVALID,
    output reg                           S_AXI_ARREADY,
    output reg  [C_S_AXI_DATA_WIDTH-1:0] S_AXI_RDATA,
    output wire [1:0]                    S_AXI_RRESP,
    output reg                           S_AXI_RVALID,
    input  wire                          S_AXI_RREADY,

    output wire [3:0]                    pl_led
);

    assign S_AXI_BRESP  = 2'b00;
    assign S_AXI_RRESP  = 2'b00;
    assign m_axis_tkeep = 16'hFFFF;

    reg [15:0] cfg_out_beats;
    reg        soft_clear_pulse;

    reg [127:0] fifo_mem [0:63];
    reg [5:0]   fifo_wptr;
    reg [5:0]   fifo_rptr;
    reg [6:0]   fifo_count;

    reg         unpack_pending;
    wire fifo_almost_full = (fifo_count >= 7'd44);
    assign s_axis_tready  = aresetn && (!fifo_almost_full) && (!unpack_pending);

    wire s_fire = s_axis_tvalid && s_axis_tready;
    wire m_fire = m_axis_tvalid && m_axis_tready;

    // -------------------------------------------------------------------------
    // 1. 14-Beat Weight Loader & II=1 Dual-Sample Payload Serializer
    // -------------------------------------------------------------------------
    reg [11:0]        beat_idx;
    reg signed [15:0] w_re [0:55];
    reg signed [15:0] w_im [0:55];

    reg signed [15:0] pend_xr, pend_xi, pend_yr, pend_yi;
    reg               pend_last_beat;

    reg               dut_valid_in_r;
    reg signed [15:0] dut_xr_r, dut_xi_r, dut_yr_r, dut_yi_r;

    integer k;
    always @(posedge aclk) begin
        if (!aresetn || soft_clear_pulse) begin
            beat_idx       <= 12'd0;
            unpack_pending <= 1'b0;
            pend_last_beat <= 1'b0;
            dut_valid_in_r <= 1'b0;
            dut_xr_r <= 16'sd0; dut_xi_r <= 16'sd0; dut_yr_r <= 16'sd0; dut_yi_r <= 16'sd0;
            pend_xr  <= 16'sd0; pend_xi  <= 16'sd0; pend_yr  <= 16'sd0; pend_yi  <= 16'sd0;
            for (k = 0; k < 56; k = k + 1) begin
                w_re[k] <= 16'sd0;
                w_im[k] <= 16'sd0;
            end
        end else begin
            dut_valid_in_r <= 1'b0;
            if (unpack_pending) begin
                // Emit 2nd sample of dual-sample beat at uninterrupted II = 1!
                dut_valid_in_r <= 1'b1;
                dut_xr_r       <= pend_xr;
                dut_xi_r       <= pend_xi;
                dut_yr_r       <= pend_yr;
                dut_yi_r       <= pend_yi;
                unpack_pending <= 1'b0;
                if (pend_last_beat)
                    beat_idx <= 12'd0;
                else
                    beat_idx <= beat_idx + 12'd1;
            end else if (s_fire) begin
                if (beat_idx < 12'd14) begin
                    w_re[{beat_idx[3:0], 2'd0}] <= $signed(s_axis_tdata[ 15:  0]);
                    w_im[{beat_idx[3:0], 2'd0}] <= $signed(s_axis_tdata[ 31: 16]);
                    w_re[{beat_idx[3:0], 2'd1}] <= $signed(s_axis_tdata[ 47: 32]);
                    w_im[{beat_idx[3:0], 2'd1}] <= $signed(s_axis_tdata[ 63: 48]);
                    w_re[{beat_idx[3:0], 2'd2}] <= $signed(s_axis_tdata[ 79: 64]);
                    w_im[{beat_idx[3:0], 2'd2}] <= $signed(s_axis_tdata[ 95: 80]);
                    w_re[{beat_idx[3:0], 2'd3}] <= $signed(s_axis_tdata[111: 96]);
                    w_im[{beat_idx[3:0], 2'd3}] <= $signed(s_axis_tdata[127:112]);
                    beat_idx <= beat_idx + 12'd1;
                end else begin
                    // Emit 1st sample immediately & stage 2nd sample for next clock!
                    dut_valid_in_r <= 1'b1;
                    dut_xr_r       <= $signed(s_axis_tdata[ 15:  0]);
                    dut_xi_r       <= $signed(s_axis_tdata[ 31: 16]);
                    dut_yr_r       <= $signed(s_axis_tdata[ 47: 32]);
                    dut_yi_r       <= $signed(s_axis_tdata[ 63: 48]);

                    pend_xr        <= $signed(s_axis_tdata[ 79: 64]);
                    pend_xi        <= $signed(s_axis_tdata[ 95: 80]);
                    pend_yr        <= $signed(s_axis_tdata[111: 96]);
                    pend_yi        <= $signed(s_axis_tdata[127:112]);
                    pend_last_beat <= (s_axis_tlast || (beat_idx == 12'd2061));
                    unpack_pending <= 1'b1;
                end
            end
        end
    end

    // -------------------------------------------------------------------------
    // 2. Simulink HDL Coder Generated 12-Stage 238-DSP48E2 GMP-56 SIC Core
    // -------------------------------------------------------------------------
    wire               dut_ce_out;
    wire               dut_valid_out;
    wire signed [15:0] dut_clean_re, dut_clean_im;

    IBFD_NL_SIC_240DSP_DUT u_ibfd_240dsp_core (
        .clk             (aclk),
        .reset           ((!aresetn) || soft_clear_pulse),
        .clk_enable      (1'b1),
        .valid_in        (dut_valid_in_r),
        .x_tx_re_s16     (dut_xr_r),
        .x_tx_im_s16     (dut_xi_r),
        .y_rx_re_s16     (dut_yr_r),
        .y_rx_im_s16     (dut_yi_r),
        .w_gmp_re_s16_0  (w_re[0]),  .w_gmp_re_s16_1  (w_re[1]),  .w_gmp_re_s16_2  (w_re[2]),  .w_gmp_re_s16_3  (w_re[3]),
        .w_gmp_re_s16_4  (w_re[4]),  .w_gmp_re_s16_5  (w_re[5]),  .w_gmp_re_s16_6  (w_re[6]),  .w_gmp_re_s16_7  (w_re[7]),
        .w_gmp_re_s16_8  (w_re[8]),  .w_gmp_re_s16_9  (w_re[9]),  .w_gmp_re_s16_10 (w_re[10]), .w_gmp_re_s16_11 (w_re[11]),
        .w_gmp_re_s16_12 (w_re[12]), .w_gmp_re_s16_13 (w_re[13]), .w_gmp_re_s16_14 (w_re[14]), .w_gmp_re_s16_15 (w_re[15]),
        .w_gmp_re_s16_16 (w_re[16]), .w_gmp_re_s16_17 (w_re[17]), .w_gmp_re_s16_18 (w_re[18]), .w_gmp_re_s16_19 (w_re[19]),
        .w_gmp_re_s16_20 (w_re[20]), .w_gmp_re_s16_21 (w_re[21]), .w_gmp_re_s16_22 (w_re[22]), .w_gmp_re_s16_23 (w_re[23]),
        .w_gmp_re_s16_24 (w_re[24]), .w_gmp_re_s16_25 (w_re[25]), .w_gmp_re_s16_26 (w_re[26]), .w_gmp_re_s16_27 (w_re[27]),
        .w_gmp_re_s16_28 (w_re[28]), .w_gmp_re_s16_29 (w_re[29]), .w_gmp_re_s16_30 (w_re[30]), .w_gmp_re_s16_31 (w_re[31]),
        .w_gmp_re_s16_32 (w_re[32]), .w_gmp_re_s16_33 (w_re[33]), .w_gmp_re_s16_34 (w_re[34]), .w_gmp_re_s16_35 (w_re[35]),
        .w_gmp_re_s16_36 (w_re[36]), .w_gmp_re_s16_37 (w_re[37]), .w_gmp_re_s16_38 (w_re[38]), .w_gmp_re_s16_39 (w_re[39]),
        .w_gmp_re_s16_40 (w_re[40]), .w_gmp_re_s16_41 (w_re[41]), .w_gmp_re_s16_42 (w_re[42]), .w_gmp_re_s16_43 (w_re[43]),
        .w_gmp_re_s16_44 (w_re[44]), .w_gmp_re_s16_45 (w_re[45]), .w_gmp_re_s16_46 (w_re[46]), .w_gmp_re_s16_47 (w_re[47]),
        .w_gmp_re_s16_48 (w_re[48]), .w_gmp_re_s16_49 (w_re[49]), .w_gmp_re_s16_50 (w_re[50]), .w_gmp_re_s16_51 (w_re[51]),
        .w_gmp_re_s16_52 (w_re[52]), .w_gmp_re_s16_53 (w_re[53]), .w_gmp_re_s16_54 (w_re[54]), .w_gmp_re_s16_55 (w_re[55]),
        .w_gmp_im_s16_0  (w_im[0]),  .w_gmp_im_s16_1  (w_im[1]),  .w_gmp_im_s16_2  (w_im[2]),  .w_gmp_im_s16_3  (w_im[3]),
        .w_gmp_im_s16_4  (w_im[4]),  .w_gmp_im_s16_5  (w_im[5]),  .w_gmp_im_s16_6  (w_im[6]),  .w_gmp_im_s16_7  (w_im[7]),
        .w_gmp_im_s16_8  (w_im[8]),  .w_gmp_im_s16_9  (w_im[9]),  .w_gmp_im_s16_10 (w_im[10]), .w_gmp_im_s16_11 (w_im[11]),
        .w_gmp_im_s16_12 (w_im[12]), .w_gmp_im_s16_13 (w_im[13]), .w_gmp_im_s16_14 (w_im[14]), .w_gmp_im_s16_15 (w_im[15]),
        .w_gmp_im_s16_16 (w_im[16]), .w_gmp_im_s16_17 (w_im[17]), .w_gmp_im_s16_18 (w_im[18]), .w_gmp_im_s16_19 (w_im[19]),
        .w_gmp_im_s16_20 (w_im[20]), .w_gmp_im_s16_21 (w_im[21]), .w_gmp_im_s16_22 (w_im[22]), .w_gmp_im_s16_23 (w_im[23]),
        .w_gmp_im_s16_24 (w_im[24]), .w_gmp_im_s16_25 (w_im[25]), .w_gmp_im_s16_26 (w_im[26]), .w_gmp_im_s16_27 (w_im[27]),
        .w_gmp_im_s16_28 (w_im[28]), .w_gmp_im_s16_29 (w_im[29]), .w_gmp_im_s16_30 (w_im[30]), .w_gmp_im_s16_31 (w_im[31]),
        .w_gmp_im_s16_32 (w_im[32]), .w_gmp_im_s16_33 (w_im[33]), .w_gmp_im_s16_34 (w_im[34]), .w_gmp_im_s16_35 (w_im[35]),
        .w_gmp_im_s16_36 (w_im[36]), .w_gmp_im_s16_37 (w_im[37]), .w_gmp_im_s16_38 (w_im[38]), .w_gmp_im_s16_39 (w_im[39]),
        .w_gmp_im_s16_40 (w_im[40]), .w_gmp_im_s16_41 (w_im[41]), .w_gmp_im_s16_42 (w_im[42]), .w_gmp_im_s16_43 (w_im[43]),
        .w_gmp_im_s16_44 (w_im[44]), .w_gmp_im_s16_45 (w_im[45]), .w_gmp_im_s16_46 (w_im[46]), .w_gmp_im_s16_47 (w_im[47]),
        .w_gmp_im_s16_48 (w_im[48]), .w_gmp_im_s16_49 (w_im[49]), .w_gmp_im_s16_50 (w_im[50]), .w_gmp_im_s16_51 (w_im[51]),
        .w_gmp_im_s16_52 (w_im[52]), .w_gmp_im_s16_53 (w_im[53]), .w_gmp_im_s16_54 (w_im[54]), .w_gmp_im_s16_55 (w_im[55]),
        .ce_out          (dut_ce_out),
        .valid_out       (dut_valid_out),
        .y_clean_re_s16  (dut_clean_re),
        .y_clean_im_s16  (dut_clean_im)
    );

    // -------------------------------------------------------------------------
    // 3. 4-Sample -> 128-Bit Output Packer & 64-Deep Elastic Output FIFO
    // -------------------------------------------------------------------------
    reg [1:0]  pack_idx;
    reg [95:0] pack_stg;
    reg        pack_push;
    reg [127:0] pack_word128;

    always @(posedge aclk) begin
        if (!aresetn || soft_clear_pulse) begin
            pack_idx     <= 2'd0;
            pack_stg     <= 96'd0;
            pack_push    <= 1'b0;
            pack_word128 <= 128'd0;
        end else begin
            pack_push <= 1'b0;
            if (dut_valid_out) begin
                case (pack_idx)
                    2'd0: begin pack_stg[31:0]  <= {dut_clean_im, dut_clean_re}; pack_idx <= 2'd1; end
                    2'd1: begin pack_stg[63:32] <= {dut_clean_im, dut_clean_re}; pack_idx <= 2'd2; end
                    2'd2: begin pack_stg[95:64] <= {dut_clean_im, dut_clean_re}; pack_idx <= 2'd3; end
                    2'd3: begin
                        pack_word128 <= {dut_clean_im, dut_clean_re, pack_stg};
                        pack_push    <= 1'b1;
                        pack_idx     <= 2'd0;
                    end
                endcase
            end
        end
    end

    reg [15:0] pkt_out_cnt;
    assign m_axis_tvalid = (fifo_count != 7'd0);
    assign m_axis_tdata  = fifo_mem[fifo_rptr];
    assign m_axis_tlast  = m_axis_tvalid && (pkt_out_cnt == (cfg_out_beats - 16'd1));

    wire fifo_push = pack_push && (fifo_count < 7'd64);
    wire fifo_pop  = m_fire;

    always @(posedge aclk) begin
        if (!aresetn || soft_clear_pulse) begin
            fifo_wptr   <= 6'd0;
            fifo_rptr   <= 6'd0;
            fifo_count  <= 7'd0;
            pkt_out_cnt <= 16'd0;
        end else begin
            if (fifo_push) begin
                fifo_mem[fifo_wptr] <= pack_word128;
                fifo_wptr <= fifo_wptr + 6'd1;
            end
            if (fifo_pop) begin
                fifo_rptr <= fifo_rptr + 6'd1;
                if (pkt_out_cnt == (cfg_out_beats - 16'd1))
                    pkt_out_cnt <= 16'd0;
                else
                    pkt_out_cnt <= pkt_out_cnt + 16'd1;
            end
            case ({fifo_push, fifo_pop})
                2'b10: fifo_count <= fifo_count + 7'd1;
                2'b01: fifo_count <= fifo_count - 7'd1;
                default: fifo_count <= fifo_count;
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // 4. IEEE 802.3 32-Bit/Clock Streaming CRC-32 (<1.2 ns path!) & Cycle Telemetry
    // -------------------------------------------------------------------------
    function [31:0] next_crc32_32b;
        input [31:0] crc_in;
        input [31:0] data_32;
        reg   [31:0] c;
        reg   [7:0]  b_val;
        integer      bi, ki;
        begin
            c = crc_in;
            for (bi = 0; bi < 4; bi = bi + 1) begin
                b_val = data_32[bi*8 +: 8];
                c = c ^ {24'd0, b_val};
                for (ki = 0; ki < 8; ki = ki + 1)
                    c = c[0] ? ((c >> 1) ^ 32'hEDB88320) : (c >> 1);
            end
            next_crc32_32b = c;
        end
    endfunction

    reg [31:0] in_beats_cnt, out_beats_cnt, active_cycles_cnt, crc32_state;
    reg        timer_run, done_sticky;

    always @(posedge aclk) begin
        if (!aresetn || soft_clear_pulse) begin
            in_beats_cnt      <= 32'd0;
            out_beats_cnt     <= 32'd0;
            active_cycles_cnt <= 32'd0;
            timer_run         <= 1'b0;
            done_sticky       <= 1'b0;
            crc32_state       <= 32'hFFFF_FFFF;
        end else begin
            if (s_fire) begin
                in_beats_cnt <= in_beats_cnt + 32'd1;
                if (!timer_run && !done_sticky) begin
                    timer_run         <= 1'b1;
                    active_cycles_cnt <= 32'd1;
                end
            end
            if (timer_run) begin
                if (m_fire && m_axis_tlast) begin
                    timer_run   <= 1'b0;
                    done_sticky <= 1'b1;
                end else if (!(s_fire && (in_beats_cnt == 32'd0))) begin
                    active_cycles_cnt <= active_cycles_cnt + 32'd1;
                end
            end
            if (dut_valid_out) begin
                crc32_state <= next_crc32_32b(crc32_state, {dut_clean_im, dut_clean_re});
            end
            if (m_fire) begin
                out_beats_cnt <= out_beats_cnt + 32'd1;
            end
        end
    end

    wire [31:0] stream_crc32_final = ~crc32_state;

    // -------------------------------------------------------------------------
    // 5. AXI4-Lite Slave Register Map (@ 0x8000_0000)
    // -------------------------------------------------------------------------
    reg [C_S_AXI_ADDR_WIDTH-1:0] awaddr_lat;
    reg                          aw_got, w_got;
    reg [C_S_AXI_DATA_WIDTH-1:0] wdata_lat;

    always @(posedge aclk) begin
        if (!aresetn) begin
            S_AXI_AWREADY <= 1'b0; S_AXI_WREADY <= 1'b0; S_AXI_BVALID <= 1'b0;
            S_AXI_ARREADY <= 1'b0; S_AXI_RVALID <= 1'b0; S_AXI_RDATA  <= 32'd0;
            aw_got <= 1'b0; w_got <= 1'b0; awaddr_lat <= 8'd0; wdata_lat <= 32'd0;
            soft_clear_pulse <= 1'b0;
            cfg_out_beats    <= 16'd1024;
        end else begin
            soft_clear_pulse <= 1'b0;
            S_AXI_AWREADY    <= 1'b0;
            S_AXI_WREADY     <= 1'b0;

            if (S_AXI_AWVALID && !aw_got && !S_AXI_BVALID) begin
                S_AXI_AWREADY <= 1'b1; awaddr_lat <= S_AXI_AWADDR; aw_got <= 1'b1;
            end
            if (S_AXI_WVALID && !w_got && !S_AXI_BVALID) begin
                S_AXI_WREADY <= 1'b1; wdata_lat <= S_AXI_WDATA; w_got <= 1'b1;
            end
            if (aw_got && w_got && !S_AXI_BVALID) begin
                case (awaddr_lat[7:2])
                    6'h00: soft_clear_pulse <= wdata_lat[0];
                    6'h02: cfg_out_beats    <= wdata_lat[15:0];
                    default: ;
                endcase
                aw_got <= 1'b0; w_got <= 1'b0; S_AXI_BVALID <= 1'b1;
            end else if (S_AXI_BVALID && S_AXI_BREADY) begin
                S_AXI_BVALID <= 1'b0;
            end

            S_AXI_ARREADY <= 1'b0;
            if (S_AXI_ARVALID && !S_AXI_RVALID && !S_AXI_ARREADY) begin
                S_AXI_ARREADY <= 1'b1;
                S_AXI_RVALID  <= 1'b1;
                case (S_AXI_ARADDR[7:2])
                    6'h00: S_AXI_RDATA <= 32'd0;
                    6'h01: S_AXI_RDATA <= {17'd0, fifo_count, 5'd0, done_sticky, s_axis_tready, timer_run};
                    6'h02: S_AXI_RDATA <= {16'd0, cfg_out_beats};
                    6'h03: S_AXI_RDATA <= active_cycles_cnt;
                    6'h04: S_AXI_RDATA <= 32'h1BFD_0840;
                    6'h05: S_AXI_RDATA <= in_beats_cnt;
                    6'h06: S_AXI_RDATA <= out_beats_cnt;
                    6'h07: S_AXI_RDATA <= stream_crc32_final;
                    default: S_AXI_RDATA <= 32'hDEAD_BEEF;
                endcase
            end else if (S_AXI_RVALID && S_AXI_RREADY) begin
                S_AXI_RVALID <= 1'b0;
            end
        end
    end

    reg [23:0] hb_cnt;
    always @(posedge aclk) begin
        if (!aresetn) hb_cnt <= 24'd0;
        else          hb_cnt <= hb_cnt + 24'd1;
    end
    assign pl_led = {hb_cnt[23], done_sticky, timer_run, (stream_crc32_final != 32'd0)};

endmodule
