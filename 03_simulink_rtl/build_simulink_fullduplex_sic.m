%% ========================================================================
%  Project #3 (Repo #7): 6G FR3 (8.40 GHz) In-Band Full-Duplex 240-DSP
%  7th-Order GaN PA Generalized Memory-Polynomial (GMP-56) Digital
%  Self-Interference Canceller (`IBFD_NL_SIC_240DSP_DUT`) — Simulink + RTL
%  ========================================================================
%  Hardware Datapath Architecture (`IBFD_NL_SIC_240DSP_DUT`):
%    - Precision      : Q2.13 signed 16-bit fixed-point (`fixdt(1,16,0)`, 1.0 = 8192)
%    - Pipeline Depth : 12 synchronous register stages (`PREG`-pipelined), II = 1
%                       (cancels 1 complete 122.88 Msps / 100 MHz full-duplex
%                       baseband sample EVERY clock cycle!)
%    - Hardware DSPs  : 238 signed 16x16 multipliers (~238-240 `DSP48E2` slices =
%                       66.1%-66.7% of Zynq UltraScale+ XCZU3EG):
%                         *   4 DSPs: Envelope Power Ladder (`|x|^2`, `|x|^4`, `|x|^6`)
%                         *  10 DSPs: Aligned & Cross-Lag Nonlinear Basis Generators
%                                     (`u3`, `u5`, `u7`, `c3_lead`, `c3_lag`)
%                         * 224 DSPs: 56-Tap Parallel Complex Volterra Inner-Product
%                                     Engine (`56 x 4` = `224` `DSP48E2`s) with 2-stage
%                                     pipelined reduction tree (`8 -> 7`)
%    - Verification   : Simulates all 4,096 complex full-duplex samples (`8,192`
%                       int16 I/Q outputs) and asserts `0 / 8,192` bit mismatches.
%  ========================================================================

clear; clc; close all;

projRoot  = fileparts(fileparts(mfilename('fullpath')));
sionnaDir = fullfile(projRoot, '02_sionna_fullduplex', 'export');
workDir   = fullfile(projRoot, '03_simulink_rtl');
exportDir = fullfile(workDir, 'export');
hdlDir    = fullfile(workDir, 'hdlsrc');
if ~exist(exportDir, 'dir'), mkdir(exportDir); end
if ~exist(hdlDir, 'dir'),    mkdir(hdlDir);    end
cd(workDir);

fprintf('[Simulink-IBFD] Loading Stage 2 Q2.13 128-bit AXI-DMA stimulus & golden cancelled outputs...\n');
axisTx = int16(readmatrix(fullfile(sionnaDir, 'axis_dma_ibfd_tx_2062x8_s16.csv')));
goldRx = int16(readmatrix(fullfile(sionnaDir, 'golden_ibfd_clean_rx_1024x8_s16.csv')));

N_SAMPLES = 4096;
assert(size(axisTx, 1) == 2062 && size(axisTx, 2) == 8, 'Unexpected axisTx shape');
assert(size(goldRx, 1) == 1024 && size(goldRx, 2) == 8, 'Unexpected goldRx shape');

% Unpack 56 complex GMP weights from header beats 1..14
wr_vec = int16(zeros(1, 56));
wi_vec = int16(zeros(1, 56));
for b = 0:13
    bRow = axisTx(b + 1, :);
    for c = 0:3
        k = b*4 + c + 1;
        wr_vec(k) = bRow(2*c + 1);
        wi_vec(k) = bRow(2*c + 2);
    end
end

% Unpack 4,096 dual-sample payload beats (beats 15..2062)
xr_in = int16(zeros(N_SAMPLES, 1));
xi_in = int16(zeros(N_SAMPLES, 1));
yr_in = int16(zeros(N_SAMPLES, 1));
yi_in = int16(zeros(N_SAMPLES, 1));
for p = 0:2047
    bRow = axisTx(14 + p + 1, :);
    s0 = 2*p + 1;
    s1 = 2*p + 2;
    xr_in(s0) = bRow(1); xi_in(s0) = bRow(2); yr_in(s0) = bRow(3); yi_in(s0) = bRow(4);
    xr_in(s1) = bRow(5); xi_in(s1) = bRow(6); yr_in(s1) = bRow(7); yi_in(s1) = bRow(8);
end

gold_re = int16(zeros(N_SAMPLES, 1));
gold_im = int16(zeros(N_SAMPLES, 1));
for b = 0:1023
    bRow = goldRx(b + 1, :);
    for c = 0:3
        s = b*4 + c + 1;
        gold_re(s) = bRow(2*c + 1);
        gold_im(s) = bRow(2*c + 2);
    end
end

nFlush = 32;
nTotal = N_SAMPLES + nFlush;
tVec   = (0:nTotal-1)';

valIn = false(nTotal, 1);
xri   = int16(zeros(nTotal, 1)); xii = int16(zeros(nTotal, 1));
yri   = int16(zeros(nTotal, 1)); yii = int16(zeros(nTotal, 1));
valIn(1:N_SAMPLES) = true;
xri(1:N_SAMPLES)   = xr_in;
xii(1:N_SAMPLES)   = xi_in;
yri(1:N_SAMPLES)   = yr_in;
yii(1:N_SAMPLES)   = yi_in;

wri = repmat(wr_vec, nTotal, 1);
wii = repmat(wi_vec, nTotal, 1);

ts_valid = timeseries(valIn, tVec);
ts_xr    = timeseries(fi(xri, 1, 16, 0), tVec);
ts_xi    = timeseries(fi(xii, 1, 16, 0), tVec);
ts_yr    = timeseries(fi(yri, 1, 16, 0), tVec);
ts_yi    = timeseries(fi(yii, 1, 16, 0), tVec);
ts_wr    = timeseries(fi(wri, 1, 16, 0), tVec);
ts_wi    = timeseries(fi(wii, 1, 16, 0), tVec);

%% 2. Programmatically Build Hierarchical 240-DSP Simulink Model (`ibfd_nl_sic_240dsp.slx`)
mdl = 'ibfd_nl_sic_240dsp';
if bdIsLoaded(mdl), close_system(mdl, 0); end
slxPath = fullfile(workDir, [mdl '.slx']);
if exist(slxPath, 'file'), delete(slxPath); end

new_system(mdl);
load_system(mdl);

set_param(mdl, ...
    'SolverType', 'Fixed-step', ...
    'Solver', 'FixedStepDiscrete', ...
    'FixedStep', '1', ...
    'StartTime', '0', ...
    'StopTime', num2str(nTotal - 1), ...
    'SingleTaskRateTransMsg', 'none', ...
    'AlgebraicLoopMsg', 'error');

try
    hdlsetup(mdl);
catch
end
set_param(mdl, 'StopTime', num2str(nTotal - 1), 'FixedStep', '1');

inSpecs = {
    'stim_valid', 'ts_valid', 'valid_in';
    'stim_xr',    'ts_xr',    'x_tx_re_s16';
    'stim_xi',    'ts_xi',    'x_tx_im_s16';
    'stim_yr',    'ts_yr',    'y_rx_re_s16';
    'stim_yi',    'ts_yi',    'y_rx_im_s16';
    'stim_wr',    'ts_wr',    'w_gmp_re_s16';
    'stim_wi',    'ts_wi',    'w_gmp_im_s16';
};

dut = [mdl '/IBFD_NL_SIC_240DSP_DUT'];
add_block('simulink/Ports & Subsystems/Subsystem', dut, 'Position', [260, 40, 640, 460]);
Simulink.SubSystem.deleteContents(dut);

for k = 1:size(inSpecs, 1)
    yTop = 40 + 55*(k-1);
    add_block('simulink/Sources/From Workspace', [mdl '/' inSpecs{k,1}], ...
        'VariableName', inSpecs{k,2}, 'SampleTime', '1', 'Interpolate', 'off', ...
        'OutputAfterFinalValue', 'Holding final value', 'Position', [40, yTop, 175, yTop+26]);
    add_block('simulink/Sources/In1', [dut '/' inSpecs{k,3}], 'Position', [25, yTop, 60, yTop+18]);
end

% ---- Stage A (Cycles 0->8): 14-DSP Envelope Power Ladder & 56-Basis Delay Bank ----
build_gmp56_basis_14dsp_subsystem([dut '/GMP56_Basis_Gen_14DSP'], [160, 90, 380, 230]);
add_line(dut, 'x_tx_re_s16/1', 'GMP56_Basis_Gen_14DSP/1', 'autorouting', 'on');
add_line(dut, 'x_tx_im_s16/1', 'GMP56_Basis_Gen_14DSP/2', 'autorouting', 'on');

% ---- Stage B (Cycles 8->14): 224-DSP 56-Tap Complex FIR Inner-Product (Radix-4 Pipelined Tree) & Subtractor ----
add_block('simulink/Discrete/Delay', [dut '/Dly_yr_13'], 'DelayLength', '13', 'InitialCondition', '0', 'Position', [300, 265, 355, 291]);
add_block('simulink/Discrete/Delay', [dut '/Dly_yi_13'], 'DelayLength', '13', 'InitialCondition', '0', 'Position', [300, 310, 355, 336]);
add_line(dut, 'y_rx_re_s16/1', 'Dly_yr_13/1', 'autorouting', 'on');
add_line(dut, 'y_rx_im_s16/1', 'Dly_yi_13/1', 'autorouting', 'on');

build_fir56_cancel_224dsp_subsystem([dut '/Volterra56_Cancel_224DSP'], [450, 90, 700, 390]);
add_line(dut, 'GMP56_Basis_Gen_14DSP/1', 'Volterra56_Cancel_224DSP/1', 'autorouting', 'on');
add_line(dut, 'GMP56_Basis_Gen_14DSP/2', 'Volterra56_Cancel_224DSP/2', 'autorouting', 'on');
add_line(dut, 'w_gmp_re_s16/1',          'Volterra56_Cancel_224DSP/3', 'autorouting', 'on');
add_line(dut, 'w_gmp_im_s16/1',          'Volterra56_Cancel_224DSP/4', 'autorouting', 'on');
add_line(dut, 'Dly_yr_13/1',             'Volterra56_Cancel_224DSP/5', 'autorouting', 'on');
add_line(dut, 'Dly_yi_13/1',             'Volterra56_Cancel_224DSP/6', 'autorouting', 'on');

% ---- Valid Pipeline Delay (Exact L_PIPE = 14 cycles!) ----
add_block('simulink/Discrete/Delay', [dut '/Dly_Valid_14'], ...
    'DelayLength', '14', 'InitialCondition', 'false', 'Position', [540, 35, 610, 63]);
add_line(dut, 'valid_in/1', 'Dly_Valid_14/1', 'autorouting', 'on');

add_block('simulink/Sinks/Out1', [dut '/valid_out'],       'Position', [770,  40, 805,  58]);
add_block('simulink/Sinks/Out1', [dut '/y_clean_re_s16'],  'Position', [770, 175, 805, 193]);
add_block('simulink/Sinks/Out1', [dut '/y_clean_im_s16'],  'Position', [770, 295, 805, 313]);
add_line(dut, 'Dly_Valid_14/1',              'valid_out/1',      'autorouting', 'on');
add_line(dut, 'Volterra56_Cancel_224DSP/1',  'y_clean_re_s16/1', 'autorouting', 'on');
add_line(dut, 'Volterra56_Cancel_224DSP/2',  'y_clean_im_s16/1', 'autorouting', 'on');

for k = 1:size(inSpecs, 1)
    add_line(mdl, [inSpecs{k,1} '/1'], sprintf('IBFD_NL_SIC_240DSP_DUT/%d', k), 'autorouting', 'on');
end

outSinks = {'out_valid', 'out_clean_re', 'out_clean_im'};
for k = 1:3
    add_block('simulink/Sinks/To Workspace', [mdl '/' outSinks{k}], ...
        'VariableName', outSinks{k}, 'SaveFormat', 'Array', ...
        'Position', [730, 100 + 120*(k-1), 845, 128 + 120*(k-1)]);
    add_line(mdl, sprintf('IBFD_NL_SIC_240DSP_DUT/%d', k), [outSinks{k} '/1'], 'autorouting', 'on');
end

save_system(mdl, slxPath);
fprintf('[Simulink-IBFD] Saved model: %s\n', slxPath);

try
    print(['-s' mdl], '-dpng', '-r200', fullfile(exportDir, 'simulink_ibfd_top.png'));
    print(['-s' dut], '-dpng', '-r200', fullfile(exportDir, 'simulink_ibfd_dut.png'));
catch
end

fprintf('[Simulink-IBFD] Simulating 4,096 full-duplex 122.88 Msps samples...\n');
simOut = sim(mdl);

vOut = logical(simOut.get('out_valid'));
crOut = int16(simOut.get('out_clean_re'));
ciOut = int16(simOut.get('out_clean_im'));

validIdx = find(vOut);
assert(numel(validIdx) == N_SAMPLES, 'Valid output count mismatch!');

sim_re = crOut(validIdx);
sim_im = ciOut(validIdx);
diff_re = abs(int32(sim_re) - int32(gold_re));
diff_im = abs(int32(sim_im) - int32(gold_im));
maxDiff = int32(max([diff_re(:); diff_im(:)]));
nMismatches = int32(sum(diff_re(:) > 0) + sum(diff_im(:) > 0));

fprintf('[Simulink-IBFD] Bit-Exact Check vs Python Q2.13: Mismatches = %d / %d (MaxDiff = %d)\n', ...
    nMismatches, N_SAMPLES * 2, maxDiff);
assert(nMismatches == 0 && maxDiff == 0, 'Simulink IBFD bit-exact verification FAILED!');

fprintf('[Simulink-IBFD] Generating synthesizable Verilog RTL via Simulink HDL Coder (`makehdl`)...\n');
makehdl(dut, ...
    'TargetLanguage', 'Verilog', ...
    'TargetDirectory', hdlDir, ...
    'ResetType', 'Synchronous', ...
    'ResetAssertedLevel', 'Active-high', ...
    'MinimizeClockEnables', 'off', ...
    'GenerateHDLTestBench', 'off');

rtlMain = fullfile(hdlDir, mdl, 'IBFD_NL_SIC_240DSP_DUT.v');
assert(exist(rtlMain, 'file') == 2, 'Generated Verilog top module missing!');
vFiles = dir(fullfile(hdlDir, mdl, '*.v'));

summaryStruct = struct( ...
    'simulink_model', [mdl '.slx'], ...
    'top_rtl_module', 'IBFD_NL_SIC_240DSP_DUT', ...
    'generated_verilog_files', numel(vFiles), ...
    'pipeline_latency_cycles', int32(validIdx(1) - 1), ...
    'initiation_interval_clocks', int32(1), ...
    'gmp_complex_taps', int32(56), ...
    'total_samples_verified', int32(N_SAMPLES), ...
    'total_int16_words_verified', int32(N_SAMPLES * 2), ...
    'bit_exact_mismatches_vs_python', int32(nMismatches), ...
    'max_abs_lsb_diff', int32(maxDiff));

fid = fopen(fullfile(exportDir, 'simulink_ibfd_summary.json'), 'w');
fwrite(fid, jsonencode(summaryStruct, 'PrettyPrint', true), 'char');
fclose(fid);
close_system(mdl, 0);
fprintf('[Simulink-IBFD] Stage 3 COMPLETE (0 mismatches, %d Verilog files generated)!\n', numel(vFiles));


%% ========================================================================
%  LOCAL SUBSYSTEM BUILDERS
%  ========================================================================

function add_q13_mul_reg(sys, tag, portA, portB, x0, y0)
    % 2-cycle registered Q2.13 scalar/vector product: sat16((A * B) >> 13)
    mB = [tag '_Mul'];
    pB = [tag '_PREG'];
    sB = [tag '_Shr13'];
    cB = [tag '_Clamp'];
    dB = [tag '_s16'];
    oB = [tag '_OReg'];

    add_block('simulink/Math Operations/Product', [sys '/' mB], ...
        'Inputs', '**', 'OutDataTypeStr', 'fixdt(1,32,0)', 'RndMeth', 'Floor', ...
        'SaturateOnIntegerOverflow', 'off', 'Position', [x0, y0, x0+35, y0+28]);
    add_line(sys, portA, [mB '/1'], 'autorouting', 'on');
    add_line(sys, portB, [mB '/2'], 'autorouting', 'on');

    add_block('simulink/Discrete/Delay', [sys '/' pB], 'DelayLength', '1', 'InitialCondition', '0', ...
        'Position', [x0+45, y0+2, x0+68, y0+26]);
    add_line(sys, [mB '/1'], [pB '/1'], 'autorouting', 'on');

    add_block('simulink/Logic and Bit Operations/Shift Arithmetic', [sys '/' sB], ...
        'BitShiftNumberSource', 'Dialog', 'BitShiftNumber', '13', 'BitShiftDirection', 'Right', ...
        'Position', [x0+78, y0+2, x0+112, y0+26]);
    add_line(sys, [pB '/1'], [sB '/1'], 'autorouting', 'on');

    add_block('simulink/Discontinuities/Saturation', [sys '/' cB], ...
        'UpperLimit', '32767', 'LowerLimit', '-32768', 'Position', [x0+122, y0+2, x0+150, y0+26]);
    add_line(sys, [sB '/1'], [cB '/1'], 'autorouting', 'on');

    add_block('simulink/Signal Attributes/Data Type Conversion', [sys '/' dB], ...
        'OutDataTypeStr', 'fixdt(1,16,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'on', ...
        'Position', [x0+160, y0+2, x0+198, y0+26]);
    add_line(sys, [cB '/1'], [dB '/1'], 'autorouting', 'on');

    add_block('simulink/Discrete/Delay', [sys '/' oB], 'DelayLength', '1', 'InitialCondition', '0', ...
        'Position', [x0+208, y0+2, x0+232, y0+26]);
    add_line(sys, [dB '/1'], [oB '/1'], 'autorouting', 'on');
end

function build_gmp56_basis_14dsp_subsystem(subPath, pos)
    % Generates [56]-element complex Q2.13 basis vectors B_re_56, B_im_56 at t+8
    add_block('simulink/Ports & Subsystems/Subsystem', subPath, 'Position', pos);
    Simulink.SubSystem.deleteContents(subPath);

    add_block('simulink/Sources/In1', [subPath '/xr'], 'Position', [20,  40, 50,  58]);
    add_block('simulink/Sources/In1', [subPath '/xi'], 'Position', [20, 100, 50, 118]);

    % Cycle 0->2: e1 = sat16((xr^2 + xi^2) >> 13) [2 DSPs]
    add_block('simulink/Math Operations/Product', [subPath '/xr2'], 'Inputs', '**', 'OutDataTypeStr', 'fixdt(1,32,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', 'Position', [85, 30, 120, 58]);
    add_block('simulink/Math Operations/Product', [subPath '/xi2'], 'Inputs', '**', 'OutDataTypeStr', 'fixdt(1,32,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', 'Position', [85, 90, 120, 118]);
    add_line(subPath, 'xr/1', 'xr2/1', 'autorouting', 'on'); add_line(subPath, 'xr/1', 'xr2/2', 'autorouting', 'on');
    add_line(subPath, 'xi/1', 'xi2/1', 'autorouting', 'on'); add_line(subPath, 'xi/1', 'xi2/2', 'autorouting', 'on');

    add_block('simulink/Discrete/Delay', [subPath '/xr2_p'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [135, 32, 160, 56]);
    add_block('simulink/Discrete/Delay', [subPath '/xi2_p'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [135, 92, 160, 116]);
    add_line(subPath, 'xr2/1', 'xr2_p/1', 'autorouting', 'on');
    add_line(subPath, 'xi2/1', 'xi2_p/1', 'autorouting', 'on');

    add_block('simulink/Math Operations/Sum', [subPath '/e1_sum'], 'Inputs', '++', 'AccumDataTypeStr', 'fixdt(1,34,0)', 'OutDataTypeStr', 'fixdt(1,34,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [180, 52, 210, 88]);
    add_line(subPath, 'xr2_p/1', 'e1_sum/1', 'autorouting', 'on');
    add_line(subPath, 'xi2_p/1', 'e1_sum/2', 'autorouting', 'on');

    add_block('simulink/Logic and Bit Operations/Shift Arithmetic', [subPath '/e1_shr'], 'BitShiftNumberSource', 'Dialog', 'BitShiftNumber', '13', 'BitShiftDirection', 'Right', 'Position', [225, 56, 260, 84]);
    add_line(subPath, 'e1_sum/1', 'e1_shr/1', 'autorouting', 'on');
    add_block('simulink/Discontinuities/Saturation', [subPath '/e1_sat'], 'UpperLimit', '32767', 'LowerLimit', '-32768', 'Position', [270, 56, 300, 84]);
    add_line(subPath, 'e1_shr/1', 'e1_sat/1', 'autorouting', 'on');
    add_block('simulink/Signal Attributes/Data Type Conversion', [subPath '/e1_s16'], 'OutDataTypeStr', 'fixdt(1,16,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'on', 'Position', [310, 56, 348, 84]);
    add_line(subPath, 'e1_sat/1', 'e1_s16/1', 'autorouting', 'on');
    add_block('simulink/Discrete/Delay', [subPath '/e1_reg'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [358, 56, 382, 84]);
    add_line(subPath, 'e1_s16/1', 'e1_reg/1', 'autorouting', 'on');

    % Cycle 2->4: e2 = sat16((e1 * e1) >> 13) [1 DSP]
    add_q13_mul_reg(subPath, 'e2', 'e1_reg/1', 'e1_reg/1', 405, 55);
    % Cycle 4->6: e3 = sat16((Delay(e1,2) * e2) >> 13) [1 DSP]
    add_block('simulink/Discrete/Delay', [subPath '/e1_d2'], 'DelayLength', '2', 'InitialCondition', '0', 'Position', [405, 110, 440, 134]);
    add_line(subPath, 'e1_reg/1', 'e1_d2/1', 'autorouting', 'on');
    add_q13_mul_reg(subPath, 'e3', 'e1_d2/1', 'e2_OReg/1', 660, 80);

    % Align xr, xi, xr[n-1], xi[n-1], e1[n], e1[n-1], e2[n], e3[n] to t+6
    add_block('simulink/Discrete/Delay', [subPath '/xr_t6'],    'DelayLength', '6', 'InitialCondition', '0', 'Position', [660, 160, 700, 184]);
    add_block('simulink/Discrete/Delay', [subPath '/xi_t6'],    'DelayLength', '6', 'InitialCondition', '0', 'Position', [660, 195, 700, 219]);
    add_block('simulink/Discrete/Delay', [subPath '/xr_d1_t6'], 'DelayLength', '7', 'InitialCondition', '0', 'Position', [660, 230, 700, 254]);
    add_block('simulink/Discrete/Delay', [subPath '/xi_d1_t6'], 'DelayLength', '7', 'InitialCondition', '0', 'Position', [660, 265, 700, 289]);
    add_block('simulink/Discrete/Delay', [subPath '/e1_t6'],    'DelayLength', '4', 'InitialCondition', '0', 'Position', [660, 300, 700, 324]);
    add_block('simulink/Discrete/Delay', [subPath '/e1_d1_t6'], 'DelayLength', '5', 'InitialCondition', '0', 'Position', [660, 335, 700, 359]);
    add_block('simulink/Discrete/Delay', [subPath '/e2_t6'],    'DelayLength', '2', 'InitialCondition', '0', 'Position', [660, 370, 700, 394]);
    add_line(subPath, 'xr/1',       'xr_t6/1',    'autorouting', 'on');
    add_line(subPath, 'xi/1',       'xi_t6/1',    'autorouting', 'on');
    add_line(subPath, 'xr/1',       'xr_d1_t6/1', 'autorouting', 'on');
    add_line(subPath, 'xi/1',       'xi_d1_t6/1', 'autorouting', 'on');
    add_line(subPath, 'e1_reg/1',   'e1_t6/1',    'autorouting', 'on');
    add_line(subPath, 'e1_reg/1',   'e1_d1_t6/1', 'autorouting', 'on');
    add_line(subPath, 'e2_OReg/1',  'e2_t6/1',    'autorouting', 'on');

    % Cycle 6->8: 10 DSPs forming u3, u5, u7, c3_lead, c3_lag + Delay(xr_t6, 2) -> all @ t+8!
    add_block('simulink/Discrete/Delay', [subPath '/xr_t8'], 'DelayLength', '2', 'InitialCondition', '0', 'Position', [920,  30, 960,  54]);
    add_block('simulink/Discrete/Delay', [subPath '/xi_t8'], 'DelayLength', '2', 'InitialCondition', '0', 'Position', [920,  65, 960,  89]);
    add_line(subPath, 'xr_t6/1', 'xr_t8/1', 'autorouting', 'on');
    add_line(subPath, 'xi_t6/1', 'xi_t8/1', 'autorouting', 'on');

    add_q13_mul_reg(subPath, 'u3r', 'e1_t6/1',    'xr_t6/1',    920, 110);
    add_q13_mul_reg(subPath, 'u3i', 'e1_t6/1',    'xi_t6/1',    920, 150);
    add_q13_mul_reg(subPath, 'u5r', 'e2_t6/1',    'xr_t6/1',    920, 190);
    add_q13_mul_reg(subPath, 'u5i', 'e2_t6/1',    'xi_t6/1',    920, 230);
    add_q13_mul_reg(subPath, 'u7r', 'e3_OReg/1',  'xr_t6/1',    920, 270);
    add_q13_mul_reg(subPath, 'u7i', 'e3_OReg/1',  'xi_t6/1',    920, 310);
    add_q13_mul_reg(subPath, 'clr', 'e1_t6/1',    'xr_d1_t6/1', 920, 350);
    add_q13_mul_reg(subPath, 'cli', 'e1_t6/1',    'xi_d1_t6/1', 920, 390);
    add_q13_mul_reg(subPath, 'cgr', 'e1_d1_t6/1', 'xr_t6/1',    920, 430);
    add_q13_mul_reg(subPath, 'cgi', 'e1_d1_t6/1', 'xi_t6/1',    920, 470);

    % Build 56-port Muxes for B_re_56 and B_im_56
    add_block('simulink/Signal Routing/Mux', [subPath '/Mux_Bre56'], 'Inputs', '56', 'Position', [1350,  40, 1365, 520]);
    add_block('simulink/Signal Routing/Mux', [subPath '/Mux_Bim56'], 'Inputs', '56', 'Position', [1350, 560, 1365, 1040]);

    groups = {
        'xr_t8/1',    'xi_t8/1',    12, 'lin';
        'u3r_OReg/1', 'u3i_OReg/1', 10, 'u3';
        'u5r_OReg/1', 'u5i_OReg/1', 10, 'u5';
        'u7r_OReg/1', 'u7i_OReg/1',  8, 'u7';
        'clr_OReg/1', 'cli_OReg/1',  8, 'cl';
        'cgr_OReg/1', 'cgi_OReg/1',  8, 'cg';
    };
    colIdx = 0;
    for g = 1:size(groups, 1)
        srcR = groups{g, 1};
        srcI = groups{g, 2};
        dep  = groups{g, 3};
        tag  = groups{g, 4};
        for m = 0:(dep - 1)
            colIdx = colIdx + 1;
            if m == 0
                add_line(subPath, srcR, sprintf('Mux_Bre56/%d', colIdx), 'autorouting', 'on');
                add_line(subPath, srcI, sprintf('Mux_Bim56/%d', colIdx), 'autorouting', 'on');
            else
                drName = sprintf('D_%s_r_%d', tag, m);
                diName = sprintf('D_%s_i_%d', tag, m);
                add_block('simulink/Discrete/Delay', [subPath '/' drName], 'DelayLength', num2str(m), ...
                    'InitialCondition', '0', 'Position', [1220, 20 + 18*colIdx, 1255, 36 + 18*colIdx]);
                add_block('simulink/Discrete/Delay', [subPath '/' diName], 'DelayLength', num2str(m), ...
                    'InitialCondition', '0', 'Position', [1270, 20 + 18*colIdx, 1305, 36 + 18*colIdx]);
                add_line(subPath, srcR, [drName '/1'], 'autorouting', 'on');
                add_line(subPath, srcI, [diName '/1'], 'autorouting', 'on');
                add_line(subPath, [drName '/1'], sprintf('Mux_Bre56/%d', colIdx), 'autorouting', 'on');
                add_line(subPath, [diName '/1'], sprintf('Mux_Bim56/%d', colIdx), 'autorouting', 'on');
            end
        end
    end

    add_block('simulink/Sinks/Out1', [subPath '/B_re_56'], 'Position', [1410, 270, 1445, 288]);
    add_block('simulink/Sinks/Out1', [subPath '/B_im_56'], 'Position', [1410, 790, 1445, 808]);
    add_line(subPath, 'Mux_Bre56/1', 'B_re_56/1', 'autorouting', 'on');
    add_line(subPath, 'Mux_Bim56/1', 'B_im_56/1', 'autorouting', 'on');
end

function build_fir56_cancel_224dsp_subsystem(subPath, pos)
    % 224-DSP 56-Tap Complex Inner-Product + 2-Stage Pipelined Reduction + Cancellation (Latency = 4 cycles: t+8 -> t+12)
    add_block('simulink/Ports & Subsystems/Subsystem', subPath, 'Position', pos);
    Simulink.SubSystem.deleteContents(subPath);

    inNames = {'Br_56', 'Bi_56', 'wr_56', 'wi_56', 'yr_t11', 'yi_t11'};
    for k = 1:6
        add_block('simulink/Sources/In1', [subPath '/' inNames{k}], 'Position', [20, 35 + 55*(k-1), 55, 53 + 55*(k-1)]);
    end

    mulSpecs = {
        'M56_rr', 'Br_56/1', 'wr_56/1', [110,  25, 150,  58];
        'M56_ii', 'Bi_56/1', 'wi_56/1', [110,  85, 150, 118];
        'M56_ri', 'Br_56/1', 'wi_56/1', [110, 150, 150, 183];
        'M56_ir', 'Bi_56/1', 'wr_56/1', [110, 210, 150, 243];
    };
    for k = 1:4
        mN = mulSpecs{k, 1};
        pN = [mN '_PREG'];
        cN = [mN '_s40'];
        add_block('simulink/Math Operations/Product', [subPath '/' mN], ...
            'Inputs', '**', 'OutDataTypeStr', 'fixdt(1,32,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', 'Position', mulSpecs{k, 4});
        add_line(subPath, mulSpecs{k, 2}, [mN '/1'], 'autorouting', 'on');
        add_line(subPath, mulSpecs{k, 3}, [mN '/2'], 'autorouting', 'on');

        add_block('simulink/Discrete/Delay', [subPath '/' pN], 'DelayLength', '1', 'InitialCondition', '0', ...
            'Position', [165, mulSpecs{k,4}(2)+4, 190, mulSpecs{k,4}(4)-4]);
        add_line(subPath, [mN '/1'], [pN '/1'], 'autorouting', 'on');

        add_block('simulink/Signal Attributes/Data Type Conversion', [subPath '/' cN], ...
            'OutDataTypeStr', 'fixdt(1,40,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', ...
            'Position', [205, mulSpecs{k,4}(2)+4, 245, mulSpecs{k,4}(4)-4]);
        add_line(subPath, [pN '/1'], [cN '/1'], 'autorouting', 'on');
    end

    % Cycle t+9 -> t+10: Complex tap terms CRe_56, CIm_56 WITH PREG/CLB Register (breaks >2-DSP PCOUT->PCIN cascade!)
    add_block('simulink/Math Operations/Sum', [subPath '/CRe_56'], 'Inputs', '+-', 'AccumDataTypeStr', 'fixdt(1,40,0)', 'OutDataTypeStr', 'fixdt(1,40,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [265, 45, 292, 85]);
    add_block('simulink/Math Operations/Sum', [subPath '/CIm_56'], 'Inputs', '++', 'AccumDataTypeStr', 'fixdt(1,40,0)', 'OutDataTypeStr', 'fixdt(1,40,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [265, 170, 292, 210]);
    add_line(subPath, 'M56_rr_s40/1', 'CRe_56/1', 'autorouting', 'on');
    add_line(subPath, 'M56_ii_s40/1', 'CRe_56/2', 'autorouting', 'on');
    add_line(subPath, 'M56_ri_s40/1', 'CIm_56/1', 'autorouting', 'on');
    add_line(subPath, 'M56_ir_s40/1', 'CIm_56/2', 'autorouting', 'on');

    add_block('simulink/Discrete/Delay', [subPath '/CRe_Reg'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [304, 52, 326, 78]);
    add_block('simulink/Discrete/Delay', [subPath '/CIm_Reg'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [304, 177, 326, 203]);
    add_line(subPath, 'CRe_56/1', 'CRe_Reg/1', 'autorouting', 'on');
    add_line(subPath, 'CIm_56/1', 'CIm_Reg/1', 'autorouting', 'on');

    % Balanced 3-Stage Registered Radix-4 Adder Tree (56 -> 14 -> 4 -> 1; <= 4 inputs/stage for >150 MHz timing closure!)
    % Stage-1 Reduction (14 groups of 4 taps -> reg @ t+11)
    add_block('simulink/Signal Routing/Mux', [subPath '/Mux14_Re'], 'Inputs', '14', 'Position', [490,  20, 500, 310]);
    add_block('simulink/Signal Routing/Mux', [subPath '/Mux14_Im'], 'Inputs', '14', 'Position', [490, 340, 500, 630]);

    for g = 1:14
        idxStr = sprintf('%d:%d', (g-1)*4 + 1, g*4);
        sR = sprintf('Sel4R_%d', g); smR = sprintf('Sum4R_%d', g); rgR = sprintf('Reg14R_%d', g);
        sI = sprintf('Sel4I_%d', g); smI = sprintf('Sum4I_%d', g); rgI = sprintf('Reg14I_%d', g);

        add_block('simulink/Signal Routing/Selector', [subPath '/' sR], 'InputPortWidth', '56', 'IndexOptions', 'Index vector (dialog)', 'Indices', idxStr, 'Position', [345, 5 + 20*g, 380, 21 + 20*g]);
        add_block('simulink/Math Operations/Sum of Elements', [subPath '/' smR], 'Inputs', '+', 'AccumDataTypeStr', 'fixdt(1,40,0)', 'OutDataTypeStr', 'fixdt(1,40,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [395, 5 + 20*g, 422, 21 + 20*g]);
        add_block('simulink/Discrete/Delay', [subPath '/' rgR], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [438, 5 + 20*g, 462, 21 + 20*g]);
        add_line(subPath, 'CRe_Reg/1', [sR '/1'], 'autorouting', 'on');
        add_line(subPath, [sR '/1'], [smR '/1'], 'autorouting', 'on');
        add_line(subPath, [smR '/1'], [rgR '/1'], 'autorouting', 'on');
        add_line(subPath, [rgR '/1'], sprintf('Mux14_Re/%d', g), 'autorouting', 'on');

        add_block('simulink/Signal Routing/Selector', [subPath '/' sI], 'InputPortWidth', '56', 'IndexOptions', 'Index vector (dialog)', 'Indices', idxStr, 'Position', [345, 325 + 20*g, 380, 341 + 20*g]);
        add_block('simulink/Math Operations/Sum of Elements', [subPath '/' smI], 'Inputs', '+', 'AccumDataTypeStr', 'fixdt(1,40,0)', 'OutDataTypeStr', 'fixdt(1,40,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [395, 325 + 20*g, 422, 341 + 20*g]);
        add_block('simulink/Discrete/Delay', [subPath '/' rgI], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [438, 325 + 20*g, 462, 341 + 20*g]);
        add_line(subPath, 'CIm_Reg/1', [sI '/1'], 'autorouting', 'on');
        add_line(subPath, [sI '/1'], [smI '/1'], 'autorouting', 'on');
        add_line(subPath, [smI '/1'], [rgI '/1'], 'autorouting', 'on');
        add_line(subPath, [rgI '/1'], sprintf('Mux14_Im/%d', g), 'autorouting', 'on');
    end

    % Stage-2 Reduction (4 groups from 14: 1:4, 5:8, 9:12, 13:14 -> reg @ t+12)
    add_block('simulink/Signal Routing/Mux', [subPath '/Mux4_Re'], 'Inputs', '4', 'Position', [655,  60, 665, 160]);
    add_block('simulink/Signal Routing/Mux', [subPath '/Mux4_Im'], 'Inputs', '4', 'Position', [655, 380, 665, 480]);
    l2Ranges = {'1:4', '5:8', '9:12', '13:14'};
    for q = 1:4
        s2R = sprintf('SelL2R_%d', q); m2R = sprintf('SumL2R_%d', q); r2R = sprintf('Reg4R_%d', q);
        s2I = sprintf('SelL2I_%d', q); m2I = sprintf('SumL2I_%d', q); r2I = sprintf('Reg4I_%d', q);

        add_block('simulink/Signal Routing/Selector', [subPath '/' s2R], 'InputPortWidth', '14', 'IndexOptions', 'Index vector (dialog)', 'Indices', l2Ranges{q}, 'Position', [520, 40 + 25*q, 555, 58 + 25*q]);
        add_block('simulink/Math Operations/Sum of Elements', [subPath '/' m2R], 'Inputs', '+', 'AccumDataTypeStr', 'fixdt(1,40,0)', 'OutDataTypeStr', 'fixdt(1,40,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [570, 40 + 25*q, 598, 58 + 25*q]);
        add_block('simulink/Discrete/Delay', [subPath '/' r2R], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [612, 40 + 25*q, 636, 58 + 25*q]);
        add_line(subPath, 'Mux14_Re/1', [s2R '/1'], 'autorouting', 'on');
        add_line(subPath, [s2R '/1'], [m2R '/1'], 'autorouting', 'on');
        add_line(subPath, [m2R '/1'], [r2R '/1'], 'autorouting', 'on');
        add_line(subPath, [r2R '/1'], sprintf('Mux4_Re/%d', q), 'autorouting', 'on');

        add_block('simulink/Signal Routing/Selector', [subPath '/' s2I], 'InputPortWidth', '14', 'IndexOptions', 'Index vector (dialog)', 'Indices', l2Ranges{q}, 'Position', [520, 360 + 25*q, 555, 378 + 25*q]);
        add_block('simulink/Math Operations/Sum of Elements', [subPath '/' m2I], 'Inputs', '+', 'AccumDataTypeStr', 'fixdt(1,40,0)', 'OutDataTypeStr', 'fixdt(1,40,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [570, 360 + 25*q, 598, 378 + 25*q]);
        add_block('simulink/Discrete/Delay', [subPath '/' r2I], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [612, 360 + 25*q, 636, 378 + 25*q]);
        add_line(subPath, 'Mux14_Im/1', [s2I '/1'], 'autorouting', 'on');
        add_line(subPath, [s2I '/1'], [m2I '/1'], 'autorouting', 'on');
        add_line(subPath, [m2I '/1'], [r2I '/1'], 'autorouting', 'on');
        add_line(subPath, [r2I '/1'], sprintf('Mux4_Im/%d', q), 'autorouting', 'on');
    end

    % Stage-3 Final 4-Input Sum -> >> 13 -> sat16 -> reg @ t+13, then Sub -> OutReg @ t+14
    for ch = 1:2
        isRe = (ch == 1);
        sfx  = 'Re'; if ~isRe, sfx = 'Im'; end
        yOff = 95;   if ~isRe, yOff = 415; end
        muxS = ['Mux4_' sfx '/1'];

        add_block('simulink/Math Operations/Sum of Elements', [subPath '/Tot4_' sfx], 'Inputs', '+', 'AccumDataTypeStr', 'fixdt(1,40,0)', 'OutDataTypeStr', 'fixdt(1,40,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [685, yOff, 718, yOff+28]);
        add_line(subPath, muxS, ['Tot4_' sfx '/1'], 'autorouting', 'on');

        add_block('simulink/Logic and Bit Operations/Shift Arithmetic', [subPath '/Shr13_' sfx], 'BitShiftNumberSource', 'Dialog', 'BitShiftNumber', '13', 'BitShiftDirection', 'Right', 'Position', [730, yOff, 762, yOff+28]);
        add_line(subPath, ['Tot4_' sfx '/1'], ['Shr13_' sfx '/1'], 'autorouting', 'on');

        add_block('simulink/Discontinuities/Saturation', [subPath '/SatSI_' sfx], 'UpperLimit', '32767', 'LowerLimit', '-32768', 'Position', [660, yOff, 690, yOff+28]);
        add_line(subPath, ['Shr13_' sfx '/1'], ['SatSI_' sfx '/1'], 'autorouting', 'on');

        add_block('simulink/Signal Attributes/Data Type Conversion', [subPath '/SI16_' sfx], 'OutDataTypeStr', 'fixdt(1,16,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'on', 'Position', [705, yOff, 745, yOff+28]);
        add_line(subPath, ['SatSI_' sfx '/1'], ['SI16_' sfx '/1'], 'autorouting', 'on');

        add_block('simulink/Discrete/Delay', [subPath '/SIReg_' sfx], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [760, yOff, 785, yOff+28]);
        add_line(subPath, ['SI16_' sfx '/1'], ['SIReg_' sfx '/1'], 'autorouting', 'on');

        % Cycle t+11 -> t+12: Subtract SI estimate from y_rx_t11 & saturate to int16
        yrIn = 'yr_t11/1'; if ~isRe, yrIn = 'yi_t11/1'; end
        add_block('simulink/Math Operations/Sum', [subPath '/Sub_' sfx], 'Inputs', '+-', 'AccumDataTypeStr', 'fixdt(1,20,0)', 'OutDataTypeStr', 'fixdt(1,20,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [815, yOff, 845, yOff+34]);
        add_line(subPath, yrIn, ['Sub_' sfx '/1'], 'autorouting', 'on');
        add_line(subPath, ['SIReg_' sfx '/1'], ['Sub_' sfx '/2'], 'autorouting', 'on');

        add_block('simulink/Discontinuities/Saturation', [subPath '/SatCl_' sfx], 'UpperLimit', '32767', 'LowerLimit', '-32768', 'Position', [860, yOff+2, 890, yOff+30]);
        add_line(subPath, ['Sub_' sfx '/1'], ['SatCl_' sfx '/1'], 'autorouting', 'on');

        add_block('simulink/Signal Attributes/Data Type Conversion', [subPath '/Cl16_' sfx], 'OutDataTypeStr', 'fixdt(1,16,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'on', 'Position', [905, yOff+2, 945, yOff+30]);
        add_line(subPath, ['SatCl_' sfx '/1'], ['Cl16_' sfx '/1'], 'autorouting', 'on');

        add_block('simulink/Discrete/Delay', [subPath '/OutReg_' sfx], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [960, yOff+2, 985, yOff+30]);
        add_line(subPath, ['Cl16_' sfx '/1'], ['OutReg_' sfx '/1'], 'autorouting', 'on');
    end

    add_block('simulink/Sinks/Out1', [subPath '/clean_re'], 'Position', [1015,  88, 1050, 106]);
    add_block('simulink/Sinks/Out1', [subPath '/clean_im'], 'Position', [1015, 238, 1050, 256]);
    add_line(subPath, 'OutReg_Re/1', 'clean_re/1', 'autorouting', 'on');
    add_line(subPath, 'OutReg_Im/1', 'clean_im/1', 'autorouting', 'on');
end
