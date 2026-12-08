import katex from 'katex';
import React from 'react';
import { normalizeFormulaToLatex } from '../src/components/workbench/mathNormalize.ts';

const formulas = [
  'I_out = 255 · (I_in / 255)^γ ,  Gray = 0.299R + 0.587G + 0.114B',
  "[x', y']ᵀ = M_2×3 · [x, y, 1]ᵀ ,  I'(x',y') = Bilinear(I, M⁻¹·[x',y',1]ᵀ)",
  'I_blend(x, y) = α · I_A(x, y) + (1 - α) · I_B(x, y) ,  α ∈ [0, 1]',
  'I(x, y) ∈ [0, 255]^{H×W}',
  'Out(x, y) = (1 / Z) · Σ_u Σ_v K(u, v) · I(x + u, y + v)',
  'G_x = ∂I/∂x ≈ K_x * I ,   G_y = ∂I/∂y ≈ K_y * I',
  'G(x, y) = √( G_x(x, y)² + G_y(x, y)² ) ≥ T',
  'D(x, y, σ) = [G(x, y, kσ) - G(x, y, σ)] * I(x, y) ≈ (k - 1)σ²∇²G',
  'kp = (x, y, σ_scale, θ_dom) ,  Descriptor ∈ ℝ^{4×4×8 = 128}',
  'Accept match  iff  d₁ / d₂ < τ_ratio   (通常 τ_ratio ∈ [0.65, 0.80])',
  's·[u, v, 1]ᵀ = H_3×3 · [x, y, 1]ᵀ ,  ‖π(H·p₂) - p₁‖₂ ≤ ε_reproj',
  'I_pano = [d₁(x,y)·I₁ + d₂(x,y)·Warp(I₂, H)] / [d₁(x,y) + d₂(x,y)]',
  'X_img = { d₁, d₂, …, d_m } ,   d_i ∈ ℝ^{128} (SIFT) ∪ ℝ^{64} (KAZE)',
  'min_{μ_1..μ_K} Σ_{i=1}^N min_{k ∈ {1..K}} ‖ d_i - μ_k ‖₂²',
  'h_k = |{ d_i ∈ I : NN(d_i) = μ_k }| ,   ĥ = h / (‖h‖₁ + ε)',
  'z_fusion = StandardScaler([ ĥ_SIFT50 ∥ ĥ_KAZE50 ]) ∈ ℝ^{100} ,  ŷ = argmax_c (w_cᵀ z + b_c)',
  'y = F(x, {W_i}) + x ,   ∂L/∂x = ∂L/∂y · (1 + ∂F/∂x)',
  'Best Checkpoint @ Epoch 194 :  Top-1 = 76.03% ,  Top-5 = 92.97%',
  'Correct@Top-5  iff  y_true ∈ argsort_5( Softmax(z_1..z_100) )',
  'X ∈ [0, 1]^{28×28×1} ,   CenterOfMass(X) → (13.5, 13.5)',
  'C₁ = tanh( W₁ * X + b₁ ) ∈ ℝ^{28×28×6} ,  S₂ = AvgPool₂×₂(C₁) ∈ ℝ^{14×14×6}',
  'C₃ = tanh( Σ_{i=1}^6 W₂^{(i)} * S₂^{(i)} + b₂ ) ∈ ℝ^{10×10×16} → S₄ ∈ ℝ^{5×5×16}',
  'P(y=k|x) = exp(z_k) / Σ_j exp(z_j) ,   ΔParams(3×3×16×16 + 16) = +2,320 (+3.76%)',
  'I(x, y) = 0.299R + 0.587G + 0.114B',
  'I_σ = G_σ(x) * [ G_σ(y) * I(x, y) ]',
  'M = √(G_x² + G_y²) ,  θ = atan2(G_y, G_x) ∈ {0°, 45°, 90°, 135°}',
  'NMS(x,y) = M(x,y)  if  M(x,y) ≥ max(M(p⁺), M(p⁻))  else  0',
  'Keep weak(p)  iff  ∃ path(p ↝ q) in 8-neighborhood with M(q) ≥ T_high',
  'S = √( (W · H) / K )',
  'D = √( d_color² + (M / S)² · d_xy² )',
  'M ↑ ⇒ 空间权重增大（网格更方正）；M ↓ ⇒ 颜色权重主导（紧贴复杂边缘）',
  'H_out = (H_in - 1) · Stride + K_size',
  'Pred_8s = Upsample_8×( Conv1×1(Pool3) + Upsample_2×(Pool4 + Upsample_2×(Pool5)) )',
  'mIoU = (1 / C) · Σ_c TP_c / (TP_c + FP_c + FN_c)',
  'f_h(x) = (1 / nh^d) · Σ_{i=1}^n K( ‖(x - x_i) / h‖² )',
  'm_h(x) = [ Σ x_i · g(‖(x - x_i)/h‖²) / Σ g(‖(x - x_i)/h‖²) ] - x',
  'K_{hs,hr}(p, q) = k( ‖p_s - q_s‖² / h_s² ) · k( ‖p_r - q_r‖² / h_r² )',
  'II(x,y) = Σ_{u≤x, v≤y} I(u,v) ,   Sum(R) = D - B - C + A',
  'H_stage(x) = sign( Σ_t α_t h_t(x) - θ_s ) ,  任一级为负立即 Reject',
  'score(w) = w_SVMᵀ · BlockNorm( HOG_8×8(w) ) + b > 0',
  'Heatmap(x,y) = Σ_i 𝟙[(x,y) ∈ Win_i] ,   ValidMask = (Heatmap ≥ T_heat)',
  'P_l = Conv3×3( Conv1×1(C_l) + Upsample_2×(P_{l+1}) )',
  't_x = (x - x_a)/w_a ,  t_y = (y - y_a)/h_a ,  t_w = log(w/w_a) ,  t_h = log(h/h_a)',
  'L({p_i}, {t_i}) = (1/N_cls) Σ L_cls(p_i, p_i*) + λ(1/N_reg) Σ p_i* L_smoothL1(t_i, t_i*)',
  'f_bin = Pool( { Bilinear(F, x_sample, y_sample) } )  (无取整偏移)',
  'L_total = L_cls + L_box + L_mask   (Sigmoid per-class binary cross-entropy)',
  'b_x = σ(t_x) + c_x ,  b_y = σ(t_y) + c_y ,  b_w = p_w e^{t_w} ,  b_h = p_h e^{t_h}',
  'Score_c = Pr(Object) · IoU_pred^{truth} · Pr(Class_c | Object)',
  'B_valid = { b_i ∈ B_all  |  Score(b_i) ≥ T_conf }',
  'Suppress b_j  iff  Class(b_j) = Class(b*)  ∧  IoU(b*, b_j) > τ_nms',
  'S×S×(B·5+C) = 7×7×(2×5+5) ,  cell = [p_{cls}×5, cf_1, x_1, y_1, w_1, h_1, cf_2, x_2, y_2, w_2, h_2]',
  'x_{img} = (c_x + x)/S ,  y_{img} = (c_y + y)/S ,  box = (x_{img} ± w/2, y_{img} ± h/2) · 448',
  'L = λ_coord·L_box + L_obj + λ_noobj·L_noobj + L_class ,  λ_coord=5 ,  λ_noobj=0.5',
  'L = L_cls(p_i, p_i*) + λ₁ p_i* L_box(t_i, t_i*) + λ₂ p_i* L_pts5(l_i, l_i*)',
  'min_{s, R, t} Σ_{k=1}^5 ‖ s · R · p_k + t - q_k^{template} ‖₂²',
  '‖f(x_a) - f(x_p)‖₂² + α < ‖f(x_a) - f(x_n)‖₂² ,   ‖f(x)‖₂ = 1',
  'Identity(x) = argmin_k ‖f(x) - f(g_k)‖₂   if  d_min < τ   else  "Unknown"',
  'output(x) = [conf_det(x) ≥ τ_det] ∧ [d_min(x) < τ]  ⇒  "Hopkins"  else  "Unknown"',
  'Out(x,y) = (1/9) · Σ I(x+u, y+v)',
  'G(u,v) = (1/16) · [1 2 1; 2 4 2; 1 2 1]',
  'G_5×5(u,v) = (1/256) · Binomial(4)^T · Binomial(4)',
  'G = √( (I(x,y)-I(x+1,y+1))² + (I(x+1,y)-I(x,y+1))² )',
  'G_x = [-1 0 1; -1 0 1; -1 0 1] * I,  G = √(G_x² + G_y²)',
  '∇²I = 4·I(x,y) - [I(x-1,y)+I(x+1,y)+I(x,y-1)+I(x,y+1)]',
  'I_sharp = I + ∇²I = 5·I(x,y) - Σ_N4 I',
];

let fail = 0;
for (const raw of formulas) {
  const norm = normalizeFormulaToLatex(raw);
  try {
    katex.renderToString(norm, { throwOnError: true, strict: 'ignore', displayMode: true });
  } catch (e) {
    fail++;
    console.log('FAIL:', raw);
    console.log('  ->', norm);
    console.log('  err:', e.message);
  }
}
console.log(`\n${formulas.length - fail}/${formulas.length} 通过；失败 ${fail}`);
if (fail) process.exit(1);
