; Machine-verified SMT-LIB2 (QF_NRA) safety & mathematical invariants for HELIX-MHD (v0.1.0).
; Run with: z3 formal/helix_mhd_invariants.smt2  (expected: 6 x unsat)
(set-logic QF_NRA)

; ============================================================================
; T1: quintic_c2_bounds_and_derivatives
; Prove s(u) = 1 - 10 u^3 + 15 u^4 - 6 u^5 in [0, 1] on u in [0, 1],
; s'(u) <= 0 (monotone), and s'(0)=s'(1)=s''(0)=s''(1)=0.
; ============================================================================
(push)
(declare-const u Real)
(define-fun s ((x Real)) Real
  (- (+ 1.0 (* 15.0 x x x x)) (+ (* 10.0 x x x) (* 6.0 x x x x x))))
(define-fun ds ((x Real)) Real
  (+ (* (- 30.0) x x) (* 60.0 x x x) (* (- 30.0) x x x x)))
(define-fun d2s ((x Real)) Real
  (+ (* (- 60.0) x) (* 180.0 x x) (* (- 120.0) x x x)))
(assert (and (<= 0.0 u) (<= u 1.0)))
(assert (or (< (s u) 0.0) (> (s u) 1.0) (> (ds u) 0.0)
            (not (= (ds 0.0) 0.0)) (not (= (ds 1.0) 0.0))
            (not (= (d2s 0.0) 0.0)) (not (= (d2s 1.0) 0.0))))
(check-sat)
(pop)

; ============================================================================
; T2: nullspace_zero_leakage
; Prove for unit vector a (||a||_2^2 = 1) and g_perp = g - (a . g) a:
; a . g_perp = 0 and (g - g_perp) . g_perp = 0.
; ============================================================================
(push)
(declare-const a1 Real)
(declare-const a2 Real)
(declare-const a3 Real)
(declare-const g1 Real)
(declare-const g2 Real)
(declare-const g3 Real)
(assert (= (+ (* a1 a1) (* a2 a2) (* a3 a3)) 1.0))
(define-fun ag () Real (+ (* a1 g1) (* a2 g2) (* a3 g3)))
(define-fun gp1 () Real (- g1 (* ag a1)))
(define-fun gp2 () Real (- g2 (* ag a2)))
(define-fun gp3 () Real (- g3 (* ag a3)))
(define-fun a_dot_gp () Real (+ (* a1 gp1) (* a2 gp2) (* a3 gp3)))
(define-fun proj_dot_gp () Real
  (+ (* (- g1 gp1) gp1) (* (- g2 gp2) gp2) (* (- g3 gp3) gp3)))
(assert (or (not (= a_dot_gp 0.0)) (not (= proj_dot_gp 0.0))))
(check-sat)
(pop)

; ============================================================================
; T3: cbf_projection_barrier_safety
; Prove 1D CBF projection v_safe satisfies b * v_safe + gamma * h >= 0
; whenever the required barrier action v_need = (-gamma * h) / b is feasible.
; ============================================================================
(push)
(declare-const b Real)
(declare-const gamma Real)
(declare-const h Real)
(declare-const u_nom Real)
(declare-const v_max Real)
(declare-const v_need Real)
(assert (> b 0.0))
(assert (> gamma 0.0))
(assert (> v_max 0.0))
(assert (= (* b v_need) (* (- 1.0) gamma h)))
(assert (and (<= (* (- 1.0) v_max) v_need) (<= v_need v_max)))
(define-fun u_clip () Real
  (ite (> u_nom v_max) v_max (ite (< u_nom (* (- 1.0) v_max)) (* (- 1.0) v_max) u_nom)))
(define-fun v_safe () Real
  (ite (>= (+ (* b u_nom) (* gamma h)) 0.0) u_clip v_need))
(assert (< (+ (* b v_safe) (* gamma h)) 0.0))
(check-sat)
(pop)

; ============================================================================
; T4: marchenko_pastur_edge_positivity
; Prove for sigma2 > 0, d > 0, n > 0 and r = sqrt(d / n) > 0:
; lambda_mp = sigma2 * (1 + r)^2 > sigma2 > 0.
; ============================================================================
(push)
(declare-const sigma2 Real)
(declare-const d Real)
(declare-const n Real)
(declare-const r Real)
(assert (> sigma2 0.0))
(assert (> d 0.0))
(assert (> n 0.0))
(assert (> r 0.0))
(assert (= (* r r n) d))
(define-fun lmp () Real (* sigma2 (+ 1.0 r) (+ 1.0 r)))
(assert (not (and (> lmp sigma2) (> sigma2 0.0))))
(check-sat)
(pop)

; ============================================================================
; T5: ht_weight_bounded_and_nonnegative
; Prove for any propensity e_t, w_ht = 1 / max(e_t, 0.05) satisfies 0 < w_ht <= 20.
; ============================================================================
(push)
(declare-const e_t Real)
(declare-const w_ht Real)
(define-fun e_eff () Real (ite (>= e_t 0.05) e_t 0.05))
(assert (= (* w_ht e_eff) 1.0))
(assert (not (and (> w_ht 0.0) (<= w_ht 20.0))))
(check-sat)
(pop)

; ============================================================================
; T6: c1_smoothstep_bounds_and_monotonicity
; Prove alpha(u) = 3 u^2 - 2 u^3 in [0, 1] on u in [0, 1],
; alpha'(u) = 6 u (1 - u) >= 0, and alpha'(0) = alpha'(1) = 0.
; ============================================================================
(push)
(declare-const u Real)
(define-fun a ((x Real)) Real (- (* 3.0 x x) (* 2.0 x x x)))
(define-fun da ((x Real)) Real (* 6.0 x (- 1.0 x)))
(assert (and (<= 0.0 u) (<= u 1.0)))
(assert (or (< (a u) 0.0) (> (a u) 1.0) (< (da u) 0.0)
            (not (= (da 0.0) 0.0)) (not (= (da 1.0) 0.0))))
(check-sat)
(pop)
