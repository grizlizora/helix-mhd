; Machine-verified SMT-LIB2 (QF_NRA) hybrid invariants T7-T10 for HELIX-MHD (v0.1.0).
; Run with: z3 formal/helix_mhd_hybrid_invariants.smt2  (expected: 4 x unsat)
(set-logic QF_NRA)

; ============================================================================
; T7: mccormick_bilinear_enclosure
; Prove w_lo <= x * y <= w_hi for all x in [xl, xu], y in [yl, yu].
; ============================================================================
(push)
(declare-const x Real)
(declare-const y Real)
(declare-const xl Real)
(declare-const xu Real)
(declare-const yl Real)
(declare-const yu Real)
(assert (and (<= xl x) (<= x xu) (<= yl y) (<= y yu)))
(define-fun w1 () Real (- (+ (* xl y) (* x yl)) (* xl yl)))
(define-fun w2 () Real (- (+ (* xu y) (* x yu)) (* xu yu)))
(define-fun w3 () Real (- (+ (* xu y) (* x yl)) (* xu yl)))
(define-fun w4 () Real (- (+ (* xl y) (* x yu)) (* xl yu)))
(define-fun w_lo () Real (ite (>= w1 w2) w1 w2))
(define-fun w_hi () Real (ite (<= w3 w4) w3 w4))
(assert (or (> w_lo (* x y)) (< w_hi (* x y))))
(check-sat)
(pop)

; ============================================================================
; T8: generic_thermostat_positivity
; Prove for c0 > 0, c1 > 0, sigma in (0, 1), Q >= 0:
; T = c0 + c1 * sigma > c0 > 0 and ds = Q / T >= 0.
; ============================================================================
(push)
(declare-const c0 Real)
(declare-const c1 Real)
(declare-const sigma Real)
(declare-const q Real)
(declare-const ds Real)
(assert (> c0 0.0))
(assert (> c1 0.0))
(assert (and (> sigma 0.0) (< sigma 1.0)))
(assert (>= q 0.0))
(define-fun temp () Real (+ c0 (* c1 sigma)))
(assert (= (* ds temp) q))
(assert (or (<= temp c0) (<= temp 0.0) (< ds 0.0)))
(check-sat)
(pop)

; ============================================================================
; T9: equator_escrow_monotonicity
; Prove for p in (0, 1], r0 > 0, L in Real:
; (r0 - p * L) - ((1 - p) * r0 - p * L) = p * r0 > 0.
; ============================================================================
(push)
(declare-const p Real)
(declare-const r0 Real)
(declare-const loss Real)
(assert (and (> p 0.0) (<= p 1.0)))
(assert (> r0 0.0))
(define-fun lhs () Real (- (- r0 (* p loss)) (- (* (- 1.0 p) r0) (* p loss))))
(define-fun rhs () Real (* p r0))
(assert (or (not (= lhs rhs)) (<= lhs 0.0)))
(check-sat)
(pop)

; ============================================================================
; T10: coil_flux_conservation_incidence
; Prove for 3-node 2-edge incidence B = [[1,0],[-1,1],[0,-1]] (1^T B = 0):
; sum_i (I0_i + (B p)_i) = sum_i I0_i for all I0_i, p_j in Real.
; ============================================================================
(push)
(declare-const i0 Real)
(declare-const i1 Real)
(declare-const i2 Real)
(declare-const p0 Real)
(declare-const p1 Real)
(define-fun j0 () Real (+ i0 p0))
(define-fun j1 () Real (+ i1 (- p1 p0)))
(define-fun j2 () Real (- i2 p1))
(assert (not (= (+ j0 j1 j2) (+ i0 i1 i2))))
(check-sat)
(pop)
