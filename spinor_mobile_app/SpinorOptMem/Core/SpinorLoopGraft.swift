import Foundation
import simd

/// Exact pure-Swift mirror of Gemma 4 E2B's Mars-v4 S^2 Cayley-Mobius LLG + D'Alembert Halting Graft.
/// Matches `MLXSpinorLoopGraft` in `gemma4_agent/gemma4_router.py` (attached after decoder layer 19):
///   - Projection to H unit 3-spinors on (S^2)^H
///   - 7-parameter Uniaxial + Dzyaloshinskii-Moriya chiral attention on S^2
///   - Exact norm-preserving Cayley rotation + Mobius damping (||s|| == 1.0 identically)
///   - SiLU reaction field + ReZero residual gate (`gateAlpha`)
///   - Zero-supervision D'Alembert velocity halting (`mean ||s_k - s_{k-1}|| < haltEps`)
public struct SpinorLoopGraft: Sendable {
    public struct Weights: Sendable {
        public let hiddenDim: Int
        public let numSpinors: Int      // H (D_s = 3 * H)
        public let rxHiddenDim: Int
        public var inNormWeight: [Float]  // [D]
        public var toS0Weight: [Float]    // [D_s, D]
        public var toCondWeight: [Float]  // [D_s, D]
        public var dmA: Float
        public var dmB: Float
        public var dmN: SIMD3<Float>
        public var dmW: SIMD3<Float>
        public var slotBias: [Float]      // [H, H]
        public var attnScale: Float
        public var rxInWeight: [Float]    // [rxH, 2 * D_s]
        public var rxInBias: [Float]      // [rxH]
        public var rxOutWeight: [Float]   // [D_s, rxH]
        public var rxOutBias: [Float]     // [D_s]
        public var omegaA: [Float]        // [H]
        public var gammaA: [Float]        // [H]
        public var omegaM: [Float]        // [H]
        public var gammaM: [Float]        // [H]
        public var outProjWeight: [Float] // [D, D_s]
        public var gateAlpha: Float

        public static func randomInit(
            hiddenDim D: Int = 32,
            numSpinors H: Int = 8,
            rxHiddenDim rxH: Int = 32,
            gateAlpha: Float = 0.0,
            seed: UInt64 = 42
        ) -> Weights {
            var state = seed
            func nextFloat() -> Float {
                state = state &* 6364136223846793005 &+ 1442695040888963407
                let u = Float((state >> 33) & 0x7FFFFFFF) / Float(0x7FFFFFFF)
                return (u * 2.0 - 1.0) * 0.15
            }
            let Ds = 3 * H
            return Weights(
                hiddenDim: D,
                numSpinors: H,
                rxHiddenDim: rxH,
                inNormWeight: Array(repeating: 1.0, count: D),
                toS0Weight: (0..<(Ds * D)).map { _ in nextFloat() },
                toCondWeight: (0..<(Ds * D)).map { _ in nextFloat() },
                dmA: 1.0,
                dmB: 0.15,
                dmN: SIMD3<Float>(0, 0, 1),
                dmW: SIMD3<Float>(0.05, -0.04, 0.08),
                slotBias: (0..<(H * H)).map { _ in nextFloat() * 0.2 },
                attnScale: 1.0 / sqrt(3.0),
                rxInWeight: (0..<(rxH * 2 * Ds)).map { _ in nextFloat() },
                rxInBias: Array(repeating: 0.0, count: rxH),
                rxOutWeight: (0..<(Ds * rxH)).map { _ in nextFloat() },
                rxOutBias: Array(repeating: 0.0, count: Ds),
                omegaA: Array(repeating: 0.3, count: H),
                gammaA: Array(repeating: 0.6, count: H),
                omegaM: Array(repeating: 0.3, count: H),
                gammaM: Array(repeating: 0.6, count: H),
                outProjWeight: (0..<(D * Ds)).map { _ in nextFloat() },
                gateAlpha: gateAlpha
            )
        }
    }

    public struct ForwardResult: Sendable {
        public let output: [Float]
        public let finalSpinors: [SIMD3<Float>]
        public let stepsTaken: Int
        public let velocities: [Float]
    }

    public let weights: Weights
    public let maxTicks: Int

    public init(weights: Weights, maxTicks: Int = 6) {
        self.weights = weights
        self.maxTicks = maxTicks
    }

    // MARK: - Exact S^2 Cayley-Mobius LLG Step

    @inline(__always)
    public static func softplus(_ x: Float) -> Float {
        x > 20.0 ? x : log1p(exp(x))
    }

    @inline(__always)
    public static func sigmoid(_ x: Float) -> Float {
        1.0 / (1.0 + exp(-x))
    }

    @inline(__always)
    public static func silu(_ x: Float) -> Float {
        x * sigmoid(x)
    }

    /// Exact norm-preserving Cayley rotation followed by Mobius contraction onto S^2.
    public static func cayleyMobiusLLG(
        s: SIMD3<Float>,
        field B: SIMD3<Float>,
        omegaRaw: Float,
        gammaRaw: Float
    ) -> SIMD3<Float> {
        let cw = 0.5 * softplus(omegaRaw)
        let gam = 0.8 * sigmoid(gammaRaw)
        let b2 = simd_length_squared(B)
        let rScale = cw / sqrt(1.0 + (cw * cw) * b2 / (1.25 * 1.25))
        let r = rScale * B
        let r2 = simd_length_squared(r)
        let rxs = simd_cross(r, s)
        let sRot = s + (2.0 / (1.0 + r2)) * (rxs + simd_cross(r, rxs))

        let pScale = (0.5 * gam) / sqrt(1.0 + b2)
        let p = pScale * B
        let p2 = simd_length_squared(p)
        let p0 = 1.0 + 0.25 * p2
        let pDotS = simd_dot(p, sRot)
        let num = (p0 * p0 - p2) * sRot + 2.0 * (pDotS + p0) * p
        let den = max((p0 * p0 + p2) + 2.0 * p0 * pDotS, 1e-6)
        return num / den
    }

    // MARK: - Single-Token Forward Pass (Decode Step on Apple Silicon / A14)

    public func forwardToken(_ h: [Float], haltEps: Float? = 0.08) -> ForwardResult {
        let D = weights.hiddenDim
        let H = weights.numSpinors
        let Ds = 3 * H
        precondition(h.count == D, "Input hidden dim mismatch: expected \(D), got \(h.count)")

        // RMSNorm
        var sqSum: Float = 0
        for i in 0..<D { sqSum += h[i] * h[i] }
        let invRms = 1.0 / sqrt(sqSum / Float(D) + 1e-6)
        var hNorm = [Float](repeating: 0, count: D)
        for i in 0..<D { hNorm[i] = h[i] * invRms * weights.inNormWeight[i] }

        // Project to initial spinors s0 on (S^2)^H and conditioning vector cond
        let s0Flat = matvec(weights.toS0Weight, rows: Ds, cols: D, x: hNorm)
        let cond = matvec(weights.toCondWeight, rows: Ds, cols: D, x: hNorm)
        var s0 = [SIMD3<Float>](repeating: .zero, count: H)
        for i in 0..<H {
            let v = SIMD3<Float>(s0Flat[3 * i], s0Flat[3 * i + 1], s0Flat[3 * i + 2])
            let n = max(simd_length(v), 1e-6)
            s0[i] = v / n
        }

        // Fixed or D'Alembert adaptive halting loop
        var s = s0
        var velocities: [Float] = []
        var stepsTaken = 0
        for k in 1...maxTicks {
            let sNew = oneTick(s: s, cond: cond)
            var vSum: Float = 0
            for i in 0..<H {
                vSum += simd_length(sNew[i] - s[i])
            }
            let meanV = vSum / Float(H)
            velocities.append(meanV)
            s = sNew
            stepsTaken = k
            if let eps = haltEps, meanV < eps {
                break
            }
        }

        // ReZero gated residual output: h + gateAlpha * W_out @ (s - s0)
        var delta = [Float](repeating: 0, count: Ds)
        for i in 0..<H {
            let d = s[i] - s0[i]
            delta[3 * i] = d.x
            delta[3 * i + 1] = d.y
            delta[3 * i + 2] = d.z
        }
        let proj = matvec(weights.outProjWeight, rows: D, cols: Ds, x: delta)
        var out = h
        let alpha = weights.gateAlpha
        for i in 0..<D {
            out[i] += alpha * proj[i]
        }

        return ForwardResult(output: out, finalSpinors: s, stepsTaken: stepsTaken, velocities: velocities)
    }

    private func oneTick(s: [SIMD3<Float>], cond: [Float]) -> [SIMD3<Float>] {
        let H = weights.numSpinors
        let Ds = 3 * H
        let nLen = max(simd_length(weights.dmN), 1e-6)
        let nUnit = weights.dmN / nLen

        // 7-param Uniaxial + DM chiral transform: M(s) = a*s + b*(s.n)*n + w x s
        var ms = [SIMD3<Float>](repeating: .zero, count: H)
        for j in 0..<H {
            let sj = s[j]
            ms[j] = weights.dmA * sj
                + weights.dmB * simd_dot(sj, nUnit) * nUnit
                + simd_cross(weights.dmW, sj)
        }

        // Attention across H spinor slots
        var sMid = [SIMD3<Float>](repeating: .zero, count: H)
        var logits = [Float](repeating: 0, count: H)
        for i in 0..<H {
            var maxL: Float = -.greatestFiniteMagnitude
            for j in 0..<H {
                let l = weights.attnScale * simd_dot(s[i], ms[j]) + weights.slotBias[i * H + j]
                logits[j] = l
                if l > maxL { maxL = l }
            }
            var sumE: Float = 0
            for j in 0..<H {
                logits[j] = exp(logits[j] - maxL)
                sumE += logits[j]
            }
            var bAttn = SIMD3<Float>.zero
            let invSum = 1.0 / max(sumE, 1e-9)
            for j in 0..<H {
                bAttn += (logits[j] * invSum) * s[j]
            }
            sMid[i] = Self.cayleyMobiusLLG(
                s: s[i],
                field: bAttn,
                omegaRaw: weights.omegaA[i],
                gammaRaw: weights.gammaA[i]
            )
        }

        // Reaction field MLP: SiLU(W_in @ [s_mid, cond] + b_in) -> W_out + b_out
        var rxInp = [Float](repeating: 0, count: 2 * Ds)
        for i in 0..<H {
            rxInp[3 * i] = sMid[i].x
            rxInp[3 * i + 1] = sMid[i].y
            rxInp[3 * i + 2] = sMid[i].z
        }
        for i in 0..<Ds {
            rxInp[Ds + i] = cond[i]
        }
        var hRx = matvec(weights.rxInWeight, rows: weights.rxHiddenDim, cols: 2 * Ds, x: rxInp)
        for i in 0..<weights.rxHiddenDim {
            hRx[i] = Self.silu(hRx[i] + weights.rxInBias[i])
        }
        var bRxFlat = matvec(weights.rxOutWeight, rows: Ds, cols: weights.rxHiddenDim, x: hRx)
        for i in 0..<Ds {
            bRxFlat[i] += weights.rxOutBias[i]
        }

        var sNext = [SIMD3<Float>](repeating: .zero, count: H)
        for i in 0..<H {
            let b = SIMD3<Float>(bRxFlat[3 * i], bRxFlat[3 * i + 1], bRxFlat[3 * i + 2])
            sNext[i] = Self.cayleyMobiusLLG(
                s: sMid[i],
                field: b,
                omegaRaw: weights.omegaM[i],
                gammaRaw: weights.gammaM[i]
            )
        }
        return sNext
    }

    private func matvec(_ W: [Float], rows: Int, cols: Int, x: [Float]) -> [Float] {
        var y = [Float](repeating: 0, count: rows)
        for r in 0..<rows {
            var acc: Float = 0
            let base = r * cols
            for c in 0..<cols {
                acc += W[base + c] * x[c]
            }
            y[r] = acc
        }
        return y
    }
}
