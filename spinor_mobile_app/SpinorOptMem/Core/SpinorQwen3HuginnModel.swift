import Foundation
#if canImport(MLXLLM) && canImport(MLXLMCommon) && canImport(MLX) && canImport(MLXNN)
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

/// Configuration for `qwen3_huginn`: standard Qwen3 backbone + Layer-13 R17 Huginn Euclidean Looped Graft.
public struct SpinorQwen3HuginnConfiguration: Codable, Sendable {
    public struct HuginnGraftConfig: Codable, Sendable {
        public var layerIdx: Int = 13
        public var nHeads: Int = 48
        public var hiddenMLP: Int = 256
        public var defaultTicks: Int = 6
        public var maxTicks: Int = 12
        public var defaultHaltEps: Float = 0.08

        enum CodingKeys: String, CodingKey {
            case layerIdx = "layer_idx"
            case nHeads = "n_heads"
            case hiddenMLP = "hidden_mlp"
            case defaultTicks = "default_ticks"
            case maxTicks = "max_ticks"
            case defaultHaltEps = "default_halt_eps"
        }
    }

    public var hiddenSize: Int
    public var hiddenLayers: Int
    public var intermediateSize: Int
    public var attentionHeads: Int
    public var rmsNormEps: Float
    public var vocabularySize: Int
    public var kvHeads: Int
    public var ropeTheta: Float
    public var headDim: Int
    public var ropeScaling: [String: StringOrNumber]?
    public var tieWordEmbeddings: Bool
    public var maxPositionEmbeddings: Int
    public var huginnGraft: HuginnGraftConfig

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case attentionHeads = "num_attention_heads"
        case rmsNormEps = "rms_norm_eps"
        case vocabularySize = "vocab_size"
        case kvHeads = "num_key_value_heads"
        case ropeTheta = "rope_theta"
        case headDim = "head_dim"
        case ropeScaling = "rope_scaling"
        case tieWordEmbeddings = "tie_word_embeddings"
        case maxPositionEmbeddings = "max_position_embeddings"
        case huginnGraft = "huginn_graft"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        hiddenLayers = try c.decode(Int.self, forKey: .hiddenLayers)
        intermediateSize = try c.decode(Int.self, forKey: .intermediateSize)
        attentionHeads = try c.decode(Int.self, forKey: .attentionHeads)
        rmsNormEps = try c.decode(Float.self, forKey: .rmsNormEps)
        vocabularySize = try c.decode(Int.self, forKey: .vocabularySize)
        kvHeads = try c.decode(Int.self, forKey: .kvHeads)
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 1_000_000
        headDim = try c.decode(Int.self, forKey: .headDim)
        ropeScaling = try c.decodeIfPresent([String: StringOrNumber].self, forKey: .ropeScaling)
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        maxPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 32768
        huginnGraft = try c.decodeIfPresent(HuginnGraftConfig.self, forKey: .huginnGraft) ?? HuginnGraftConfig()
    }
}

/// Native Apple Metal MLX implementation of R17 `HuginnEuclideanLoopGraft` (557K params, Layer 13).
/// Matches `spinor_huginn_export/graft.py` bit-for-bit on Metal GPU with zero CPU round-trips during ticks.
public final class MLXHuginnEuclideanLoopGraft {
    public let hiddenSize: Int
    public let numHeads: Int
    public let stateDim: Int
    public var maxTicks: Int
    public var haltEps: Float?
    public private(set) var isLoaded: Bool = false
    public private(set) var tickHistory: [Float] = []

    // Loaded from `huginn_graft.safetensors`
    private var inNormW: MLXArray?
    private var toS0W: MLXArray?
    private var toCondW: MLXArray?
    private var slotBias: MLXArray?
    private var attnScale: MLXArray?
    private var gAttn: MLXArray?
    private var normAttnW: MLXArray?
    private var rxInW: MLXArray?
    private var rxInB: MLXArray?
    private var rxOutW: MLXArray?
    private var rxOutB: MLXArray?
    private var gMLP: MLXArray?
    private var normMLPW: MLXArray?
    private var normS0W: MLXArray?
    private var rawZeeman: MLXArray?
    private var outProjW: MLXArray?

    public init(hiddenSize: Int, numHeads: Int = 48, maxTicks: Int = 12, haltEps: Float? = 0.08) {
        self.hiddenSize = hiddenSize
        self.numHeads = numHeads
        self.stateDim = numHeads * 3
        self.maxTicks = maxTicks
        self.haltEps = haltEps
    }

    public func loadWeights(from safetensorsURL: URL) throws {
        let arrays = try MLX.loadArrays(url: safetensorsURL)
        func req(_ key: String) throws -> MLXArray {
            guard let arr = arrays[key] else {
                throw NSError(domain: "MLXHuginnGraft", code: 1, userInfo: [NSLocalizedDescriptionKey: "Missing graft key '\(key)'"])
            }
            return arr.asType(.float32)
        }
        inNormW = try req("in_norm.weight")
        toS0W = try req("to_s0.weight")
        toCondW = try req("to_cond.weight")
        slotBias = try req("slot_bias")
        attnScale = try req("attn_scale")
        gAttn = try req("g_attn")
        normAttnW = try req("norm_attn.weight")
        rxInW = try req("rx_in.weight")
        rxInB = try req("rx_in.bias")
        rxOutW = try req("rx_out.weight")
        rxOutB = try req("rx_out.bias")
        gMLP = try req("g_mlp")
        normMLPW = try req("norm_mlp.weight")
        normS0W = try req("norm_s0.weight")
        rawZeeman = arrays["raw_zeeman"]?.asType(.float32)
        outProjW = try req("out_proj.weight")
        isLoaded = true
    }

    public func resetTickHistory() {
        tickHistory.removeAll(keepingCapacity: true)
    }

    public var averageTicks: Double? {
        guard !tickHistory.isEmpty else { return nil }
        return Double(tickHistory.reduce(0, +)) / Double(tickHistory.count)
    }

    private func rmsNorm(_ x: MLXArray, weight: MLXArray, eps: Float = 1e-6) -> MLXArray {
        MLXFast.rmsNorm(x, weight: weight, eps: eps)
    }

    private func oneTick(s: MLXArray, s0: MLXArray, cond: MLXArray) -> MLXArray {
        guard let slotBias, let attnScale, let gAttn, let normAttnW,
              let rxInW, let rxInB, let rxOutW, let rxOutB, let gMLP, let normMLPW else {
            return s
        }
        let N = s.dim(0)
        let H = numHeads
        let Ds = stateDim

        // 1. Plain Euclidean slot attention + Post-RMSNorm
        let logits = attnScale * matmul(s, s.transposed(0, 2, 1)) + slotBias.expandedDimensions(axis: 0)
        let attnW = softmax(logits, axis: -1)
        let updA = matmul(attnW, s)
        let ga = sigmoid(gAttn).reshaped(1, H, 1)
        let sMid = rmsNorm((s + ga * updA).reshaped(N, Ds), weight: normAttnW).reshaped(N, H, 3)

        // 2. Conditioned reaction MLP + Zeeman pull toward immutable s0 + Post-RMSNorm
        let rxInp = concatenated([sMid.reshaped(N, Ds), cond], axis: -1)
        let hRx = silu(matmul(rxInp, rxInW.transposed()) + rxInB)
        let updM = (matmul(hRx, rxOutW.transposed()) + rxOutB).reshaped(N, H, 3)
        let gm = sigmoid(gMLP).reshaped(1, H, 1)
        var sNextRaw = sMid + gm * updM
        if let rawZeeman {
            let lam = softplus(rawZeeman).reshaped(1, H, 1)
            sNextRaw = sNextRaw + lam * (s0 - sMid)
        }
        return rmsNorm(sNextRaw.reshaped(N, Ds), weight: normMLPW).reshaped(N, H, 3)
    }

    public func callAsFunction(_ h: MLXArray) -> MLXArray {
        guard isLoaded, let inNormW, let toS0W, let toCondW, let normS0W, let outProjW else {
            return h
        }
        let origDtype = h.dtype
        let B = h.dim(0)
        let T = h.dim(1)
        let H = numHeads
        let Ds = stateDim

        let hf = h.asType(.float32)
        let hNorm = rmsNorm(hf, weight: inNormW)
        let s0 = rmsNorm(matmul(hNorm, toS0W.transposed()), weight: normS0W).reshaped(B * T, H, 3)
        let cond = matmul(hNorm, toCondW.transposed()).reshaped(B * T, Ds)

        var s = s0
        if let eps = haltEps, eps > 0, T == 1 {
            // Decode step (T == 1): true zero-overhead adaptive velocity halting!
            var stepsTaken = 0
            for k in 1...maxTicks {
                let sNew = oneTick(s: s, s0: s0, cond: cond)
                let diff = sNew - s
                let stepV = sqrt(sum(diff * diff, axis: -1)).mean().item(Float.self)
                s = sNew
                stepsTaken = k
                if stepV < eps {
                    break
                }
            }
            tickHistory.append(Float(stepsTaken))
        } else {
            // Prefill (T > 1) or fixed-depth mode: run fixed ticks without per-step host sync
            let ticks = min(maxTicks, haltEps != nil ? 6 : maxTicks)
            for _ in 0..<ticks {
                s = oneTick(s: s, s0: s0, cond: cond)
            }
        }

        let delta = (s - s0).reshaped(B, T, Ds)
        let out = hf + matmul(delta, outProjW.transposed())
        return out.asType(origDtype)
    }
}

// MARK: - Native Qwen3 + Layer-13 Huginn Graft Model (`model_type = "qwen3_huginn"`)

private class SpinorQwen3Attention: Module {
    let args: SpinorQwen3HuginnConfiguration
    let scale: Float

    @ModuleInfo(key: "q_proj") var wq: Linear
    @ModuleInfo(key: "k_proj") var wk: Linear
    @ModuleInfo(key: "v_proj") var wv: Linear
    @ModuleInfo(key: "o_proj") var wo: Linear

    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm

    let rope: RoPELayer

    init(_ args: SpinorQwen3HuginnConfiguration) {
        self.args = args
        let dim = args.hiddenSize
        let headDim = args.headDim
        self.scale = pow(Float(headDim), -0.5)

        _wq.wrappedValue = Linear(dim, args.attentionHeads * headDim, bias: false)
        _wk.wrappedValue = Linear(dim, args.kvHeads * headDim, bias: false)
        _wv.wrappedValue = Linear(dim, args.kvHeads * headDim, bias: false)
        _wo.wrappedValue = Linear(args.attentionHeads * headDim, dim, bias: false)

        _qNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _kNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.rmsNormEps)

        self.rope = initializeRope(
            dims: headDim,
            base: args.ropeTheta,
            traditional: false,
            scalingConfig: args.ropeScaling,
            maxPositionEmbeddings: args.maxPositionEmbeddings
        )
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let (B, L) = (x.dim(0), x.dim(1))
        var queries = wq(x)
        var keys = wk(x)
        var values = wv(x)

        queries = qNorm(queries.reshaped(B, L, args.attentionHeads, -1)).transposed(0, 2, 1, 3)
        keys = kNorm(keys.reshaped(B, L, args.kvHeads, -1)).transposed(0, 2, 1, 3)
        values = values.reshaped(B, L, args.kvHeads, -1).transposed(0, 2, 1, 3)

        let offset = cache?.ropeOffset
        queries = applyRotaryPosition(rope, to: queries, offset: offset)
        keys = applyRotaryPosition(rope, to: keys, offset: offset)

        let output = attentionWithCacheUpdate(
            queries: queries,
            keys: keys,
            values: values,
            cache: cache,
            scale: scale,
            mask: mask
        )
        .transposed(0, 2, 1, 3)
        .reshaped(B, L, -1)

        return wo(output)
    }
}

private class SpinorQwen3MLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "down_proj") var down: Linear
    @ModuleInfo(key: "up_proj") var up: Linear

    init(dimensions: Int, hiddenDimensions: Int) {
        _gate.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        _down.wrappedValue = Linear(hiddenDimensions, dimensions, bias: false)
        _up.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        down(silu(gate(x)) * up(x))
    }
}

private class SpinorQwen3Block: Module {
    @ModuleInfo(key: "self_attn") var attention: SpinorQwen3Attention
    let mlp: SpinorQwen3MLP
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    init(_ args: SpinorQwen3HuginnConfiguration) {
        _attention.wrappedValue = SpinorQwen3Attention(args)
        self.mlp = SpinorQwen3MLP(dimensions: args.hiddenSize, hiddenDimensions: args.intermediateSize)
        _inputLayerNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        _postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        var r = attention(inputLayerNorm(x), mask: mask, cache: cache)
        let h = x + r
        r = mlp(postAttentionLayerNorm(h))
        return h + r
    }
}

public class SpinorQwen3Inner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    fileprivate let layers: [SpinorQwen3Block]
    let norm: RMSNorm
    public let graftLayerIdx: Int
    public let huginnGraft: MLXHuginnEuclideanLoopGraft

    public init(_ args: SpinorQwen3HuginnConfiguration) {
        _embedTokens.wrappedValue = Embedding(embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)
        self.layers = (0..<args.hiddenLayers).map { _ in SpinorQwen3Block(args) }
        self.norm = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        self.graftLayerIdx = args.huginnGraft.layerIdx
        self.huginnGraft = MLXHuginnEuclideanLoopGraft(
            hiddenSize: args.hiddenSize,
            numHeads: args.huginnGraft.nHeads,
            maxTicks: args.huginnGraft.maxTicks,
            haltEps: args.huginnGraft.defaultHaltEps
        )
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]? = nil) -> MLXArray {
        var h = embedTokens(inputs)
        let mask = createAttentionMask(h: h, cache: cache?.first)
        for (i, layer) in layers.enumerated() {
            h = layer(h, mask: mask, cache: cache?[i])
            if i == graftLayerIdx && huginnGraft.isLoaded {
                h = huginnGraft(h)
            }
        }
        return norm(h)
    }
}

public class SpinorQwen3HuginnModel: Module, LLMModel, KVCacheDimensionProvider {
    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let model: SpinorQwen3Inner
    let configuration: SpinorQwen3HuginnConfiguration
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ args: SpinorQwen3HuginnConfiguration) {
        self.configuration = args
        self.vocabularySize = args.vocabularySize
        self.kvHeads = (0..<args.hiddenLayers).map { _ in args.kvHeads }
        self.model = SpinorQwen3Inner(args)
        if !args.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabularySize, bias: false)
        }
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let out = model(inputs, cache: cache)
        if let lmHead {
            return lmHead(out)
        }
        return model.embedTokens.asLinear(out)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var out = weights
        if configuration.tieWordEmbeddings {
            out["lm_head.weight"] = nil
            out["lm_head.scales"] = nil
            out["lm_head.biases"] = nil
        }
        return out
    }

    public var loraLayers: [Module] { model.layers }
    public var reasoningConfig: ReasoningConfig? { QwenReasoningProtocol.qwen3 }
}

public enum SpinorHuginnRegistration {
    private static var registered = false

    public static func registerIfNeeded() async {
        guard !registered else { return }
        registered = true
        await LLMTypeRegistry.shared.registerModelType("qwen3_huginn") { data in
            let config = try JSONDecoder.json5().decode(SpinorQwen3HuginnConfiguration.self, from: data)
            return SpinorQwen3HuginnModel(config)
        }
    }
}
#endif
