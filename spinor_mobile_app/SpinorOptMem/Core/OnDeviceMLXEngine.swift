import Foundation
#if canImport(MLXLLM) && canImport(MLXLMCommon) && canImport(MLX) && canImport(Tokenizers)
import MLX
import MLXLLM
import MLXLMCommon
import Tokenizers
#endif

/// Parsed result returned by on-device MLX generation, including real Metal peak memory telemetry.
public struct OnDeviceTurnResult: @unchecked Sendable {
    public let toolCalls: [(name: String, arguments: [String: Any])]
    public let text: String
    public let rawText: String
    public let tokensPerSecond: Double
    public let promptTokens: Int
    public let ttftMs: Double
    public let totalMs: Double
    public let tokenCount: Int
    public let peakMemoryMB: Double
    public let huginnAvgTicks: Double?
    public let huginnMaxTicks: Int
}

/// Hermes `<tool_call>{...}</tool_call>` parser & `<think>` cleaner.
/// Rejects malformed JSON instead of fabricating empty argument dictionaries.
public enum HermesToolParser {
    public static func stripThinking(_ raw: String) -> String {
        var s = raw
        if let range = s.range(of: #"<think>[\s\S]*?</think>\s*"#, options: .regularExpression) {
            s.removeSubrange(range)
        }
        return s.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    public static func parseToolCalls(from raw: String) -> [(name: String, arguments: [String: Any])] {
        let cleaned = stripThinking(raw)
        guard let regex = try? NSRegularExpression(pattern: #"<tool_call>\s*(\{[\s\S]*?\})\s*</tool_call>"#, options: []) else {
            return []
        }
        let nsRange = NSRange(cleaned.startIndex..<cleaned.endIndex, in: cleaned)
        var out: [(String, [String: Any])] = []
        for match in regex.matches(in: cleaned, range: nsRange) {
            guard match.numberOfRanges >= 2,
                  let r = Range(match.range(at: 1), in: cleaned) else { continue }
            let jsonStr = String(cleaned[r])
            guard let data = jsonStr.data(using: .utf8),
                  let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let name = obj["name"] as? String else { continue }
            let args: [String: Any]
            if let dict = obj["arguments"] as? [String: Any] {
                args = dict
            } else if let str = obj["arguments"] as? String,
                      let d = str.data(using: .utf8),
                      let parsed = try? JSONSerialization.jsonObject(with: d) as? [String: Any] {
                args = parsed
            } else if obj["arguments"] == nil {
                args = [:]
            } else {
                // Malformed non-object arguments: skip rather than executing with `{}`
                continue
            }
            out.append((name, args))
        }
        return out
    }

    public static func cleanFinalText(from raw: String) -> String {
        var s = stripThinking(raw)
        if let regex = try? NSRegularExpression(pattern: #"<tool_call>[\s\S]*?</tool_call>"#, options: []) {
            let range = NSRange(s.startIndex..<s.endIndex, in: s)
            s = regex.stringByReplacingMatches(in: s, range: range, withTemplate: "")
        }
        return s.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

#if canImport(MLXLLM) && canImport(MLXLMCommon) && canImport(MLX) && canImport(Tokenizers)

private struct LocalTokenizerBridge: MLXLMCommon.Tokenizer {
    private let upstream: any Tokenizers.Tokenizer

    init(_ upstream: any Tokenizers.Tokenizer) {
        self.upstream = upstream
    }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        upstream.encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        upstream.decode(tokens: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }

    func convertTokenToId(_ token: String) -> Int? {
        upstream.convertTokenToId(token)
    }

    func convertIdToToken(_ id: Int) -> String? {
        upstream.convertIdToToken(id)
    }

    var bosToken: String? { upstream.bosToken }
    var eosToken: String? { upstream.eosToken }
    var unknownToken: String? { upstream.unknownToken }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        do {
            return try upstream.applyChatTemplate(
                messages: messages, tools: tools, additionalContext: additionalContext)
        } catch Tokenizers.TokenizerError.missingChatTemplate {
            throw MLXLMCommon.TokenizerError.missingChatTemplate
        }
    }
}

private struct LocalTokenizerLoader: MLXLMCommon.TokenizerLoader {
    func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
        let upstream = try await Tokenizers.AutoTokenizer.from(modelFolder: directory)
        return LocalTokenizerBridge(upstream)
    }
}

/// 100% On-Device Apple Metal MLX inference engine running our fine-tuned 331 MB Qwen3-0.6B Zero-CoT tool router.
/// Features:
/// - Shared in-flight load task (prevents reentrant duplicate allocations on startup)
/// - Explicit `generateTask` cancellation + awaitable Metal settlement before redirect or unload
/// - Strict cancellation check before returning any parsed tool calls
/// - Live Metal `peakMemory` reporting
public actor OnDeviceMLXEngine {
    public static let bundledModelFolderName = "qwen3-0.6b-tool-4bit"

    private var container: ModelContainer?
    private var inFlightLoad: Task<ModelContainer, Error>?
    private var activeDecodeTask: Task<Void, Never>?
    public private(set) var loadedModelName: String?
    public private(set) var huginnGraftActive: Bool = false

    public init() {}

    public static func resolveDefaultModelDirectory() -> URL? {
        if let bundled = Bundle.main.url(forResource: bundledModelFolderName, withExtension: nil) {
            return bundled
        }
        if let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first {
            let docModel = docs.appendingPathComponent("models/\(bundledModelFolderName)", isDirectory: true)
            if FileManager.default.fileExists(atPath: docModel.appendingPathComponent("config.json").path) {
                return docModel
            }
        }
        return nil
    }

    public func isLoaded() -> Bool {
        container != nil
    }

    /// Reentrant-safe shared loader: concurrent callers await the same in-flight load.
    public func load(from directory: URL? = nil) async throws -> String {
        if let loadedModelName, container != nil {
            return loadedModelName
        }
        guard let dir = directory ?? Self.resolveDefaultModelDirectory() else {
            throw NSError(
                domain: "OnDeviceMLXEngine",
                code: 404,
                userInfo: [NSLocalizedDescriptionKey: "Bundled MLX model '\(Self.bundledModelFolderName)' not found."]
            )
        }

        if let existing = inFlightLoad {
            let loaded = try await existing.value
            self.container = loaded
            self.loadedModelName = dir.lastPathComponent
            return dir.lastPathComponent
        }

        let loadTask = Task<ModelContainer, Error> {
            await SpinorHuginnRegistration.registerIfNeeded()
            MLX.Memory.cacheLimit = 20 * 1024 * 1024
            let loadedContainer = try await LLMModelFactory.shared.loadContainer(
                from: dir,
                using: LocalTokenizerLoader()
            )
            let graftURL = dir.appendingPathComponent("huginn_graft.safetensors")
            if FileManager.default.fileExists(atPath: graftURL.path) {
                try await loadedContainer.perform { context in
                    if let huginnModel = context.model as? SpinorQwen3HuginnModel {
                        try huginnModel.model.huginnGraft.loadWeights(from: graftURL)
                    }
                }
            }
            return loadedContainer
        }
        inFlightLoad = loadTask
        defer { inFlightLoad = nil }

        let loaded = try await loadTask.value
        self.container = loaded
        self.loadedModelName = dir.lastPathComponent
        self.huginnGraftActive = await loaded.perform { context in
            (context.model as? SpinorQwen3HuginnModel)?.model.huginnGraft.isLoaded ?? false
        }
        return dir.lastPathComponent
    }

    /// Cancel any active GPU decode task and await clean settlement before continuing.
    public func cancelActiveGeneration() async {
        if let task = activeDecodeTask {
            task.cancel()
            await task.value
            activeDecodeTask = nil
        }
    }

    /// Safe background / memory-pressure cleanup: settles active GPU work, clears Metal cache.
    public func pauseForBackground() async {
        await cancelActiveGeneration()
        MLX.Memory.clearCache()
    }

    public func unload() async {
        await cancelActiveGeneration()
        inFlightLoad?.cancel()
        inFlightLoad = nil
        container = nil
        loadedModelName = nil
        huginnGraftActive = false
        MLX.Memory.clearCache()
    }

    /// Run one Zero-CoT tool-calling turn completely locally on the iPhone/Mac GPU with full cancellation support.
    public func generateTurn(
        messages: [[String: Any]],
        tools: [[String: Any]],
        maxTokens: Int = 256,
        temperature: Float = 0.0,
        haltEps: Float? = 0.08
    ) async throws -> OnDeviceTurnResult {
        await cancelActiveGeneration()
        try Task.checkCancellation()

        if container == nil {
            _ = try await load()
        }
        try Task.checkCancellation()

        guard let container else {
            throw NSError(domain: "OnDeviceMLXEngine", code: 500, userInfo: [NSLocalizedDescriptionKey: "Model failed to load."])
        }

        let sendableMessages = messages.map { Self.toSendableDict($0) }
        let sendableTools = tools.map { Self.toSendableDict($0) }
        let userInput = UserInput(
            messages: sendableMessages,
            tools: sendableTools.isEmpty ? nil : sendableTools,
            additionalContext: ["enable_thinking": false]
        )
        let params = GenerateParameters(
            maxTokens: maxTokens,
            temperature: temperature
        )

        let t0 = CFAbsoluteTimeGetCurrent()
        var firstTokenTime: CFAbsoluteTime?
        var fullText = ""
        var parsedCalls: [(String, [String: Any])] = []
        var tokPerSec: Double = 0.0
        var genTokens: Int = 0
        var promptTokens: Int = 0

        var huginnAvgTicks: Double? = nil
        var huginnMaxTicks: Int = 0

        let outcome: (String, [(String, [String: Any])], Double, Int, Int, CFAbsoluteTime?, Double?, Int) = try await container.perform { context in
            try Task.checkCancellation()
            if let huginnModel = context.model as? SpinorQwen3HuginnModel, huginnModel.model.huginnGraft.isLoaded {
                huginnModel.model.huginnGraft.haltEps = (haltEps != nil && haltEps! > 0) ? haltEps : nil
                huginnModel.model.huginnGraft.resetTickHistory()
            }
            let lmInput = try await context.processor.prepare(input: userInput)
            let pCount = lmInput.text.tokens.size
            try Task.checkCancellation()

            let iterator = try TokenIterator(
                input: lmInput,
                model: context.model,
                parameters: params
            )
            let (stream, decodeTask) = MLXLMCommon.generateTask(
                promptTokenCount: pCount,
                modelConfiguration: context.configuration,
                tokenizer: context.tokenizer,
                iterator: iterator,
                tools: sendableTools.isEmpty ? nil : sendableTools,
                toolCallPolicy: params.toolCallPolicy
            )

            return try await withTaskCancellationHandler {
                var textBuf = ""
                var callsBuf: [(String, [String: Any])] = []
                var tps = 0.0
                var gToks = 0
                var firstT: CFAbsoluteTime?

                for await event in stream {
                    if Task.isCancelled {
                        decodeTask.cancel()
                        break
                    }
                    switch event {
                    case .chunk(let chunk):
                        if firstT == nil { firstT = CFAbsoluteTimeGetCurrent() }
                        textBuf += chunk
                    case .toolCall(let tc):
                        if firstT == nil { firstT = CFAbsoluteTimeGetCurrent() }
                        let args: [String: Any] = tc.function.arguments.mapValues { $0.anyValue }
                        callsBuf.append((tc.function.name, args))
                    case .info(let info):
                        tps = info.tokensPerSecond
                        gToks = info.generationTokenCount
                    case .reasoning:
                        break
                    default:
                        break
                    }
                }
                await decodeTask.value
                try Task.checkCancellation()
                var avgTicks: Double? = nil
                var maxT = 0
                if let huginnModel = context.model as? SpinorQwen3HuginnModel, huginnModel.model.huginnGraft.isLoaded {
                    avgTicks = huginnModel.model.huginnGraft.averageTicks
                    maxT = huginnModel.model.huginnGraft.maxTicks
                }
                return (textBuf, callsBuf, tps, gToks, pCount, firstT, avgTicks, maxT)
            } onCancel: {
                decodeTask.cancel()
            }
        }

        try Task.checkCancellation()

        fullText = outcome.0
        parsedCalls = outcome.1
        tokPerSec = outcome.2
        genTokens = outcome.3
        promptTokens = outcome.4
        firstTokenTime = outcome.5
        huginnAvgTicks = outcome.6
        huginnMaxTicks = outcome.7

        let tEnd = CFAbsoluteTimeGetCurrent()
        let totalMs = (tEnd - t0) * 1000.0
        let ttftMs = ((firstTokenTime ?? tEnd) - t0) * 1000.0
        let peakMB = Double(MLX.Memory.peakMemory) / (1024.0 * 1024.0)

        // Fallback Hermes regex parse only if native MLX stream didn't emit structured calls
        if parsedCalls.isEmpty {
            parsedCalls = HermesToolParser.parseToolCalls(from: fullText)
        }
        let cleanText = HermesToolParser.cleanFinalText(from: fullText)

        return OnDeviceTurnResult(
            toolCalls: parsedCalls,
            text: cleanText,
            rawText: fullText,
            tokensPerSecond: tokPerSec,
            promptTokens: promptTokens,
            ttftMs: ttftMs,
            totalMs: totalMs,
            tokenCount: genTokens,
            peakMemoryMB: peakMB,
            huginnAvgTicks: huginnAvgTicks,
            huginnMaxTicks: huginnMaxTicks
        )
    }

    private static func toSendableValue(_ v: Any) -> any Sendable {
        if let s = v as? String { return s }
        if let b = v as? Bool { return b }
        if let i = v as? Int { return i }
        if let d = v as? Double { return d }
        if let arr = v as? [Any] { return arr.map { toSendableValue($0) } }
        if let dict = v as? [String: Any] { return toSendableDict(dict) }
        return String(describing: v)
    }

    private static func toSendableDict(_ dict: [String: Any]) -> [String: any Sendable] {
        var out: [String: any Sendable] = [:]
        for (k, v) in dict {
            out[k] = toSendableValue(v)
        }
        return out
    }
}

#else

public actor OnDeviceMLXEngine {
    public static let bundledModelFolderName = "qwen3-0.6b-tool-4bit"
    public private(set) var loadedModelName: String?
    public private(set) var huginnGraftActive: Bool = false

    public init() {}

    public static func resolveDefaultModelDirectory() -> URL? { nil }
    public func isLoaded() -> Bool { false }
    public func load(from directory: URL? = nil) async throws -> String {
        throw NSError(domain: "OnDeviceMLXEngine", code: 501, userInfo: [NSLocalizedDescriptionKey: "MLXLLM not linked in this build."])
    }
    public func cancelActiveGeneration() async {}
    public func pauseForBackground() async {}
    public func unload() async {}
    public func generateTurn(messages: [[String: Any]], tools: [[String: Any]], maxTokens: Int = 256, temperature: Float = 0.0, haltEps: Float? = 0.08) async throws -> OnDeviceTurnResult {
        throw NSError(domain: "OnDeviceMLXEngine", code: 501, userInfo: [NSLocalizedDescriptionKey: "MLXLLM not linked in this build."])
    }
}

#endif
