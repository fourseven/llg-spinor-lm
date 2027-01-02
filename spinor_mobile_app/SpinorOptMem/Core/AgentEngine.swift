import Foundation

public enum InferenceMode: String, CaseIterable, Identifiable, Sendable {
    case onDevice = "on_device"
    case companion = "companion"
    public var id: String { rawValue }
    public var displayName: String {
        switch self {
        case .onDevice: return "On-Device (Qwen3-0.6B MLX)"
        case .companion: return "Mac Companion (Gemma 4 S²)"
        }
    }
}

public struct ToolCallRecord: Identifiable, Hashable, Codable, Sendable {
    public let id: UUID
    public let name: String
    public let argumentsJSON: String
    public let output: String

    public init(id: UUID = UUID(), name: String, argumentsJSON: String, output: String) {
        self.id = id
        self.name = name
        self.argumentsJSON = argumentsJSON
        self.output = output
    }
}

public struct ChatTurn: Identifiable, Codable, Sendable {
    public let id: UUID
    public let role: String // "user" | "assistant"
    public var text: String
    public var isAudio: Bool
    public var isError: Bool
    public var isCancelled: Bool
    public var toolCalls: [ToolCallRecord]
    public var tokensPerSecond: Double?
    public var promptTokens: Int?
    public var peakMemoryMB: Double?
    public var s2AvgSteps: Double?
    public var s2MaxTicks: Int
    public var maxEntropy: Double?
    public var latencyMs: Double?
    public var escalated: Bool
    public var backend: String

    public init(
        id: UUID = UUID(),
        role: String,
        text: String,
        isAudio: Bool = false,
        isError: Bool = false,
        isCancelled: Bool = false,
        toolCalls: [ToolCallRecord] = [],
        tokensPerSecond: Double? = nil,
        promptTokens: Int? = nil,
        peakMemoryMB: Double? = nil,
        s2AvgSteps: Double? = nil,
        s2MaxTicks: Int = 6,
        maxEntropy: Double? = nil,
        latencyMs: Double? = nil,
        escalated: Bool = false,
        backend: String = ""
    ) {
        self.id = id
        self.role = role
        self.text = text
        self.isAudio = isAudio
        self.isError = isError
        self.isCancelled = isCancelled
        self.toolCalls = toolCalls
        self.tokensPerSecond = tokensPerSecond
        self.promptTokens = promptTokens
        self.peakMemoryMB = peakMemoryMB
        self.s2AvgSteps = s2AvgSteps
        self.s2MaxTicks = s2MaxTicks
        self.maxEntropy = maxEntropy
        self.latencyMs = latencyMs
        self.escalated = escalated
        self.backend = backend
    }

    enum CodingKeys: String, CodingKey {
        case id, role, text, isAudio, isError, isCancelled, toolCalls
        case tokensPerSecond, promptTokens, peakMemoryMB
        case s2AvgSteps, s2MaxTicks, maxEntropy, latencyMs, escalated, backend
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decodeIfPresent(UUID.self, forKey: .id) ?? UUID()
        role = try c.decode(String.self, forKey: .role)
        text = try c.decode(String.self, forKey: .text)
        isAudio = try c.decodeIfPresent(Bool.self, forKey: .isAudio) ?? false
        isError = try c.decodeIfPresent(Bool.self, forKey: .isError) ?? false
        isCancelled = try c.decodeIfPresent(Bool.self, forKey: .isCancelled) ?? false
        toolCalls = try c.decodeIfPresent([ToolCallRecord].self, forKey: .toolCalls) ?? []
        tokensPerSecond = try c.decodeIfPresent(Double.self, forKey: .tokensPerSecond)
        promptTokens = try c.decodeIfPresent(Int.self, forKey: .promptTokens)
        peakMemoryMB = try c.decodeIfPresent(Double.self, forKey: .peakMemoryMB)
        s2AvgSteps = try c.decodeIfPresent(Double.self, forKey: .s2AvgSteps)
        s2MaxTicks = try c.decodeIfPresent(Int.self, forKey: .s2MaxTicks) ?? 6
        maxEntropy = try c.decodeIfPresent(Double.self, forKey: .maxEntropy)
        latencyMs = try c.decodeIfPresent(Double.self, forKey: .latencyMs)
        escalated = try c.decodeIfPresent(Bool.self, forKey: .escalated) ?? false
        backend = try c.decodeIfPresent(String.self, forKey: .backend) ?? ""
    }
}

public struct ServerHealth: Decodable, Sendable {
    public let status: String
    public let model: String
    public let s2_graft_active: Bool
    public let s2_layer: Int?
    public let s2_alpha: Double
    public let s2_max_ticks: Int
    public let escalate_model: String?
}

public struct PendingToolApproval: Identifiable, @unchecked Sendable {
    public let id = UUID()
    public let turnId: UUID
    public let calls: [ValidatedToolCall]
}

/// Pure helper enforcing a bounded prompt token budget (protects 6 GB iPhone 12 Pro KV memory).
public enum PromptBudgeter {
    /// Conservative 3,200-token prompt budget (reserves 384 output tokens -> <= 3,584 total tokens).
    public static let defaultMaxPromptTokens = 3200
    /// Estimated fixed overhead for the 9 built-in tool schemas (~850 tokens).
    public static let toolSchemaOverheadTokens = 900

    public static func estimateTokens(_ text: String) -> Int {
        max(1, Int(ceil(Double(text.utf8.count) / 3.4)))
    }

    /// Build bounded OpenAI-style messages from persisted `ChatTurn`s + fresh system prompt.
    public static func buildMessages(
        systemPrompt: String,
        turns: [ChatTurn],
        maxPromptTokens: Int = defaultMaxPromptTokens,
        includeToolOverhead: Bool = true
    ) -> [[String: Any]] {
        let fixedCost = estimateTokens(systemPrompt) + (includeToolOverhead ? toolSchemaOverheadTokens : 0)
        var remaining = max(256, maxPromptTokens - fixedCost)

        // Walk newest -> oldest, excluding failed/cancelled turns, keeping complete exchanges within budget
        let usable = turns.filter { !$0.isError && !$0.isCancelled }
        var selected: [[String: Any]] = []
        for turn in usable.reversed() {
            let content = turn.text.count > 1200 ? String(turn.text.prefix(1200)) + "…" : turn.text
            let cost = estimateTokens(content) + 8
            if cost > remaining && !selected.isEmpty {
                break
            }
            selected.append(["role": turn.role, "content": content])
            remaining = max(0, remaining - cost)
        }
        selected.reverse()

        // Ensure first non-system turn is a user message
        while let first = selected.first, (first["role"] as? String) != "user" {
            selected.removeFirst()
        }

        var out: [[String: Any]] = [["role": "system", "content": systemPrompt]]
        out.append(contentsOf: selected)
        return out
    }
}

/// Main @MainActor agent & TurnCoordinator uniting OptMem + 100% On-Device Qwen3-0.6B MLX
/// + ToolPolicy confirmation gate + Mid-Turn Steering (Cancel/Redirect) + Keychain secrets.
@MainActor
public final class AgentEngine: ObservableObject {
    @Published public var sessions: [ChatSessionRecord] = []
    @Published public var activeSessionId: UUID = UUID()
    @Published public var activeSessionTitle: String = "New Chat"
    @Published public var turns: [ChatTurn] = []
    @Published public var isBusy: Bool = false
    @Published public var isLoadingModel: Bool = false
    @Published public var onDeviceModelName: String?
    @Published public var onDeviceHuginnActive: Bool = false
    @Published public var lastPeakMemoryMB: Double?
    @Published public var serverHealth: ServerHealth?
    @Published public var statusBanner: String?
    @Published public var wakeItems: [OptMemStore.WakeItem] = []
    @Published public var pendingMerge: OptMemStore.PendingMerge?
    @Published public var memoryCount: Int = 0
    @Published public var discoveredMCPTools: [MCPDiscoveredTool] = []
    @Published public var pendingApproval: PendingToolApproval?

    // Persisted Settings (non-secret settings in UserDefaults; credentials in Keychain)
    @Published public var inferenceMode: InferenceMode {
        didSet { UserDefaults.standard.set(inferenceMode.rawValue, forKey: "spinor.inferenceMode") }
    }
    @Published public var serverURL: String {
        didSet { UserDefaults.standard.set(serverURL, forKey: "spinor.serverURL") }
    }
    @Published public var exaAPIKey: String {
        didSet {
            let trimmed = exaAPIKey.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty {
                KeychainStore.delete("exa_api_key")
                UserDefaults.standard.set(true, forKey: "spinor.exaKeyExplicitlyCleared")
            } else {
                KeychainStore.set(trimmed, for: "exa_api_key")
                UserDefaults.standard.set(false, forKey: "spinor.exaKeyExplicitlyCleared")
            }
            UserDefaults.standard.removeObject(forKey: "spinor.exaAPIKey")
        }
    }
    @Published public var autoApproveMemorySave: Bool {
        didSet { UserDefaults.standard.set(autoApproveMemorySave, forKey: "spinor.autoApproveMemorySave") }
    }
    @Published public var allowCompanionEscalation: Bool {
        didSet { UserDefaults.standard.set(allowCompanionEscalation, forKey: "spinor.allowCompanionEscalation") }
    }
    @Published public var enableDebugLog: Bool {
        didSet { UserDefaults.standard.set(enableDebugLog, forKey: "spinor.enableDebugLog") }
    }
    @Published public var haltEps: Double {
        didSet { UserDefaults.standard.set(haltEps, forKey: "spinor.haltEps") }
    }
    @Published public var entropyThreshold: Double {
        didSet { UserDefaults.standard.set(entropyThreshold, forKey: "spinor.entropyThreshold") }
    }
    @Published public var mcpServers: [MCPServerConfig] {
        didSet { saveMCPServersSecurely(mcpServers) }
    }

    public let optMem: OptMemStore
    public let sessionStore: SessionStore
    public let registry: ToolRegistry
    public let mlxEngine = OnDeviceMLXEngine()
    private let debugLogURL: URL
    private var activeSessionCreatedAt: Date = Date()

    // TurnCoordinator state
    private var activeTurnTask: Task<Void, Never>?
    private var activeTurnId: UUID?
    private var approvalContinuation: CheckedContinuation<Bool, Never>?

    public init() {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
        let memURL = docs.appendingPathComponent("optmem", isDirectory: true)
        let sessionsURL = docs.appendingPathComponent("sessions", isDirectory: true)
        self.debugLogURL = docs.appendingPathComponent("chat_debug.jsonl")
        self.optMem = try! OptMemStore(rootURL: memURL)
        self.sessionStore = try! SessionStore(rootURL: sessionsURL)
        self.registry = ToolRegistry(optMem: optMem)

        let savedMode = UserDefaults.standard.string(forKey: "spinor.inferenceMode")
        self.inferenceMode = InferenceMode(rawValue: savedMode ?? "") ?? .onDevice
        self.serverURL = UserDefaults.standard.string(forKey: "spinor.serverURL") ?? "http://192.168.1.164:8090"

        // Load Exa API key from Keychain (with one-time migration from legacy UserDefaults or bundled dev plist unless explicitly cleared)
        let explicitlyCleared = UserDefaults.standard.bool(forKey: "spinor.exaKeyExplicitlyCleared")
        if let kc = KeychainStore.get("exa_api_key"), !kc.isEmpty {
            self.exaAPIKey = kc
        } else if let legacy = UserDefaults.standard.string(forKey: "spinor.exaAPIKey"), !legacy.isEmpty {
            KeychainStore.set(legacy, for: "exa_api_key")
            UserDefaults.standard.removeObject(forKey: "spinor.exaAPIKey")
            self.exaAPIKey = legacy
        } else if !explicitlyCleared {
            let bundled = Self.loadBundledSecret(key: "EXA_API_KEY")
            if !bundled.isEmpty {
                KeychainStore.set(bundled, for: "exa_api_key")
            }
            self.exaAPIKey = bundled
        } else {
            self.exaAPIKey = ""
        }

        let savedAutoMem = UserDefaults.standard.object(forKey: "spinor.autoApproveMemorySave") as? Bool
        self.autoApproveMemorySave = savedAutoMem ?? true
        self.allowCompanionEscalation = UserDefaults.standard.bool(forKey: "spinor.allowCompanionEscalation")
        self.enableDebugLog = UserDefaults.standard.bool(forKey: "spinor.enableDebugLog")
        let savedEps = UserDefaults.standard.object(forKey: "spinor.haltEps") as? Double
        self.haltEps = savedEps ?? 0.08
        let savedEnt = UserDefaults.standard.object(forKey: "spinor.entropyThreshold") as? Double
        self.entropyThreshold = savedEnt ?? 0.85

        // Load MCP servers metadata from UserDefaults and hydrate bearer tokens from Keychain
        if let d = UserDefaults.standard.data(forKey: "spinor.mcpServers"),
           var decoded = try? JSONDecoder().decode([MCPServerConfig].self, from: d) {
            for i in decoded.indices {
                let account = "mcp_token_\(decoded[i].id.uuidString)"
                if let kcTok = KeychainStore.get(account) {
                    decoded[i].bearerToken = kcTok
                } else if !decoded[i].bearerToken.isEmpty {
                    KeychainStore.set(decoded[i].bearerToken, for: account)
                }
            }
            self.mcpServers = decoded
        } else {
            self.mcpServers = []
        }

        refreshMemoryState()
        self.sessions = sessionStore.listSessions()
        if let latest = self.sessions.first {
            selectSession(latest)
        } else {
            startFreshSession()
        }
    }

    private func saveMCPServersSecurely(_ servers: [MCPServerConfig]) {
        var stripped: [MCPServerConfig] = []
        for s in servers {
            let account = "mcp_token_\(s.id.uuidString)"
            KeychainStore.set(s.bearerToken, for: account)
            var copy = s
            copy.bearerToken = ""
            stripped.append(copy)
        }
        if let d = try? JSONEncoder().encode(stripped) {
            UserDefaults.standard.set(d, forKey: "spinor.mcpServers")
        }
    }

    public var isBackendReady: Bool {
        switch inferenceMode {
        case .onDevice: return onDeviceModelName != nil
        case .companion: return serverHealth != nil
        }
    }

    public func refreshMemoryState() {
        wakeItems = optMem.wakeItems(budget: 48)
        pendingMerge = optMem.nextPendingMerge()
        memoryCount = optMem.count
    }

    private static func loadBundledSecret(key: String) -> String {
        guard let url = Bundle.main.url(forResource: "LocalSecrets", withExtension: "plist"),
              let data = try? Data(contentsOf: url),
              let dict = try? PropertyListSerialization.propertyList(from: data, format: nil) as? [String: Any],
              let val = dict[key] as? String else {
            return ""
        }
        return val.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func buildSystemPrompt() -> String {
        let df = DateFormatter()
        df.locale = Locale(identifier: "en_US_POSIX")
        df.dateFormat = "yyyy-MM-dd (EEEE) HH:mm zzz"
        df.timeZone = TimeZone.current
        let nowLine = df.string(from: Date())

        // Keep wake bounded to 16 nodes (~450 tokens max) for tight 6 GB iPhone KV budget
        let wakeContext = optMem.wakeText(budget: 16)
        return """
        You are Spinor, an on-device mobile assistant with Exa web search and permanent OptMem memory.
        Current local date/time: \(nowLine). Resolve relative dates (today, tomorrow, next Friday) using this date.
        For ANY question about places, food, restaurants, travel, facts, or recommendations — including broad or follow-up questions like "what's the best food there?" — ALWAYS call `exa_search` with a self-contained query instead of refusing.
        Call `save_memory` only when explicitly asked to remember something, and `search_memory` only when asked what you remember.
        Answer simple greetings directly without calling a tool.

        ## OptMem (wake)
        \(wakeContext)
        """
    }

    public func startFreshSession() {
        stopCurrentTurn()
        refreshMemoryState()
        activeSessionId = UUID()
        activeSessionTitle = "New Chat"
        activeSessionCreatedAt = Date()
        turns = []
    }

    public func selectSession(_ session: ChatSessionRecord) {
        stopCurrentTurn()
        refreshMemoryState()
        activeSessionId = session.id
        activeSessionTitle = session.title
        activeSessionCreatedAt = session.createdAt
        turns = session.turns
    }

    public func deleteSession(id: UUID) {
        if activeSessionId == id {
            stopCurrentTurn()
        }
        sessionStore.delete(id: id)
        sessions = sessionStore.listSessions()
        if activeSessionId == id {
            if let next = sessions.first {
                selectSession(next)
            } else {
                startFreshSession()
            }
        }
    }

    private func persistActiveSession() {
        guard !turns.isEmpty else { return }
        if activeSessionTitle == "New Chat", let firstUser = turns.first(where: { $0.role == "user" })?.text {
            let cleaned = firstUser
                .replacingOccurrences(of: "\n", with: " ")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if !cleaned.isEmpty {
                activeSessionTitle = cleaned.count > 44 ? String(cleaned.prefix(44)) + "…" : cleaned
            }
        }
        let record = ChatSessionRecord(
            id: activeSessionId,
            title: activeSessionTitle,
            createdAt: activeSessionCreatedAt,
            updatedAt: Date(),
            turns: turns,
            apiMessagesJSON: nil
        )
        let store = sessionStore
        // Update in-memory list immediately without re-decoding every file on disk on MainActor
        if let idx = sessions.firstIndex(where: { $0.id == record.id }) {
            sessions[idx] = record
        } else {
            sessions.insert(record, at: 0)
        }
        sessions.sort { $0.updatedAt > $1.updatedAt }
        Task.detached(priority: .utility) {
            try? store.save(record)
        }
    }

    // MARK: - Backend & Lifecycle

    public func prepareBackend() async {
        switch inferenceMode {
        case .onDevice:
            await loadOnDeviceModel()
        case .companion:
            await pingServer()
        }
    }

    public func loadOnDeviceModel(from customURL: URL? = nil) async {
        guard !isLoadingModel else { return }
        isLoadingModel = true
        statusBanner = "Loading Qwen3-0.6B 4-bit MLX onto Metal GPU…"
        defer { isLoadingModel = false }
        do {
            let name = try await mlxEngine.load(from: customURL)
            onDeviceModelName = name
            onDeviceHuginnActive = await mlxEngine.huginnGraftActive
            statusBanner = onDeviceHuginnActive
                ? "On-device ready: \(name) + Huginn L13"
                : "On-device ready: \(name)"
        } catch {
            onDeviceModelName = nil
            onDeviceHuginnActive = false
            statusBanner = "On-device load error: \(error.localizedDescription)"
        }
    }

    public func unloadOnDeviceModel() async {
        stopCurrentTurn()
        await mlxEngine.unload()
        onDeviceModelName = nil
        onDeviceHuginnActive = false
        statusBanner = "Model unloaded from Metal memory."
    }

    /// Pause Metal GPU work cleanly whenever the app leaves `.active` so iOS never kills the app for background GPU commands.
    public func handleScenePhase(isActive: Bool) {
        if !isActive {
            stopCurrentTurn()
            Task {
                await mlxEngine.pauseForBackground()
            }
        }
    }

    public func pingServer() async {
        guard let url = URL(string: "\(serverURL.trimmingCharacters(in: CharacterSet(charactersIn: "/")))/health") else {
            statusBanner = "Invalid server URL"
            serverHealth = nil
            return
        }
        do {
            let (data, _) = try await URLSession.shared.data(from: url)
            let h = try JSONDecoder().decode(ServerHealth.self, from: data)
            serverHealth = h
            statusBanner = "Connected: \(h.model) · S² \(h.s2_graft_active ? "active (L\(h.s2_layer ?? 19))" : "off")"
        } catch {
            serverHealth = nil
            statusBanner = "Server offline (\(error.localizedDescription))"
        }
    }

    public func refreshMCP() async {
        let (tools, logs) = await registry.refreshMCPTools(servers: mcpServers)
        discoveredMCPTools = tools
        statusBanner = logs.isEmpty ? "No enabled MCP servers" : logs.joined(separator: " · ")
    }

    // MARK: - TurnCoordinator: Send, Stop, Mid-Turn Steer, & Tool Approval

    public func sendText(_ text: String, fromVoice: Bool = false) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        if isBusy {
            steerTurn(trimmed, fromVoice: fromVoice)
            return
        }
        turns.append(ChatTurn(role: "user", text: trimmed, isAudio: fromVoice))
        persistActiveSession()
        launchTurn(audioData: nil)
    }

    public func sendAudio(_ wavData: Data) {
        guard !wavData.isEmpty, !isBusy else { return }
        turns.append(ChatTurn(role: "user", text: "Voice command (\(wavData.count / 1024) KB WAV)", isAudio: true))
        persistActiveSession()
        launchTurn(audioData: wavData)
    }

    /// Cancel any in-flight generation, network request, or pending approval cleanly.
    public func stopCurrentTurn() {
        resolvePendingApproval(approved: false)
        let hadActive = (activeTurnTask != nil) || isBusy
        activeTurnId = nil
        activeTurnTask?.cancel()
        activeTurnTask = nil
        isBusy = false
        if hadActive {
            Task { await mlxEngine.cancelActiveGeneration() }
        }
    }

    /// Mid-turn steering: immediately cancels the in-flight turn (Metal decode / Exa / MCP) and redirects with the new instruction.
    public func steerTurn(_ newText: String, fromVoice: Bool = false) {
        let trimmed = newText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        stopCurrentTurn()
        turns.append(ChatTurn(role: "assistant", text: "(Steered — cancelled previous turn)", isCancelled: true))
        turns.append(ChatTurn(role: "user", text: trimmed, isAudio: fromVoice))
        persistActiveSession()
        launchTurn(audioData: nil)
    }

    public func approvePendingTools() {
        resolvePendingApproval(approved: true)
    }

    public func denyPendingTools() {
        resolvePendingApproval(approved: false)
    }

    private func resolvePendingApproval(approved: Bool) {
        pendingApproval = nil
        if let cont = approvalContinuation {
            approvalContinuation = nil
            cont.resume(returning: approved)
        }
    }

    private func requestUserApproval(turnId: UUID, calls: [ValidatedToolCall]) async -> Bool {
        guard activeTurnId == turnId, !Task.isCancelled else { return false }
        return await withTaskCancellationHandler {
            await withCheckedContinuation { (cont: CheckedContinuation<Bool, Never>) in
                self.approvalContinuation = cont
                self.pendingApproval = PendingToolApproval(turnId: turnId, calls: calls)
            }
        } onCancel: {
            Task { @MainActor in
                self.resolvePendingApproval(approved: false)
            }
        }
    }

    /// Trigger binary-tree summary compression (`memo nap`) with safety length & non-empty checks.
    public func runAutoNap() async {
        guard !isBusy, let pending = optMem.nextPendingMerge() else { return }
        isBusy = true
        defer { isBusy = false }

        // Deterministic compact merge for short pairs; otherwise ask active model and validate length
        let combined = "\(pending.leftText); \(pending.rightText)"
        if combined.utf8.count <= 240 {
            if let _ = try? optMem.nap(lo: pending.node.lo, hi: pending.node.hi, summary: combined) {
                refreshMemoryState()
                statusBanner = "OptMem napped \(pending.node.label) (lossless merge)"
                return
            }
        }

        let snap = captureTurnSnapshot(turnId: UUID())
        let napPrompt = """
        Merge these two OptMem entries into ONE concise factual line (max 220 chars, preserving all names, numbers, dates, and decisions):
        A (\(pending.left.label)): \(pending.leftText)
        B (\(pending.right.label)): \(pending.rightText)
        Reply with ONLY the single merged summary line.
        """
        do {
            let resp = try await generateTurn(
                messages: [["role": "user", "content": napPrompt]],
                tools: [],
                audioB64: nil,
                maxTokens: 96,
                snapshot: snap
            )
            let cleaned = resp.text
                .replacingOccurrences(of: "\n", with: " ")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard !cleaned.isEmpty, cleaned.count >= 8, !cleaned.lowercased().hasPrefix("i'm sorry") else {
                statusBanner = "Nap skipped (summary did not pass quality check)."
                return
            }
            _ = try optMem.nap(lo: pending.node.lo, hi: pending.node.hi, summary: String(cleaned.prefix(240)))
            refreshMemoryState()
            statusBanner = "OptMem napped \(pending.node.label)"
        } catch {
            statusBanner = "Nap failed: \(error.localizedDescription)"
        }
    }

    // MARK: - Opt-in Redacted Debug Log

    public func clearDebugLog() {
        try? FileManager.default.removeItem(at: debugLogURL)
        statusBanner = "Cleared diagnostic log."
    }

    private func appendDebugLog(_ entry: [String: Any]) {
        guard enableDebugLog else { return }
        var payload = entry
        payload["ts"] = ISO8601DateFormatter().string(from: Date())
        guard let data = try? JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys]),
              let line = String(data: data, encoding: .utf8) else { return }
        let url = debugLogURL
        Task.detached(priority: .utility) {
            var lines: [String] = []
            if let existing = try? String(contentsOf: url, encoding: .utf8) {
                lines = existing.components(separatedBy: .newlines).filter { !$0.isEmpty }
            }
            lines.append(line)
            if lines.count > 100 {
                lines = Array(lines.suffix(100))
            }
            try? (lines.joined(separator: "\n") + "\n").write(to: url, atomically: true, encoding: .utf8)
        }
    }

    // MARK: - Immutable Turn Snapshot & Execution Loop

    private struct TurnSnapshot: Sendable {
        let turnId: UUID
        let sessionId: UUID
        let inferenceMode: InferenceMode
        let serverURL: String
        let haltEps: Double
        let entropyThreshold: Double
        let allowCompanionEscalation: Bool
        let autoApproveMemorySave: Bool
        let toolSnapshot: ToolExecutionSnapshot
    }

    private struct UnifiedTurnResponse {
        let toolCalls: [(name: String, arguments: [String: Any])]
        let text: String
        let rawText: String
        let tokensPerSecond: Double?
        let promptTokens: Int?
        let peakMemoryMB: Double?
        let maxEntropy: Double?
        let s2AvgSteps: Double?
        let s2MaxTicks: Int
        let escalated: Bool
        let backend: String
        let totalMs: Double
    }

    private func captureTurnSnapshot(turnId: UUID) -> TurnSnapshot {
        TurnSnapshot(
            turnId: turnId,
            sessionId: activeSessionId,
            inferenceMode: inferenceMode,
            serverURL: serverURL,
            haltEps: haltEps,
            entropyThreshold: entropyThreshold,
            allowCompanionEscalation: allowCompanionEscalation,
            autoApproveMemorySave: autoApproveMemorySave,
            toolSnapshot: ToolExecutionSnapshot(
                exaAPIKey: exaAPIKey,
                mcpServers: mcpServers,
                mcpTools: discoveredMCPTools
            )
        )
    }

    private func isTurnCurrent(_ snap: TurnSnapshot) -> Bool {
        activeTurnId == snap.turnId && activeSessionId == snap.sessionId && !Task.isCancelled
    }

    private func launchTurn(audioData: Data?) {
        let turnId = UUID()
        let snap = captureTurnSnapshot(turnId: turnId)
        activeTurnId = turnId
        isBusy = true

        activeTurnTask = Task { [weak self] in
            guard let self else { return }
            await self.executeTurn(snapshot: snap, audioData: audioData)
        }
    }

    private func executeTurn(snapshot snap: TurnSnapshot, audioData: Data?) async {
        defer {
            if activeTurnId == snap.turnId {
                activeTurnId = nil
                activeTurnTask = nil
                isBusy = false
                refreshMemoryState()
                persistActiveSession()
            }
        }

        let (tools, allowedToolNames) = registry.buildTurnTools(snapshot: snap.toolSnapshot)
        let systemPrompt = buildSystemPrompt()
        var turnMessages = PromptBudgeter.buildMessages(
            systemPrompt: systemPrompt,
            turns: turns,
            includeToolOverhead: !tools.isEmpty
        )
        if audioData != nil {
            if let last = turnMessages.last, (last["role"] as? String) == "user" {
                turnMessages[turnMessages.count - 1] = ["role": "user", "content": "(spoken audio command)"]
            } else {
                turnMessages.append(["role": "user", "content": "(spoken audio command)"])
            }
        }

        var pendingAudioB64 = audioData?.base64EncodedString()
        var executedRecords: [ToolCallRecord] = []
        var lastResp: UnifiedTurnResponse?
        let maxIterations = (snap.inferenceMode == .onDevice) ? 1 : 6

        for iter in 0..<maxIterations {
            guard isTurnCurrent(snap) else { return }
            do {
                let resp = try await generateTurn(
                    messages: turnMessages,
                    tools: tools,
                    audioB64: pendingAudioB64,
                    maxTokens: 256,
                    snapshot: snap
                )
                guard isTurnCurrent(snap) else { return }
                lastResp = resp
                pendingAudioB64 = nil
                if let peak = resp.peakMemoryMB {
                    lastPeakMemoryMB = peak
                }

                appendDebugLog([
                    "event": "model_turn",
                    "iter": iter,
                    "mode": snap.inferenceMode.rawValue,
                    "tool_calls": resp.toolCalls.map { $0.name },
                    "prompt_tokens": resp.promptTokens ?? -1,
                    "tok_per_s": resp.tokensPerSecond ?? -1,
                    "peak_mb": resp.peakMemoryMB ?? -1,
                    "total_ms": resp.totalMs,
                ])

                let latestUserText = turns.last(where: { $0.role == "user" })?.text ?? ""
                let previousSearchTopic: String? = turns
                    .flatMap { $0.toolCalls }
                    .last(where: { $0.name == "exa_search" })
                    .flatMap { rec in
                        guard let d = rec.argumentsJSON.data(using: .utf8),
                              let obj = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else { return nil }
                        return obj["query"] as? String
                    }

                var effectiveRawCalls = resp.toolCalls
                // Recover from memorized 0.6B knowledge-refusal templates on real questions by dispatching Exa search
                if effectiveRawCalls.isEmpty,
                   snap.inferenceMode == .onDevice,
                   !snap.toolSnapshot.exaAPIKey.isEmpty,
                   allowedToolNames.contains("exa_search"),
                   SearchQueryGuard.isKnowledgeRefusal(resp.text) {
                    let fallbackQuery = SearchQueryGuard.buildFallbackSearchQuery(
                        userMessage: latestUserText,
                        previousSearchTopic: previousSearchTopic
                    )
                    if !fallbackQuery.isEmpty {
                        effectiveRawCalls = [("exa_search", ["query": fallbackQuery])]
                    }
                }

                if effectiveRawCalls.isEmpty {
                    let reply = resp.text.isEmpty ? "(done)" : resp.text
                    turns.append(ChatTurn(
                        role: "assistant",
                        text: reply,
                        toolCalls: executedRecords,
                        tokensPerSecond: resp.tokensPerSecond,
                        promptTokens: resp.promptTokens,
                        peakMemoryMB: resp.peakMemoryMB,
                        s2AvgSteps: resp.s2AvgSteps,
                        s2MaxTicks: resp.s2MaxTicks,
                        maxEntropy: resp.maxEntropy,
                        latencyMs: resp.totalMs,
                        escalated: resp.escalated,
                        backend: resp.backend
                    ))
                    return
                }

                // Enforce ToolPolicy allowlist, typed validation, deduplication, and risk classification
                let evaluation = ToolPolicy.evaluate(
                    rawCalls: effectiveRawCalls,
                    allowedToolNames: allowedToolNames,
                    autoApproveMemorySave: snap.autoApproveMemorySave
                )

                for rej in evaluation.rejected {
                    executedRecords.append(ToolCallRecord(
                        name: rej.name,
                        argumentsJSON: "{}",
                        output: "Blocked by ToolPolicy: \(rej.reason)"
                    ))
                }

                // Pause for user confirmation if any call is consequential (.writeConfirm)
                let confirmNeeded = evaluation.accepted.filter { $0.risk == .writeConfirm }
                var approvedWrites = true
                if !confirmNeeded.isEmpty {
                    approvedWrites = await requestUserApproval(turnId: snap.turnId, calls: confirmNeeded)
                    guard isTurnCurrent(snap) else { return }
                }

                if snap.inferenceMode == .companion {
                    let oaCalls: [[String: Any]] = evaluation.accepted.map { tc in
                        ["type": "function", "function": ["name": tc.name, "arguments": tc.arguments]]
                    }
                    if !oaCalls.isEmpty {
                        turnMessages.append(["role": "assistant", "tool_calls": oaCalls])
                    }
                }

                for tc in evaluation.accepted {
                    guard isTurnCurrent(snap) else { return }
                    var effectiveCall = tc
                    if tc.name == "exa_search", let q = tc.arguments["query"] as? String {
                        let refined = SearchQueryGuard.refine(
                            modelQuery: q,
                            userMessage: latestUserText,
                            previousSearchTopic: previousSearchTopic
                        )
                        if refined != q {
                            var newArgs = tc.arguments
                            newArgs["query"] = refined
                            effectiveCall = ValidatedToolCall(
                                id: tc.id,
                                name: tc.name,
                                arguments: newArgs,
                                canonicalArgsJSON: ToolPolicy.canonicalJSON(newArgs),
                                risk: tc.risk
                            )
                        }
                    }
                    let toolOut: String
                    if effectiveCall.risk == .writeConfirm && !approvedWrites {
                        toolOut = "Denied by user."
                    } else {
                        toolOut = await registry.execute(call: effectiveCall, snapshot: snap.toolSnapshot)
                    }
                    guard isTurnCurrent(snap) else { return }
                    appendDebugLog([
                        "event": "tool_exec",
                        "name": effectiveCall.name,
                        "risk": effectiveCall.risk.rawValue,
                        "output_chars": toolOut.count,
                    ])
                    executedRecords.append(ToolCallRecord(name: effectiveCall.name, argumentsJSON: effectiveCall.canonicalArgsJSON, output: toolOut))
                    if snap.inferenceMode == .companion {
                        turnMessages.append(["role": "tool", "name": effectiveCall.name, "content": toolOut])
                    }
                }
                refreshMemoryState()
            } catch is CancellationError {
                return
            } catch let e as URLError where e.code == .cancelled {
                return
            } catch {
                guard isTurnCurrent(snap) else { return }
                appendDebugLog([
                    "event": "error",
                    "mode": snap.inferenceMode.rawValue,
                    "error": error.localizedDescription,
                ])
                let hint = snap.inferenceMode == .onDevice
                    ? "Check that the bundled `qwen3-0.6b-tool-4bit` model is present."
                    : "Check that gemma4_s2_server.py is running at \(snap.serverURL)."
                turns.append(ChatTurn(
                    role: "assistant",
                    text: "Inference error: \(error.localizedDescription)\n\(hint)",
                    isError: true,
                    toolCalls: executedRecords
                ))
                return
            }
        }

        // Always surface executed tool results directly on single-shot on-device routing or max-iter exit
        guard isTurnCurrent(snap), !executedRecords.isEmpty else { return }
        let summary = executedRecords.map { rec in
            executedRecords.count == 1 ? rec.output : "[\(rec.name)]\n\(rec.output)"
        }.joined(separator: "\n\n")
        turns.append(ChatTurn(
            role: "assistant",
            text: summary,
            toolCalls: executedRecords,
            tokensPerSecond: lastResp?.tokensPerSecond,
            promptTokens: lastResp?.promptTokens,
            peakMemoryMB: lastResp?.peakMemoryMB,
            s2AvgSteps: lastResp?.s2AvgSteps,
            s2MaxTicks: lastResp?.s2MaxTicks ?? 0,
            maxEntropy: lastResp?.maxEntropy,
            latencyMs: lastResp?.totalMs,
            escalated: lastResp?.escalated ?? false,
            backend: lastResp?.backend ?? "on_device_qwen3_0.6b"
        ))
    }

    private func generateTurn(
        messages: [[String: Any]],
        tools: [[String: Any]],
        audioB64: String?,
        maxTokens: Int,
        snapshot snap: TurnSnapshot
    ) async throws -> UnifiedTurnResponse {
        switch snap.inferenceMode {
        case .onDevice:
            if onDeviceModelName == nil {
                let name = try await mlxEngine.load()
                onDeviceModelName = name
                onDeviceHuginnActive = await mlxEngine.huginnGraftActive
            }
            let r = try await mlxEngine.generateTurn(
                messages: messages,
                tools: tools,
                maxTokens: maxTokens,
                temperature: 0.0,
                haltEps: Float(snap.haltEps)
            )
            return UnifiedTurnResponse(
                toolCalls: r.toolCalls,
                text: r.text,
                rawText: r.rawText,
                tokensPerSecond: r.tokensPerSecond,
                promptTokens: r.promptTokens,
                peakMemoryMB: r.peakMemoryMB,
                maxEntropy: nil,
                s2AvgSteps: r.huginnAvgTicks,
                s2MaxTicks: r.huginnMaxTicks,
                escalated: false,
                backend: onDeviceHuginnActive ? "on_device_qwen3_huginn" : "on_device_qwen3_0.6b",
                totalMs: r.totalMs
            )

        case .companion:
            return try await callCompanionServer(
                messages: messages,
                tools: tools,
                audioB64: audioB64,
                maxTokens: maxTokens,
                snapshot: snap
            )
        }
    }

    private func callCompanionServer(
        messages: [[String: Any]],
        tools: [[String: Any]],
        audioB64: String?,
        maxTokens: Int,
        snapshot snap: TurnSnapshot
    ) async throws -> UnifiedTurnResponse {
        let base = snap.serverURL.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        guard let url = URL(string: "\(base)/v1/agent/turn") else {
            throw NSError(domain: "AgentEngine", code: 1, userInfo: [NSLocalizedDescriptionKey: "Invalid server URL"])
        }
        var payload: [String: Any] = [
            "messages": messages,
            "tools": tools,
            "max_tokens": maxTokens,
            "halt_eps": snap.haltEps,
            "entropy_threshold": snap.entropyThreshold,
            "allow_escalation": snap.allowCompanionEscalation,
        ]
        if let audioB64 {
            payload["audio_b64"] = audioB64
        }

        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.timeoutInterval = 45
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try JSONSerialization.data(withJSONObject: payload)

        let (data, resp) = try await URLSession.shared.data(for: req)
        guard let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            let code = (resp as? HTTPURLResponse)?.statusCode ?? -1
            throw NSError(domain: "AgentEngine", code: code, userInfo: [NSLocalizedDescriptionKey: "HTTP \(code)"])
        }
        guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw NSError(domain: "AgentEngine", code: 2, userInfo: [NSLocalizedDescriptionKey: "Bad JSON response"])
        }
        let rawCalls = obj["tool_calls"] as? [[String: Any]] ?? []
        let parsedCalls: [(String, [String: Any])] = rawCalls.compactMap { c in
            guard let name = c["name"] as? String else { return nil }
            let args = c["arguments"] as? [String: Any] ?? [:]
            return (name, args)
        }
        return UnifiedTurnResponse(
            toolCalls: parsedCalls,
            text: obj["text"] as? String ?? "",
            rawText: obj["text"] as? String ?? "",
            tokensPerSecond: nil,
            promptTokens: nil,
            peakMemoryMB: nil,
            maxEntropy: obj["max_entropy"] as? Double,
            s2AvgSteps: obj["s2_avg_steps"] as? Double,
            s2MaxTicks: obj["s2_max_ticks"] as? Int ?? 6,
            escalated: obj["escalated"] as? Bool ?? false,
            backend: obj["backend"] as? String ?? "gemma4_s2",
            totalMs: obj["total_ms"] as? Double ?? 0.0
        )
    }
}
