import Foundation

/// Risk classification for tools before execution.
public enum ToolRiskLevel: String, Sendable {
    case readOnly
    case writeConfirm
}

public struct ValidatedToolCall: Identifiable, @unchecked Sendable {
    public let id: UUID
    public let name: String
    public let arguments: [String: Any]
    public let canonicalArgsJSON: String
    public let risk: ToolRiskLevel

    public init(
        id: UUID = UUID(),
        name: String,
        arguments: [String: Any],
        canonicalArgsJSON: String,
        risk: ToolRiskLevel
    ) {
        self.id = id
        self.name = name
        self.arguments = arguments
        self.canonicalArgsJSON = canonicalArgsJSON
        self.risk = risk
    }
}

public struct RejectedToolCall: Sendable {
    public let name: String
    public let reason: String
}

/// Shared authorization, typed argument validation, deduplication, and risk gate
/// sitting strictly between LLM output and tool execution.
public enum ToolPolicy {
    /// Strict set of read-only built-in tools that may run automatically without confirmation.
    public static let readOnlyBuiltins: Set<String> = [
        "search_memory",
        "zoom_memory",
        "exa_search",
        "exa_get_contents",
        "calendar_list_events",
        "contacts_lookup",
    ]

    /// Consequential / write built-in tools.
    public static let writeBuiltins: Set<String> = [
        "save_memory",
        "reminders_add",
        "run_shortcut",
    ]

    /// Internal OptMem maintenance ops that models are NEVER allowed to invoke directly.
    public static let forbiddenModelTools: Set<String> = [
        "memo_forget",
        "memo_nap",
        "memo_wake",
    ]

    public static func riskLevel(for name: String, autoApproveMemorySave: Bool) -> ToolRiskLevel {
        if readOnlyBuiltins.contains(name) {
            return .readOnly
        }
        if name == "save_memory" && autoApproveMemorySave {
            return .readOnly
        }
        // reminders_add, run_shortcut, save_memory (when confirm enabled), and all remote MCP tools require confirmation
        return .writeConfirm
    }

    /// Filter, allowlist-check, validate, and deduplicate raw model tool calls.
    public static func evaluate(
        rawCalls: [(name: String, arguments: [String: Any])],
        allowedToolNames: Set<String>,
        autoApproveMemorySave: Bool = false,
        maxCallsPerTurn: Int = 3
    ) -> (accepted: [ValidatedToolCall], rejected: [RejectedToolCall]) {
        var accepted: [ValidatedToolCall] = []
        var rejected: [RejectedToolCall] = []
        var seenKeys: Set<String> = []

        for raw in rawCalls.prefix(maxCallsPerTurn) {
            let name = raw.name.trimmingCharacters(in: .whitespacesAndNewlines)

            if forbiddenModelTools.contains(name) {
                rejected.append(RejectedToolCall(name: name, reason: "Internal maintenance tool '\(name)' cannot be invoked by the model."))
                continue
            }
            guard allowedToolNames.contains(name) else {
                rejected.append(RejectedToolCall(name: name, reason: "Tool '\(name)' was not authorized for this turn."))
                continue
            }
            if let validationError = validateArguments(name: name, args: raw.arguments) {
                rejected.append(RejectedToolCall(name: name, reason: validationError))
                continue
            }

            let canonical = canonicalJSON(raw.arguments)
            let dedupeKey = "\(name)::\(canonical)"
            if seenKeys.contains(dedupeKey) {
                continue
            }
            seenKeys.insert(dedupeKey)

            accepted.append(ValidatedToolCall(
                name: name,
                arguments: raw.arguments,
                canonicalArgsJSON: canonical,
                risk: riskLevel(for: name, autoApproveMemorySave: autoApproveMemorySave)
            ))
        }
        return (accepted, rejected)
    }

    public static func canonicalJSON(_ dict: [String: Any]) -> String {
        guard JSONSerialization.isValidJSONObject(dict),
              let data = try? JSONSerialization.data(withJSONObject: dict, options: [.sortedKeys]),
              let str = String(data: data, encoding: .utf8) else {
            return "{}"
        }
        return str
    }

    public static func parseFlexibleDate(_ raw: String) -> Date? {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        let iso = ISO8601DateFormatter()
        if let d = iso.date(from: trimmed) { return d }
        let isoFrac = ISO8601DateFormatter()
        isoFrac.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        if let d = isoFrac.date(from: trimmed) { return d }

        let ymd = DateFormatter()
        ymd.locale = Locale(identifier: "en_US_POSIX")
        ymd.dateFormat = "yyyy-MM-dd"
        if let d = ymd.date(from: trimmed) { return d }

        let ymdhm = DateFormatter()
        ymdhm.locale = Locale(identifier: "en_US_POSIX")
        ymdhm.dateFormat = "yyyy-MM-dd'T'HH:mm"
        if let d = ymdhm.date(from: trimmed) { return d }

        return nil
    }

    private static func nonEmptyString(_ val: Any?) -> String? {
        guard let s = val as? String else { return nil }
        let t = s.trimmingCharacters(in: .whitespacesAndNewlines)
        return t.isEmpty ? nil : t
    }

    private static func intValue(_ val: Any?) -> Int? {
        if let i = val as? Int { return i }
        if let d = val as? Double, d.isFinite, d >= Double(Int.min), d <= Double(Int.max), d.rounded() == d {
            return Int(d)
        }
        if let s = val as? String { return Int(s) }
        return nil
    }

    private static func validateArguments(name: String, args: [String: Any]) -> String? {
        switch name {
        case "save_memory":
            guard nonEmptyString(args["fact"]) != nil else {
                return "save_memory requires a non-empty `fact` string."
            }
            return nil

        case "search_memory":
            guard nonEmptyString(args["query"]) != nil else {
                return "search_memory requires a non-empty `query` string."
            }
            return nil

        case "zoom_memory":
            guard let lo = intValue(args["lo"]), let hi = intValue(args["hi"]), lo >= 0, hi > lo else {
                return "zoom_memory requires nonnegative integers lo < hi."
            }
            return nil

        case "exa_search":
            guard nonEmptyString(args["query"]) != nil else {
                return "exa_search requires a non-empty `query` string."
            }
            return nil

        case "exa_get_contents":
            guard let urls = args["urls"] as? [String], !urls.isEmpty,
                  urls.allSatisfy({ URL(string: $0)?.scheme?.lowercased().hasPrefix("http") == true }) else {
                return "exa_get_contents requires a non-empty array of http(s) URLs."
            }
            return nil

        case "calendar_list_events":
            guard let s = nonEmptyString(args["start_date"]),
                  let e = nonEmptyString(args["end_date"]),
                  parseFlexibleDate(s) != nil,
                  parseFlexibleDate(e) != nil else {
                return "calendar_list_events requires valid YYYY-MM-DD `start_date` and `end_date`."
            }
            return nil

        case "reminders_add":
            guard nonEmptyString(args["title"]) != nil else {
                return "reminders_add requires a non-empty `title` string."
            }
            if let dueRaw = args["due_iso"] as? String, !dueRaw.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                guard parseFlexibleDate(dueRaw) != nil else {
                    return "reminders_add received an invalid `due_iso` date ('\(dueRaw)')."
                }
            }
            return nil

        case "contacts_lookup":
            guard nonEmptyString(args["name"]) != nil else {
                return "contacts_lookup requires a non-empty `name` string."
            }
            return nil

        case "run_shortcut":
            guard nonEmptyString(args["name"]) != nil else {
                return "run_shortcut requires a non-empty `name` string."
            }
            return nil

        default:
            // Remote MCP tools: must be a valid JSON object
            guard JSONSerialization.isValidJSONObject(args) else {
                return "Tool '\(name)' arguments are not valid JSON."
            }
            return nil
        }
    }
}

/// Preserves rare proper nouns, place names, and qualifiers that a tiny 0.6B router can drop or misspell
/// when rewriting a standalone user question into an `exa_search` query (e.g. "feilding" -> "field").
public enum SearchQueryGuard {
    private static let stopwords: Set<String> = [
        "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in", "on", "at", "for",
        "with", "about", "what", "who", "where", "when", "why", "how", "can", "could", "would",
        "should", "do", "does", "did", "you", "your", "me", "my", "i", "we", "tell", "know",
        "search", "exa", "find", "look", "up", "please", "any", "some", "give", "info", "information",
        "and", "or", "but", "not", "this", "that", "these", "those", "there", "here", "it", "they", "them",
    ]

    private static let anaphora: Set<String> = [
        "it", "its", "they", "them", "their", "there", "that", "those", "he", "she", "his", "her",
    ]

    private static let leadIns: [String] = [
        "what can you tell me about ",
        "what do you know about ",
        "can you tell me about ",
        "tell me about ",
        "search exa for ",
        "search the web for ",
        "search online for ",
        "search for ",
        "look up ",
        "find out about ",
    ]

    public static func refine(
        modelQuery: String,
        userMessage: String,
        previousSearchTopic: String? = nil
    ) -> String {
        let mq = modelQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        let um = userMessage.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !um.isEmpty, um.count <= 180 else { return mq }

        let userWords = tokenize(um)
        let modelWords = tokenize(mq)

        // If the user relies on pronouns ("food there", "how far is it"):
        // - If the model resolved the pronoun away, trust the model's rewrite.
        // - If the model left a dangling pronoun in `mq` and we have a prior search topic, attach that topic.
        if userWords.contains(where: { anaphora.contains($0) }) {
            if modelWords.contains(where: { anaphora.contains($0) }),
               let prev = previousSearchTopic?.trimmingCharacters(in: .whitespacesAndNewlines),
               !prev.isEmpty,
               !mq.lowercased().hasPrefix(prev.lowercased()) {
                return "\(prev) — \(mq)"
            }
            return mq
        }

        let modelSet = Set(modelWords)
        let missingImportant = userWords.filter { w in
            w.count >= 4 && !stopwords.contains(w) && !modelSet.contains(w)
        }
        if missingImportant.isEmpty {
            return mq
        }

        // Preserve exact user phrasing (stripping only conversational lead-in boilerplate)
        let cleaned = stripLeadIn(um)
        return cleaned.isEmpty ? mq : cleaned
    }

    public static func isKnowledgeRefusal(_ reply: String) -> Bool {
        let low = reply.lowercased()
        return low.contains("i'm sorry, but i can't provide")
            || low.contains("i'm sorry, but i don't have enough information")
            || low.contains("without specific information")
            || low.contains("i cannot provide recommendations")
    }

    public static func buildFallbackSearchQuery(userMessage: String, previousSearchTopic: String?) -> String {
        let cleaned = stripLeadIn(userMessage)
        let words = tokenize(cleaned)
        if words.contains(where: { anaphora.contains($0) }),
           let prev = previousSearchTopic?.trimmingCharacters(in: .whitespacesAndNewlines),
           !prev.isEmpty {
            return "\(prev) — \(cleaned)"
        }
        return cleaned
    }

    private static func stripLeadIn(_ text: String) -> String {
        var cleaned = text.trimmingCharacters(in: .whitespacesAndNewlines)
        let lower = cleaned.lowercased()
        for prefix in leadIns {
            if lower.hasPrefix(prefix) {
                cleaned = String(cleaned.dropFirst(prefix.count))
                break
            }
        }
        return cleaned.trimmingCharacters(in: CharacterSet.whitespacesAndNewlines.union(CharacterSet(charactersIn: "?!")))
    }

    private static func tokenize(_ s: String) -> [String] {
        s.lowercased()
            .components(separatedBy: CharacterSet.alphanumerics.inverted)
            .filter { !$0.isEmpty }
    }
}
