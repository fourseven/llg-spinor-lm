import Foundation
#if canImport(EventKit)
import EventKit
#endif
#if canImport(Contacts)
import Contacts
#endif
#if canImport(UIKit)
import UIKit
#endif

/// Cleans Exa `/answer` inline `[1][2][3]` noise and renders clickable Markdown source links for mobile SwiftUI.
public enum ExaResponseFormatter {
    public struct Citation: Sendable {
        public let title: String
        public let url: String
        public init(title: String, url: String) {
            self.title = title
            self.url = url
        }
    }

    public static func formatAnswer(_ rawAnswer: String, citations: [Citation], maxAnswerChars: Int = 3200) -> String {
        var text = String(rawAnswer.trimmingCharacters(in: .whitespacesAndNewlines).prefix(maxAnswerChars))

        // Strip bare inline numeric citation clusters like `[1]`, `[1][2][3]`, `[1, 2]` (but keep real markdown links `[label](url)`).
        if let citeRe = try? NSRegularExpression(pattern: #"[ \t]*(?:\[\d+(?:\s*,\s*\d+)*\](?!\())+"#, options: []) {
            let range = NSRange(text.startIndex..<text.endIndex, in: text)
            text = citeRe.stringByReplacingMatches(in: text, range: range, withTemplate: "")
        }
        // Also strip markdown-wrapped numeric citations like `([1](https://...))` or `[1](https://...)`
        if let mdNumRe = try? NSRegularExpression(pattern: #"[ \t]*\(?(?:\[\d+\]\([^)]+\))+\)?"#, options: []) {
            let range = NSRange(text.startIndex..<text.endIndex, in: text)
            text = mdNumRe.stringByReplacingMatches(in: text, range: range, withTemplate: "")
        }
        // Collapse any double spaces introduced inside sentences and space before punctuation
        if let spaceBeforePunct = try? NSRegularExpression(pattern: #" +([.,;:!?])"#, options: []) {
            let range = NSRange(text.startIndex..<text.endIndex, in: text)
            text = spaceBeforePunct.stringByReplacingMatches(in: text, range: range, withTemplate: "$1")
        }
        if let multiSpace = try? NSRegularExpression(pattern: #" {2,}"#, options: []) {
            let range = NSRange(text.startIndex..<text.endIndex, in: text)
            text = multiSpace.stringByReplacingMatches(in: text, range: range, withTemplate: " ")
        }
        text = text.trimmingCharacters(in: .whitespacesAndNewlines)

        // Deduplicate & format clickable Markdown source links with hostnames
        var seenURLs: Set<String> = []
        var sourceLines: [String] = []
        for c in citations {
            let link = c.url.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !link.isEmpty, seenURLs.insert(link).inserted else { continue }
            let host = URL(string: link)?.host?.replacingOccurrences(of: "^www\\.", with: "", options: .regularExpression) ?? ""
            let rawTitle = c.title.trimmingCharacters(in: .whitespacesAndNewlines)
            let safeTitle = (rawTitle.isEmpty ? (host.isEmpty ? link : host) : rawTitle)
                .replacingOccurrences(of: "[", with: "(")
                .replacingOccurrences(of: "]", with: ")")
            let hostSuffix = (!host.isEmpty && safeTitle.lowercased() != host.lowercased()) ? " · \(host)" : ""
            sourceLines.append("• [\(safeTitle)](\(link))\(hostSuffix)")
            if sourceLines.count >= 4 { break }
        }

        if !sourceLines.isEmpty {
            text += "\n\n**Sources**\n" + sourceLines.joined(separator: "\n")
        }
        return text
    }
}

/// Immutable per-turn snapshot of tool credentials & discovered remote MCP tools (prevents cross-actor data races).
public struct ToolExecutionSnapshot: Sendable {
    public let exaAPIKey: String
    public let mcpServers: [MCPServerConfig]
    public let mcpTools: [MCPDiscoveredTool]

    public init(exaAPIKey: String, mcpServers: [MCPServerConfig], mcpTools: [MCPDiscoveredTool]) {
        self.exaAPIKey = exaAPIKey
        self.mcpServers = mcpServers
        self.mcpTools = mcpTools
    }
}

/// Unified tool schema builder & executor for SpinorOptMem:
///   1. OptMem (`save_memory`, `search_memory`, `zoom_memory`) — internal `memo_forget`/`memo_nap` are NOT model-callable
///   2. Exa Search (`exa_search` via `/answer` + `/search` fallback, `exa_get_contents`)
///   3. Native iOS tools (EventKit calendar/reminders, Contacts, Shortcuts)
///   4. Namespaced remote Streamable HTTP MCP tools
public final class ToolRegistry: Sendable {
    public let optMem: OptMemStore
    public let mcpClient: MCPClient

    public init(optMem: OptMemStore, mcpClient: MCPClient = MCPClient()) {
        self.optMem = optMem
        self.mcpClient = mcpClient
    }

    public static func namespacedMCPToolName(serverName: String, toolName: String) -> String {
        let cleanServer = serverName
            .lowercased()
            .replacingOccurrences(of: #"[^a-z0-9]+"#, with: "_", options: .regularExpression)
            .trimmingCharacters(in: CharacterSet(charactersIn: "_"))
        let prefix = cleanServer.isEmpty ? "mcp" : "mcp_\(cleanServer)"
        return "\(prefix)__\(toolName)"
    }

    public func refreshMCPTools(servers: [MCPServerConfig]) async -> (tools: [MCPDiscoveredTool], logs: [String]) {
        var logs: [String] = []
        var all: [MCPDiscoveredTool] = []
        for srv in servers where srv.enabled {
            do {
                let tools = try await mcpClient.listTools(server: srv)
                all.append(contentsOf: tools)
                logs.append("\(srv.name): \(tools.count) tools")
            } catch {
                logs.append("\(srv.name): error (\(error.localizedDescription))")
            }
        }
        return (all, logs)
    }

    /// Build OpenAI/Qwen3/Gemma4-compatible tool definitions list + exact allowed tool names for this turn.
    public func buildTurnTools(snapshot: ToolExecutionSnapshot) -> (definitions: [[String: Any]], allowedNames: Set<String>) {
        var defs: [[String: Any]] = [
            fnDef(
                name: "save_memory",
                desc: "Store a new fact or preference in permanent OptMem memory ONLY when the user explicitly asks to remember, note, or save something.",
                props: ["fact": ["type": "string", "description": "Concise single-line fact to remember (<=280 chars)"]],
                required: ["fact"]
            ),
            fnDef(
                name: "search_memory",
                desc: "Search previously saved OptMem personal notes ONLY when the user explicitly asks what you remember, recall, or saved before.",
                props: ["query": ["type": "string", "description": "Keyword or regex to search"]],
                required: ["query"]
            ),
            fnDef(
                name: "zoom_memory",
                desc: "Expand a compressed OptMem tree summary node #lo-hi into its two child halves down to raw memories.",
                props: [
                    "lo": ["type": "integer", "description": "Start index"],
                    "hi": ["type": "integer", "description": "End index"],
                ],
                required: ["lo", "hi"]
            ),
            fnDef(
                name: "exa_search",
                desc: "Search the web via Exa for places, food, restaurants, cafes, hotels, travel, kids activities, distances, facts, news, or any follow-up question. Always call this instead of refusing, and replace 'there'/'it' with the topic from chat history.",
                props: [
                    "query": ["type": "string", "description": "Full self-contained search query preserving proper nouns and replacing 'there'/'it' with the topic from chat history"],
                ],
                required: ["query"]
            ),
            fnDef(
                name: "exa_get_contents",
                desc: "Fetch compact text highlights for one or more URLs via Exa.",
                props: [
                    "urls": ["type": "array", "items": ["type": "string"]],
                    "max_characters": ["type": "integer"],
                ],
                required: ["urls"]
            ),
            fnDef(
                name: "calendar_list_events",
                desc: "List events from iOS Calendar between start_date and end_date (YYYY-MM-DD).",
                props: [
                    "start_date": ["type": "string"],
                    "end_date": ["type": "string"],
                ],
                required: ["start_date", "end_date"]
            ),
            fnDef(
                name: "reminders_add",
                desc: "Add a task to iOS Reminders when the user asks to create a reminder.",
                props: [
                    "title": ["type": "string"],
                    "due_iso": ["type": "string", "description": "Optional due date (YYYY-MM-DD or ISO-8601)"],
                    "list_name": ["type": "string"],
                ],
                required: ["title"]
            ),
            fnDef(
                name: "contacts_lookup",
                desc: "Look up a person's phone number and email in iOS Contacts.",
                props: ["name": ["type": "string"]],
                required: ["name"]
            ),
            fnDef(
                name: "run_shortcut",
                desc: "Trigger an iOS Shortcut by name with optional text input.",
                props: [
                    "name": ["type": "string"],
                    "input_text": ["type": "string"],
                ],
                required: ["name"]
            ),
        ]

        var allowed: Set<String> = Set(defs.compactMap { ($0["function"] as? [String: Any])?["name"] as? String })

        for t in snapshot.mcpTools {
            let namespaced = Self.namespacedMCPToolName(serverName: t.serverName, toolName: t.name)
            guard !allowed.contains(namespaced) else { continue }
            let schemaObj = (try? JSONSerialization.jsonObject(with: Data(t.inputSchemaJSON.utf8)) as? [String: Any])
                ?? ["type": "object", "properties": [:]]
            defs.append([
                "type": "function",
                "function": [
                    "name": namespaced,
                    "description": "[\(t.serverName)] \(t.description)",
                    "parameters": schemaObj,
                ],
            ])
            allowed.insert(namespaced)
        }
        return (defs, allowed)
    }

    private func fnDef(name: String, desc: String, props: [String: Any], required: [String]) -> [String: Any] {
        [
            "type": "function",
            "function": [
                "name": name,
                "description": desc,
                "parameters": [
                    "type": "object",
                    "properties": props,
                    "required": required,
                ],
            ],
        ]
    }

    /// Execute an already-authorized `ValidatedToolCall` using the turn's immutable snapshot.
    public func execute(call: ValidatedToolCall, snapshot: ToolExecutionSnapshot) async -> String {
        let name = call.name
        let arguments = call.arguments

        switch name {
        case "save_memory":
            let text = (arguments["fact"] as? String) ?? ""
            guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                return "Error: missing `fact` argument."
            }
            do {
                let res = try optMem.note(text)
                return "Saved to OptMem: \(res.line)"
            } catch {
                return "OptMem save error: \(error.localizedDescription)"
            }

        case "search_memory":
            let rx = (arguments["query"] as? String) ?? ""
            let hits = optMem.recall(pattern: rx)
            return hits.isEmpty ? "No OptMem entries matched \"\(rx)\"." : hits.joined(separator: "\n")

        case "zoom_memory":
            guard let lo = intArg(arguments["lo"]), let hi = intArg(arguments["hi"]) else {
                return "Error: zoom_memory requires integer lo and hi."
            }
            let children = optMem.zoom(lo: lo, hi: hi)
            return children.isEmpty ? "Memory range #\(lo)-\(hi) is out of bounds." : children.map { $0.text }.joined(separator: "\n")

        case "exa_search":
            return await runExaSearch(arguments: arguments, apiKey: snapshot.exaAPIKey)

        case "exa_get_contents":
            return await runExaContents(arguments: arguments, apiKey: snapshot.exaAPIKey)

        case "calendar_list_events":
            return await runCalendarList(arguments: arguments)

        case "reminders_add":
            return await runRemindersAdd(arguments: arguments)

        case "contacts_lookup":
            return await runContactsLookup(arguments: arguments)

        case "run_shortcut":
            return await runShortcut(arguments: arguments)

        default:
            for t in snapshot.mcpTools {
                let namespaced = Self.namespacedMCPToolName(serverName: t.serverName, toolName: t.name)
                if namespaced == name,
                   let srv = snapshot.mcpServers.first(where: { $0.id == t.serverId && $0.enabled }) {
                    do {
                        return try await mcpClient.callTool(server: srv, name: t.name, arguments: arguments)
                    } catch {
                        return "MCP \(srv.name)/\(t.name) error: \(error.localizedDescription)"
                    }
                }
            }
            return "Blocked unauthorized or unknown tool '\(name)'."
        }
    }

    private func intArg(_ v: Any?) -> Int? {
        if let i = v as? Int { return i }
        if let d = v as? Double, d.isFinite { return Int(d) }
        if let s = v as? String { return Int(s) }
        return nil
    }

    // MARK: - Exa Search HTTPS (/answer with clear error discrimination + /search fallback)

    private enum ExaAnswerOutcome {
        case answer(String)
        case fatalError(String)
        case fallbackToSearch
    }

    private func runExaSearch(arguments: [String: Any], apiKey: String) async -> String {
        let key = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty else {
            return "Exa API key not configured. Open Settings -> Exa API Key to enable live Exa Search."
        }
        let query = (arguments["query"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        guard !query.isEmpty else { return "Error: empty search query." }

        switch await postExaAnswer(apiKey: key, query: query) {
        case .answer(let text):
            return text
        case .fatalError(let msg):
            return msg
        case .fallbackToSearch:
            let num = min(6, max(1, intArg(arguments["num_results"]) ?? 4))
            let body: [String: Any] = [
                "query": query,
                "numResults": num,
                "type": "auto",
                "contents": ["highlights": ["maxCharacters": 420]],
            ]
            return await postExa(endpoint: "https://api.exa.ai/search", apiKey: key, body: body)
        }
    }

    private func postExaAnswer(apiKey: String, query: String) async -> ExaAnswerOutcome {
        guard let url = URL(string: "https://api.exa.ai/answer") else { return .fallbackToSearch }
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.timeoutInterval = 25
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue(apiKey, forHTTPHeaderField: "x-api-key")
        let body: [String: Any] = ["query": query, "text": false]
        do {
            req.httpBody = try JSONSerialization.data(withJSONObject: body)
            let (data, resp) = try await URLSession.shared.data(for: req)
            let status = (resp as? HTTPURLResponse)?.statusCode ?? -1
            if status == 401 || status == 403 {
                return .fatalError("Exa API authentication failed (HTTP \(status)). Check your Exa API key in Settings.")
            }
            if status == 429 {
                return .fatalError("Exa API rate limit reached (HTTP 429). Please retry shortly.")
            }
            guard (200..<300).contains(status),
                  let obj = try JSONSerialization.jsonObject(with: data.prefix(256 * 1024)) as? [String: Any],
                  let ans = obj["answer"] as? String,
                  !ans.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                return .fallbackToSearch
            }
            let cites: [ExaResponseFormatter.Citation] = (obj["citations"] as? [[String: Any]] ?? []).compactMap { c in
                let link = (c["url"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                guard !link.isEmpty else { return nil }
                let title = (c["title"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                return ExaResponseFormatter.Citation(title: title, url: link)
            }
            return .answer(ExaResponseFormatter.formatAnswer(ans, citations: cites))
        } catch is CancellationError {
            return .fatalError("Exa search cancelled.")
        } catch let e as URLError where e.code == .cancelled {
            return .fatalError("Exa search cancelled.")
        } catch {
            return .fallbackToSearch
        }
    }

    private func runExaContents(arguments: [String: Any], apiKey: String) async -> String {
        let key = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty else {
            return "Exa API key not configured. Open Settings -> Exa API Key."
        }
        let urls = arguments["urls"] as? [String] ?? []
        let maxChars = min(2000, max(300, intArg(arguments["max_characters"]) ?? 1200))
        let body: [String: Any] = [
            "urls": urls,
            "text": ["maxCharacters": maxChars],
        ]
        return await postExa(endpoint: "https://api.exa.ai/contents", apiKey: key, body: body)
    }

    private func postExa(endpoint: String, apiKey: String, body: [String: Any]) async -> String {
        guard let url = URL(string: endpoint) else { return "Invalid Exa URL" }
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.timeoutInterval = 20
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue(apiKey, forHTTPHeaderField: "x-api-key")
        do {
            req.httpBody = try JSONSerialization.data(withJSONObject: body)
            let (data, resp) = try await URLSession.shared.data(for: req)
            let status = (resp as? HTTPURLResponse)?.statusCode ?? -1
            guard (200..<300).contains(status) else {
                return "Exa HTTP \(status): \(String(data: data.prefix(200), encoding: .utf8) ?? "")"
            }
            if let obj = try JSONSerialization.jsonObject(with: data.prefix(256 * 1024)) as? [String: Any],
               let results = obj["results"] as? [[String: Any]] {
                let compact = results.prefix(5).map { r -> String in
                    let rawTitle = (r["title"] as? String ?? "(untitled)")
                        .replacingOccurrences(of: "[", with: "(")
                        .replacingOccurrences(of: "]", with: ")")
                    let link = r["url"] as? String ?? ""
                    let hl = (r["highlights"] as? [String])?.joined(separator: " ") ?? (r["text"] as? String ?? "")
                    let header = link.isEmpty ? "**\(rawTitle)**" : "[\(rawTitle)](\(link))"
                    return "• \(header) — \(String(hl.prefix(340)))"
                }
                return compact.isEmpty ? "No Exa results found." : compact.joined(separator: "\n")
            }
            return String((String(data: data.prefix(2000), encoding: .utf8) ?? "").prefix(1800))
        } catch {
            return "Exa request error: \(error.localizedDescription)"
        }
    }

    // MARK: - Native iOS Tools (EventKit, Contacts, Shortcuts)

    private func runCalendarList(arguments: [String: Any]) async -> String {
        #if canImport(EventKit) && os(iOS)
        let store = EKEventStore()
        do {
            let granted = try await store.requestFullAccessToEvents()
            guard granted else { return "Calendar permission denied." }
            let startStr = arguments["start_date"] as? String ?? ""
            let endStr = arguments["end_date"] as? String ?? startStr
            guard let start = ToolPolicy.parseFlexibleDate(startStr),
                  let endBase = ToolPolicy.parseFlexibleDate(endStr) else {
                return "Invalid calendar date range (\(startStr) to \(endStr))."
            }
            let end = Calendar.current.date(byAdding: .day, value: 1, to: endBase) ?? endBase
            let pred = store.predicateForEvents(withStart: start, end: end, calendars: nil)
            let events = store.events(matching: pred)
            if events.isEmpty { return "No calendar events between \(startStr) and \(endStr)." }
            let tf = ISO8601DateFormatter()
            return events.prefix(15).map { "\($0.title ?? "Event") | \(tf.string(from: $0.startDate)) - \(tf.string(from: $0.endDate))" }.joined(separator: "\n")
        } catch {
            return "Calendar error: \(error.localizedDescription)"
        }
        #else
        return "Calendar tool requires iOS EventKit runtime."
        #endif
    }

    private func runRemindersAdd(arguments: [String: Any]) async -> String {
        #if canImport(EventKit) && os(iOS)
        let store = EKEventStore()
        do {
            let granted = try await store.requestFullAccessToReminders()
            guard granted else { return "Reminders permission denied." }
            let rem = EKReminder(eventStore: store)
            rem.title = arguments["title"] as? String ?? "Reminder"
            if let listName = arguments["list_name"] as? String,
               let cal = store.calendars(for: .reminder).first(where: { $0.title.caseInsensitiveCompare(listName) == .orderedSame }) {
                rem.calendar = cal
            } else {
                rem.calendar = store.defaultCalendarForNewReminders()
            }
            if let dueStr = arguments["due_iso"] as? String, !dueStr.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                guard let d = ToolPolicy.parseFlexibleDate(dueStr) else {
                    return "Invalid due date '\(dueStr)' — reminder not created."
                }
                rem.dueDateComponents = Calendar.current.dateComponents([.year, .month, .day, .hour, .minute], from: d)
            }
            try store.save(rem, commit: true)
            let dueSuffix = (arguments["due_iso"] as? String).flatMap { $0.isEmpty ? nil : " (due \($0))" } ?? ""
            return "Added reminder '\(rem.title ?? "")'\(dueSuffix)."
        } catch {
            return "Reminders error: \(error.localizedDescription)"
        }
        #else
        return "Reminders tool requires iOS EventKit runtime."
        #endif
    }

    private func runContactsLookup(arguments: [String: Any]) async -> String {
        #if canImport(Contacts) && os(iOS)
        let query = arguments["name"] as? String ?? ""
        let store = CNContactStore()
        let status = CNContactStore.authorizationStatus(for: .contacts)
        if status == .denied || status == .restricted {
            return "Contacts permission denied or restricted."
        }
        if status == .notDetermined {
            let granted = (try? await store.requestAccess(for: .contacts)) ?? false
            guard granted else { return "Contacts permission denied." }
        }
        let keys: [CNKeyDescriptor] = [
            CNContactGivenNameKey as CNKeyDescriptor,
            CNContactFamilyNameKey as CNKeyDescriptor,
            CNContactPhoneNumbersKey as CNKeyDescriptor,
            CNContactEmailAddressesKey as CNKeyDescriptor,
        ]
        do {
            let pred = CNContact.predicateForContacts(matchingName: query)
            let matches = try store.unifiedContacts(matching: pred, keysToFetch: keys)
            if matches.isEmpty { return "No contact found matching '\(query)'." }
            return matches.prefix(5).map { c in
                let full = "\(c.givenName) \(c.familyName)".trimmingCharacters(in: .whitespaces)
                let phone = c.phoneNumbers.first?.value.stringValue ?? "none"
                let email = (c.emailAddresses.first?.value as String?) ?? "none"
                return "\(full) | phone: \(phone) | email: \(email)"
            }.joined(separator: "\n")
        } catch {
            return "Contacts error: \(error.localizedDescription)"
        }
        #else
        return "Contacts tool requires iOS Contacts runtime."
        #endif
    }

    private func runShortcut(arguments: [String: Any]) async -> String {
        #if canImport(UIKit) && os(iOS)
        let name = arguments["name"] as? String ?? ""
        let input = arguments["input_text"] as? String ?? ""
        var comps = URLComponents(string: "shortcuts://run-shortcut")!
        var q: [URLQueryItem] = [URLQueryItem(name: "name", value: name)]
        if !input.isEmpty {
            q.append(URLQueryItem(name: "input", value: "text"))
            q.append(URLQueryItem(name: "text", value: input))
        }
        comps.queryItems = q
        guard let url = comps.url else { return "Invalid shortcut URL" }
        await MainActor.run { UIApplication.shared.open(url) }
        return "Triggered iOS Shortcut '\(name)'."
        #else
        return "Shortcuts tool requires iOS UIKit runtime."
        #endif
    }
}
