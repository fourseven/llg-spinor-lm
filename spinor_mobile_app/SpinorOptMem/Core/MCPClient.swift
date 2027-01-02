import Foundation

/// Lightweight Streamable HTTP MCP (Model Context Protocol) JSON-RPC 2.0 Client for iOS & macOS.
/// Actor-isolated: preserves `Mcp-Session-Id`, sends `notifications/initialized`, correlates JSON-RPC response IDs,
/// checks `isError`, and parses multi-line SSE responses cleanly.
public struct MCPServerConfig: Identifiable, Codable, Hashable, Sendable {
    public var id: UUID
    public var name: String
    public var url: String
    public var bearerToken: String
    public var enabled: Bool

    public init(id: UUID = UUID(), name: String, url: String, bearerToken: String = "", enabled: Bool = true) {
        self.id = id
        self.name = name
        self.url = url
        self.bearerToken = bearerToken
        self.enabled = enabled
    }
}

public struct MCPDiscoveredTool: Identifiable, Hashable, Sendable {
    public let serverId: UUID
    public let serverName: String
    public let name: String
    public let description: String
    public let inputSchemaJSON: String
    public var id: String { "\(serverId.uuidString):\(name)" }
}

public actor MCPClient {
    private static let maxResponseBytes = 256 * 1024
    private let session: URLSession
    private var nextId = 1
    private var sessionIds: [UUID: String] = [:]

    public init(session: URLSession = .shared) {
        self.session = session
    }

    private func sendRPC(
        server: MCPServerConfig,
        method: String,
        params: [String: Any],
        isNotification: Bool = false
    ) async throws -> [String: Any] {
        guard let endpoint = URL(string: server.url),
              let scheme = endpoint.scheme?.lowercased(),
              scheme == "https" || scheme == "http" else {
            throw NSError(domain: "MCPClient", code: 1, userInfo: [NSLocalizedDescriptionKey: "Invalid MCP URL: \(server.url)"])
        }

        let reqId = nextId
        if !isNotification {
            nextId += 1
        }

        var payload: [String: Any] = [
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        ]
        if !isNotification {
            payload["id"] = reqId
        }

        var req = URLRequest(url: endpoint)
        req.httpMethod = "POST"
        req.timeoutInterval = 25
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue("application/json, text/event-stream", forHTTPHeaderField: "Accept")
        if let sid = sessionIds[server.id] {
            req.setValue(sid, forHTTPHeaderField: "Mcp-Session-Id")
        }
        let token = server.bearerToken.trimmingCharacters(in: .whitespacesAndNewlines)
        if !token.isEmpty {
            req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        req.httpBody = try JSONSerialization.data(withJSONObject: payload)

        let (data, resp) = try await session.data(for: req)
        guard let http = resp as? HTTPURLResponse else {
            throw NSError(domain: "MCPClient", code: -1, userInfo: [NSLocalizedDescriptionKey: "Invalid HTTP response"])
        }
        if let sid = http.value(forHTTPHeaderField: "Mcp-Session-Id"), !sid.isEmpty {
            sessionIds[server.id] = sid
        }
        guard (200..<300).contains(http.statusCode) else {
            let body = String(data: data.prefix(256), encoding: .utf8) ?? ""
            throw NSError(domain: "MCPClient", code: http.statusCode, userInfo: [NSLocalizedDescriptionKey: "MCP HTTP \(http.statusCode): \(body)"])
        }
        if isNotification || data.isEmpty {
            return [:]
        }
        let bounded = data.count > Self.maxResponseBytes ? data.prefix(Self.maxResponseBytes) : data

        // Parse either direct JSON or SSE event frames matching reqId
        let candidates = Self.extractJSONObjects(from: Data(bounded), contentType: http.value(forHTTPHeaderField: "Content-Type"))
        let matched = candidates.first(where: { ($0["id"] as? Int) == reqId }) ?? candidates.last
        guard let obj = matched else {
            throw NSError(domain: "MCPClient", code: 2, userInfo: [NSLocalizedDescriptionKey: "Non-JSON MCP response"])
        }
        if let err = obj["error"] as? [String: Any] {
            let msg = err["message"] as? String ?? "Unknown MCP error"
            throw NSError(domain: "MCPClient", code: 3, userInfo: [NSLocalizedDescriptionKey: msg])
        }
        return (obj["result"] as? [String: Any]) ?? [:]
    }

    private static func extractJSONObjects(from data: Data, contentType: String?) -> [[String: Any]] {
        let isSSE = (contentType?.lowercased().contains("text/event-stream") ?? false)
        if !isSSE, let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            return [obj]
        }
        let raw = String(decoding: data, as: UTF8.self)
        var results: [[String: Any]] = []
        var eventDataLines: [String] = []

        func flushEvent() {
            guard !eventDataLines.isEmpty else { return }
            let joined = eventDataLines.joined(separator: "\n")
            eventDataLines.removeAll()
            if let d = joined.data(using: .utf8),
               let obj = try? JSONSerialization.jsonObject(with: d) as? [String: Any] {
                results.append(obj)
            }
        }

        for line in raw.components(separatedBy: .newlines) {
            if line.trimmingCharacters(in: .whitespaces).isEmpty {
                flushEvent()
            } else if line.hasPrefix("data:") {
                eventDataLines.append(String(line.dropFirst(5)).trimmingCharacters(in: .whitespaces))
            }
        }
        flushEvent()
        return results
    }

    public func listTools(server: MCPServerConfig) async throws -> [MCPDiscoveredTool] {
        _ = try await sendRPC(server: server, method: "initialize", params: [
            "protocolVersion": "2025-03-26",
            "capabilities": [:],
            "clientInfo": ["name": "SpinorOptMem", "version": "0.3.0"],
        ])
        _ = try? await sendRPC(server: server, method: "notifications/initialized", params: [:], isNotification: true)

        var allTools: [MCPDiscoveredTool] = []
        var cursor: String? = nil
        for _ in 0..<5 {
            var params: [String: Any] = [:]
            if let cursor { params["cursor"] = cursor }
            let result = try await sendRPC(server: server, method: "tools/list", params: params)
            let toolsArr = result["tools"] as? [[String: Any]] ?? []
            for t in toolsArr {
                guard let name = t["name"] as? String else { continue }
                let desc = t["description"] as? String ?? ""
                let schema = t["inputSchema"] as? [String: Any] ?? ["type": "object", "properties": [:]]
                let schemaData = (try? JSONSerialization.data(withJSONObject: schema)) ?? Data("{}".utf8)
                let schemaStr = String(data: schemaData, encoding: .utf8) ?? "{}"
                allTools.append(MCPDiscoveredTool(
                    serverId: server.id,
                    serverName: server.name,
                    name: name,
                    description: desc,
                    inputSchemaJSON: schemaStr
                ))
            }
            if let next = result["nextCursor"] as? String, !next.isEmpty {
                cursor = next
            } else {
                break
            }
        }
        return allTools
    }

    public func callTool(server: MCPServerConfig, name: String, arguments: [String: Any]) async throws -> String {
        let result = try await sendRPC(server: server, method: "tools/call", params: [
            "name": name,
            "arguments": arguments,
        ])
        let isError = (result["isError"] as? Bool) ?? false
        let rendered: String
        if let content = result["content"] as? [[String: Any]] {
            let texts = content.compactMap { $0["text"] as? String }
            if !texts.isEmpty {
                rendered = String(texts.joined(separator: "\n").prefix(2500))
            } else {
                let d = (try? JSONSerialization.data(withJSONObject: result)) ?? Data("{}".utf8)
                rendered = String((String(data: d, encoding: .utf8) ?? "{}").prefix(2500))
            }
        } else {
            let d = (try? JSONSerialization.data(withJSONObject: result)) ?? Data("{}".utf8)
            rendered = String((String(data: d, encoding: .utf8) ?? "{}").prefix(2500))
        }
        return isError ? "MCP tool error: \(rendered)" : rendered
    }
}
