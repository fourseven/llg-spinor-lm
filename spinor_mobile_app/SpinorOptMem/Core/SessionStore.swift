import Foundation

/// Persisted chat session record stored as lightweight JSON under `Documents/sessions/<uuid>.json`.
/// All sessions share the single permanent OptMem memory (`LOG.txt` + `TREE/`).
public struct ChatSessionRecord: Identifiable, Codable, Sendable {
    public let id: UUID
    public var title: String
    public let createdAt: Date
    public var updatedAt: Date
    public var turns: [ChatTurn]
    public var apiMessagesJSON: Data?

    public init(
        id: UUID = UUID(),
        title: String = "New Chat",
        createdAt: Date = Date(),
        updatedAt: Date = Date(),
        turns: [ChatTurn] = [],
        apiMessagesJSON: Data? = nil
    ) {
        self.id = id
        self.title = title
        self.createdAt = createdAt
        self.updatedAt = updatedAt
        self.turns = turns
        self.apiMessagesJSON = apiMessagesJSON
    }
}

public final class SessionStore: @unchecked Sendable {
    public let rootURL: URL
    private let fm = FileManager.default
    private let encoder: JSONEncoder
    private let decoder: JSONDecoder

    public init(rootURL: URL) throws {
        self.rootURL = rootURL
        try fm.createDirectory(at: rootURL, withIntermediateDirectories: true)
        let enc = JSONEncoder()
        enc.dateEncodingStrategy = .iso8601
        self.encoder = enc
        let dec = JSONDecoder()
        dec.dateDecodingStrategy = .iso8601
        self.decoder = dec
    }

    private func fileURL(for id: UUID) -> URL {
        rootURL.appendingPathComponent("\(id.uuidString).json")
    }

    public func listSessions() -> [ChatSessionRecord] {
        guard let urls = try? fm.contentsOfDirectory(at: rootURL, includingPropertiesForKeys: nil) else {
            return []
        }
        var out: [ChatSessionRecord] = []
        for url in urls where url.pathExtension == "json" {
            if let data = try? Data(contentsOf: url),
               let rec = try? decoder.decode(ChatSessionRecord.self, from: data) {
                out.append(rec)
            }
        }
        return out.sorted { $0.updatedAt > $1.updatedAt }
    }

    public func save(_ session: ChatSessionRecord) throws {
        let data = try encoder.encode(session)
        try data.write(to: fileURL(for: session.id), options: [.atomic])
    }

    public func delete(id: UUID) {
        try? fm.removeItem(at: fileURL(for: id))
    }
}
