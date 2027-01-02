import Foundation

/// Exact native Swift port of Victor Taelin's OptMem:
/// Fixed-width append-only `LOG.txt` (320-byte records) + power-of-two binary summary `TREE/<size>` (288-byte records).
/// Position is identity -> O(1) file seeks, zero vector DB, zero embeddings, bounded startup context.
public final class OptMemStore: @unchecked Sendable {
    public static let logRecordBytes = 320
    public static let treeRecordBytes = 288
    public static let maxEntryBytes = 280
    public static let rawMaxSpan = 16

    public struct NodeRef: Identifiable, Hashable, Codable, Sendable {
        public let lo: Int
        public let hi: Int
        public var id: String { "\(lo)-\(hi)" }
        public var size: Int { hi - lo }
        public var isLeaf: Bool { size == 1 }
        public var label: String { isLeaf ? "#\(lo)" : "#\(lo)-\(hi - 1)" }
        public init(lo: Int, hi: Int) {
            self.lo = lo
            self.hi = hi
        }
    }

    public struct WakeItem: Identifiable, Hashable, Sendable {
        public let node: NodeRef
        public let text: String
        public let isSummary: Bool
        public let needsNap: Bool
        public var id: String { node.id }
    }

    public struct PendingMerge: Identifiable, Hashable, Sendable {
        public let node: NodeRef
        public let left: NodeRef
        public let right: NodeRef
        public let leftText: String
        public let rightText: String
        public var id: String { node.id }
    }

    public let rootURL: URL
    private let logURL: URL
    private let treeURL: URL
    private let fm = FileManager.default
    private let lock = NSLock()

    public init(rootURL: URL) throws {
        self.rootURL = rootURL
        self.logURL = rootURL.appendingPathComponent("LOG.txt")
        self.treeURL = rootURL.appendingPathComponent("TREE", isDirectory: true)
        try ensureDirectories()
        try repairLogAlignmentIfNeeded()
    }

    private func ensureDirectories() throws {
        try fm.createDirectory(at: rootURL, withIntermediateDirectories: true)
        try fm.createDirectory(at: treeURL, withIntermediateDirectories: true)
        if !fm.fileExists(atPath: logURL.path) {
            fm.createFile(atPath: logURL.path, contents: Data())
        }
    }

    /// Startup integrity guard: if an interrupted write left a partial trailing record in LOG.txt,
    /// preserve the damaged tail to `LOG.corrupt_tail.bak` and truncate cleanly to an exact 320-byte boundary.
    private func repairLogAlignmentIfNeeded() throws {
        lock.lock()
        defer { lock.unlock() }
        guard let attrs = try? fm.attributesOfItem(atPath: logURL.path),
              let sz = (attrs[.size] as? NSNumber)?.intValue,
              sz > 0 else { return }
        let rem = sz % Self.logRecordBytes
        guard rem != 0 else { return }
        let alignedSize = UInt64(sz - rem)
        let fh = try FileHandle(forUpdating: logURL)
        defer { try? fh.close() }
        try fh.seek(toOffset: alignedSize)
        if let tail = try fh.readToEnd(), !tail.isEmpty {
            let bak = rootURL.appendingPathComponent("LOG.corrupt_tail.bak")
            try? tail.write(to: bak, options: [.atomic])
        }
        try fh.truncate(atOffset: alignedSize)
    }

    /// Total number of raw memories stored in LOG.txt (O(1) via file size).
    public var count: Int {
        lock.lock()
        defer { lock.unlock() }
        return _countUnlocked()
    }

    private func _countUnlocked() -> Int {
        guard let attrs = try? fm.attributesOfItem(atPath: logURL.path),
              let sz = attrs[.size] as? NSNumber else {
            return 0
        }
        return sz.intValue / Self.logRecordBytes
    }

    // MARK: - Exact Victor Taelin OptMem cover(T, budget)

    public static func cover(total T: Int, budget: Int) -> [NodeRef] {
        guard T > 0 else { return [] }
        if T <= budget {
            return (0..<T).map { NodeRef(lo: $0, hi: $0 + 1) }
        }
        var lo = 0.0
        var hi = 1.0
        for _ in 0..<60 {
            let mid = 0.5 * (lo + hi)
            if _cover(total: T, alpha: mid).count > budget {
                lo = mid
            } else {
                hi = mid
            }
        }
        return _cover(total: T, alpha: hi)
    }

    private static func _cover(total T: Int, alpha: Double) -> [NodeRef] {
        var root = 1
        while root < T { root *= 2 }
        var out: [NodeRef] = []
        var stack: [(Int, Int)] = [(0, root)]
        while let (lo, hi) = stack.popLast() {
            if lo >= T { continue }
            let size = hi - lo
            if size > 1 && (hi > T || Double(size) > alpha * Double(T - lo)) {
                let mid = (lo + hi) / 2
                stack.append((mid, hi))
                stack.append((lo, mid))
            } else {
                out.append(NodeRef(lo: lo, hi: hi))
            }
        }
        return out.sorted { $0.lo < $1.lo }
    }

    // MARK: - Fixed-Width O(1) Seek I/O

    private func encodeFixed(_ text: String, width: Int) -> Data {
        let singleLine = text
            .replacingOccurrences(of: "\r", with: " ")
            .replacingOccurrences(of: "\n", with: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        var bytes = Array(singleLine.utf8)
        let maxContent = width - 1
        if bytes.count > maxContent {
            // Trim cleanly on UTF-8 boundary
            var end = maxContent
            while end > 0 && (bytes[end] & 0xC0) == 0x80 { end -= 1 }
            bytes = Array(bytes[0..<end])
        }
        if bytes.count < maxContent {
            bytes.append(contentsOf: repeatElement(UInt8(ascii: " "), count: maxContent - bytes.count))
        }
        bytes.append(UInt8(ascii: "\n"))
        return Data(bytes)
    }

    private func readLogUnlocked(index: Int) -> String? {
        let total = _countUnlocked()
        guard index >= 0 && index < total else { return nil }
        guard let fh = try? FileHandle(forReadingFrom: logURL) else { return nil }
        defer { try? fh.close() }
        do {
            try fh.seek(toOffset: UInt64(index * Self.logRecordBytes))
            guard let data = try fh.read(upToCount: Self.logRecordBytes), !data.isEmpty else { return nil }
            return String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        } catch {
            return nil
        }
    }

    private func treeFileURL(size: Int) -> URL {
        treeURL.appendingPathComponent("\(size)")
    }

    private func readSummaryUnlocked(node: NodeRef) -> String? {
        guard !node.isLeaf else { return readLogUnlocked(index: node.lo) }
        let url = treeFileURL(size: node.size)
        guard fm.fileExists(atPath: url.path),
              let fh = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? fh.close() }
        let slot = node.lo / node.size
        let offset = UInt64(slot * Self.treeRecordBytes)
        do {
            let fileSize = try fh.seekToEnd()
            guard offset + UInt64(Self.treeRecordBytes) <= fileSize else { return nil }
            try fh.seek(toOffset: offset)
            guard let data = try fh.read(upToCount: Self.treeRecordBytes) else { return nil }
            let trimmed = String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
            return trimmed.isEmpty ? nil : trimmed
        } catch {
            return nil
        }
    }

    private func writeSummaryUnlocked(node: NodeRef, summary: String) throws {
        let T = _countUnlocked()
        guard !node.isLeaf,
              node.lo >= 0,
              node.hi <= T,
              node.size >= 2,
              (node.size & (node.size - 1)) == 0,
              node.lo % node.size == 0 else {
            throw NSError(domain: "OptMem", code: 1, userInfo: [NSLocalizedDescriptionKey: "Invalid or out-of-bounds aligned tree node \(node.id)"])
        }
        let url = treeFileURL(size: node.size)
        if !fm.fileExists(atPath: url.path) {
            fm.createFile(atPath: url.path, contents: Data())
        }
        let fh = try FileHandle(forUpdating: url)
        defer { try? fh.close() }
        let slot = node.lo / node.size
        let targetOffset = UInt64(slot * Self.treeRecordBytes)
        let currentEnd = try fh.seekToEnd()
        if currentEnd < targetOffset {
            let padSlots = Int((targetOffset - currentEnd) / UInt64(Self.treeRecordBytes))
            let blank = encodeFixed("", width: Self.treeRecordBytes)
            for _ in 0..<padSlots {
                try fh.write(contentsOf: blank)
            }
        }
        try fh.seek(toOffset: targetOffset)
        try fh.write(contentsOf: encodeFixed(summary, width: Self.treeRecordBytes))
    }

    // MARK: - The 6 Core OptMem Operations

    /// `memo note "..."` — append 1 durable memory (<= 280 bytes) and report any newly due merge.
    public func note(_ text: String, date: Date = Date()) throws -> (index: Int, line: String, pending: PendingMerge?) {
        lock.lock()
        defer { lock.unlock() }
        let idx = _countUnlocked()
        let df = DateFormatter()
        df.dateFormat = "yyyy-MM-dd"
        df.timeZone = TimeZone(secondsFromGMT: 0)
        let prefix = "#\(idx) \(df.string(from: date)) "
        let clean = text
            .replacingOccurrences(of: "\r", with: " ")
            .replacingOccurrences(of: "\n", with: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let fullLine = prefix + clean
        let rec = encodeFixed(fullLine, width: Self.logRecordBytes)

        let fh = try FileHandle(forWritingTo: logURL)
        defer { try? fh.close() }
        try fh.seekToEnd()
        try fh.write(contentsOf: rec)

        let newT = idx + 1
        let pending = _nextPendingMergeUnlocked(total: newT)
        let stored = String(decoding: rec, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        return (idx, stored, pending)
    }

    /// `memo wake` — return the bounded compressed memory view (finest near present, logarithmic in past).
    public func wakeItems(budget: Int = 48) -> [WakeItem] {
        lock.lock()
        defer { lock.unlock() }
        let T = _countUnlocked()
        guard T > 0 else { return [] }
        let nodes = Self.cover(total: T, budget: budget)
        var items: [WakeItem] = []
        for node in nodes {
            if node.isLeaf {
                let txt = readLogUnlocked(index: node.lo) ?? ""
                items.append(WakeItem(node: node, text: txt, isSummary: false, needsNap: false))
            } else if let summary = readSummaryUnlocked(node: node) {
                items.append(WakeItem(node: node, text: "\(node.label) \(summary)", isSummary: true, needsNap: false))
            } else {
                // Fallback: show raw boundary hint if not yet napped
                let first = readLogUnlocked(index: node.lo) ?? ""
                let last = readLogUnlocked(index: node.hi - 1) ?? ""
                items.append(WakeItem(
                    node: node,
                    text: "\(node.label) [pending nap: \(first.prefix(70)) ... \(last.prefix(70))]",
                    isSummary: true,
                    needsNap: true
                ))
            }
        }
        return items
    }

    public func wakeText(budget: Int = 48) -> String {
        let items = wakeItems(budget: budget)
        if items.isEmpty {
            return "(OptMem is empty — 0 memories recorded yet.)"
        }
        var lines = items.map { $0.text }
        if let pending = nextPendingMerge() {
            lines.append("")
            lines.append("[OptMem nap due: merge \(pending.node.label) from \(pending.left.label) + \(pending.right.label)]")
        }
        return lines.joined(separator: "\n")
    }

    /// Find the lowest-level power-of-two aligned block [lo, hi) <= T missing its summary whose children exist.
    public func nextPendingMerge() -> PendingMerge? {
        lock.lock()
        defer { lock.unlock() }
        return _nextPendingMergeUnlocked(total: _countUnlocked())
    }

    private func _nextPendingMergeUnlocked(total T: Int) -> PendingMerge? {
        var size = 2
        while size <= T {
            var lo = 0
            while lo + size <= T {
                let node = NodeRef(lo: lo, hi: lo + size)
                if readSummaryUnlocked(node: node) == nil {
                    let mid = lo + size / 2
                    let left = NodeRef(lo: lo, hi: mid)
                    let right = NodeRef(lo: mid, hi: lo + size)
                    if let lt = readSummaryUnlocked(node: left),
                       let rt = readSummaryUnlocked(node: right) {
                        return PendingMerge(node: node, left: left, right: right, leftText: lt, rightText: rt)
                    }
                }
                lo += size
            }
            size *= 2
        }
        return nil
    }

    /// `memo nap lo-hi "summary"` — commit a compressed summary for aligned node [lo, hi).
    public func nap(lo: Int, hi: Int, summary: String) throws -> PendingMerge? {
        lock.lock()
        defer { lock.unlock() }
        // Accept inclusive hi-1 notation (e.g. #0-1 means [0, 2)) OR exclusive power-of-two hi
        let resolvedHi: Int
        let diff = hi - lo
        if diff >= 2 && (diff & (diff - 1)) == 0 && lo % diff == 0 {
            resolvedHi = hi
        } else {
            let incDiff = (hi + 1) - lo
            if incDiff >= 2 && (incDiff & (incDiff - 1)) == 0 && lo % incDiff == 0 {
                resolvedHi = hi + 1
            } else {
                throw NSError(domain: "OptMem", code: 2, userInfo: [NSLocalizedDescriptionKey: "Node \(lo)-\(hi) is not an aligned power-of-two block."])
            }
        }
        let node = NodeRef(lo: lo, hi: resolvedHi)
        try writeSummaryUnlocked(node: node, summary: summary)
        return _nextPendingMergeUnlocked(total: _countUnlocked())
    }

    /// `memo zoom lo-hi` — expand a validated tree node into its two child halves (or raw lines).
    public func zoom(lo: Int, hi: Int) -> [WakeItem] {
        lock.lock()
        defer { lock.unlock() }
        let T = _countUnlocked()
        guard T > 0, lo >= 0, lo < T, hi >= lo else { return [] }
        let resolvedHi: Int
        let diff = hi - lo
        if diff >= 2 && (diff & (diff - 1)) == 0 && lo % diff == 0 && hi <= T {
            resolvedHi = hi
        } else if (hi + 1 - lo) >= 2 && (((hi + 1 - lo) & (hi - lo)) == 0) && lo % (hi + 1 - lo) == 0 && (hi + 1) <= T {
            resolvedHi = hi + 1
        } else if diff <= 1 {
            resolvedHi = min(T, lo + 1)
        } else {
            return []
        }
        let span = resolvedHi - lo
        if span <= 1 {
            let txt = readLogUnlocked(index: lo) ?? "(missing)"
            return [WakeItem(node: NodeRef(lo: lo, hi: lo + 1), text: txt, isSummary: false, needsNap: false)]
        }
        let mid = lo + span / 2
        let children = [NodeRef(lo: lo, hi: mid), NodeRef(lo: mid, hi: resolvedHi)]
        return children.map { child in
            if child.isLeaf {
                let txt = readLogUnlocked(index: child.lo) ?? "(missing)"
                return WakeItem(node: child, text: txt, isSummary: false, needsNap: false)
            } else if let sum = readSummaryUnlocked(node: child) {
                return WakeItem(node: child, text: "\(child.label) \(sum)", isSummary: true, needsNap: false)
            } else {
                return WakeItem(node: child, text: "\(child.label) [pending nap]", isSummary: true, needsNap: true)
            }
        }
    }

    /// `memo recall <regex>` — case-insensitive regex search across all raw memories in LOG.txt (single reused handle).
    public func recall(pattern: String, maxResults: Int = 30) -> [String] {
        lock.lock()
        defer { lock.unlock() }
        let T = _countUnlocked()
        guard T > 0,
              let regex = try? NSRegularExpression(pattern: pattern, options: [.caseInsensitive]),
              let fh = try? FileHandle(forReadingFrom: logURL) else {
            return []
        }
        defer { try? fh.close() }
        var hits: [String] = []
        for i in stride(from: T - 1, through: 0, by: -1) {
            do {
                try fh.seek(toOffset: UInt64(i * Self.logRecordBytes))
                guard let data = try fh.read(upToCount: Self.logRecordBytes), !data.isEmpty else { continue }
                let line = String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
                let range = NSRange(line.startIndex..<line.endIndex, in: line)
                if regex.firstMatch(in: line, range: range) != nil {
                    hits.append(line)
                    if hits.count >= maxResults { break }
                }
            } catch {
                continue
            }
        }
        return hits.reversed()
    }

    /// `memo forget lo-hi` — clear a bad summary AND invalidate all ancestor summaries containing it.
    public func forget(lo: Int, hi: Int) throws {
        lock.lock()
        defer { lock.unlock() }
        let T = _countUnlocked()
        guard lo >= 0, hi > lo else {
            throw NSError(domain: "OptMem", code: 3, userInfo: [NSLocalizedDescriptionKey: "Invalid range \(lo)-\(hi)"])
        }
        let resolvedHi = ((hi - lo) >= 2 && ((hi - lo) & (hi - lo - 1)) == 0 && lo % (hi - lo) == 0) ? hi : (hi + 1)
        guard resolvedHi <= T else {
            throw NSError(domain: "OptMem", code: 3, userInfo: [NSLocalizedDescriptionKey: "Range \(lo)-\(resolvedHi) exceeds count \(T)"])
        }
        try writeSummaryUnlocked(node: NodeRef(lo: lo, hi: resolvedHi), summary: "")

        // Cascade invalidation upward through every ancestor summary block covering [lo, resolvedHi)
        var size = (resolvedHi - lo) * 2
        while size <= T {
            let parentLo = (lo / size) * size
            let parentHi = parentLo + size
            if parentHi <= T {
                let parent = NodeRef(lo: parentLo, hi: parentHi)
                if readSummaryUnlocked(node: parent) != nil {
                    try writeSummaryUnlocked(node: parent, summary: "")
                }
            }
            size *= 2
        }
    }
}
