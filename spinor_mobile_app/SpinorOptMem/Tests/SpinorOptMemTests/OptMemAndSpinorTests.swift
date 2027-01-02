import XCTest
import simd
@testable import SpinorOptMemCore

final class OptMemAndSpinorTests: XCTestCase {
    private func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("spinor_optmem_test_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    func testOptMemFixedWidthAndBinaryTreeCompression() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = try OptMemStore(rootURL: dir)
        XCTAssertEqual(store.count, 0)

        // Append 8 durable memories
        for i in 0..<8 {
            let res = try store.note("Durable fact number \(i) about SpinorOptMem")
            XCTAssertEqual(res.index, i)
        }
        XCTAssertEqual(store.count, 8)

        // Exact 320-byte fixed-width LOG.txt layout check
        let logAttrs = try FileManager.default.attributesOfItem(atPath: dir.appendingPathComponent("LOG.txt").path)
        XCTAssertEqual((logAttrs[.size] as? NSNumber)?.intValue, 8 * OptMemStore.logRecordBytes)

        // Drain all pending merges bottom-up: 4 pairs (size 2), 2 quads (size 4), 1 oct (size 8) = 7 merges
        var mergesDone = 0
        while let pending = store.nextPendingMerge() {
            _ = try store.nap(lo: pending.node.lo, hi: pending.node.hi, summary: "Summary of \(pending.node.label)")
            mergesDone += 1
        }
        XCTAssertEqual(mergesDone, 7)
        XCTAssertNil(store.nextPendingMerge())

        // Verify TREE/2 has 4 * 288 bytes
        let tree2Attrs = try FileManager.default.attributesOfItem(atPath: dir.appendingPathComponent("TREE/2").path)
        XCTAssertEqual((tree2Attrs[.size] as? NSNumber)?.intValue, 4 * OptMemStore.treeRecordBytes)

        // Cover(T=64, budget=12) stays within budget and keeps finest resolution at the tail
        let cov = OptMemStore.cover(total: 64, budget: 12)
        XCTAssertLessThanOrEqual(cov.count, 12)
        XCTAssertEqual(cov.first?.lo, 0)
        XCTAssertEqual(cov.last?.hi, 64)
        XCTAssertTrue(cov.last!.isLeaf)
        XCTAssertGreaterThan(cov.first!.size, 1)

        // Zoom #0-7 -> #0-3 and #4-7
        let children = store.zoom(lo: 0, hi: 8)
        XCTAssertEqual(children.count, 2)
        XCTAssertEqual(children[0].node.label, "#0-3")
        XCTAssertEqual(children[1].node.label, "#4-7")
        XCTAssertTrue(children[0].text.contains("Summary of #0-3"))

        // Recall regex across LOG.txt
        let hits = store.recall(pattern: "fact number [35]")
        XCTAssertEqual(hits.count, 2)
        XCTAssertTrue(hits[0].contains("#3"))
        XCTAssertTrue(hits[1].contains("#5"))

        // Forget summary #0-1 makes it pending again
        try store.forget(lo: 0, hi: 2)
        let afterForget = store.nextPendingMerge()
        XCTAssertEqual(afterForget?.node.label, "#0-1")
    }

    func testSpinorLoopGraftUnitarityAndReZeroIdentity() {
        // 1. Exact S^2 unitarity across 20 random Cayley-Mobius LLG steps
        var s = simd_normalize(SIMD3<Float>(0.3, -0.7, 0.5))
        for k in 0..<20 {
            let B = SIMD3<Float>(sin(Float(k) * 1.3) * 4.0, cos(Float(k) * 0.7) * 3.0, Float(k % 5) - 2.0)
            s = SpinorLoopGraft.cayleyMobiusLLG(s: s, field: B, omegaRaw: 0.9, gammaRaw: 0.4)
            let err = abs(simd_length(s) - 1.0)
            XCTAssertLessThan(err, 1e-5, "Spinor norm drifted off S^2: \(err)")
        }

        // 2. Exact ReZero identity when gateAlpha == 0
        let wZero = SpinorLoopGraft.Weights.randomInit(hiddenDim: 24, numSpinors: 6, rxHiddenDim: 24, gateAlpha: 0.0)
        let graftZero = SpinorLoopGraft(weights: wZero, maxTicks: 6)
        let x: [Float] = (0..<24).map { Float($0) * 0.1 - 1.0 }
        let resZero = graftZero.forwardToken(x, haltEps: nil)
        XCTAssertEqual(resZero.stepsTaken, 6)
        for (a, b) in zip(x, resZero.output) {
            XCTAssertEqual(a, b, accuracy: 1e-6)
        }
        for sp in resZero.finalSpinors {
            XCTAssertEqual(simd_length(sp), 1.0, accuracy: 1e-5)
        }

        // 3. Adaptive halting stops earlier when haltEps is looser
        let wActive = SpinorLoopGraft.Weights.randomInit(hiddenDim: 24, numSpinors: 6, rxHiddenDim: 24, gateAlpha: -0.02)
        let graftActive = SpinorLoopGraft(weights: wActive, maxTicks: 6)
        let fixedRes = graftActive.forwardToken(x, haltEps: nil)
        let looseRes = graftActive.forwardToken(x, haltEps: 10.0)
        XCTAssertEqual(fixedRes.stepsTaken, 6)
        XCTAssertEqual(looseRes.stepsTaken, 1)
    }

    func testHermesToolCallParser() {
        let raw = """
        <think>

        </think>

        <tool_call>
        {"name": "memo_note", "arguments": {"text": "Prefers oat flat whites in Auckland"}}
        </tool_call>
        """
        let calls = HermesToolParser.parseToolCalls(from: raw)
        XCTAssertEqual(calls.count, 1)
        XCTAssertEqual(calls[0].name, "memo_note")
        XCTAssertEqual(calls[0].arguments["text"] as? String, "Prefers oat flat whites in Auckland")
        XCTAssertEqual(HermesToolParser.cleanFinalText(from: raw), "")
    }

    func testSessionStorePersistenceAndSorting() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = try SessionStore(rootURL: dir)
        let older = ChatSessionRecord(
            title: "First chat",
            createdAt: Date(timeIntervalSince1970: 1000),
            updatedAt: Date(timeIntervalSince1970: 1000),
            turns: [ChatTurn(role: "user", text: "Hi"), ChatTurn(role: "assistant", text: "Hello!")]
        )
        let newer = ChatSessionRecord(
            title: "Feilding NZ with kids",
            createdAt: Date(timeIntervalSince1970: 2000),
            updatedAt: Date(timeIntervalSince1970: 2500),
            turns: [ChatTurn(role: "user", text: "Feilding NZ with kids")]
        )
        try store.save(older)
        try store.save(newer)

        let listed = store.listSessions()
        XCTAssertEqual(listed.count, 2)
        XCTAssertEqual(listed[0].id, newer.id)
        XCTAssertEqual(listed[1].id, older.id)
        XCTAssertEqual(listed[1].turns.count, 2)

        store.delete(id: newer.id)
        XCTAssertEqual(store.listSessions().count, 1)
    }

    func testToolPolicyAllowlistValidationDedupeAndRisk() {
        let allowed: Set<String> = ["exa_search", "reminders_add", "save_memory", "mcp_exa__crawl"]
        let raw: [(String, [String: Any])] = [
            // Forbidden internal OptMem op must be rejected even if somehow named
            ("memo_forget", ["lo": 0, "hi": 2]),
            // Unadvertised tool must be rejected
            ("run_shortcut", ["name": "WipeAll"]),
            // Invalid due_iso date on reminders_add must be rejected (never silently dropped)
            ("reminders_add", ["title": "Buy milk", "due_iso": "next banana"]),
            // Valid reminder -> writeConfirm
            ("reminders_add", ["title": "Buy milk", "due_iso": "2026-12-28"]),
            // Duplicate reminder -> deduplicated
            ("reminders_add", ["due_iso": "2026-12-28", "title": "Buy milk"]),
            // Valid read-only Exa search -> readOnly
            ("exa_search", ["query": "Feilding NZ with kids"]),
            // Remote MCP tool -> always writeConfirm
            ("mcp_exa__crawl", ["url": "https://example.com"]),
        ]

        let res = ToolPolicy.evaluate(rawCalls: raw, allowedToolNames: allowed, autoApproveMemorySave: true, maxCallsPerTurn: 10)
        XCTAssertEqual(res.rejected.count, 3)
        XCTAssertEqual(res.accepted.count, 3)
        XCTAssertEqual(res.accepted[0].name, "reminders_add")
        XCTAssertEqual(res.accepted[0].risk, .writeConfirm)
        XCTAssertEqual(res.accepted[1].name, "exa_search")
        XCTAssertEqual(res.accepted[1].risk, .readOnly)
        XCTAssertEqual(res.accepted[2].name, "mcp_exa__crawl")
        XCTAssertEqual(res.accepted[2].risk, .writeConfirm)
    }

    func testOptMemAlignmentRepairAndForgetCascade() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = try OptMemStore(rootURL: dir)
        for i in 0..<4 {
            _ = try store.note("Entry \(i)")
        }
        // Nap [0,2), [2,4), and parent [0,4)
        _ = try store.nap(lo: 0, hi: 2, summary: "Sum 0-1")
        _ = try store.nap(lo: 2, hi: 4, summary: "Sum 2-3")
        _ = try store.nap(lo: 0, hi: 4, summary: "Sum 0-3")
        XCTAssertNil(store.nextPendingMerge())

        // Forgetting child #0-1 must cascade and invalidate parent #0-3 too
        try store.forget(lo: 0, hi: 2)
        XCTAssertEqual(store.nextPendingMerge()?.node.label, "#0-1")
        _ = try store.nap(lo: 0, hi: 2, summary: "Rebuilt 0-1")
        XCTAssertEqual(store.nextPendingMerge()?.node.label, "#0-3")

        // Out-of-bounds zoom returns empty instead of crashing
        XCTAssertTrue(store.zoom(lo: -2, hi: 4).isEmpty)
        XCTAssertTrue(store.zoom(lo: 10, hi: 12).isEmpty)

        // Simulate partial trailing write corruption in LOG.txt -> repaired cleanly on re-init
        let logURL = dir.appendingPathComponent("LOG.txt")
        let fh = try FileHandle(forWritingTo: logURL)
        try fh.seekToEnd()
        try fh.write(contentsOf: Data("partial corrupt tail".utf8))
        try fh.close()

        let repaired = try OptMemStore(rootURL: dir)
        XCTAssertEqual(repaired.count, 4)
        let attrs = try FileManager.default.attributesOfItem(atPath: logURL.path)
        XCTAssertEqual((attrs[.size] as? NSNumber)?.intValue, 4 * OptMemStore.logRecordBytes)
        XCTAssertTrue(FileManager.default.fileExists(atPath: dir.appendingPathComponent("LOG.corrupt_tail.bak").path))
    }

    func testPromptBudgeterBoundsHistoryAndSkipsErrors() {
        var turns: [ChatTurn] = []
        for i in 0..<30 {
            turns.append(ChatTurn(role: "user", text: "Question \(i) " + String(repeating: "word ", count: 40)))
            turns.append(ChatTurn(role: "assistant", text: "Answer \(i) " + String(repeating: "info ", count: 40)))
        }
        turns.append(ChatTurn(role: "assistant", text: "Inference error", isError: true))
        turns.append(ChatTurn(role: "assistant", text: "(Steered)", isCancelled: true))
        turns.append(ChatTurn(role: "user", text: "Latest question"))

        let msgs = PromptBudgeter.buildMessages(systemPrompt: "System prompt", turns: turns, maxPromptTokens: 1600)
        XCTAssertEqual(msgs.first?["role"] as? String, "system")
        XCTAssertEqual(msgs.last?["content"] as? String, "Latest question")
        XCTAssertLessThan(msgs.count, 20)
        XCTAssertFalse(msgs.contains { ($0["content"] as? String) == "Inference error" })
        XCTAssertFalse(msgs.contains { ($0["content"] as? String) == "(Steered)" })
    }

    func testSearchQueryGuardPreservesProperNounsAndAllowsContextualFollowUps() {
        // Rare place name mangled by 0.6B ("feilding" -> "field") is restored verbatim
        let fixed = SearchQueryGuard.refine(
            modelQuery: "field nz with kids",
            userMessage: "What can you tell me about feilding nz with kids?"
        )
        XCTAssertEqual(fixed, "feilding nz with kids")

        // Contextual follow-up using pronouns keeps model's resolved query
        let contextual = SearchQueryGuard.refine(
            modelQuery: "Feilding NZ best cafes",
            userMessage: "What are the best cafes there?"
        )
        XCTAssertEqual(contextual, "Feilding NZ best cafes")

        // Accurate model query is left untouched
        let untouched = SearchQueryGuard.refine(
            modelQuery: "Mars-v4 spherical transformers paper",
            userMessage: "Search Exa for Mars-v4 spherical transformers"
        )
        XCTAssertEqual(untouched, "Mars-v4 spherical transformers paper")

        // Dangling pronoun left in model query inherits prior search topic
        let dangling = SearchQueryGuard.refine(
            modelQuery: "How far is it from Palmerston North?",
            userMessage: "How far is it from Palmerston North?",
            previousSearchTopic: "feilding nz with kids"
        )
        XCTAssertEqual(dangling, "feilding nz with kids — How far is it from Palmerston North?")

        // Already-contextualized fallback query is not double-prepended
        let noDouble = SearchQueryGuard.refine(
            modelQuery: "feilding nz with kids — What's the best food there",
            userMessage: "What's the best food there?",
            previousSearchTopic: "feilding nz with kids"
        )
        XCTAssertEqual(noDouble, "feilding nz with kids — What's the best food there")

        // Memorized 0.6B refusal triggers fallback search recovery
        XCTAssertTrue(SearchQueryGuard.isKnowledgeRefusal("I'm sorry, but I can't provide recommendations for the best food in Feilding NZ without specific information."))
        XCTAssertEqual(
            SearchQueryGuard.buildFallbackSearchQuery(userMessage: "What's the best food there?", previousSearchTopic: "feilding nz with kids"),
            "feilding nz with kids — What's the best food there"
        )
    }

    func testExaResponseFormatterCleansInlineRefsAndFormatsMarkdownLinks() {
        let raw = "Rosebowl Cafe & Bakery is iconic [1][2][3]. Families enjoy mini golf [1, 3] or pools [2](https://example.com/a)."
        let cites = [
            ExaResponseFormatter.Citation(title: "[2026] A day out with the kids", url: "https://www.manawatunz.co.nz/stories/kids"),
            ExaResponseFormatter.Citation(title: "[2026] A day out with the kids", url: "https://www.manawatunz.co.nz/stories/kids"),
            ExaResponseFormatter.Citation(title: "Feilding Guide", url: "https://feilding.co.nz/guide"),
        ]
        let formatted = ExaResponseFormatter.formatAnswer(raw, citations: cites)
        XCTAssertFalse(formatted.contains("[1]"))
        XCTAssertFalse(formatted.contains("[2]"))
        XCTAssertFalse(formatted.contains("[1, 3]"))
        XCTAssertTrue(formatted.contains("Rosebowl Cafe & Bakery is iconic. Families enjoy mini golf or pools."))
        XCTAssertTrue(formatted.contains("**Sources**"))
        XCTAssertTrue(formatted.contains("• [(2026) A day out with the kids](https://www.manawatunz.co.nz/stories/kids) · manawatunz.co.nz"))
        XCTAssertTrue(formatted.contains("• [Feilding Guide](https://feilding.co.nz/guide) · feilding.co.nz"))
    }
}
