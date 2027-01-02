import SwiftUI

struct OptMemView: View {
    @EnvironmentObject private var engine: AgentEngine
    @State private var searchPattern = ""
    @State private var newNoteText = ""
    @State private var zoomedNode: OptMemStore.NodeRef?
    @State private var errorMessage: String?

    private var recallHits: [String] {
        let q = searchPattern.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { return [] }
        return engine.optMem.recall(pattern: q, maxResults: 40)
    }

    var body: some View {
        NavigationStack {
            List {
                summaryHeaderSection
                quickNoteSection

                if !searchPattern.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    Section("Recall matches (\(recallHits.count))") {
                        if recallHits.isEmpty {
                            Text("No OptMem entries match /\(searchPattern)/.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        } else {
                            ForEach(recallHits, id: \.self) { line in
                                Text(line)
                                    .font(.caption.monospaced())
                                    .textSelection(.enabled)
                            }
                        }
                    }
                } else {
                    Section("Wake Cover (\(engine.wakeItems.count) nodes / \(engine.memoryCount) total)") {
                        if engine.wakeItems.isEmpty {
                            Text("OptMem is empty. Add a note above or tell Spinor something worth remembering.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        } else {
                            ForEach(engine.wakeItems) { item in
                                WakeRow(item: item) {
                                    if !item.node.isLeaf {
                                        zoomedNode = item.node
                                    }
                                }
                            }
                        }
                    }
                }
            }
            .navigationTitle("OptMem")
            .searchable(text: $searchPattern, prompt: "Recall regex across LOG.txt")
            .refreshable {
                engine.refreshMemoryState()
            }
            .sheet(item: $zoomedNode) { node in
                ZoomSheetView(initialNode: node)
                    .environmentObject(engine)
            }
        }
    }

    private var summaryHeaderSection: some View {
        Section {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("\(engine.memoryCount) memories")
                        .font(.headline.monospacedDigit())
                    Text("320B LOG.txt · 288B TREE/<size> · O(1) seek")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Text("\(engine.wakeItems.count) wake")
                    .font(.caption.monospacedDigit())
                    .padding(.horizontal, 8)
                    .padding(.vertical, 4)
                    .background(Color.teal.opacity(0.14), in: Capsule())
                    .foregroundStyle(.teal)
            }

            if let pending = engine.pendingMerge {
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Label("Nap due: \(pending.node.label)", systemImage: "moon.zzz.fill")
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(.orange)
                        Spacer()
                        Button {
                            Task { await engine.runAutoNap() }
                        } label: {
                            if engine.isBusy {
                                ProgressView()
                            } else {
                                Text("Nap Now")
                                    .font(.caption.weight(.semibold))
                            }
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.orange)
                        .disabled(engine.isBusy)
                    }
                    Text("\(pending.left.label): \(pending.leftText)")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                    Text("\(pending.right.label): \(pending.rightText)")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                }
                .padding(.vertical, 2)
            }
        }
    }

    private var quickNoteSection: some View {
        Section("Quick Note (offline)") {
            HStack(spacing: 8) {
                TextField("Append durable memory (<=280 chars)…", text: $newNoteText)
                    .textFieldStyle(.plain)
                Button("Add") {
                    let t = newNoteText.trimmingCharacters(in: .whitespacesAndNewlines)
                    guard !t.isEmpty else { return }
                    do {
                        _ = try engine.optMem.note(t)
                        newNoteText = ""
                        errorMessage = nil
                        engine.refreshMemoryState()
                    } catch {
                        errorMessage = error.localizedDescription
                    }
                }
                .buttonStyle(.bordered)
                .disabled(newNoteText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
            if let err = errorMessage {
                Text(err)
                    .font(.caption2)
                    .foregroundStyle(.red)
            }
        }
    }
}

private struct WakeRow: View {
    let item: OptMemStore.WakeItem
    let onTap: () -> Void

    var body: some View {
        Button(action: onTap) {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 6) {
                    Text(item.node.label)
                        .font(.caption2.weight(.semibold).monospaced())
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(badgeColor.opacity(0.16), in: Capsule())
                        .foregroundStyle(badgeColor)

                    if item.isSummary {
                        Text(item.needsNap ? "pending nap" : "summary (\(item.node.size))")
                            .font(.caption2)
                            .foregroundStyle(item.needsNap ? .orange : .secondary)
                    } else {
                        Text("raw")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    if !item.node.isLeaf {
                        Image(systemName: "chevron.right")
                            .font(.caption2)
                            .foregroundStyle(.tertiary)
                    }
                }

                Text(item.text)
                    .font(.caption)
                    .foregroundStyle(.primary)
                    .multilineTextAlignment(.leading)
            }
            .padding(.vertical, 2)
        }
        .buttonStyle(.plain)
    }

    private var badgeColor: Color {
        if item.needsNap { return .orange }
        return item.isSummary ? .indigo : .teal
    }
}

private struct ZoomSheetView: View {
    @EnvironmentObject private var engine: AgentEngine
    @Environment(\.dismiss) private var dismiss
    @State private var stack: [OptMemStore.NodeRef]

    init(initialNode: OptMemStore.NodeRef) {
        _stack = State(initialValue: [initialNode])
    }

    private var currentNode: OptMemStore.NodeRef {
        stack.last!
    }

    var body: some View {
        NavigationStack {
            let children = engine.optMem.zoom(lo: currentNode.lo, hi: currentNode.hi)
            List {
                Section("Children of \(currentNode.label) (span \(currentNode.size))") {
                    ForEach(children) { child in
                        WakeRow(item: child) {
                            if !child.node.isLeaf {
                                stack.append(child.node)
                            }
                        }
                    }
                }

                if !currentNode.isLeaf {
                    Section {
                        Button(role: .destructive) {
                            try? engine.optMem.forget(lo: currentNode.lo, hi: currentNode.hi)
                            engine.refreshMemoryState()
                            dismiss()
                        } label: {
                            Label("Forget Summary \(currentNode.label) (Rebuild on Next Nap)", systemImage: "trash")
                        }
                    }
                }
            }
            .navigationTitle("Zoom \(currentNode.label)")
            #if os(iOS)
            .navigationBarTitleDisplayMode(.inline)
            #endif
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    if stack.count > 1 {
                        Button("Up") { _ = stack.popLast() }
                    } else {
                        Button("Close") { dismiss() }
                    }
                }
            }
        }
    }
}
