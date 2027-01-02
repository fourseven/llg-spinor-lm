import SwiftUI

struct ChatView: View {
    @EnvironmentObject private var engine: AgentEngine
    @StateObject private var speech = SpeechRecognizer()
    @StateObject private var recorder = AudioRecorder()
    @State private var draft = ""
    @State private var showSessions = false
    @FocusState private var inputFocused: Bool

    private var isVoiceActive: Bool {
        engine.inferenceMode == .onDevice ? speech.isListening : recorder.isRecording
    }

    private var trimmedDraft: String {
        draft.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                statusStrip

                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 12) {
                            if engine.turns.isEmpty {
                                emptyState
                            }
                            ForEach(engine.turns) { turn in
                                TurnBubble(turn: turn, entropyThreshold: engine.entropyThreshold)
                                    .id(turn.id)
                            }
                            if let approval = engine.pendingApproval {
                                ApprovalCard(
                                    approval: approval,
                                    onApprove: { engine.approvePendingTools() },
                                    onDeny: { engine.denyPendingTools() }
                                )
                                .id("approval_card")
                            } else if engine.isBusy {
                                HStack(spacing: 8) {
                                    ProgressView()
                                    Text(engine.inferenceMode == .onDevice ? "Running on-device MLX… type below to steer" : "Thinking on S² graft… type below to steer")
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                }
                                .padding(.horizontal, 14)
                                .padding(.vertical, 8)
                                .id("busy_indicator")
                            }
                        }
                        .padding(.horizontal, 14)
                        .padding(.vertical, 12)
                    }
                    .onChange(of: engine.turns.count) { _, _ in
                        if let last = engine.turns.last {
                            withAnimation(.easeOut(duration: 0.2)) {
                                proxy.scrollTo(last.id, anchor: .bottom)
                            }
                        }
                    }
                    .onChange(of: engine.isBusy) { _, busy in
                        if busy {
                            withAnimation(.easeOut(duration: 0.2)) {
                                proxy.scrollTo("busy_indicator", anchor: .bottom)
                            }
                        }
                    }
                    .onChange(of: engine.pendingApproval?.id) { _, id in
                        if id != nil {
                            withAnimation(.easeOut(duration: 0.2)) {
                                proxy.scrollTo("approval_card", anchor: .bottom)
                            }
                        }
                    }
                }

                Divider()
                composerBar
            }
            .navigationTitle(engine.turns.isEmpty ? "Spinor" : engine.activeSessionTitle)
            #if os(iOS)
            .navigationBarTitleDisplayMode(.inline)
            #endif
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button {
                        showSessions = true
                    } label: {
                        Label("Sessions", systemImage: "clock.arrow.circlepath")
                    }
                }
                ToolbarItem(placement: .primaryAction) {
                    Button {
                        engine.startFreshSession()
                    } label: {
                        Label("New Chat", systemImage: "square.and.pencil")
                    }
                }
            }
            .sheet(isPresented: $showSessions) {
                SessionsSheetView()
                    .environmentObject(engine)
            }
        }
    }

    private var statusStrip: some View {
        HStack(spacing: 8) {
            Circle()
                .fill(engine.isBackendReady ? Color.green : (engine.isLoadingModel ? Color.yellow : Color.orange))
                .frame(width: 8, height: 8)

            if engine.inferenceMode == .onDevice {
                if engine.isLoadingModel {
                    Text("Loading Qwen3-0.6B MLX…")
                        .font(.caption.weight(.medium))
                } else if engine.onDeviceModelName != nil {
                    Text(engine.onDeviceHuginnActive ? "On-Device · Qwen3 + Huginn L13" : "On-Device · Qwen3-0.6B MLX")
                        .font(.caption.weight(.medium))
                } else {
                    Text("On-Device model not loaded")
                        .font(.caption.weight(.medium))
                        .foregroundStyle(.secondary)
                }
            } else if let h = engine.serverHealth {
                Text("Gemma 4 · \(h.s2_graft_active ? "S² L\(h.s2_layer ?? 19)" : "Base")")
                    .font(.caption.weight(.medium))
            } else {
                Text("Companion offline")
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.secondary)
            }

            Spacer()

            Text("\(engine.memoryCount) mem")
                .font(.caption2.monospacedDigit())
                .padding(.horizontal, 7)
                .padding(.vertical, 2)
                .background(Color.indigo.opacity(0.12), in: Capsule())
                .foregroundStyle(.indigo)

            if engine.pendingMerge != nil {
                Button("Nap") {
                    Task { await engine.runAutoNap() }
                }
                .font(.caption2.weight(.semibold))
                .padding(.horizontal, 8)
                .padding(.vertical, 2)
                .background(Color.orange.opacity(0.18), in: Capsule())
                .foregroundStyle(.orange)
                .disabled(engine.isBusy)
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 7)
        .background(.bar)
    }

    private var emptyState: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(engine.inferenceMode == .onDevice
                 ? "100% On-Device Agent · OptMem"
                 : "Gemma 4 E2B + S² Graft · OptMem")
                .font(.headline)
            Text(engine.inferenceMode == .onDevice
                 ? "Running our fine-tuned 331 MB Qwen3-0.6B tool router directly on your iPhone Metal GPU, with strict offline speech, mid-turn steering, and permanent OptMem memory."
                 : "Connected to your Mac's Gemma 4 E2B + S² companion server with direct 16 kHz audio-in and permanent OptMem memory.")
                .font(.subheadline)
                .foregroundStyle(.secondary)

            VStack(alignment: .leading, spacing: 6) {
                quickPrompt("Remember I prefer oat flat whites and live in Auckland.")
                quickPrompt("Feilding, NZ with kids")
                quickPrompt("What's on my calendar tomorrow?")
            }
            .padding(.top, 4)
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.secondary.opacity(0.08), in: RoundedRectangle(cornerRadius: 14))
    }

    private func quickPrompt(_ text: String) -> some View {
        Button {
            engine.sendText(text)
        } label: {
            Text(text)
                .font(.caption)
                .multilineTextAlignment(.leading)
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color.accentColor.opacity(0.1), in: RoundedRectangle(cornerRadius: 9))
        }
        .buttonStyle(.plain)
    }

    private var composerBar: some View {
        VStack(spacing: 4) {
            if let err = (engine.inferenceMode == .onDevice ? speech.lastError : recorder.lastError) {
                Text(err)
                    .font(.caption2)
                    .foregroundStyle(.red)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, 14)
            }
            if engine.inferenceMode == .onDevice && speech.isListening && !speech.transcript.isEmpty {
                Text(speech.transcript)
                    .font(.caption)
                    .foregroundStyle(.indigo)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, 14)
                    .padding(.top, 4)
            }
            HStack(alignment: .bottom, spacing: 10) {
                Button {
                    if engine.inferenceMode == .onDevice {
                        if speech.isListening {
                            Task {
                                let spoken = await speech.stopListening()
                                if !spoken.isEmpty {
                                    draft = draft.isEmpty ? spoken : "\(draft) \(spoken)"
                                    inputFocused = true
                                }
                            }
                        } else {
                            inputFocused = false
                            speech.startListening()
                        }
                    } else {
                        if recorder.isRecording {
                            if let wav = recorder.stopRecording() {
                                engine.sendAudio(wav)
                            }
                        } else {
                            inputFocused = false
                            recorder.startRecording()
                        }
                    }
                } label: {
                    Image(systemName: isVoiceActive ? "stop.circle.fill" : "mic.circle.fill")
                        .font(.system(size: 30))
                        .foregroundStyle(isVoiceActive ? .red : .indigo)
                }

                // Composer stays unlocked while busy so the user can steer mid-turn
                TextField(
                    isVoiceActive
                        ? (engine.inferenceMode == .onDevice ? "Listening offline… tap stop to edit & send" : "Recording 16kHz WAV… tap stop")
                        : (engine.isBusy ? "Type to steer / redirect…" : "Message or command…"),
                    text: $draft,
                    axis: .vertical
                )
                .lineLimit(1...5)
                .textFieldStyle(.plain)
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .background(Color.secondary.opacity(0.12), in: RoundedRectangle(cornerRadius: 18))
                .focused($inputFocused)
                .disabled(isVoiceActive)

                if engine.isBusy && trimmedDraft.isEmpty {
                    Button {
                        engine.stopCurrentTurn()
                    } label: {
                        Image(systemName: "stop.circle.fill")
                            .font(.system(size: 30))
                            .foregroundStyle(.red)
                    }
                    .accessibilityLabel("Stop")
                } else {
                    Button {
                        let msg = trimmedDraft
                        draft = ""
                        inputFocused = false
                        if engine.isBusy {
                            engine.steerTurn(msg)
                        } else {
                            engine.sendText(msg)
                        }
                    } label: {
                        Image(systemName: engine.isBusy ? "arrow.uturn.right.circle.fill" : "arrow.up.circle.fill")
                            .font(.system(size: 30))
                            .foregroundStyle(engine.isBusy ? .orange : .accentColor)
                    }
                    .disabled(trimmedDraft.isEmpty || isVoiceActive)
                    .accessibilityLabel(engine.isBusy ? "Steer" : "Send")
                }
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
        }
        .background(.bar)
    }
}

private struct ApprovalCard: View {
    let approval: PendingToolApproval
    let onApprove: () -> Void
    let onDeny: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Label("Confirm Action", systemImage: "exclamationmark.shield.fill")
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(.orange)

            ForEach(approval.calls) { call in
                VStack(alignment: .leading, spacing: 2) {
                    Text(call.name)
                        .font(.caption.weight(.semibold).monospaced())
                    Text(call.canonicalArgsJSON)
                        .font(.caption2.monospaced())
                        .foregroundStyle(.secondary)
                        .lineLimit(4)
                }
                .padding(8)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color.secondary.opacity(0.1), in: RoundedRectangle(cornerRadius: 8))
            }

            HStack(spacing: 10) {
                Button(role: .destructive, action: onDeny) {
                    Text("Deny")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)

                Button(action: onApprove) {
                    Text("Allow")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .tint(.indigo)
            }
        }
        .padding(12)
        .background(Color.orange.opacity(0.12), in: RoundedRectangle(cornerRadius: 14))
        .overlay(
            RoundedRectangle(cornerRadius: 14)
                .stroke(Color.orange.opacity(0.35), lineWidth: 1)
        )
    }
}

private struct TurnBubble: View {
    let turn: ChatTurn
    let entropyThreshold: Double

    var isUser: Bool { turn.role == "user" }

    var body: some View {
        VStack(alignment: isUser ? .trailing : .leading, spacing: 6) {
            if !turn.toolCalls.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    ForEach(turn.toolCalls) { tc in
                        ToolCallPill(record: tc)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }

            HStack(spacing: 6) {
                if turn.isAudio {
                    Image(systemName: "waveform")
                        .font(.caption.weight(.semibold))
                }
                if !isUser, let md = try? AttributedString(
                    markdown: turn.text,
                    options: AttributedString.MarkdownParsingOptions(interpretedSyntax: .inlineOnlyPreservingWhitespace)
                ) {
                    Text(md)
                        .font(turn.isCancelled ? .caption.italic() : .body)
                        .textSelection(.enabled)
                } else {
                    Text(turn.text)
                        .font(turn.isCancelled ? .caption.italic() : .body)
                        .textSelection(.enabled)
                }
            }
            .padding(.horizontal, 13)
            .padding(.vertical, 9)
            .background(
                bubbleBackground,
                in: RoundedRectangle(cornerRadius: 16)
            )
            .foregroundStyle(isUser ? .white : (turn.isCancelled ? .secondary : .primary))
            .frame(maxWidth: .infinity, alignment: isUser ? .trailing : .leading)

            if !isUser && (turn.tokensPerSecond != nil || turn.s2AvgSteps != nil || turn.maxEntropy != nil || turn.latencyMs != nil) {
                telemetryRow
            }
        }
    }

    private var bubbleBackground: Color {
        if isUser { return .accentColor }
        if turn.isCancelled { return Color.secondary.opacity(0.07) }
        if turn.isError { return Color.red.opacity(0.12) }
        return Color.secondary.opacity(0.13)
    }

    private var telemetryRow: some View {
        HStack(spacing: 6) {
            if let tps = turn.tokensPerSecond, tps > 0 {
                chip(String(format: "%.0f tok/s", tps), color: .teal)
            }
            if let peak = turn.peakMemoryMB, peak > 0 {
                chip(String(format: "%.0f MB", peak), color: .blue)
            }
            if let steps = turn.s2AvgSteps, turn.s2MaxTicks > 0 {
                let tag = turn.backend == "on_device_qwen3_huginn" ? "Huginn" : "S²"
                chip(String(format: "%@ %.1f/%d", tag, steps, turn.s2MaxTicks), color: .indigo)
            }
            if let ent = turn.maxEntropy {
                let high = ent >= entropyThreshold
                chip(String(format: "H %.2f", ent), color: high ? .orange : .green)
            }
            if let ms = turn.latencyMs {
                chip(String(format: "%.0fms", ms), color: .secondary)
            }
            if turn.escalated {
                chip("Escalated", color: .purple)
            }
        }
    }

    private func chip(_ label: String, color: Color) -> some View {
        Text(label)
            .font(.caption2.monospacedDigit())
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(color.opacity(0.14), in: Capsule())
            .foregroundStyle(color)
    }
}

private struct ToolCallPill: View {
    let record: ToolCallRecord
    @State private var expanded = false

    var body: some View {
        DisclosureGroup(isExpanded: $expanded) {
            VStack(alignment: .leading, spacing: 4) {
                Text("Args: \(record.argumentsJSON)")
                    .font(.caption2.monospaced())
                    .foregroundStyle(.secondary)
                Text(record.output)
                    .font(.caption2.monospaced())
                    .foregroundStyle(.primary)
                    .textSelection(.enabled)
            }
            .padding(.top, 4)
        } label: {
            HStack(spacing: 5) {
                Image(systemName: "wrench.and.screwdriver.fill")
                    .font(.caption2)
                    .foregroundStyle(.indigo)
                Text(record.name)
                    .font(.caption.weight(.semibold).monospaced())
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(Color.indigo.opacity(0.08), in: RoundedRectangle(cornerRadius: 10))
    }
}

private struct SessionsSheetView: View {
    @EnvironmentObject private var engine: AgentEngine
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List {
                if engine.sessions.isEmpty {
                    Text("No saved chats yet. Your conversations auto-save here while sharing one permanent OptMem memory.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                } else {
                    ForEach(engine.sessions) { session in
                        Button {
                            engine.selectSession(session)
                            dismiss()
                        } label: {
                            HStack(spacing: 10) {
                                VStack(alignment: .leading, spacing: 3) {
                                    Text(session.title)
                                        .font(.subheadline.weight(.medium))
                                        .foregroundStyle(.primary)
                                        .lineLimit(1)
                                    HStack(spacing: 6) {
                                        Text("\(session.turns.count) msg")
                                            .font(.caption2)
                                            .foregroundStyle(.secondary)
                                        Text("·")
                                            .font(.caption2)
                                            .foregroundStyle(.tertiary)
                                        Text(session.updatedAt, style: .relative)
                                            .font(.caption2)
                                            .foregroundStyle(.secondary)
                                    }
                                }
                                Spacer()
                                if session.id == engine.activeSessionId {
                                    Image(systemName: "checkmark.circle.fill")
                                        .foregroundStyle(.indigo)
                                }
                            }
                            .padding(.vertical, 2)
                        }
                        .buttonStyle(.plain)
                    }
                    .onDelete { offsets in
                        for idx in offsets {
                            engine.deleteSession(id: engine.sessions[idx].id)
                        }
                    }
                }
            }
            .navigationTitle("Chat Sessions")
            #if os(iOS)
            .navigationBarTitleDisplayMode(.inline)
            #endif
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Close") { dismiss() }
                }
                ToolbarItem(placement: .primaryAction) {
                    Button {
                        engine.startFreshSession()
                        dismiss()
                    } label: {
                        Label("New Chat", systemImage: "plus")
                    }
                }
            }
        }
    }
}
