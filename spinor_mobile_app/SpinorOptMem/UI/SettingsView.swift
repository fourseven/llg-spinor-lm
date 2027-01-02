import SwiftUI

struct SettingsView: View {
    @EnvironmentObject private var engine: AgentEngine
    @State private var showAddMCP = false
    @State private var newMCPName = ""
    @State private var newMCPURL = ""
    @State private var newMCPToken = ""

    var body: some View {
        NavigationStack {
            Form {
                Section("Inference Backend") {
                    Picker("Mode", selection: $engine.inferenceMode) {
                        ForEach(InferenceMode.allCases) { mode in
                            Text(mode.displayName).tag(mode)
                        }
                    }
                    .onChange(of: engine.inferenceMode) { _, _ in
                        Task { await engine.prepareBackend() }
                    }

                    if engine.inferenceMode == .onDevice {
                        HStack {
                            Text("Bundled Model")
                            Spacer()
                            Text(engine.onDeviceModelName ?? "Not loaded")
                                .font(.caption.monospaced())
                                .foregroundStyle(engine.onDeviceModelName != nil ? .green : .secondary)
                        }
                        if engine.onDeviceHuginnActive {
                            HStack {
                                Text("Looped Graft")
                                Spacer()
                                Text("Huginn L13 (557K)")
                                    .font(.caption.monospaced())
                                    .foregroundStyle(.indigo)
                            }
                            VStack(alignment: .leading, spacing: 4) {
                                HStack {
                                    Text("Adaptive Halt ε")
                                    Spacer()
                                    Text(String(format: "%.2f", engine.haltEps))
                                        .monospacedDigit()
                                        .foregroundStyle(.indigo)
                                }
                                Slider(value: $engine.haltEps, in: 0.0...0.15, step: 0.01)
                            }
                        }
                        if let peak = engine.lastPeakMemoryMB {
                            HStack {
                                Text("Measured Peak Metal")
                                Spacer()
                                Text(String(format: "%.0f MB", peak))
                                    .font(.caption.monospacedDigit())
                                    .foregroundStyle(.blue)
                            }
                        }
                        if engine.isLoadingModel {
                            HStack(spacing: 8) {
                                ProgressView()
                                Text("Loading 331 MB weights into Metal…")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                        } else if engine.onDeviceModelName == nil {
                            Button("Load On-Device Model") {
                                Task { await engine.loadOnDeviceModel() }
                            }
                        } else {
                            Button("Unload Model (Free RAM)", role: .destructive) {
                                Task { await engine.unloadOnDeviceModel() }
                            }
                        }
                        Text("100% local Qwen3-0.6B 4-bit router (`331 MB` weights, bounded 3.2K-token prompt window) + strict offline iOS speech.")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    } else {
                        TextField("http://192.168.1.164:8090", text: $engine.serverURL)
                            .autocorrectionDisabled()
                            #if os(iOS)
                            .textInputAutocapitalization(.never)
                            .keyboardType(.URL)
                            #endif

                        Toggle("Allow Companion Escalation", isOn: $engine.allowCompanionEscalation)

                        Button {
                            Task { await engine.pingServer() }
                        } label: {
                            Label("Test Connection", systemImage: "antenna.radiowaves.left.and.right")
                        }

                        if let h = engine.serverHealth {
                            VStack(alignment: .leading, spacing: 3) {
                                Text("Model: \(h.model)")
                                    .font(.caption.monospaced())
                                Text(String(
                                    format: "S² Graft: %@ (L%d, α=%.4f, K=%d)",
                                    h.s2_graft_active ? "active" : "off",
                                    h.s2_layer ?? 19,
                                    h.s2_alpha,
                                    h.s2_max_ticks
                                ))
                                .font(.caption2.monospaced())
                                .foregroundStyle(.indigo)
                            }
                        }
                    }

                    if let banner = engine.statusBanner {
                        Text(banner)
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                }

                Section("Safety & Privacy") {
                    Toggle("Auto-approve OptMem saves", isOn: $engine.autoApproveMemorySave)
                    Text("Reminders, Shortcuts, and remote MCP tools always ask for explicit confirmation before executing.")
                        .font(.caption2)
                        .foregroundStyle(.secondary)

                    Toggle("Diagnostic telemetry log (redacted)", isOn: $engine.enableDebugLog)
                    Button("Clear Diagnostic Log", role: .destructive) {
                        engine.clearDebugLog()
                    }
                }

                if engine.inferenceMode == .companion {
                    Section("S² Adaptive Halting & Escalation") {
                        VStack(alignment: .leading, spacing: 4) {
                            HStack {
                                Text("D'Alembert Halt ε")
                                Spacer()
                                Text(String(format: "%.2f", engine.haltEps))
                                    .monospacedDigit()
                                    .foregroundStyle(.indigo)
                            }
                            Slider(value: $engine.haltEps, in: 0.0...0.15, step: 0.01)
                        }

                        VStack(alignment: .leading, spacing: 4) {
                            HStack {
                                Text("max_entropy Escalation")
                                Spacer()
                                Text(String(format: "%.2f", engine.entropyThreshold))
                                    .monospacedDigit()
                                    .foregroundStyle(.orange)
                            }
                            Slider(value: $engine.entropyThreshold, in: 0.50...1.50, step: 0.05)
                        }
                    }
                }

                Section("Exa Search (Keychain)") {
                    SecureField("Exa API Key (api.exa.ai)", text: $engine.exaAPIKey)
                        .autocorrectionDisabled()
                        #if os(iOS)
                        .textInputAutocapitalization(.never)
                        #endif
                    Text("Stored in iOS Keychain. Powers `exa_search` (/answer with citations) and `exa_get_contents`.")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }

                Section("Remote MCP Servers (Streamable HTTP)") {
                    if engine.mcpServers.isEmpty {
                        Text("No remote MCP servers configured.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    } else {
                        ForEach($engine.mcpServers) { $srv in
                            HStack {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(srv.name)
                                        .font(.subheadline.weight(.medium))
                                    Text(srv.url)
                                        .font(.caption2.monospaced())
                                        .foregroundStyle(.secondary)
                                        .lineLimit(1)
                                }
                                Spacer()
                                Toggle("", isOn: $srv.enabled)
                                    .labelsHidden()
                            }
                        }
                        .onDelete { offsets in
                            engine.mcpServers.remove(atOffsets: offsets)
                        }
                    }

                    Button {
                        showAddMCP = true
                    } label: {
                        Label("Add MCP Server", systemImage: "plus.circle")
                    }

                    Button {
                        Task { await engine.refreshMCP() }
                    } label: {
                        Label("Discover Tools (\(engine.discoveredMCPTools.count))", systemImage: "arrow.triangle.2.circlepath")
                    }
                    .disabled(engine.mcpServers.isEmpty)
                }
            }
            .navigationTitle("Settings")
            .sheet(isPresented: $showAddMCP) {
                NavigationStack {
                    Form {
                        TextField("Name (e.g. Exa MCP)", text: $newMCPName)
                        TextField("HTTPS Endpoint URL", text: $newMCPURL)
                            .autocorrectionDisabled()
                            #if os(iOS)
                            .textInputAutocapitalization(.never)
                            .keyboardType(.URL)
                            #endif
                        SecureField("Bearer Token (stored in Keychain)", text: $newMCPToken)
                    }
                    .navigationTitle("Add MCP Server")
                    .toolbar {
                        ToolbarItem(placement: .cancellationAction) {
                            Button("Cancel") { showAddMCP = false }
                        }
                        ToolbarItem(placement: .confirmationAction) {
                            Button("Save") {
                                let name = newMCPName.trimmingCharacters(in: .whitespacesAndNewlines)
                                let url = newMCPURL.trimmingCharacters(in: .whitespacesAndNewlines)
                                guard !name.isEmpty, !url.isEmpty else { return }
                                engine.mcpServers.append(MCPServerConfig(name: name, url: url, bearerToken: newMCPToken))
                                newMCPName = ""
                                newMCPURL = ""
                                newMCPToken = ""
                                showAddMCP = false
                            }
                        }
                    }
                }
            }
        }
    }
}
