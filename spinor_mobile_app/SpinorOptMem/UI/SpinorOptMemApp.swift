import SwiftUI

@main
struct SpinorOptMemApp: App {
    @StateObject private var engine = AgentEngine()
    @Environment(\.scenePhase) private var scenePhase

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(engine)
                .task {
                    await engine.prepareBackend()
                    if !engine.mcpServers.isEmpty {
                        await engine.refreshMCP()
                    }
                }
                .onChange(of: scenePhase) { _, phase in
                    engine.handleScenePhase(isActive: phase == .active)
                }
        }
    }
}
