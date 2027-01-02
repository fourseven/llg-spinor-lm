import SwiftUI

struct ContentView: View {
    @EnvironmentObject private var engine: AgentEngine

    var body: some View {
        TabView {
            ChatView()
                .tabItem {
                    Label("Agent", systemImage: "bubble.left.and.text.bubble.right")
                }

            OptMemView()
                .tabItem {
                    Label("OptMem", systemImage: "brain.head.profile")
                }
                .badge(engine.pendingMerge == nil ? 0 : 1)

            SettingsView()
                .tabItem {
                    Label("Settings", systemImage: "slider.horizontal.3")
                }
        }
    }
}
