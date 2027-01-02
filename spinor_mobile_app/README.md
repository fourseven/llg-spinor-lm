# SpinorOptMem — 100% On-Device iOS Agent (`Qwen3-0.6B` MLX + OptMem)

A lightweight, **100% on-device** native SwiftUI iOS agent built for an **iPhone 12 Pro** (6 GB RAM) bundling our fine-tuned **331 MB `Qwen3-0.6B` Zero-CoT tool router** (`80.0%` AST / `94.0%` Tool Name / `96.0%` Abstain) via `mlx-swift-lm`, offline Apple Neural Engine speech recognition, and a native Swift port of Victor Taelin's **OptMem** permanent memory (`LOG.txt` + binary summary `TREE/<size>`).

## Architecture (All On-Device by Default)

- **On-Device Metal LLM (`331 MB`, `<650 MB` peak RAM):**
  - [OnDeviceMLXEngine.swift](SpinorOptMem/Core/OnDeviceMLXEngine.swift): Runs the bundled `qwen3-0.6b-tool-4bit` (`4-bit, g64`) model natively on the iPhone GPU via `mlx-swift-lm` (`MLXLLM` + `MLXLMCommon`) + `Tokenizers` with `MLX.Memory.cacheLimit = 20 MB`, Zero-CoT (`enable_thinking: false`), and Hermes `<tool_call>` parsing.
- **Offline On-Device Voice:**
  - [SpeechRecognizer.swift](SpinorOptMem/Core/SpeechRecognizer.swift): Streams live transcription completely offline using `SFSpeechRecognizer` (`requiresOnDeviceRecognition = true`) with ~0 MB extra RAM.
- **Permanent OptMem Memory (100% Offline, `<1 ms`):**
  - [OptMemStore.swift](SpinorOptMem/Core/OptMemStore.swift): Fixed-width `320`-byte append-only `LOG.txt` + `288`-byte power-of-two summary `TREE/<size>`, `cover(T, budget)`, and all 6 operations (`wake`, `note`, `nap`, `recall`, `zoom`, `forget`). Automatic `Nap Now` summarization also runs locally on-device.
- **Tools & Remote MCP:**
  - [ToolRegistry.swift](SpinorOptMem/Core/ToolRegistry.swift) & [MCPClient.swift](SpinorOptMem/Core/MCPClient.swift): Built-in `memo_*`, Exa Search (`exa_search`, `exa_get_contents`), native iOS (`EventKit` Calendar/Reminders, `Contacts`, `Shortcuts`), plus dynamic Streamable HTTP MCP (JSON-RPC 2.0 + SSE).
- **Optional Mac Companion Mode (`Gemma 4 E2B + Mars-v4 S²`):**
  - Settings also includes a toggle to switch to [gemma4_s2_server.py](server/gemma4_s2_server.py) on your Mac for direct 16 kHz `.wav` audio-in + $S^2$ D'Alembert halting, plus [SpinorLoopGraft.swift](SpinorOptMem/Core/SpinorLoopGraft.swift) compiled natively in Swift.

## Install onto Your iPhone 12 Pro

Open [SpinorOptMem.xcodeproj](SpinorOptMem/SpinorOptMem.xcodeproj) in Xcode (pre-configured with team `88X59PVX4X`, bundle ID `app.spinor.optmem`, iOS 17.0+, and the `331 MB` model bundled inside the app) and press **Run**, or build & install via CLI:

```bash
cd /Users/mathew/Development/llg-spinor-lm/spinor_mobile_app/SpinorOptMem
xcodebuild -project SpinorOptMem.xcodeproj -scheme SpinorOptMem -sdk iphoneos -configuration Release -allowProvisioningUpdates build
xcrun devicectl device install app --device 00008101-001629410081401E build/Release-iphoneos/SpinorOptMem.app
```

*(Tip: use **Release** configuration on iPhone so MLX Metal kernels and Swift run at full speed.)*

## Run Unit Tests (macOS)
```bash
cd /Users/mathew/Development/llg-spinor-lm/spinor_mobile_app/SpinorOptMem
swift test
```
