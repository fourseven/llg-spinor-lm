import Foundation
#if canImport(Speech) && canImport(AVFoundation) && os(iOS)
import AVFoundation
import Speech
#endif

/// Strictly On-Device Apple Neural Engine Speech-to-Text (`requiresOnDeviceRecognition = true`).
/// Never silently falls back to cloud speech recognition; validates mic & speech permissions and audio format,
/// and settles the final partial transcript cleanly on stop.
@MainActor
public final class SpeechRecognizer: ObservableObject {
    @Published public private(set) var isListening = false
    @Published public private(set) var transcript = ""
    @Published public private(set) var lastError: String?

    #if canImport(Speech) && canImport(AVFoundation) && os(iOS)
    private let recognizer = SFSpeechRecognizer(locale: Locale.current) ?? SFSpeechRecognizer(locale: Locale(identifier: "en-US"))
    private var audioEngine: AVAudioEngine?
    private var request: SFSpeechAudioBufferRecognitionRequest?
    private var task: SFSpeechRecognitionTask?
    private var isRequestingAuth = false
    private var sessionToken = UUID()
    #endif

    public init() {}

    public func startListening() {
        #if canImport(Speech) && canImport(AVFoundation) && os(iOS)
        guard !isListening, !isRequestingAuth else { return }
        lastError = nil
        transcript = ""
        isRequestingAuth = true

        Task {
            defer { self.isRequestingAuth = false }
            let speechStatus = await withCheckedContinuation { (cont: CheckedContinuation<SFSpeechRecognizerAuthorizationStatus, Never>) in
                SFSpeechRecognizer.requestAuthorization { cont.resume(returning: $0) }
            }
            guard speechStatus == .authorized else {
                self.lastError = "Speech recognition permission denied."
                return
            }

            let micGranted: Bool
            if #available(iOS 17.0, *) {
                micGranted = await AVAudioApplication.requestRecordPermission()
            } else {
                micGranted = await withCheckedContinuation { (cont: CheckedContinuation<Bool, Never>) in
                    AVAudioSession.sharedInstance().requestRecordPermission { cont.resume(returning: $0) }
                }
            }
            guard micGranted else {
                self.lastError = "Microphone permission denied."
                return
            }
            self.beginEngine()
        }
        #else
        lastError = "On-device speech recognition requires iOS."
        #endif
    }

    #if canImport(Speech) && canImport(AVFoundation) && os(iOS)
    private func beginEngine() {
        guard let recognizer, recognizer.isAvailable else {
            lastError = "On-device speech recognizer unavailable."
            return
        }
        guard recognizer.supportsOnDeviceRecognition else {
            lastError = "Offline speech pack not installed for this locale (iOS Settings -> General -> Keyboard -> Dictation)."
            return
        }
        do {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.record, mode: .measurement, options: .duckOthers)
            try session.setActive(true, options: .notifyOthersOnDeactivation)

            let engine = AVAudioEngine()
            let inputNode = engine.inputNode
            let format = inputNode.outputFormat(forBus: 0)
            guard format.sampleRate > 0, format.channelCount > 0 else {
                lastError = "Audio input unavailable (invalid sample rate/channel count)."
                try? session.setActive(false, options: .notifyOthersOnDeactivation)
                return
            }

            let req = SFSpeechAudioBufferRecognitionRequest()
            req.shouldReportPartialResults = true
            req.requiresOnDeviceRecognition = true

            inputNode.removeTap(onBus: 0)
            inputNode.installTap(onBus: 0, bufferSize: 1024, format: format) { buffer, _ in
                req.append(buffer)
            }

            engine.prepare()
            try engine.start()

            let token = UUID()
            self.sessionToken = token
            self.audioEngine = engine
            self.request = req
            self.isListening = true

            self.task = recognizer.recognitionTask(with: req) { [weak self] result, error in
                Task { @MainActor in
                    guard let self, self.sessionToken == token else { return }
                    if let result {
                        self.transcript = result.bestTranscription.formattedString
                    }
                    if let error, self.isListening {
                        self.lastError = error.localizedDescription
                        self.teardownEngine()
                    }
                }
            }
        } catch {
            lastError = "Mic/Speech error: \(error.localizedDescription)"
            teardownEngine()
        }
    }

    private func teardownEngine() {
        audioEngine?.stop()
        audioEngine?.inputNode.removeTap(onBus: 0)
        request?.endAudio()
        task?.cancel()
        audioEngine = nil
        request = nil
        task = nil
        isListening = false
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }
    #endif

    /// Ends audio capture, waits briefly (~220ms) for final on-device words to settle, then returns trimmed transcript.
    public func stopListening() async -> String {
        #if canImport(Speech) && canImport(AVFoundation) && os(iOS)
        guard isListening else { return transcript.trimmingCharacters(in: .whitespacesAndNewlines) }
        audioEngine?.stop()
        audioEngine?.inputNode.removeTap(onBus: 0)
        request?.endAudio()
        isListening = false
        try? await Task.sleep(nanoseconds: 220_000_000)
        let final = transcript.trimmingCharacters(in: .whitespacesAndNewlines)
        sessionToken = UUID()
        task?.cancel()
        audioEngine = nil
        request = nil
        task = nil
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        return final
        #else
        isListening = false
        return ""
        #endif
    }

    public func cancelImmediately() {
        #if canImport(Speech) && canImport(AVFoundation) && os(iOS)
        sessionToken = UUID()
        teardownEngine()
        #else
        isListening = false
        #endif
    }
}
