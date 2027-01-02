import Foundation
#if canImport(AVFoundation)
import AVFoundation
#endif

/// Captures 16kHz mono 16-bit Linear PCM `.wav` directly for Gemma 4 E2B's AudioEncoder (zero STT!).
@MainActor
public final class AudioRecorder: NSObject, ObservableObject {
    @Published public private(set) var isRecording = false
    @Published public private(set) var lastError: String?

    #if canImport(AVFoundation) && os(iOS)
    private var recorder: AVAudioRecorder?
    #endif
    private var currentURL: URL?

    public func startRecording() {
        #if canImport(AVFoundation) && os(iOS)
        lastError = nil
        let session = AVAudioSession.sharedInstance()
        do {
            try session.setCategory(.playAndRecord, mode: .default, options: [.defaultToSpeaker])
            try session.setActive(true)
            let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("spinor_voice_\(UUID().uuidString).wav")
            let settings: [String: Any] = [
                AVFormatIDKey: Int(kAudioFormatLinearPCM),
                AVSampleRateKey: 16000.0,
                AVNumberOfChannelsKey: 1,
                AVLinearPCMBitDepthKey: 16,
                AVLinearPCMIsFloatKey: false,
                AVLinearPCMIsBigEndianKey: false,
            ]
            let rec = try AVAudioRecorder(url: tmp, settings: settings)
            rec.prepareToRecord()
            rec.record()
            recorder = rec
            currentURL = tmp
            isRecording = true
        } catch {
            lastError = "Mic error: \(error.localizedDescription)"
            isRecording = false
        }
        #else
        lastError = "Audio recording requires iOS AVFoundation."
        #endif
    }

    public func stopRecording() -> Data? {
        #if canImport(AVFoundation) && os(iOS)
        recorder?.stop()
        recorder = nil
        isRecording = false
        guard let url = currentURL else { return nil }
        let data = try? Data(contentsOf: url)
        try? FileManager.default.removeItem(at: url)
        currentURL = nil
        return data
        #else
        isRecording = false
        return nil
        #endif
    }
}
