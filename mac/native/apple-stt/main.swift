// apple-stt: file-based Apple Speech Recognition for RYODA (macOS only).
//
// Reads a WAV, asks SFSpeechRecognizer to transcribe it, prints ONE line of JSON:
//   {"text": "...", "on_device": false, "locale": "en-IN"}
// Errors go to stderr as {"error": "..."} with a non-zero exit.
//
// Cloud vs on-device: with `requiresOnDeviceRecognition = false` (default) the audio
// is uploaded to Apple's servers. `--on-device` forces local recognition and fails
// when the locale has no local model.
//
// macOS only. Invoked as a subprocess by ryoda.stt_apple (same pattern as whisper-cli).
//
// Two platform details this file exists to handle:
//  1. NSSpeechRecognitionUsageDescription must be embedded in __TEXT,__info_plist
//     (see build_apple_stt.sh); without it TCC kills the process instead of prompting.
//  2. TCC only prompts for a properly bundled application launched by LaunchServices,
//     not for a bare CLI binary. The build script wraps this binary in AppleSTT.app and
//     stt_apple launches it with `open`; `--out` is how results get back.
//
// The dev entitlement `com.apple.developer.speech-recognition` MUST NOT be ad-hoc signed
// here: macOS SIGKILLs any ad-hoc binary carrying it (verified even on a trivial C
// program). It is not needed for TCC on macOS.

import Foundation
import Speech

struct Options {
    var wav = ""
    var locale = "en-IN"
    var onDevice = false
    var timeout: Double = 20
    var authTimeout: Double = 90
    var outPath = ""       // set when launched by LaunchServices; stdout is not visible
    var statusOnly = false
}

/// The parsed options live in a global so `fail()` can still write to --out.
var opts = Options()

func emit(_ payload: [String: Any]) {
    guard let data = try? JSONSerialization.data(withJSONObject: payload),
          let line = String(data: data, encoding: .utf8) else { return }
    if !opts.outPath.isEmpty {
        try? (line + "\n").write(toFile: opts.outPath, atomically: true, encoding: .utf8)
    }
    print(line)
}

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(("{\"error\": " + jsonEscape(message) + "}\n").data(using: .utf8)!)
    emit(["error": message])
    exit(2)
}

func jsonEscape(_ s: String) -> String {
    let data = (try? JSONSerialization.data(withJSONObject: [s])) ?? Data("[]".utf8)
    var text = String(data: data, encoding: .utf8) ?? "[]"
    text.removeFirst()                                   // [
    text.removeLast()                                    // ]
    return text
}

func statusName(_ status: SFSpeechRecognizerAuthorizationStatus) -> String {
    switch status {
    case .authorized: return "authorized"
    case .denied: return "denied"
    case .restricted: return "restricted"
    case .notDetermined: return "notDetermined"
    @unknown default: return "unknown"
    }
}

/// Shared state written by framework callbacks and read by the main thread.
/// The callbacks are delivered on arbitrary queues, so every access is locked.
final class Shared<T>: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: T
    init(_ value: T) { stored = value }
    var value: T {
        get { lock.lock(); defer { lock.unlock() }; return stored }
        set { lock.lock(); stored = newValue; lock.unlock() }
    }
}

/// Pump the main run loop until `done` or the deadline. `requestAuthorization` and
/// `recognitionTask` may deliver on the main queue, so blocking the main thread on a
/// semaphore would deadlock (which is exactly how the first version timed out).
@discardableResult
func pumpMainRunLoop(until done: () -> Bool, seconds: Double) -> Bool {
    let deadline = Date().addingTimeInterval(seconds)
    while !done() && Date() < deadline {
        RunLoop.main.run(mode: .default, before: Date().addingTimeInterval(0.05))
    }
    return done()
}

var args = CommandLine.arguments.dropFirst().makeIterator()
while let arg = args.next() {
    switch arg {
    case "--locale": opts.locale = args.next() ?? opts.locale
    case "--on-device": opts.onDevice = true
    case "--timeout": opts.timeout = Double(args.next() ?? "") ?? opts.timeout
    case "--auth-timeout": opts.authTimeout = Double(args.next() ?? "") ?? opts.authTimeout
    case "--out": opts.outPath = args.next() ?? opts.outPath
    case "--status": opts.statusOnly = true
    case "-h", "--help":
        print("usage: apple-stt <wav> [--locale en-IN] [--on-device] [--timeout 20] "
              + "[--auth-timeout 90] [--out PATH] [--status]")
        exit(0)
    default: opts.wav = arg
    }
}

// Diagnostics: prints the persisted TCC answer without prompting.
if opts.statusOnly {
    emit(["authorization": statusName(SFSpeechRecognizer.authorizationStatus())])
    exit(0)
}

if opts.wav.isEmpty { fail("missing <wav> argument") }
if !FileManager.default.fileExists(atPath: opts.wav) { fail("no such file: \(opts.wav)") }

// 1. TCC authorization. Needs NSSpeechRecognitionUsageDescription (embedded plist).
//    Request it, then PUMP the run loop: the completion is not guaranteed to arrive on
//    a background queue, and a blocked main thread would never see it.
let auth = Shared<SFSpeechRecognizerAuthorizationStatus>(.notDetermined)
let authDone = Shared(false)
SFSpeechRecognizer.requestAuthorization { status in
    auth.value = status
    authDone.value = true
}
_ = pumpMainRunLoop(until: { authDone.value }, seconds: opts.authTimeout)

switch auth.value {
case .authorized:
    break
case .notDetermined:
    fail("speech recognition permission was not granted: no TCC answer within "
         + "\(Int(opts.authTimeout))s (prompt missing or dismissed; check System Settings "
         + "> Privacy & Security > Speech Recognition)")
case .denied:
    fail("speech recognition permission denied (System Settings > Privacy & Security > Speech Recognition)")
case .restricted:
    fail("speech recognition is restricted on this system")
@unknown default:
    fail("unknown speech recognition authorization status")
}

// 2. Recognizer for the locale.
guard let recognizer = SFSpeechRecognizer(locale: Locale(identifier: opts.locale)) else {
    fail("no speech recognizer for locale \(opts.locale)")
}
if !recognizer.isAvailable { fail("speech recognizer unavailable right now for \(opts.locale)") }
if opts.onDevice && !recognizer.supportsOnDeviceRecognition {
    fail("on-device recognition not supported for \(opts.locale) on this Mac")
}

// 3. Transcribe the file. Results go to a background OperationQueue, then wait on the
//    main run loop (not a bare semaphore) so a main-queue delivery cannot deadlock.
let request = SFSpeechURLRecognitionRequest(url: URL(fileURLWithPath: opts.wav))
request.shouldReportPartialResults = false
request.requiresOnDeviceRecognition = opts.onDevice
request.addsPunctuation = true
request.taskHint = .dictation

let results = OperationQueue()
results.name = "apple-stt.results"
recognizer.queue = results

let outcome = Shared<[String: String]>([:])   // "text" or "error"
let finished = Shared(false)

let task = recognizer.recognitionTask(with: request) { result, error in
    if let error = error {
        outcome.value = ["error": error.localizedDescription]
        finished.value = true
        return
    }
    if let result = result, result.isFinal {
        outcome.value = ["text": result.bestTranscription.formattedString]
        finished.value = true
    }
}

if !pumpMainRunLoop(until: { finished.value }, seconds: opts.timeout) {
    task.cancel()
    fail("timed out after \(Int(opts.timeout))s")
}
if let error = outcome.value["error"] { fail("recognition failed: \(error)") }
guard let text = outcome.value["text"] else { fail("no final transcription") }

emit(["text": text, "on_device": opts.onDevice, "locale": opts.locale])
