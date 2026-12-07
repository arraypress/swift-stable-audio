//
//  MLXTests.swift
//  StableAudioKit
//
//  The MLX engine's pieces. Tests that need Stability's weights look in
//  `$SA3_MLX_FOLDER` if set, else the Hugging Face cache, and are skipped without
//  them; the end-to-end one also needs MLX's Metal library beside the test
//  binary (plain `swift build` / `swift test` put it there; Xcode's test
//  runner may not).
//

import Testing
import Foundation
import MLX
import StableAudioKit
@testable import StableAudioKitMLX

/// `MLX/` of `stabilityai/stable-audio-3-optimized`, if it is on this Mac.
private let weightsFolder: URL? = {
    let fm = FileManager.default
    let snapshots = fm.homeDirectoryForCurrentUser
        .appendingPathComponent(".cache/huggingface/hub/models--stabilityai--stable-audio-3-optimized/snapshots")
    let revisions = (try? fm.contentsOfDirectory(atPath: snapshots.path)) ?? []
    // An explicit folder is the only place looked (so an empty one skips).
    let candidates = ProcessInfo.processInfo.environment["SA3_MLX_FOLDER"].map { [URL(fileURLWithPath: $0)] }
        ?? revisions.sorted().map { snapshots.appendingPathComponent($0).appendingPathComponent("MLX") }
    return candidates.first { fm.fileExists(atPath: $0.appendingPathComponent("t5gemma_f16.npz").path) }
}()

private func hasWeights(for model: StableAudioModel) -> Bool {
    guard let folder = weightsFolder, let files = model.mlxFiles else { return false }
    return files.required.allSatisfy { FileManager.default.fileExists(atPath: folder.appendingPathComponent($0).path) }
}

/// MLX's kernels, as SwiftPM stages them: `mlx-swift_Cmlx.bundle` in the
/// products folder the test bundle sits in.
private let hasMetalLibrary: Bool = {
    var dir = Bundle(for: Marker.self).bundleURL
    for _ in 0..<4 {
        dir = dir.deletingLastPathComponent()
        let lib = dir.appendingPathComponent("mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib")
        if FileManager.default.fileExists(atPath: lib.path) { return true }
    }
    return false
}()
private final class Marker {}

// MARK: - .npz

/// `np.savez(w=arange(6, float16).reshape(2, 3), ids=[7, -1, 42] int32)`.
private let fixture = Data(base64Encoded: "UEsDBC0AAAAAAAAAIQDOPGOv//////////8FABQAdy5ucHkBABAAjAAAAAAAAACMAAAAAAAAAJNOVU1QWQEAdgB7J2Rlc2NyJzogJzxmMicsICdmb3J0cmFuX29yZGVyJzogRmFsc2UsICdzaGFwZSc6ICgyLCAzKSwgfSAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKAAAAPABAAEIARABFUEsDBC0AAAAAAAAAIQBUotTu//////////8HABQAaWRzLm5weQEAEACMAAAAAAAAAIwAAAAAAAAAk05VTVBZAQB2AHsnZGVzY3InOiAnPGk0JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDMsKSwgfSAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAoHAAAA/////yoAAABQSwECLQMtAAAAAAAAACEAzjxjr4wAAACMAAAABQAAAAAAAAAAAAAAgAEAAAAAdy5ucHlQSwECLQMtAAAAAAAAACEAVKLU7owAAACMAAAABwAAAAAAAAAAAAAAgAHDAAAAaWRzLm5weVBLBQYAAAAAAgACAGgAAACIAQAAAAA=")!

@Test func npzReadsStoredMembers() throws {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("sa-\(UUID().uuidString).npz")
    try fixture.write(to: url)
    defer { try? FileManager.default.removeItem(at: url) }
    let archive = try NPZArchive(contentsOf: url)
    #expect(Set(archive.names) == ["w", "ids"])
    #expect(try archive.entry("w").shape == [2, 3])
    #expect(try archive.entry("w").descr == "<f2")
    #expect(try archive.entry("ids").descr == "<i4")
    let ids = try archive.bytes("ids").withUnsafeBytes { Array($0.bindMemory(to: Int32.self)) }
    #expect(ids == [7, -1, 42])
    let w = try archive.bytes("w").withUnsafeBytes { $0.bindMemory(to: Float16.self).map(Float.init) }
    #expect(w == [0, 1, 2, 3, 4, 5])
    #expect(!archive.contains("missing"))
    #expect(throws: NPZError.self) { _ = try archive.entry("missing") }
}

@Test func npzRefusesNotAZip() throws {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("sa-\(UUID().uuidString).npz")
    try Data("not a zip at all, just some text".utf8).write(to: url)
    defer { try? FileManager.default.removeItem(at: url) }
    #expect(throws: NPZError.self) { _ = try NPZArchive(contentsOf: url) }
}

// MARK: - Tokenizer

/// Ids from Stability's runner (`sentencepiece` 0.2, `tok.Encode(p)`).
@Test(.enabled(if: weightsFolder != nil, "no Stable Audio 3 MLX weights"))
func tokenizerMatchesSentencePiece() throws {
    let archive = try NPZArchive(contentsOf: weightsFolder!.appendingPathComponent("t5gemma_f16.npz"))
    let tokenizer = try SentencePieceTokenizer(modelProto: archive.bytes("TOKENIZER_MODEL"))
    #expect(tokenizer.vocabularySize == 256_000)
    let cases: [(String, [Int])] = [
        ("rain on a tin roof", [6942, 611, 476, 10689, 11306]),
        ("124 BPM techno loop, punchy kick!",
         [235274, 235284, 235310, 125940, 99388, 10273, 235269, 25787, 235267, 12656, 235341]),
        ("", []),
        ("   ", [140]),
        ("  leading and trailing  spaces   inside    ", [139, 26650, 578, 60732, 139, 46633, 140, 36355, 141]),
        ("日本の祭り太鼓 🥁🔥 with émigré naïve façade",
         [47172, 126224, 235996, 238283, 235248, 245017, 237638, 675, 1428, 8016, 3814, 155245, 84523]),
        ("line one\nline two\n\n\ttabbed\r\nwindows", [703, 974, 108, 703, 1378, 109, 226, 1189, 2907, 235316, 108, 29409]),
        ("\u{1D11E} \u{13000} \u{A66E} \u{07} \u{A0}nbsp \u{200B}zero-width \u{FEFF}bom",
         [457, 374, 349, 375, 235248, 457, 364, 345, 345, 235248, 255218, 235248, 249340, 84306, 11450, 24624,
          14033, 235290, 2791, 45835, 30306]),
    ]
    for (prompt, ids) in cases { #expect(tokenizer.encode(prompt) == ids, "\(prompt.debugDescription)") }
}

// MARK: - Pipeline

@Test func latentFramesFollowStability() {
    #expect(StableAudio3Pipeline.latentFrames(seconds: 10) == 108)     // ceil(441000 / 4096)
    #expect(StableAudio3Pipeline.latentFrames(seconds: 0.01) == 1)
    #expect(StableAudio3Pipeline.latentFrames(seconds: 120) == 1292)
}

@Test func missingFilesAreRefused() throws {
    let empty = FileManager.default.temporaryDirectory.appendingPathComponent("sa-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: empty, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: empty) }
    #expect(throws: (any Error).self) { _ = try MLXEngine(model: .sa3SmallSFX, folder: empty) }
}

@Test(.enabled(if: hasWeights(for: .sa3SmallSFX) && hasMetalLibrary, "needs sm-sfx MLX weights and MLX's metallib"))
func smallSFXMakesASeededClip() async throws {
    let engine = try MLXEngine(model: .sa3SmallSFX, folder: weightsFolder!)
    let options = GenerationOptions(seconds: 2, steps: 4, seed: 3)
    let a = try await engine.generate(prompt: "glass bottle shattering", options: options)
    #expect(a.seed == 3)
    #expect(a.channelCount == 2 && a.sampleRate == 44_100)
    #expect(a.frameCount == 88_200)
    #expect(a.samples.contains { abs($0) > 0.01 })
    let b = try await engine.generate(prompt: "glass bottle shattering", options: options)
    #expect(a.samples == b.samples)
    #expect(try await engine.generate(prompt: "x", options: GenerationOptions(seconds: 1, steps: 1)).seed != nil)
}

/// Lengths the small models break at (1.3 s and 3.8 s, whatever the prompt
/// or seed) come back clean: the model is told 8 s and the clip is cut.
@Test(.enabled(if: hasWeights(for: .sa3SmallSFX) && hasMetalLibrary, "needs sm-sfx MLX weights and MLX's metallib"))
func smallSFXShortLengthsComeBackClean() async throws {
    let engine = try MLXEngine(model: .sa3SmallSFX, folder: weightsFolder!)
    for seconds in [1.3, 3.8] {
        let audio = try await engine.generate(prompt: "door slam", options: GenerationOptions(seconds: seconds, seed: 1))
        #expect(audio.frameCount == Int((seconds * 44_100).rounded()))
        #expect(!MLXEngine.isBroken(audio.samples))
        #expect(engine.lastRun?.toldSeconds == 8)
    }
}

@Test func toldSecondsRule() {
    #expect(MLXEngine.toldSeconds(1.3, model: .sa3SmallSFX) == 8)
    #expect(MLXEngine.toldSeconds(8, model: .sa3SmallMusic) == 8)
    #expect(MLXEngine.toldSeconds(9.2, model: .sa3SmallSFX) == 10)
    #expect(MLXEngine.toldSeconds(1.3, model: .sa3Medium) == 1.3)
    #expect(MLXEngine.isBroken([Float](repeating: 1, count: 10) + [Float](repeating: 0, count: 90)))
    #expect(!MLXEngine.isBroken([Float](repeating: 1, count: 1) + [Float](repeating: 0.5, count: 99)))
}
