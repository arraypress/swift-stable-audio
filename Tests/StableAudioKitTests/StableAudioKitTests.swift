//
//  StableAudioKitTests.swift
//  StableAudioKit
//

import Testing
import Foundation
@testable import StableAudioKit

// MARK: - Model registry

@Test func registryIsTheSA3Family() {
    #expect(StableAudioModel.all.count == 3)
    let ids = Set(StableAudioModel.all.map(\.id))
    #expect(ids == ["sa3-small-sfx", "sa3-small-music", "sa3-medium"])
    // legacy Open-series exist but are not in the on-device set
    #expect(!StableAudioModel.all.contains(.legacyOpenSmall))
}

@Test func sa3SmallSFXMetadata() {
    let m = StableAudioModel.sa3SmallSFX
    #expect(m.repoID == "stabilityai/stable-audio-3-small-sfx")
    #expect(m.kind == .soundEffects)
    #expect(m.maxSeconds == 120)
    #expect(m.sampler == .pingpong)
    #expect(m.defaultSteps == 8)
    #expect(m.defaultCFG == 1.0)
    #expect(m.runsOnMobile)
}

@Test func legacyOpen1_0IsHeavyMacTier() {
    let m = StableAudioModel.legacyOpen1_0
    #expect(!m.runsOnMobile)
    #expect(m.sampler == .dpmppSDE)
    #expect(m.defaultSteps == 100)
    #expect(m.defaultCFG == 7.0)
}

@Test func recommendedSFXIsSA3() {
    #expect(StableAudioModel.recommendedSFX(onMobile: true) == .sa3SmallSFX)
    #expect(StableAudioModel.recommendedSFX(onMobile: false) == .sa3SmallSFX)
}

// MARK: - GenerationOptions

@Test func optionsFallBackToModelDefaults() {
    let r = GenerationOptions(seconds: 5).resolved(for: .sa3SmallSFX)
    #expect(r.steps == 8)
    #expect(r.cfgScale == 1.0)
    #expect(r.seconds == 5)
}

@Test func optionsCapSecondsToModelMax() {
    let r = GenerationOptions(seconds: 999).resolved(for: .legacyOpenSmall)
    #expect(r.seconds == 12)          // legacyOpenSmall maxSeconds
}

@Test func optionsOverrideDefaults() {
    let r = GenerationOptions(seconds: 3, steps: 25, cfgScale: 4).resolved(for: .sa3SmallSFX)
    #expect(r.steps == 25)
    #expect(r.cfgScale == 4)
}

// MARK: - GeneratedAudio WAV round-trip

@Test func wavRoundTripPreservesShapeAndSamples() throws {
    // 0.02s stereo ramp
    let sr = 44_100, ch = 2
    var samples = [Float]()
    for i in 0..<(sr / 50) {
        let v = Float(i) / Float(sr / 50) * 2 - 1     // -1 … 1
        samples.append(v); samples.append(-v)
    }
    let audio = GeneratedAudio(samples: samples, sampleRate: sr, channelCount: ch)

    for (encoding, tolerance) in [(WAVEncoding.pcm16, Float(1e-4)), (.pcm24, 1e-6), (.float32, 0)] {
        let decoded = try GeneratedAudio(wav: audio.wavData(encoding))
        #expect(decoded.sampleRate == sr)
        #expect(decoded.channelCount == ch)
        #expect(decoded.frameCount == audio.frameCount)
        #expect(zip(samples, decoded.samples).allSatisfy { abs($0 - $1) <= tolerance }, "\(encoding)")
    }
}

/// Float keeps what is past full scale; the integer encodings clip it.
@Test func floatWAVKeepsOvers() throws {
    let audio = GeneratedAudio(samples: [1.25, -1.5, 0.5, 0], sampleRate: 44_100, channelCount: 2)
    #expect(try GeneratedAudio(wav: audio.wavData()).samples == [1.25, -1.5, 0.5, 0])
    #expect(try GeneratedAudio(wav: audio.wavData(.pcm24)).samples.map { ($0 * 1000).rounded() } == [1000, -1000, 500, 0])
    let header = audio.wavData()
    #expect(header[20] == 3 && header[34] == 32, "IEEE float, 32 bits")
    #expect(WAVEncoding(bits: 24) == .pcm24 && WAVEncoding(bits: 8) == nil)
}

@Test func generatedAudioDurationIsCorrect() {
    let audio = GeneratedAudio(samples: [Float](repeating: 0, count: 44_100 * 2), sampleRate: 44_100, channelCount: 2)
    #expect(audio.frameCount == 44_100)
    #expect(abs(audio.duration - 1.0) < 1e-6)
}

@Test func decodingGarbageThrows() {
    #expect(throws: AudioGenError.self) {
        _ = try GeneratedAudio(wav: Data([0, 1, 2, 3]))
    }
}

// MARK: - RemoteEngine request shaping (offline)

@Test func remoteRequestBodyHasPromptAndDuration() {
    let engine = RemoteEngine(.elevenLabsSoundEffects(apiKey: "k"))
    let body = engine.requestBody(prompt: "rain", options: GenerationOptions(seconds: 8))
    #expect(body["text"] as? String == "rain")
    #expect(body["duration_seconds"] as? Double == 8)
}

@Test func remoteRequestHasHeadersAndPOST() throws {
    let engine = RemoteEngine(.elevenLabsSoundEffects(apiKey: "secret"))
    let req = try engine.makeRequest(prompt: "thunder", options: GenerationOptions(seconds: 5))
    #expect(req.httpMethod == "POST")
    #expect(req.url?.absoluteString == "https://api.elevenlabs.io/v1/sound-generation")
    #expect(req.value(forHTTPHeaderField: "xi-api-key") == "secret")
    #expect(req.value(forHTTPHeaderField: "Content-Type") == "application/json")
    #expect(req.httpBody != nil)
}

@Test func remoteRejectsEmptyPrompt() {
    let engine = RemoteEngine(.elevenLabsSoundEffects(apiKey: "k"))
    #expect(throws: AudioGenError.self) {
        _ = try engine.makeRequest(prompt: "   ", options: GenerationOptions())
    }
}

@Test func remoteEngineIsAlwaysReady() {
    #expect(RemoteEngine(.elevenLabsSoundEffects(apiKey: "k")).isReady)
}

// MARK: - Seeds

/// A fixed-sequence generator, so a "random" draw is checkable.
private struct CountingGenerator: RandomNumberGenerator {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

@Test func aGivenSeedIsTheSeedUsed() {
    var generator = CountingGenerator(state: 1)
    #expect(GenerationOptions(seed: 99).resolvedSeed(using: &generator) == 99)
    #expect(GenerationOptions(seed: 0).resolvedSeed() == 0)
}

@Test func noSeedDrawsARandomOneInRange() {
    // The bug this guards: no seed used to mean seed 0, so every run without
    // one made the same sound.
    var generator = CountingGenerator(state: 7)
    let draws = (0..<50).map { _ in GenerationOptions().resolvedSeed(using: &generator) }
    #expect(draws.allSatisfy { GenerationOptions.seedRange.contains($0) })
    #expect(Set(draws).count == 50)
    #expect(!draws.contains(0))
    let system = Set((0..<20).map { _ in GenerationOptions().resolvedSeed() })
    #expect(system.count > 1)
    #expect(GenerationOptions.seedRange == 0...4_294_967_295)
}

@Test func theSeedSurvivesPostProcessing() {
    let audio = GeneratedAudio(samples: [Float](repeating: 0.5, count: 44_100 * 2), sampleRate: 44_100,
                               channelCount: 2, seed: 1234)
    #expect(audio.faded().seed == 1234)
    #expect(audio.seamlessLoop().seed == 1234)
    #expect(audio.trimmingEnd(ms: 10).seed == 1234)
    #expect(GeneratedAudio(samples: [0, 0], sampleRate: 44_100, channelCount: 2).seed == nil)
}

// MARK: - Modes

@Test func modeFollowsInitAudioAndRange() {
    let clip = GeneratedAudio(samples: [0, 0], sampleRate: 44_100, channelCount: 2)
    #expect(GenerationOptions().mode == .textToAudio)
    #expect(GenerationOptions(initAudio: clip).mode == .audioToAudio)
    #expect(GenerationOptions(initAudio: clip, inpaintRange: 1 ..< 2).mode == .inpainting)
    let defaults = GenerationOptions()
    #expect(defaults.apg == 1 && defaults.initNoiseLevel == 1 && defaults.inpaintRange == nil)
}

@Test func mlxFilesPerModel() {
    let medium = StableAudioModel.sa3Medium.mlxFiles
    #expect(medium?.repository == "stabilityai/stable-audio-3-optimized")
    #expect(medium?.folder == "MLX")
    #expect(medium?.required == ["t5gemma_f16.npz", "dit_medium_f16.npz", "same_l_decoder_f32.npz"])
    #expect(medium?.all.last == "same_l_encoder_f32.npz")
    #expect(StableAudioModel.sa3SmallSFX.mlxFiles?.dit == "dit_sm-sfx_f16.npz")
    #expect(StableAudioModel.sa3SmallSFX.mlxFiles?.decoder == "same_s_decoder_f32.npz")
    #expect(StableAudioModel.sa3SmallMusic.mlxFiles?.encoder == "same_s_encoder_f32.npz")
    #expect(StableAudioModel.legacyOpenSmall.mlxFiles == nil)
}
