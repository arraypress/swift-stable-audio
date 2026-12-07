//
//  MLXEngine.swift
//  StableAudioKitMLX
//
//  Stable Audio 3 on MLX behind `AudioGenEngine`: a `StableAudio3Pipeline`
//  for the model, plus what every engine shares — the clip plan (length,
//  bar-snapped loops, de-click fades) and a random seed reported back when
//  none was asked for.
//

import Foundation
import MLX
import StableAudioKit

/// On-device Stable Audio 3 through MLX, on Stability's own `.npz` weights.
///
/// ```swift
/// let engine = try MLXEngine(model: .sa3Medium, folder: mlxFolder)
/// let audio = try await engine.generate(prompt: "loud rain on a tin roof",
///                                       options: GenerationOptions(seconds: 10, seed: 3))
/// try audio.wavData().write(to: url)   // 32-bit float; .pcm24 or .pcm16 to ask
/// ```
public final class MLXEngine: AudioGenEngine, @unchecked Sendable {

    public let model: StableAudioModel
    public let pipeline: StableAudio3Pipeline

    /// What the last clip was generated as: the length the model was told,
    /// and whether the first try came back broken and was made again.
    public private(set) var lastRun: (toldSeconds: Double, retried: Bool)?

    /// - Parameters:
    ///   - model: `.sa3Medium`, `.sa3SmallSFX` or `.sa3SmallMusic`.
    ///   - folder: The folder holding the model's ``StableAudioModel/MLXFiles``
    ///     (`MLX/` of `stabilityai/stable-audio-3-optimized`). The encoder is
    ///     needed only for audio input.
    ///   - precision: The transformer's precision (fp16, as Stability's default).
    ///   - keepLoaded: Hold every net between clips (faster batches, more memory).
    public init(model: StableAudioModel, folder: URL, precision: StableAudio3Pipeline.Precision = .float16,
                keepLoaded: Bool = false) throws {
        self.model = model
        pipeline = try StableAudio3Pipeline(model: model, folder: folder, precision: precision, keepLoaded: keepLoaded)
    }

    public var isReady: Bool { true }

    /// The longest clip the engine makes with this model.
    public var maxSeconds: Double { model.maxSeconds }

    public func generate(prompt: String, options: GenerationOptions) async throws -> GeneratedAudio {
        let plan = ClipPlan(options: options, maxSeconds: maxSeconds, sampleRate: StableAudio3Pipeline.sampleRate)
        // No seed asked for is a random one, reported back on the audio.
        let seed = options.resolvedSeed()
        guard seed >= 0 else { throw AudioGenError.invalidInput("seed \(seed) is negative") }
        var told = Self.toldSeconds(plan.generationSeconds, model: model)
        var request = StableAudio3Pipeline.Request(
            prompt: prompt, negativePrompt: options.negativePrompt, seconds: told,
            steps: options.steps ?? model.defaultSteps, cfgScale: options.cfgScale ?? model.defaultCFG,
            apg: options.apg, seed: UInt64(seed), initAudio: options.initAudio,
            initNoiseLevel: options.initNoiseLevel, inpaintRange: options.inpaintRange)
        var planar = try pipeline.render(request).asArray(Float.self)
        // A broken take is mostly full-scale noise. One more try, told a
        // second longer, which has always come back clean.
        var retried = false
        if Self.isBroken(planar), told + 1 <= max(model.maxSeconds, told) {
            told += 1
            request.seconds = told
            planar = try pipeline.render(request).asArray(Float.self)
            retried = true
        }
        lastRun = (told, retried)
        guard !planar.contains(where: { !$0.isFinite }) else {
            throw AudioGenError.decodingFailed("the model produced non-finite samples")
        }
        let frames = planar.count / 2
        var interleaved = [Float](repeating: 0, count: planar.count)
        for f in 0..<frames {
            interleaved[2 * f] = planar[f]
            interleaved[2 * f + 1] = planar[frames + f]
        }
        return plan.finish(GeneratedAudio(samples: interleaved, sampleRate: StableAudio3Pipeline.sampleRate,
                                          channelCount: 2, seed: seed))
    }

    // MARK: - The length the model is told

    /// The length the model is told for a clip of `seconds`; what is
    /// generated beyond the clip is cut off.
    ///
    /// The small models come back as full-scale noise for some lengths,
    /// whatever the prompt or seed: 0.2–1.3 s, 1.6–1.8, 2.2, 2.8, 3.8, 4.6–4.8
    /// and 7.2 among those scanned (Stability's runner does the same). Whole
    /// seconds from 8 up all came back clean, so they are told a whole number
    /// of seconds, at least 8. Medium was clean at every length scanned.
    public static func toldSeconds(_ seconds: Double, model: StableAudioModel) -> Double {
        guard model != .sa3Medium else { return seconds }
        return max(minimumSmallSeconds, (seconds - 1e-9).rounded(.up))
    }

    /// The shortest length the small models are told.
    public static let minimumSmallSeconds: Double = 8

    /// Whether a take is the broken kind: over 2% of its samples at or past
    /// full scale (a broken one is 50–85%, a clean one under 0.2%).
    public static func isBroken(_ samples: [Float]) -> Bool {
        guard !samples.isEmpty else { return false }
        let loud = samples.reduce(0) { $0 + (abs($1) >= 0.999 ? 1 : 0) }
        return Double(loud) / Double(samples.count) > 0.02
    }
}
