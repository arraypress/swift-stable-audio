//
//  GenerationOptions.swift
//  StableAudioKit
//
//  Per-request knobs. Anything left `nil` falls back to the model's own
//  defaults via `resolved(for:)`, so callers usually just set `seconds`.
//

import Foundation

/// Options for a single generation request.
public struct GenerationOptions: Sendable, Equatable {

    /// Desired clip length (seconds). Capped to the model's `maxSeconds`.
    public var seconds: Double

    /// Diffusion steps. `nil` → the model's `defaultSteps`.
    public var steps: Int?

    /// Classifier-free-guidance scale. `nil` → the model's `defaultCFG`.
    /// Any value other than 1 runs a second, unconditional branch each step
    /// (the ``negativePrompt``, or zeros without one).
    public var cfgScale: Double?

    /// Adaptive projected guidance, 0…1, used only when ``cfgScale`` is not 1:
    /// 1 keeps only the part of the guidance orthogonal to the conditional
    /// estimate (prevents over-saturation at high guidance, the models'
    /// default); 0 is plain classifier-free guidance; between blends the two.
    public var apg: Double

    /// Fixed seed for reproducibility, in ``seedRange``. `nil` → a random
    /// one, drawn per generation; the engine reports the seed it used in
    /// ``GeneratedAudio/seed``, so any take can be made again.
    public var seed: Int?

    /// Optional negative prompt (things to steer away from).
    public var negativePrompt: String?

    /// Produce a seamless loop (crossfades the tail into the head). Best for
    /// steady content — rain, wind, fire, drones, pads.
    public var loop: Bool

    /// Tempo for a *musical* loop. When set together with `loop`, the clip is
    /// cropped to an exact whole number of bars at this BPM so the loop point
    /// lands on a downbeat, and only a short de-click crossfade is applied (a
    /// long blend would smear the beat). `nil` → texture loop (long crossfade).
    public var loopBPM: Double?

    /// Audio to start from: 44.1 kHz, mono or stereo. With it alone the
    /// request is audio-to-audio (a variation whose closeness is set by
    /// ``initNoiseLevel``); with ``inpaintRange`` too it is inpainting. It is
    /// cut or zero-padded to the generated length.
    public var initAudio: GeneratedAudio?

    /// The schedule's starting noise level, σmax, at least 0.01. 1 is plain
    /// text-to-audio, and with ``initAudio`` a full regeneration; 0.4–0.8
    /// keeps more of the init audio. Honoured in every mode, as Stability's
    /// runner does: below 1 without init audio is a creative effect.
    public var initNoiseLevel: Double

    /// Seconds of ``initAudio`` to regenerate; the rest is kept exactly.
    /// Needs ``initAudio``.
    public var inpaintRange: Range<Double>?

    public init(
        seconds: Double = 10,
        steps: Int? = nil,
        cfgScale: Double? = nil,
        apg: Double = 1,
        seed: Int? = nil,
        negativePrompt: String? = nil,
        loop: Bool = false,
        loopBPM: Double? = nil,
        initAudio: GeneratedAudio? = nil,
        initNoiseLevel: Double = 1,
        inpaintRange: Range<Double>? = nil
    ) {
        self.seconds = seconds
        self.steps = steps
        self.cfgScale = cfgScale
        self.apg = apg
        self.seed = seed
        self.negativePrompt = negativePrompt
        self.loop = loop
        self.loopBPM = loopBPM
        self.initAudio = initAudio
        self.initNoiseLevel = initNoiseLevel
        self.inpaintRange = inpaintRange
    }

    /// What the request does with its inputs.
    public enum Mode: String, Sendable {
        case textToAudio, audioToAudio, inpainting
    }

    /// Text-to-audio, audio-to-audio (``initAudio``) or inpainting
    /// (``initAudio`` and ``inpaintRange``).
    public var mode: Mode {
        guard initAudio != nil else { return .textToAudio }
        return inpaintRange == nil ? .audioToAudio : .inpainting
    }

    /// The seeds an engine draws from when none is given: what fits in an
    /// unsigned 32-bit integer, so a seed survives JSON and any caller's
    /// integer type.
    public static let seedRange: ClosedRange<Int> = 0...Int(UInt32.max)

    /// The seed to generate with: ``seed`` when one was given, otherwise a
    /// fresh draw from ``seedRange``.
    public func resolvedSeed() -> Int {
        var generator = SystemRandomNumberGenerator()
        return resolvedSeed(using: &generator)
    }

    /// ``resolvedSeed()`` drawing from `generator` — for tests.
    public func resolvedSeed<G: RandomNumberGenerator>(using generator: inout G) -> Int {
        seed ?? Int.random(in: Self.seedRange, using: &generator)
    }

    /// Resolve the effective parameters against a model's defaults and limits.
    public func resolved(for model: StableAudioModel)
        -> (steps: Int, cfgScale: Double, seconds: Double)
    {
        (
            steps: steps ?? model.defaultSteps,
            cfgScale: cfgScale ?? model.defaultCFG,
            seconds: min(max(seconds, 0), model.maxSeconds)
        )
    }
}
