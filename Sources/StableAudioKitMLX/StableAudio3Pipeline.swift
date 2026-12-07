//
//  StableAudio3Pipeline.swift
//  StableAudioKitMLX
//
//  One generation, stage for stage as Stability's `scripts/sa3_mlx.py`
//  runs it:
//
//      prompt ─▶ T5Gemma ─▶ conditioning (padded prompt ‖ duration, duration)
//             ─▶ [SAME encoder: init audio → latents]
//             ─▶ DiT × steps (ping-pong; CFG + APG when cfg ≠ 1)
//             ─▶ SAME decoder ─▶ unpatch ─▶ stereo, cut to the seconds asked
//
//  The latent length is ceil(seconds · 44100 / 4096) and the duration
//  conditioner is told `seconds`. Noise is MLX's own: the start latent from
//  key(seed), the step noise from key(seed + 1), split per step — the same
//  stream Python MLX draws, so a seed makes the same audio in both.
//
//  By default each net is loaded when its stage starts and released when it
//  ends (Stability's `--free-models`), which is what keeps medium under
//  5 GB; `keepLoaded` holds them for a batch instead.
//

import Foundation
import MLX
import StableAudioKit

/// Stable Audio 3 on MLX: Stability's published weights and inference.
public final class StableAudio3Pipeline: @unchecked Sendable {

    public static let sampleRate = 44_100
    /// Audio samples per latent frame (patch 256 × codec stride 16).
    public static let samplesPerLatent = 4_096
    public static let latentChannels = 256
    /// Below this σmax the model is undefined and emits NaN.
    public static let minimumNoiseLevel = 0.01

    /// The transformer's compute precision. Stability ships it fp16 and runs
    /// it fp16 by default (50–57 dB from fp32); fp32 casts the fp16 weights
    /// up. The codec always runs fp32 and T5Gemma fp16, as theirs do.
    public enum Precision: String, Sendable, CaseIterable {
        case float16, float32
        var dtype: DType { self == .float16 ? .float16 : .float32 }
    }

    /// One generation's inputs.
    public struct Request: Sendable {
        public var prompt: String
        /// The unconditional branch when `cfgScale` is not 1; `nil` or
        /// empty guides against zeros, as Stability's runner does.
        public var negativePrompt: String?
        public var seconds: Double
        public var steps: Int
        public var cfgScale: Double
        public var apg: Double
        public var seed: UInt64
        public var initAudio: GeneratedAudio?
        public var initNoiseLevel: Double
        public var inpaintRange: Range<Double>?
        /// Replaces the seeded start noise: `256 × T` float32 values, row-major
        /// — for parity checks.
        public var initialNoise: [Float]?

        public init(prompt: String, negativePrompt: String? = nil, seconds: Double, steps: Int = 8,
                    cfgScale: Double = 1, apg: Double = 1, seed: UInt64, initAudio: GeneratedAudio? = nil,
                    initNoiseLevel: Double = 1, inpaintRange: Range<Double>? = nil) {
            self.prompt = prompt
            self.negativePrompt = negativePrompt
            self.seconds = seconds
            self.steps = steps
            self.cfgScale = cfgScale
            self.apg = apg
            self.seed = seed
            self.initAudio = initAudio
            self.initNoiseLevel = initNoiseLevel
            self.inpaintRange = inpaintRange
        }
    }

    /// Sees each stage's result as it is made: `tokens`, `t5`, `cross_attn`,
    /// `global_cond`, `null_cross_attn`, `init_latents`, `noise`, `step_N`
    /// (1-based), `latents`, `patches`, `audio`; and `timing:<stage>` with a
    /// scalar of milliseconds.
    public typealias Observer = (String, MLXArray) -> Void

    public let files: StableAudioModel.MLXFiles
    public let folder: URL
    public let precision: Precision
    public let keepLoaded: Bool

    private var textEncoder: T5GemmaEncoder?
    private var transformer: DiffusionTransformer?
    private var decoder: SAMEDecoder?
    private var encoder: SAMEEncoder?
    private var conditioner: Conditioner?
    private let lock = NSLock()

    /// - Parameters:
    ///   - model: Which Stable Audio 3 model; its ``StableAudioModel/mlxFiles`` name the files.
    ///   - folder: The folder holding them (Stability's `MLX/` folder, or a copy).
    ///   - precision: The transformer's precision.
    ///   - keepLoaded: Hold every net between generations instead of loading
    ///     each per stage. Faster for a batch; holds all of them in memory.
    public init(model: StableAudioModel, folder: URL, precision: Precision = .float16, keepLoaded: Bool = false) throws {
        guard let files = model.mlxFiles else {
            throw AudioGenError.unavailable("\(model.id) has no MLX weights")
        }
        let missing = files.required.filter { !FileManager.default.fileExists(atPath: folder.appendingPathComponent($0).path) }
        guard missing.isEmpty else {
            throw AudioGenError.unavailable("\(folder.path) is missing \(missing.joined(separator: ", "))")
        }
        self.files = files
        self.folder = folder
        self.precision = precision
        self.keepLoaded = keepLoaded
    }

    /// The latent frames a clip of `seconds` is generated in.
    public static func latentFrames(seconds: Double) -> Int {
        max(1, Int((seconds * Double(sampleRate) / Double(samplesPerLatent)).rounded(.up)))
    }

    /// The token ids and mask the text encoder sees for `prompt` (loads it).
    public func tokenize(_ prompt: String) throws -> (ids: [Int32], mask: [Int32]) {
        lock.lock(); defer { lock.unlock() }
        let encoder = try loadTextEncoder()
        defer { if !keepLoaded { textEncoder = nil; Memory.clearCache() } }
        return encoder.tokenize(prompt)
    }

    /// Generates planar stereo: `(2, round(seconds · 44100))` float32, in [-1, 1] mostly
    /// but not clipped.
    public func render(_ request: Request, observer: Observer? = nil) throws -> MLXArray {
        lock.lock(); defer { lock.unlock() }
        let observe = observer ?? { _, _ in }
        var clock = Date()
        func lap(_ stage: String) {
            observe("timing:\(stage)", MLXArray(Float(-clock.timeIntervalSinceNow * 1000)))
            clock = Date()
        }

        // Validate before anything loads.
        guard request.steps >= 1 else { throw AudioGenError.invalidInput("steps must be at least 1") }
        guard request.seconds > 0 else { throw AudioGenError.invalidInput("seconds must be positive") }
        let sigmaMax = request.initNoiseLevel
        guard sigmaMax >= Self.minimumNoiseLevel else {
            throw AudioGenError.invalidInput("init noise level \(sigmaMax) is below \(Self.minimumNoiseLevel); "
                                             + "the model emits NaN near t = 0")
        }
        let frames = Self.latentFrames(seconds: request.seconds)
        var inpaint: Range<Int>?
        if let range = request.inpaintRange {
            guard request.initAudio != nil else { throw AudioGenError.invalidInput("inpainting needs init audio") }
            guard range.lowerBound >= 0, range.lowerBound < range.upperBound, range.upperBound <= request.seconds else {
                throw AudioGenError.invalidInput("inpaint range \(range.lowerBound)–\(range.upperBound) s is not "
                                                 + "inside 0–\(request.seconds) s")
            }
            let perLatent = Double(Self.sampleRate) / Double(Self.samplesPerLatent)
            let start = max(0, Int((range.lowerBound * perLatent).rounded(.toNearestOrEven)))
            let end = min(frames, Int((range.upperBound * perLatent).rounded(.toNearestOrEven)))
            inpaint = start ..< max(start, end)
        }
        let dtype = precision.dtype

        // Each stage loads its net, and unless `keepLoaded` the net is let go
        // once the stage has returned — so only one is resident at a time,
        // as in Stability's runner.
        defer { release { $0.textEncoder = nil; $0.conditioner = nil; $0.encoder = nil; $0.transformer = nil; $0.decoder = nil } }
        let conditioning = try condition(request, dtype: dtype, observe: observe, lap: lap)
        release { $0.textEncoder = nil; $0.conditioner = nil }
        var initLatents: MLXArray?
        if let audio = request.initAudio {
            initLatents = try encode(audio, frames: frames, dtype: dtype, observe: observe)
            release { $0.encoder = nil }
            lap("encode")
        }
        let latents = try sample(request, conditioning: conditioning, initLatents: initLatents, inpaint: inpaint,
                                 frames: frames, dtype: dtype, observe: observe, lap: lap)
        release { $0.transformer = nil }
        lap("release_dit")
        let patches = try decodePatches(latents, observe: observe, lap: lap)
        release { $0.decoder = nil }
        return unpatch(patches, seconds: request.seconds, observe: observe, lap: lap)
    }

    // MARK: - Stages

    private struct Conditioning {
        let crossAttention: MLXArray
        let global: MLXArray
        let nullCrossAttention: MLXArray?
    }

    /// 1–2: T5Gemma, then the padded prompt ‖ duration and the duration.
    private func condition(_ request: Request, dtype: DType, observe: Observer,
                           lap: (String) -> Void) throws -> Conditioning {
        let t5 = try loadTextEncoder()
        let tokens = t5.tokenize(request.prompt)
        observe("tokens", MLXArray(tokens.ids + tokens.mask, [2, T5GemmaEncoder.maxLength]))
        var (embeddings, mask) = t5.encode(request.prompt)
        eval(embeddings, mask)
        observe("t5", embeddings)
        lap("t5gemma")

        // The conditioner's weights live in the DiT file under `cond.`.
        let conditioner = try loadConditioner()
        embeddings = embeddings.asType(dtype)
        let padded = conditioner.padPrompt(embeddings, mask: mask)
        let secondsEmbedding = conditioner.seconds(request.seconds).asType(dtype)
        let crossAttention = concatenated([padded, secondsEmbedding], axis: 1)
        let global = secondsEmbedding[0..., 0, 0...]
        var nullCrossAttention: MLXArray?
        if request.cfgScale != 1 {
            if let negative = request.negativePrompt, !negative.isEmpty {
                let (negEmbeddings, negMask) = t5.encode(negative)
                eval(negEmbeddings, negMask)
                let negPadded = conditioner.padPrompt(negEmbeddings.asType(dtype), mask: negMask)
                nullCrossAttention = concatenated([negPadded, secondsEmbedding], axis: 1)
            } else {
                nullCrossAttention = MLX.zeros(like: crossAttention)
            }
            eval(nullCrossAttention!)
        }
        eval(crossAttention, global)
        observe("cross_attn", crossAttention)
        observe("global_cond", global)
        if let nullCrossAttention { observe("null_cross_attn", nullCrossAttention) }
        lap("conditioning")
        return Conditioning(crossAttention: crossAttention, global: global, nullCrossAttention: nullCrossAttention)
    }

    /// 3a: init audio → latents, on a grid the encoder accepts, cut to `frames`.
    private func encode(_ audio: GeneratedAudio, frames: Int, dtype: DType, observe: Observer) throws -> MLXArray {
        let encoder = try loadEncoder()
        let modulo = encoder.kind.encoderPadModulo
        var encodeFrames = frames
        if (frames * 16) % modulo != 0 {
            encodeFrames = Int((Double(frames * 16) / Double(modulo)).rounded(.up)) * modulo / 16
        }
        let patches = try Self.patches(audio, samples: encodeFrames * Self.samplesPerLatent)
        let latents = encoder(patches)[.ellipsis, ..<frames]
        eval(latents)
        observe("init_latents", latents)
        return latents.asType(dtype)
    }

    /// 3b: the transformer under the ping-pong sampler.
    private func sample(_ request: Request, conditioning c: Conditioning, initLatents: MLXArray?, inpaint: Range<Int>?,
                        frames: Int, dtype: DType, observe: @escaping Observer,
                        lap: (String) -> Void) throws -> MLXArray {
        let dit = try loadTransformer()
        lap("dit_load")
        let sigmaMax = request.initNoiseLevel
        let sigmas = PingPongSampler.schedule(steps: request.steps, sigmaMax: sigmaMax)
        observe("sigmas", sigmas)
        let pureNoise = request.initialNoise.map { MLXArray($0, [1, Self.latentChannels, frames]).asType(dtype) }
            ?? MLXRandom.normal([1, Self.latentChannels, frames], dtype: dtype, key: MLXRandom.key(request.seed))
        let noise: MLXArray
        if let initLatents, inpaint == nil {
            // Audio-to-audio: the init latent mixed with noise at σmax.
            noise = initLatents * Float(1 - sigmaMax) + pureNoise * Float(sigmaMax)
        } else {
            noise = pureNoise
        }
        eval(noise)
        observe("noise", pureNoise)

        // Inpainting: the keep-mask and the masked latent condition every
        // layer, and the kept frames are pasted back at the end.
        var localCondition: MLXArray?
        var pasteBack: (latents: MLXArray, mask: MLXArray)?
        if let inpaint, let initLatents {
            var keep = [Float](repeating: 1, count: frames)
            for i in inpaint { keep[i] = 0 }
            let keepMask = MLXArray(keep, [1, 1, frames])
            let masked = initLatents.asType(.float32) * keepMask
            localCondition = concatenated([keepMask, masked], axis: 1).transposed(0, 2, 1).asType(dtype)
            pasteBack = (initLatents, keepMask)
        }

        let cfg = request.cfgScale, apg = request.apg
        let velocity: (MLXArray, MLXArray) -> MLXArray = { x, t in
            guard let null = c.nullCrossAttention else {
                return dit(x, t: t, crossCondition: c.crossAttention, globalCondition: c.global,
                           localCondition: localCondition)
            }
            // Conditional and unconditional in one batch of two.
            let v = dit(concatenated([x, x], axis: 0), t: concatenated([t, t], axis: 0),
                        crossCondition: concatenated([c.crossAttention, null], axis: 0),
                        globalCondition: concatenated([c.global, c.global], axis: 0),
                        localCondition: localCondition.map { concatenated([$0, $0], axis: 0) })
            let halves = split(v, parts: 2, axis: 0)
            return PingPongSampler.guided(x: x, t: t, conditional: halves[0], unconditional: halves[1],
                                          scale: cfg, apg: apg)
        }
        let latents = try PingPongSampler.sample(
            noise, sigmas: sigmas, seed: request.seed &+ 1, pasteBack: pasteBack, velocity: velocity,
            afterStep: { i, x in observe("step_\(i + 1)", x) })
        observe("latents", latents)
        lap("sample")
        return latents
    }

    /// 4: the decoder, fp32.
    private func decodePatches(_ latents: MLXArray, observe: Observer, lap: (String) -> Void) throws -> MLXArray {
        let decoder = try loadDecoder()
        lap("decoder_load")
        let patches = decoder.decode(latents.asType(.float32))
        eval(patches)
        observe("patches", patches)
        lap("decode")
        return patches
    }

    /// 5: patches → stereo, cut to `seconds`.
    private func unpatch(_ patches: MLXArray, seconds: Double, observe: Observer, lap: (String) -> Void) -> MLXArray {
        var audio = Self.unpatch(patches)[0]
        let requested = Int((seconds * Double(Self.sampleRate)).rounded(.toNearestOrEven))
        if audio.dim(-1) > requested { audio = audio[0..., ..<requested] }
        eval(audio)
        observe("audio", audio)
        lap("unpatch")
        return audio
    }

    /// Drops what `body` clears unless nets are kept, and returns MLX's
    /// freed buffers to the system (Stability's `_free_to_pool`).
    private func release(_ body: (StableAudio3Pipeline) -> Void) {
        guard !keepLoaded else { return }
        body(self)
        Memory.clearCache()
    }

    // MARK: - Patching

    /// `patch_audio`: stereo cut or zero-padded to `samples`, as `(1, 512, samples / 256)`.
    static func patches(_ audio: GeneratedAudio, samples: Int) throws -> MLXArray {
        guard audio.sampleRate == sampleRate else {
            throw AudioGenError.invalidInput("init audio is \(audio.sampleRate) Hz; resample it to \(sampleRate) Hz")
        }
        guard audio.channelCount == 1 || audio.channelCount == 2 else {
            throw AudioGenError.invalidInput("init audio has \(audio.channelCount) channels; give mono or stereo")
        }
        var planar = [Float](repeating: 0, count: 2 * samples)
        let frames = min(audio.frameCount, samples)
        for f in 0..<frames {
            let left = audio.samples[f * audio.channelCount]
            planar[f] = left
            planar[samples + f] = audio.channelCount == 2 ? audio.samples[f * 2 + 1] : left
        }
        let x = MLXArray(planar, [1, 2, samples / 256, 256])
        return x.transposed(0, 1, 3, 2).reshaped(1, 512, samples / 256)
    }

    /// `patched_decode`: `(B, 512, L)` → `(B, 2, L · 256)`.
    static func unpatch(_ patches: MLXArray) -> MLXArray {
        let (B, L) = (patches.dim(0), patches.dim(2))
        return patches.reshaped(B, 2, 256, L).transposed(0, 1, 3, 2).reshaped(B, 2, L * 256)
    }

    // MARK: - Loading

    private func url(_ name: String) -> URL { folder.appendingPathComponent(name) }

    private func loadTextEncoder() throws -> T5GemmaEncoder {
        if let textEncoder { return textEncoder }
        let loaded = try T5GemmaEncoder(contentsOf: url(files.textEncoder))
        textEncoder = loaded
        return loaded
    }

    private func loadConditioner() throws -> Conditioner {
        if let conditioner { return conditioner }
        let loaded = try Conditioner(contentsOf: url(files.dit))
        conditioner = loaded
        return loaded
    }

    private func loadTransformer() throws -> DiffusionTransformer {
        if let transformer { return transformer }
        let loaded = try DiffusionTransformer(contentsOf: url(files.dit), dtype: precision.dtype)
        transformer = loaded
        return loaded
    }

    private func loadDecoder() throws -> SAMEDecoder {
        if let decoder { return decoder }
        let loaded = try SAMEDecoder(contentsOf: url(files.decoder))
        decoder = loaded
        return loaded
    }

    private func loadEncoder() throws -> SAMEEncoder {
        if let encoder { return encoder }
        let path = url(files.encoder)
        guard FileManager.default.fileExists(atPath: path.path) else {
            throw AudioGenError.unavailable("audio input needs \(files.encoder) in \(folder.path)")
        }
        let kind: SAMEKind = files.encoder.contains("same_s") ? .small : .large
        let loaded = try SAMEEncoder(contentsOf: path, kind: kind)
        encoder = loaded
        return loaded
    }
}
