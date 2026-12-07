//
//  Conditioner.swift
//  StableAudioKitMLX
//
//  What the transformer is conditioned on, from Stability's
//  `sa3_pipeline.py`: the prompt embeddings with padded positions replaced
//  by a learned padding embedding, and the clip's duration as an
//  exponential-Fourier feature through one linear layer. The weights are
//  the `cond.` arrays inside each `dit_*_f16.npz`, kept float32.
//

import Foundation
import MLX

/// The prompt-padding and duration conditioner.
struct Conditioner {

    /// The duration range the embedder was trained on (seconds).
    static let minSeconds: Float = 0, maxSeconds: Float = 384

    let paddingEmbedding: MLXArray     // (768,)
    private let weight: MLXArray       // (768, 256)
    private let bias: MLXArray         // (768,)

    init(contentsOf url: URL) throws {
        let archive = try NPZArchive(contentsOf: url)
        paddingEmbedding = try archive.array("cond.padding_embedding").asType(.float32)
        weight = try archive.array("cond.seconds_total_weight").asType(.float32)
        bias = try archive.array("cond.seconds_total_bias").asType(.float32)
    }

    /// `SecondsTotalEmbedder(seconds)`: `(1, 1, 768)` float32.
    func seconds(_ seconds: Double) -> MLXArray {
        var s = MLXArray([Float(seconds)])
        s = clip(s, min: Self.minSeconds, max: Self.maxSeconds)
        let normalized = (s - Self.minSeconds) / (Self.maxSeconds - Self.minSeconds)
        let features = Self.expoFourierFeatures(normalized, dim: 256)
        let out = matmul(features, weight.T) + bias
        return out[0..., .newAxis, 0...]
    }

    /// `apply_prompt_padding`: positions the mask marks as padding take the
    /// learned padding embedding.
    func padPrompt(_ embeddings: MLXArray, mask: MLXArray) -> MLXArray {
        let m = mask.asType(embeddings.dtype)[.ellipsis, .newAxis]
        let pe = paddingEmbedding.asType(embeddings.dtype).reshaped(1, 1, -1)
        return embeddings * m + pe * (1 - m)
    }

    /// `expo_fourier_features` for the duration: `(B,)` → `(B, dim)`, float32.
    static func expoFourierFeatures(_ t: MLXArray, dim: Int, minFrequency: Double = 0.5,
                                    maxFrequency: Double = 10000) -> MLXArray {
        let t = t.asType(.float32).reshaped(-1, 1)
        let half = dim / 2
        let ramp = MLXArray(0 ..< half).asType(.float32) / max(half - 1, 1)
        let span = Foundation.log(maxFrequency) - Foundation.log(minFrequency)
        let frequencies = exp(ramp * Float(span) + Float(Foundation.log(minFrequency)))
        let args = t * frequencies * 2 * piFloat
        return concatenated([MLX.cos(args), MLX.sin(args)], axis: -1)
    }
}
