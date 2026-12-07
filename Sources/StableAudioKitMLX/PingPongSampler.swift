//
//  PingPongSampler.swift
//  StableAudioKitMLX
//
//  The rectified-flow ping-pong sampler and its log-SNR schedule, from
//  Stability's `sa3_pipeline.py`, in the same MLX ops so the schedule and
//  every step round exactly as theirs do.
//

import Foundation
import MLX

enum PingPongSampler {

    /// `build_pingpong_schedule(steps, sigma_max, use_logsnr_shift=True)`:
    /// `steps + 1` float32 values from `sigmaMax` to 0.
    static func schedule(steps: Int, sigmaMax: Double) -> MLXArray {
        var t = linspace(sigmaMax, 0.0, count: steps + 1, dtype: .float32)
        t = logSNRShift(t)
        return concatenated([MLXArray([Float(sigmaMax)]), t[1...]], axis: 0)
    }

    /// `logsnr_shift` with anchor −6.2 and end 2.0: endpoints kept.
    static func logSNRShift(_ t: MLXArray, anchor: Double = -6.2, end: Double = 2.0) -> MLXArray {
        let t32 = t.asType(.float32)
        let logSNR = Float(end) - t32 * Float(end - anchor)
        var out = sigmoid(-logSNR)
        out = MLX.where(t32 .<= 0, MLX.zeros(like: out), out)
        out = MLX.where(t32 .>= 1, MLX.ones(like: out), out)
        return out
    }

    /// `sample_flow_pingpong`: per step, `denoised = x − t·v`, then re-noise
    /// to the next t with fresh noise (seeded by `seed`), the last step left
    /// clean. `afterStep(i, x)` sees each step's latent once evaluated.
    static func sample(_ x: MLXArray, sigmas: MLXArray, seed: UInt64,
                       pasteBack: (latents: MLXArray, mask: MLXArray)?,
                       velocity: (MLXArray, MLXArray) -> MLXArray,
                       afterStep: ((Int, MLXArray) throws -> Void)? = nil) throws -> MLXArray {
        var key = MLXRandom.key(seed)
        var x = x
        let steps = sigmas.dim(0) - 1
        for i in 0..<steps {
            try Task.checkCancellation()
            let now = sigmas[i], next = sigmas[i + 1]
            let tTensor = now * MLXArray.ones([x.dim(0)], dtype: x.dtype)
            let v = velocity(x, tTensor)
            let denoised = x - now.asType(x.dtype) * v
            if i < steps - 1, next.item(Float.self) > 0 {
                let (newKey, sub) = MLXRandom.split(key: key)
                key = newKey
                let noise = MLXRandom.normal(x.shape, dtype: x.dtype, key: sub)
                x = (1 - next).asType(x.dtype) * denoised + next.asType(x.dtype) * noise
            } else {
                x = denoised
            }
            eval(x)
            try afterStep?(i, x)
        }
        if let (latents, mask) = pasteBack {
            let m = mask.asType(x.dtype)
            x = latents.asType(x.dtype) * m + x * (1 - m)
            eval(x)
        }
        return x
    }

    /// The batched CFG + APG velocity of Stability's runner: cond and
    /// uncond in one batch-2 pass, combined in denoised space in float32.
    static func guided(x: MLXArray, t: MLXArray, conditional: MLXArray, unconditional: MLXArray,
                       scale: Double, apg: Double) -> MLXArray {
        let sigma = t.reshaped(-1, 1, 1).asType(.float32)
        let x32 = x.asType(.float32)
        let cond = x32 - conditional.asType(.float32) * sigma
        let uncond = x32 - unconditional.asType(.float32) * sigma
        let diff = cond - uncond
        let guidance: MLXArray
        if apg <= 0 {
            guidance = diff
        } else {
            let norm = sqrt((cond * cond).sum(axes: [-2, -1], keepDims: true))
            let unit = cond / maximum(norm, Float(1e-8))
            let parallel = (diff * unit).sum(axes: [-2, -1], keepDims: true) * unit
            let orthogonal = diff - parallel
            guidance = apg >= 1 ? orthogonal : Float(apg) * orthogonal + Float(1 - apg) * diff
        }
        let guided = cond + Float(scale - 1) * guidance
        return ((x32 - guided) / sigma).asType(x.dtype)
    }
}
