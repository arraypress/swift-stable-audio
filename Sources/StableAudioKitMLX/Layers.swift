//
//  Layers.swift
//  StableAudioKitMLX
//
//  The building blocks Stability's MLX nets use, as the exact MLX ops their
//  `mlx.nn` versions run (Linear is addmm, RMSNorm is fast.rms_norm, the
//  activations are the same shapeless-compiled graphs), so every kernel —
//  and every rounding — matches the Python runner. Weights come from an
//  `NPZArchive`, cast to the precision a net runs at.
//

import Foundation
import MLX
import MLXNN

/// A net's weights by key, read from one archive and cast to one type.
struct WeightTable {
    let file: String
    private var arrays: [String: MLXArray]

    /// Every array in `archive` whose key passes `keep`, cast to `dtype`
    /// (`nil` keeps each stored type). A cast is evaluated tensor by tensor,
    /// so the stored copy never piles up beside the cast one.
    init(_ archive: NPZArchive, dtype: DType?, keep: (String) -> Bool = { _ in true }) throws {
        file = archive.url.lastPathComponent
        var arrays: [String: MLXArray] = [:]
        for name in archive.names where keep(name) {
            var array = try archive.array(name)
            if let dtype, array.dtype != dtype {
                array = array.asType(dtype)
                eval(array)
            }
            arrays[name] = array
        }
        self.arrays = arrays
    }

    subscript(_ key: String) -> MLXArray {
        get throws {
            guard let array = arrays[key] else { throw NPZError("\(file) has no \(key)") }
            return array
        }
    }

    func has(_ key: String) -> Bool { arrays[key] != nil }

    /// `nn.Linear` from `prefix.weight` (and `prefix.bias` when present).
    func linear(_ prefix: String) throws -> Linear {
        Linear(weight: try self["\(prefix).weight"], bias: arrays["\(prefix).bias"])
    }

    /// `DyT` from `prefix.{alpha,gamma,beta}`.
    func dyt(_ prefix: String) throws -> DyT {
        DyT(alpha: try self["\(prefix).alpha"], gamma: try self["\(prefix).gamma"], beta: try self["\(prefix).beta"])
    }

    /// Replaces one array (a load-time reshape or transpose).
    mutating func set(_ key: String, _ array: MLXArray) { arrays[key] = array }

    /// The layer indices present under `prefix` (`prefix.N.…`).
    func count(_ prefix: String) -> Int {
        var n = 0
        while arrays.keys.contains(where: { $0.hasPrefix("\(prefix).\(n).") }) { n += 1 }
        return n
    }
}

/// `mlx.nn.Linear`: `addmm(bias, x, W.T)`, or `x @ W.T` without a bias.
struct Linear {
    let weight: MLXArray
    let bias: MLXArray?

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        if let bias { return addMM(bias, x, weight.T) }
        return matmul(x, weight.T)
    }
}

/// Dynamic tanh: `gamma * tanh(alpha * x) + beta`.
struct DyT {
    let alpha: MLXArray
    let gamma: MLXArray
    let beta: MLXArray

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        gamma * tanh(alpha * x) + beta
    }
}

/// `mlx.nn.RMSNorm`: `mx.fast.rms_norm`.
struct RMSNorm {
    let weight: MLXArray
    let eps: Float

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(x, weight: weight, eps: eps)
    }
}

enum Activation {
    /// `mlx.nn.silu` (a shapeless-compiled `x * sigmoid(x)`; MLXNN's is the same graph).
    static func silu(_ x: MLXArray) -> MLXArray { MLXNN.silu(x) }

    /// `mlx.nn.gelu_approx` as mlx 0.32.5 defines it — clipped, with the
    /// stop-gradient split — compiled shapeless like the Python one, so the
    /// fused kernel is the same.
    static func geluApprox(_ x: MLXArray) -> MLXArray { compiledGeluApprox(x) }

    private static let compiledGeluApprox: @Sendable (MLXArray) -> MLXArray = compile(shapeless: true) { x in
        let t = clip(x, min: -10, max: 10)
        let u = 1 + tanh(Float((2 / Double.pi).squareRoot()) * (t + Float(0.044715) * pow(t, 3)))
        let v = stopGradient(u)
        return Float(0.5) * x * v + Float(0.5) * t * (u - v)
    }
}

// Scalars: Python hands MLX a float scalar as a C float, then casts it to
// the array's type, so every non-integer constant here is written `Float(…)`
// (a Double scalar would be cast to float16 in one rounding, not two). For π
// that also matters: `Float.pi` rounds toward zero, Python's rounds to nearest.
let piFloat = Float(Double.pi)
