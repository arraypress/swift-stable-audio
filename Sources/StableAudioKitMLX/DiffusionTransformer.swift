//
//  DiffusionTransformer.swift
//  StableAudioKitMLX
//
//  The diffusion transformer, from Stability's `dit_*_f16.npz`. One type
//  for both of their nets, told apart by the weights:
//
//    small (sm-sfx, sm-music) — `dit_mlx.py`: 1024 wide, 20 layers, 16
//      heads, standard self- and cross-attention, FF 4096.
//    medium — `dit_mlx_medium.py`: 1536 wide, 24 layers, 24 heads,
//      differential attention (to_qkv ×5, to_q ×2, to_kv ×3), FF 6144.
//
//  Both: 64 memory tokens, qk RMSNorm, RoPE on 32 of 64 head dims, adaLN
//  scale/shift/gate from the timestep + duration, per-layer local
//  conditioning (the inpainting mask and masked latent). The `cond.` arrays
//  baked into the same file are the conditioner (see `Conditioner`).
//

import Foundation
import MLX

/// Stable Audio 3's diffusion transformer.
final class DiffusionTransformer {

    static let memoryTokens = 64
    static let headDim = 64
    static let ropeDims = 32
    static let localConditionDim = 257

    private struct Attention {
        let qkv: Linear?            // self: q k v (q_diff k_diff)
        let q: Linear?              // cross: q (q_diff)
        let kv: Linear?             // cross: k (k_diff) v
        let out: Linear
        let qNorm, kNorm: RMSNorm
    }

    private struct Block {
        let preNorm, crossNorm, ffNorm: RMSNorm
        let selfAttention, crossAttention: Attention
        let ffIn, ffOut: Linear
        let scaleShiftGate: MLXArray
        let local0, local2: Linear
    }

    let width: Int
    let heads: Int
    let differential: Bool
    let dtype: DType

    private let preprocess, postprocess: MLXArray
    private let condEmbed0, condEmbed2, globalEmbed0, globalEmbed2, timeEmbed0, timeEmbed2: Linear
    private let projectIn, projectOut, globalCond0, globalCond2: Linear
    private let memory: MLXArray
    private let blocks: [Block]
    private let timestepFrequencies: MLXArray

    /// Loads a `dit_*_f16.npz`, every weight cast to `dtype` as
    /// Stability's loader does (fp16 is the stored and default precision).
    init(contentsOf url: URL, dtype: DType) throws {
        let archive = try NPZArchive(contentsOf: url)
        let w = try WeightTable(archive, dtype: dtype) {
            !$0.hasPrefix("cond.") && $0 != "transformer.rotary_pos_emb.inv_freq"
        }
        self.dtype = dtype
        let condEmbed0 = try w.linear("to_cond_embed.0")
        width = condEmbed0.weight.dim(0)
        heads = width / Self.headDim
        let depth = w.count("transformer.layers")
        guard depth > 0 else { throw NPZError("\(url.lastPathComponent) has no transformer layers") }
        let qkvRows = try w["transformer.layers.0.self_attn.to_qkv.weight"].dim(0)
        differential = qkvRows == 5 * width
        guard differential || qkvRows == 3 * width else {
            throw NPZError("\(url.lastPathComponent): to_qkv has \(qkvRows) rows for width \(width)")
        }

        self.condEmbed0 = condEmbed0
        condEmbed2 = try w.linear("to_cond_embed.2")
        globalEmbed0 = try w.linear("to_global_embed.0")
        globalEmbed2 = try w.linear("to_global_embed.2")
        timeEmbed0 = try w.linear("to_timestep_embed.0")
        timeEmbed2 = try w.linear("to_timestep_embed.2")
        preprocess = try w["preprocess_conv.weight"]
        postprocess = try w["postprocess_conv.weight"]
        projectIn = try w.linear("transformer.project_in")
        projectOut = try w.linear("transformer.project_out")
        globalCond0 = try w.linear("transformer.global_cond_embedder.0")
        globalCond2 = try w.linear("transformer.global_cond_embedder.2")
        memory = try w["transformer.memory_tokens"]

        func norm(_ key: String, _ eps: Float) throws -> RMSNorm { RMSNorm(weight: try w["\(key).weight"], eps: eps) }
        blocks = try (0..<depth).map { i in
            let p = "transformer.layers.\(i)"
            return Block(
                preNorm: try norm("\(p).pre_norm", 1e-5),
                crossNorm: try norm("\(p).cross_attend_norm", 1e-5),
                ffNorm: try norm("\(p).ff_norm", 1e-5),
                selfAttention: Attention(qkv: try w.linear("\(p).self_attn.to_qkv"), q: nil, kv: nil,
                                         out: try w.linear("\(p).self_attn.to_out"),
                                         qNorm: try norm("\(p).self_attn.q_norm", 1e-6),
                                         kNorm: try norm("\(p).self_attn.k_norm", 1e-6)),
                crossAttention: Attention(qkv: nil, q: try w.linear("\(p).cross_attn.to_q"),
                                          kv: try w.linear("\(p).cross_attn.to_kv"),
                                          out: try w.linear("\(p).cross_attn.to_out"),
                                          qNorm: try norm("\(p).cross_attn.q_norm", 1e-6),
                                          kNorm: try norm("\(p).cross_attn.k_norm", 1e-6)),
                ffIn: try w.linear("\(p).ff.ff.0.proj"), ffOut: try w.linear("\(p).ff.ff.2"),
                scaleShiftGate: try w["\(p).to_scale_shift_gate"],
                local0: try w.linear("\(p).to_local_embed.seq.0"),
                local2: try w.linear("\(p).to_local_embed.seq.2"))
        }

        // ExpoFourierFeatures(256, 0.5, 10000): a float32 buffer, not a weight.
        let ramp = linspace(Float(0), Float(1), count: 128)
        let logMin = Foundation.log(0.5), logMax = Foundation.log(10000.0)
        let frequencies = exp(ramp * Float(logMax - logMin) + Float(logMin))
        timestepFrequencies = frequencies * 2 * piFloat
        eval(timestepFrequencies)
    }

    /// The velocity: `x (B, 256, T)`, `t (B)`, `crossCondition (B, 257, 768)`,
    /// `globalCondition (B, 768)`, `localCondition (B, T, 257)` or `nil`.
    func callAsFunction(_ x: MLXArray, t: MLXArray, crossCondition: MLXArray, globalCondition: MLXArray,
                        localCondition: MLXArray?) -> MLXArray {
        let B = x.dim(0)

        let context = condEmbed2(Activation.silu(condEmbed0(crossCondition)))
        let globalPre = globalEmbed2(Activation.silu(globalEmbed0(globalCondition)))
        var tf = t[0..., .newAxis] * timestepFrequencies
        tf = concatenated([MLX.cos(tf), MLX.sin(tf)], axis: -1)
        let tEmbed = timeEmbed2(Activation.silu(timeEmbed0(tf)))
        let globalEmbed = globalPre + tEmbed

        let xLC = x.transposed(0, 2, 1)
        let xPP = conv1d(xLC, preprocess) + xLC

        let local = localCondition ?? MLXArray.zeros([B, x.dim(-1), Self.localConditionDim], type: Float.self)
        let h = transformer(xPP, context: context, globalEmbed: globalEmbed, local: local)

        let out = conv1d(h, postprocess) + h
        return out.transposed(0, 2, 1)
    }

    private func transformer(_ input: MLXArray, context: MLXArray, globalEmbed: MLXArray, local: MLXArray) -> MLXArray {
        let B = input.dim(0)
        var x = projectIn(input)
        let mem = broadcast(memory[.newAxis], to: [B, Self.memoryTokens, width])
        x = concatenated([mem, x], axis: 1)
        let g = globalCond2(Activation.silu(globalCond0(globalEmbed)))
        for block in blocks {
            let localEmbedding = block.local2(Activation.silu(block.local0(local)))
            let pad = MLXArray.zeros([B, Self.memoryTokens, width], dtype: localEmbedding.dtype)
            let padded = concatenated([pad, localEmbedding], axis: 1)
            x = layer(block, x, context: context, global: g, local: padded)
        }
        x = x[0..., Self.memoryTokens..., 0...]
        return projectOut(x)
    }

    private func layer(_ b: Block, _ x: MLXArray, context: MLXArray, global: MLXArray, local: MLXArray) -> MLXArray {
        let ss = (b.scaleShiftGate + global)[0..., .newAxis, 0...]
        let parts = split(ss, parts: 6, axis: -1)
        let (scaleSelf, shiftSelf, gateSelf, scaleFF, shiftFF, gateFF) = (parts[0], parts[1], parts[2], parts[3], parts[4], parts[5])

        var residual = x
        var h = b.preNorm(x)
        h = h * (1 + scaleSelf) + shiftSelf
        h = selfAttention(b.selfAttention, h)
        h = h * sigmoid(1 - gateSelf)
        var x = h + residual

        x = x + crossAttention(b.crossAttention, b.crossNorm(x), context: context)
        x = x + local

        residual = x
        h = b.ffNorm(x)
        h = h * (1 + scaleFF) + shiftFF
        h = feedForward(b, h)
        h = h * sigmoid(1 - gateFF)
        return h + residual
    }

    private func feedForward(_ b: Block, _ x: MLXArray) -> MLXArray {
        let projected = split(b.ffIn(x), parts: 2, axis: -1)
        return b.ffOut(projected[0] * Activation.silu(projected[1]))
    }

    private func heads(_ t: MLXArray, _ B: Int, _ T: Int) -> MLXArray {
        t.reshaped(B, T, heads, Self.headDim).transposed(0, 2, 1, 3)
    }

    private func rope(_ t: MLXArray) -> MLXArray {
        MLXFast.RoPE(t, dimensions: Self.ropeDims, traditional: false, base: 10000, scale: 1, offset: 0)
    }

    private var scale: Float { Float(pow(Double(Self.headDim), -0.5)) }

    private func selfAttention(_ a: Attention, _ x: MLXArray) -> MLXArray {
        let (B, T) = (x.dim(0), x.dim(1))
        let qkv = a.qkv!(x)
        let out: MLXArray
        if differential {
            let p = split(qkv, parts: 5, axis: -1)
            var q = heads(p[0], B, T), k = heads(p[1], B, T)
            let v = heads(p[2], B, T)
            var qd = heads(p[3], B, T), kd = heads(p[4], B, T)
            q = a.qNorm(q); k = a.kNorm(k); qd = a.qNorm(qd); kd = a.kNorm(kd)
            q = rope(q); k = rope(k); qd = rope(qd); kd = rope(kd)
            let main = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: nil)
            let diff = MLXFast.scaledDotProductAttention(queries: qd, keys: kd, values: v, scale: scale, mask: nil)
            out = main - diff
        } else {
            let p = split(qkv, parts: 3, axis: -1)
            var q = heads(p[0], B, T), k = heads(p[1], B, T)
            let v = heads(p[2], B, T)
            q = a.qNorm(q); k = a.kNorm(k)
            q = rope(q); k = rope(k)
            out = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: nil)
        }
        return a.out(out.transposed(0, 2, 1, 3).reshaped(B, T, width))
    }

    private func crossAttention(_ a: Attention, _ x: MLXArray, context: MLXArray) -> MLXArray {
        let (B, Tx, Tc) = (x.dim(0), x.dim(1), context.dim(1))
        let out: MLXArray
        if differential {
            let qs = split(a.q!(x), parts: 2, axis: -1)
            let kvs = split(a.kv!(context), parts: 3, axis: -1)
            var q = heads(qs[0], B, Tx), qd = heads(qs[1], B, Tx)
            var k = heads(kvs[0], B, Tc), kd = heads(kvs[1], B, Tc)
            let v = heads(kvs[2], B, Tc)
            q = a.qNorm(q); k = a.kNorm(k); qd = a.qNorm(qd); kd = a.kNorm(kd)
            let main = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: nil)
            let diff = MLXFast.scaledDotProductAttention(queries: qd, keys: kd, values: v, scale: scale, mask: nil)
            out = main - diff
        } else {
            let q0 = a.q!(x)
            let kvs = split(a.kv!(context), parts: 2, axis: -1)
            var q = heads(q0, B, Tx), k = heads(kvs[0], B, Tc)
            let v = heads(kvs[1], B, Tc)
            q = a.qNorm(q); k = a.kNorm(k)
            out = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: nil)
        }
        return a.out(out.transposed(0, 2, 1, 3).reshaped(B, Tx, width))
    }
}
