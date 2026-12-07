//
//  T5GemmaEncoder.swift
//  StableAudioKitMLX
//
//  The prompt encoder: google/t5gemma-b-b-ul2's encoder, fp16, from
//  `t5gemma_f16.npz` (weights, `META` config and the SentencePiece model).
//  A transcription of Stability's `models/defs/t5gemma_mlx.py`:
//  12 Gemma-2 layers, RMSNorm(1 + w) in fp32, RoPE (half-half), attention
//  logits soft-capped at 50, GeGLU feed-forward.
//

import Foundation
import MLX

/// T5Gemma's encoder and tokenizer.
public final class T5GemmaEncoder: @unchecked Sendable {

    /// The prompt length the conditioner always uses: shorter prompts are
    /// padded with id 0, longer ones cut.
    public static let maxLength = 256

    public let tokenizer: SentencePieceTokenizer

    private struct Config: Decodable {
        let hidden_size: Int
        let num_hidden_layers: Int
        let num_attention_heads: Int
        let head_dim: Int
        let rms_norm_eps: Double
        let attn_logit_softcapping: Double?
        let query_pre_attn_scalar: Double
        let rope_theta: Double
        let pad_token_id: Int
    }

    private struct Layer {
        let q, k, v, o: Linear
        let gate, up, down: Linear
        let preAttention, postAttention, preFeedForward, postFeedForward: MLXArray
    }

    private let config: Config
    private let embedding: MLXArray
    private let layers: [Layer]
    private let finalNorm: MLXArray
    private let ropeInverseFrequencies: MLXArray?

    /// Loads `t5gemma_f16.npz`: weights at their stored fp16.
    public init(contentsOf url: URL) throws {
        let archive = try NPZArchive(contentsOf: url)
        guard archive.contains("META"), archive.contains("TOKENIZER_MODEL") else {
            throw NPZError("\(url.lastPathComponent) is not a t5gemma_f16.npz (no META / TOKENIZER_MODEL)")
        }
        config = try JSONDecoder().decode(Config.self, from: try archive.bytes("META"))
        tokenizer = try SentencePieceTokenizer(modelProto: try archive.bytes("TOKENIZER_MODEL"))
        let w = try WeightTable(archive, dtype: nil) { $0 != "META" && $0 != "TOKENIZER_MODEL" }
        embedding = try w["embed_tokens.weight"]
        finalNorm = try w["norm.weight"]
        ropeInverseFrequencies = w.has("rope_inv_freq") ? try w["rope_inv_freq"].asType(.float32) : nil
        layers = try (0..<config.num_hidden_layers).map { i in
            let p = "layers.\(i)"
            return Layer(
                q: try w.linear("\(p).self_attn.q_proj"), k: try w.linear("\(p).self_attn.k_proj"),
                v: try w.linear("\(p).self_attn.v_proj"), o: try w.linear("\(p).self_attn.o_proj"),
                gate: try w.linear("\(p).mlp.gate_proj"), up: try w.linear("\(p).mlp.up_proj"),
                down: try w.linear("\(p).mlp.down_proj"),
                preAttention: try w["\(p).pre_self_attn_layernorm.weight"],
                postAttention: try w["\(p).post_self_attn_layernorm.weight"],
                preFeedForward: try w["\(p).pre_feedforward_layernorm.weight"],
                postFeedForward: try w["\(p).post_feedforward_layernorm.weight"])
        }
        eval(layers.flatMap { [$0.q.weight, $0.k.weight, $0.v.weight, $0.o.weight] }, embedding)
    }

    /// The ids and mask the encoder runs on: `maxLength` of each, pad id
    /// (0) and mask 0 past the prompt, which is cut at `maxLength`.
    public func tokenize(_ prompt: String, maxLength: Int = T5GemmaEncoder.maxLength) -> (ids: [Int32], mask: [Int32]) {
        let tokens = tokenizer.encode(prompt).prefix(maxLength).map { Int32($0) }
        let padding = maxLength - tokens.count
        return (tokens + [Int32](repeating: Int32(config.pad_token_id), count: padding),
                [Int32](repeating: 1, count: tokens.count) + [Int32](repeating: 0, count: padding))
    }

    /// `T5Gemma.encode([prompt])`: the last hidden state `(1, maxLength,
    /// 768)` fp16 and the mask `(1, maxLength)` int32.
    public func encode(_ prompt: String, maxLength: Int = T5GemmaEncoder.maxLength) -> (embeddings: MLXArray, mask: MLXArray) {
        let (ids, mask) = tokenize(prompt, maxLength: maxLength)
        let idArray = MLXArray(ids, [1, maxLength])
        let maskArray = MLXArray(mask, [1, maxLength])
        // An all-pad prompt would softmax over nothing: let the forward pass
        // see position 0, and return the true (empty) mask.
        if !mask.contains(1) {
            var visible = mask
            visible[0] = 1
            return (forward(idArray, mask: MLXArray(visible, [1, maxLength])), maskArray)
        }
        return (forward(idArray, mask: maskArray), maskArray)
    }

    // MARK: - Forward

    private func forward(_ ids: MLXArray, mask: MLXArray) -> MLXArray {
        var x = embedding[ids].asType(.float16)
        x = x * MLXArray(Float((Double(config.hidden_size)).squareRoot()), dtype: x.dtype)

        let (cos, sin) = rope(length: x.dim(1))
        let keep = mask.asType(.float32)
        let additive = ((Float(1) - keep) * Float(-1e9))[0..., .newAxis, .newAxis, 0...].asType(x.dtype)

        for layer in layers {
            x = block(layer, x, cos: cos, sin: sin, mask: additive)
        }
        return rmsNorm(x, finalNorm)
    }

    private func block(_ l: Layer, _ x: MLXArray, cos: MLXArray, sin: MLXArray, mask: MLXArray) -> MLXArray {
        var h = rmsNorm(x, l.preAttention)
        h = attention(l, h, cos: cos, sin: sin, mask: mask)
        h = rmsNorm(h, l.postAttention)
        let x = x + h
        h = rmsNorm(x, l.preFeedForward)
        h = l.down(Activation.geluApprox(l.gate(h)) * l.up(h))
        h = rmsNorm(h, l.postFeedForward)
        return x + h
    }

    private func attention(_ l: Layer, _ x: MLXArray, cos: MLXArray, sin: MLXArray, mask: MLXArray) -> MLXArray {
        let (B, S) = (x.dim(0), x.dim(1))
        let H = config.num_attention_heads, D = config.head_dim
        var q = l.q(x).reshaped(B, S, H, D).transposed(0, 2, 1, 3)
        var k = l.k(x).reshaped(B, S, H, D).transposed(0, 2, 1, 3)
        let v = l.v(x).reshaped(B, S, H, D).transposed(0, 2, 1, 3)
        let c = cos[.newAxis, .newAxis, 0..., 0...], s = sin[.newAxis, .newAxis, 0..., 0...]
        q = (q * c.asType(q.dtype)) + (rotateHalf(q) * s.asType(q.dtype))
        k = (k * c.asType(k.dtype)) + (rotateHalf(k) * s.asType(k.dtype))
        var qk = matmul(q, k.transposed(0, 1, 3, 2)) * Float(pow(config.query_pre_attn_scalar, -0.5))
        if let cap = config.attn_logit_softcapping {
            qk = tanh(qk / Float(cap)) * Float(cap)
        }
        qk = qk + mask
        let p = softmax(qk.asType(.float32), axis: -1).asType(v.dtype)
        let out = matmul(p, v).transposed(0, 2, 1, 3).reshaped(B, S, H * D)
        return l.o(out)
    }

    /// Gemma RMSNorm: normalise in fp32, scale by `1 + weight`, cast back.
    private func rmsNorm(_ x: MLXArray, _ weight: MLXArray) -> MLXArray {
        let x32 = x.asType(.float32)
        let variance = (x32 * x32).mean(axis: -1, keepDims: true)
        let n = x32 * rsqrt(variance + Float(config.rms_norm_eps))
        return (n * (Float(1) + weight.asType(.float32))).asType(x.dtype)
    }

    private func rope(length: Int) -> (MLXArray, MLXArray) {
        let D = config.head_dim
        let inverse = ropeInverseFrequencies
            ?? Float(1) / pow(MLXArray(Float(config.rope_theta)),
                              MLXArray(stride(from: 0, to: D, by: 2).map(Float.init)) / Float(D))
        let positions = MLXArray(0 ..< length).asType(.float32)
        let freqs = outer(positions, inverse)
        let emb = concatenated([freqs, freqs], axis: -1)
        return (MLX.cos(emb), MLX.sin(emb))
    }

    private func rotateHalf(_ x: MLXArray) -> MLXArray {
        let half = x.dim(-1) / 2
        return concatenated([-x[.ellipsis, half...], x[.ellipsis, ..<half]], axis: -1)
    }
}
