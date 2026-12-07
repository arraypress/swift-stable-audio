//
//  SAMECodec.swift
//  StableAudioKitMLX
//
//  The SAME audio codec: latents (256 × T) ↔ patches (512 × 16T) ↔ stereo
//  (2 × 4096T). Transcribed from Stability's `same_{s,l}_{decoder,encoder}.py`,
//  fp32 as their runner always loads them (SAME-S cancels catastrophically
//  in fp16).
//
//    SAME-S (small models): 6 blocks, 768 wide, differential attention in
//      34-token chunks, the second half shifted by 17 (chunk midpoint shift),
//      a k=3 conv mapping. Windows must be an even number of latents.
//    SAME-L (medium): 12 blocks, 1536 wide, differential sliding-window
//      attention (17 queries see 51 keys), sin(πx) gates in blocks 5…11.
//

import Foundation
import MLX

/// Which SAME codec a file holds.
enum SAMEKind {
    case small, large

    static let stride = 16
    static let subChunk = 17               // one latent + 16 new tokens
    static let headDim = 64
    static let ropeDims = 32

    /// `decode_chunked`'s (chunk, overlap) in Stability's runner.
    var decodeChunking: (chunk: Int, overlap: Int) { self == .small ? (8, 2) : (128, 8) }

    /// The encoder's required patch-count modulo.
    var encoderPadModulo: Int { self == .small ? 32 : 16 }
}

/// A SAME transformer block: DyT norms, differential attention, GLU FF.
private struct SAMEBlock {
    let preNorm, ffNorm, qNorm, kNorm: DyT
    let qkv, out, glu, ffOut: Linear
    let sinGate: Bool
}

/// The shared transformer body of the four SAME nets.
private struct SAMEBody {
    let kind: SAMEKind
    let width: Int
    let blocks: [SAMEBlock]

    init(_ w: WeightTable, kind: SAMEKind, sinFrom: Int?) throws {
        self.kind = kind
        let count = w.count("blocks")
        blocks = try (0..<count).map { i in
            let p = "blocks.\(i)"
            return SAMEBlock(
                preNorm: try w.dyt("\(p).pre_norm"), ffNorm: try w.dyt("\(p).ff_norm"),
                qNorm: try w.dyt("\(p).attn.q_norm"), kNorm: try w.dyt("\(p).attn.k_norm"),
                qkv: try w.linear("\(p).attn.to_qkv"), out: try w.linear("\(p).attn.to_out"),
                glu: try w.linear("\(p).ff.glu_proj"), ffOut: try w.linear("\(p).ff.proj_out"),
                sinGate: sinFrom.map { i >= $0 } ?? false)
        }
        width = try w["blocks.0.attn.to_out.weight"].dim(0)
    }

    var heads: Int { width / SAMEKind.headDim }

    /// SAME-L's static band: each 17-query group sees 3 consecutive key groups.
    static func swaMask() -> MLXArray {
        let q = MLXArray(0 ..< SAMEKind.subChunk)[0..., .newAxis]
        let kv = MLXArray(0 ..< (3 * SAMEKind.subChunk))[.newAxis, 0...]
        let valid = (kv .>= q) .&& (kv .<= q + 2 * SAMEKind.subChunk)
        return MLX.where(valid, MLXArray(Float(0)), MLXArray(Float(-1e9)))
    }

    func block(_ b: SAMEBlock, _ x: MLXArray, mask: MLXArray?) -> MLXArray {
        let x = x + attention(b, b.preNorm(x), mask: mask)
        return x + feedForward(b, b.ffNorm(x))
    }

    private func feedForward(_ b: SAMEBlock, _ x: MLXArray) -> MLXArray {
        let parts = split(b.glu(x), parts: 2, axis: -1)
        let activated = b.sinGate ? parts[0] * MLX.sin(parts[1] * piFloat) : parts[0] * Activation.silu(parts[1])
        return b.ffOut(activated)
    }

    private func attention(_ b: SAMEBlock, _ x: MLXArray, mask: MLXArray?) -> MLXArray {
        let (B, T) = (x.dim(0), x.dim(1))
        let H = heads, D = SAMEKind.headDim
        let p = split(b.qkv(x), parts: 5, axis: -1)
        func toHeads(_ t: MLXArray) -> MLXArray { t.reshaped(B, T, H, D).transposed(0, 2, 1, 3) }
        func rope(_ t: MLXArray) -> MLXArray {
            MLXFast.RoPE(t, dimensions: SAMEKind.ropeDims, traditional: false, base: 10000, scale: 1, offset: 0)
        }
        var q1 = toHeads(p[0]), k1 = toHeads(p[1])
        let v = toHeads(p[2])
        var q2 = toHeads(p[3]), k2 = toHeads(p[4])
        q1 = b.qNorm(q1); k1 = b.kNorm(k1); q2 = b.qNorm(q2); k2 = b.kNorm(k2)
        q1 = rope(q1); k1 = rope(k1); q2 = rope(q2); k2 = rope(k2)
        let scale = Float(pow(Double(D), -0.5))

        let out: MLXArray
        switch kind {
        case .small:
            let main = MLXFast.scaledDotProductAttention(queries: q1, keys: k1, values: v, scale: scale, mask: nil)
            let diff = MLXFast.scaledDotProductAttention(queries: q2, keys: k2, values: v, scale: scale, mask: nil)
            out = main - diff
        case .large:
            if T <= SAMEKind.subChunk {
                let o = MLXFast.scaledDotProductAttention(
                    queries: concatenated([q1, q2], axis: 1), keys: concatenated([k1, k2], axis: 1),
                    values: concatenated([v, v], axis: 1), scale: scale, mask: nil)
                let halves = split(o, parts: 2, axis: 1)
                out = halves[0] - halves[1]
            } else {
                out = slidingWindow(q1, k1, v, q2, k2, mask: mask, scale: scale)
            }
        }
        return b.out(out.transposed(0, 2, 1, 3).reshaped(B, T, width))
    }

    /// SAME-L's grouped sliding-window attention: K/V padded one group each
    /// side, viewed as 51-token windows, one fused SDPA for both branches.
    private func slidingWindow(_ q1: MLXArray, _ k1: MLXArray, _ v: MLXArray, _ q2: MLXArray, _ k2: MLXArray,
                               mask: MLXArray?, scale: Float) -> MLXArray {
        let (B, H, T, D) = (q1.dim(0), q1.dim(1), q1.dim(2), q1.dim(3))
        let S = SAMEKind.subChunk
        let G = T / S
        let W = 3 * S
        let widths: [IntOrPair] = [0, 0, .init((S, S)), 0]
        let k1p = padded(k1, widths: widths), k2p = padded(k2, widths: widths), vp = padded(v, widths: widths)
        let Tp = T + 2 * S
        let strides = [H * Tp * D, Tp * D, S * D, D, 1]
        let shape = [B, H, G, W, D]
        var k1w = asStrided(k1p, shape, strides: strides)
        var k2w = asStrided(k2p, shape, strides: strides)
        var vw = asStrided(vp, shape, strides: strides)
        var q1g = q1.reshaped(B, H, G, S, D)
        var q2g = q2.reshaped(B, H, G, S, D)

        let g = MLXArray(0 ..< G)[0..., .newAxis]
        let wIndex = MLXArray(0 ..< W)[.newAxis, 0...]
        let position = g * S + wIndex
        let boundary = MLX.where((position .>= S) .&& (position .< T + S),
                                 MLXArray(Float(0), dtype: q1.dtype), MLXArray(Float(-1e9), dtype: q1.dtype)
        )[0..., .newAxis, 0...]
        var combined = mask.map { $0 + boundary } ?? boundary
        combined = broadcast(combined[.newAxis], to: [B, G, S, W]).reshaped(B * G, 1, S, W)

        q1g = q1g.transposed(0, 2, 1, 3, 4).reshaped(B * G, H, S, D)
        q2g = q2g.transposed(0, 2, 1, 3, 4).reshaped(B * G, H, S, D)
        k1w = k1w.transposed(0, 2, 1, 3, 4).reshaped(B * G, H, W, D)
        k2w = k2w.transposed(0, 2, 1, 3, 4).reshaped(B * G, H, W, D)
        vw = vw.transposed(0, 2, 1, 3, 4).reshaped(B * G, H, W, D)

        let out = MLXFast.scaledDotProductAttention(
            queries: concatenated([q1g, q2g], axis: 1), keys: concatenated([k1w, k2w], axis: 1),
            values: concatenated([vw, vw], axis: 1), scale: scale, mask: combined)
        let halves = split(out, parts: 2, axis: 1)
        let diff = halves[0] - halves[1]
        return diff.reshaped(B, G, H, S, D).transposed(0, 2, 1, 3, 4).reshaped(B, H, T, D)
    }

    /// The blocks over an expanded `(B, T·17, width)` sequence: SAME-L with
    /// its band mask, SAME-S in 34-token chunks with the midpoint shift.
    func run(_ x: MLXArray) -> MLXArray {
        let B = x.dim(0), internalT = x.dim(1)
        switch kind {
        case .large:
            let mask = Self.swaMask().asType(x.dtype)
            return blocks.reduce(x) { block($1, $0, mask: mask) }
        case .small:
            let chunk = 2 * SAMEKind.subChunk, shift = SAMEKind.subChunk
            let half = blocks.count / 2
            var x = x.reshaped(B * (internalT / chunk), chunk, width)
            for b in blocks[..<half] { x = block(b, x, mask: nil) }
            x = x.reshaped(B, internalT, width)
            let left = x[0..., ..<shift, 0...], right = x[0..., (internalT - shift)..., 0...]
            x = concatenated([left, x, right], axis: 1)
            x = x.reshaped(B * ((internalT + chunk) / chunk), chunk, width)
            for b in blocks[half...] { x = block(b, x, mask: nil) }
            x = x.reshaped(B, internalT + chunk, width)
            return x[0..., shift ..< (shift + internalT), 0...]
        }
    }
}

/// SAME decoder: latents `(B, 256, T)` → patches `(B, 512, 16T)`.
final class SAMEDecoder {
    let kind: SAMEKind
    private let body: SAMEBody
    private let runningStd, newTokens: MLXArray
    private let projectIn: Linear
    private let mapping: MLXArray, mappingBias: MLXArray     // SAME-S: conv k=3; SAME-L: linear
    private let mappingLinear: Linear?

    init(contentsOf url: URL) throws {
        let archive = try NPZArchive(contentsOf: url)
        var w = try WeightTable(archive, dtype: .float32)
        let raw = try w["mapping.weight"]
        kind = raw.ndim == 3 && raw.dim(2) == 3 ? .small : .large
        switch kind {
        case .small:
            // PyTorch conv [out, in, k] → MLX [out, k, in].
            w.set("mapping.weight", raw.transposed(0, 2, 1))
        case .large:
            if raw.ndim == 3 && raw.dim(-1) == 1 { w.set("mapping.weight", raw.reshaped(raw.dim(0), raw.dim(1))) }
        }
        body = try SAMEBody(w, kind: kind, sinFrom: kind == .large ? 5 : nil)
        runningStd = try w["running_std"]
        newTokens = try w["new_tokens"]
        projectIn = try w.linear("project_in")
        mapping = try w["mapping.weight"]
        mappingBias = try w["mapping.bias"]
        mappingLinear = kind == .large ? try w.linear("mapping") : nil
        eval(mapping)
    }

    func callAsFunction(_ latents: MLXArray) -> MLXArray {
        let (B, T) = (latents.dim(0), latents.dim(2))
        let width = body.width
        var x = latents * runningStd
        x = projectIn(x.transposed(0, 2, 1))
        let xe = x[0..., 0..., .newAxis, 0...]
        let nt = broadcast(newTokens[.newAxis], to: [B, T, SAMEKind.stride, width])
        x = concatenated([xe, nt], axis: 2).reshaped(B, T * SAMEKind.subChunk, width)
        x = body.run(x)
        // Drop each group's latent slot, keep its 16 new tokens.
        switch kind {
        case .large:
            x = x.reshaped(B, T, SAMEKind.subChunk, width)[0..., 0..., 1..., 0...]
            x = x.reshaped(B, T * SAMEKind.stride, width)
            return mappingLinear!(x).transposed(0, 2, 1)
        case .small:
            x = x.reshaped(B * T, SAMEKind.subChunk, width)[0..., 1..., 0...]
            x = x.reshaped(B, T * SAMEKind.stride, width)
            let out = conv1d(x, mapping, stride: 1, padding: 1) + mappingBias
            return out.transposed(0, 2, 1)
        }
    }

    /// Stability's runner's decode dispatch for `T` latents: uniform-kernel
    /// chunks when longer than the kernel, else one call (SAME-S needs an
    /// even length, so odd short clips take smaller chunks or a pad).
    func decode(_ latents: MLXArray) -> MLXArray {
        let T = latents.dim(2)
        let (chunk, overlap) = kind.decodeChunking
        if T > chunk + 2 * overlap { return decodeChunked(latents, chunk: chunk, overlap: overlap) }
        if T % 2 == 0 { return self(latents) }
        if T > 6 { return decodeChunked(latents, chunk: 2, overlap: 2) }
        let even = concatenated([latents, latents[.ellipsis, (T - 1)...]], axis: -1)
        return self(even)[.ellipsis, ..<(T * SAMEKind.stride)]
    }

    /// `decode_chunked`: every call sees `chunk + 2·overlap` real latents.
    private func decodeChunked(_ latents: MLXArray, chunk: Int, overlap: Int) -> MLXArray {
        let T = latents.dim(2)
        let kernel = chunk + 2 * overlap
        let s = SAMEKind.stride
        if T <= kernel { return self(latents) }
        var pieces: [MLXArray] = []
        let first = self(latents[.ellipsis, 0 ..< kernel])
        let validFirst = chunk + overlap
        pieces.append(first[.ellipsis, ..<(validFirst * s)])
        var i = validFirst
        while i + chunk + overlap <= T {
            let out = self(latents[.ellipsis, (i - overlap) ..< (i + chunk + overlap)])
            pieces.append(out[.ellipsis, (overlap * s) ..< ((overlap + chunk) * s)])
            i += chunk
        }
        let remaining = T - i
        if remaining > 0 {
            let last = self(latents[.ellipsis, (T - kernel) ..< T])
            pieces.append(last[.ellipsis, (last.dim(-1) - remaining * s)...])
        }
        return concatenated(pieces, axis: -1)
    }
}

/// SAME encoder: patches `(B, 512, 16T)` → latents `(B, 256, T)`.
final class SAMEEncoder {
    let kind: SAMEKind
    private let body: SAMEBody
    private let mapping, projectOut: Linear
    private let newTokens, scalingFactor, bias, runningStd: MLXArray

    init(contentsOf url: URL, kind: SAMEKind) throws {
        let archive = try NPZArchive(contentsOf: url)
        var w = try WeightTable(archive, dtype: .float32)
        let raw = try w["mapping.weight"]
        if raw.ndim == 3 { w.set("mapping.weight", raw.reshaped(raw.dim(0), -1)) }
        self.kind = kind
        body = try SAMEBody(w, kind: kind, sinFrom: nil)
        mapping = try w.linear("mapping")
        projectOut = try w.linear("project_out")
        newTokens = try w["new_tokens"]
        scalingFactor = try w["scaling_factor"]
        bias = try w["bias"]
        runningStd = try w["running_std"]
    }

    func callAsFunction(_ patches: MLXArray) -> MLXArray {
        let (B, Ta) = (patches.dim(0), patches.dim(2))
        let width = body.width
        let T = Ta / SAMEKind.stride
        var x = mapping(patches.transposed(0, 2, 1))
        x = x.reshaped(B * T, SAMEKind.stride, width)
        let nt = broadcast(newTokens, to: [B * T, 1, width])
        x = concatenated([x, nt], axis: 1).reshaped(B, T * SAMEKind.subChunk, width)
        x = body.run(x)
        // The new token closing each group is the latent.
        switch kind {
        case .large:
            x = x.reshaped(B, T, SAMEKind.subChunk, width)[0..., 0..., -1, 0...]
        case .small:
            x = x.reshaped(B * T, SAMEKind.subChunk, width)[0..., (SAMEKind.subChunk - 1)..., 0...]
            x = x.reshaped(B, T, width)
        }
        x = projectOut(x).transposed(0, 2, 1)
        x = x * scalingFactor + bias
        return x / runningStd
    }
}
