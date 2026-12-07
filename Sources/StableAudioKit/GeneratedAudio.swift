//
//  GeneratedAudio.swift
//  StableAudioKit
//
//  A block of generated PCM audio, with lossless WAV (16-bit) encode/decode
//  so a result can be saved, played, or round-tripped without extra deps.
//

import Foundation

/// Generated PCM audio: interleaved float samples in the range `[-1, 1]`.
public struct GeneratedAudio: Sendable, Equatable {

    /// Interleaved samples (`frame0_ch0, frame0_ch1, frame1_ch0, …`), each `[-1, 1]`.
    public let samples: [Float]

    /// Samples per second (e.g. 44_100).
    public let sampleRate: Int

    /// Number of interleaved channels (1 = mono, 2 = stereo).
    public let channelCount: Int

    /// The seed the engine generated with — the one asked for, or the random
    /// one it drew. `nil` from an engine with no seed to report (a cloud
    /// one). The post-processing below carries it through.
    public var seed: Int?

    public init(samples: [Float], sampleRate: Int, channelCount: Int, seed: Int? = nil) {
        self.samples = samples
        self.sampleRate = sampleRate
        self.channelCount = channelCount
        self.seed = seed
    }

    /// Frames per channel.
    public var frameCount: Int { channelCount > 0 ? samples.count / channelCount : 0 }

    /// Duration in seconds.
    public var duration: Double {
        (sampleRate > 0) ? Double(frameCount) / Double(sampleRate) : 0
    }
}

// MARK: - Post-processing (fades, seamless loop)

extension GeneratedAudio {

    /// Drop the last `ms` milliseconds — Stable Audio appends a brief tone/"horn"
    /// artifact after the content ends; trimming removes it.
    public func trimmingEnd(ms: Double) -> GeneratedAudio {
        let ch = channelCount
        guard ch > 0 else { return self }
        let drop = min(Int(ms / 1000 * Double(sampleRate)), frameCount)
        let keep = max(0, frameCount - drop) * ch
        return GeneratedAudio(samples: Array(samples[0 ..< keep]), sampleRate: sampleRate, channelCount: ch, seed: seed)
    }

    /// Linear fade-in / fade-out (milliseconds) — removes the boundary click or
    /// end "beep" that raw generated clips have. Applied by default on output.
    public func faded(inMs: Double = 20, outMs: Double = 120) -> GeneratedAudio {
        guard channelCount > 0, frameCount > 0 else { return self }
        var s = samples
        let ch = channelCount
        let fin = max(0, min(Int(inMs / 1000 * Double(sampleRate)), frameCount / 2))
        let fout = max(0, min(Int(outMs / 1000 * Double(sampleRate)), frameCount / 2))
        for f in 0 ..< fin {
            let g = Float(f) / Float(fin)
            for c in 0 ..< ch { s[f * ch + c] *= g }
        }
        for f in 0 ..< fout {
            let g = Float(f) / Float(fout)
            let idx = frameCount - 1 - f
            for c in 0 ..< ch { s[idx * ch + c] *= g }
        }
        return GeneratedAudio(samples: s, sampleRate: sampleRate, channelCount: ch, seed: seed)
    }

    /// Turn the clip into a **seamless loop** by equal-gain crossfading the tail
    /// back into the head. The returned clip is `crossfadeMs` shorter and loops
    /// with no click. Best for steady content (rain, wind, fire, drones, pads).
    public func seamlessLoop(crossfadeMs: Double = 250) -> GeneratedAudio {
        let ch = channelCount
        guard ch > 0, frameCount > 4 else { return self }
        let xf = max(1, min(Int(crossfadeMs / 1000 * Double(sampleRate)), frameCount / 3))
        let outLen = frameCount - xf
        var s = [Float](repeating: 0, count: outLen * ch)
        for f in 0 ..< outLen {
            for c in 0 ..< ch { s[f * ch + c] = samples[f * ch + c] }
        }
        // First `xf` samples blend the head (fading in) with the removed tail
        // (fading out), so the wrap point outLen-1 -> 0 is continuous. Use an
        // equal-POWER curve (sin/cos): for uncorrelated texture the two gains
        // satisfy gh^2 + gt^2 = 1, so loudness stays constant across the seam
        // instead of dipping ~6 dB at the midpoint (the linear-crossfade "pulse").
        for i in 0 ..< xf {
            let t = (Float(i) + 0.5) / Float(xf) * (.pi / 2)
            let gh = sin(t), gt = cos(t)
            for c in 0 ..< ch {
                let head = samples[i * ch + c]
                let tail = samples[(outLen + i) * ch + c]
                s[i * ch + c] = head * gh + tail * gt
            }
        }
        return GeneratedAudio(samples: s, sampleRate: sampleRate, channelCount: ch, seed: seed)
    }
}

// MARK: - WAV encode / decode

/// How a WAV file holds its samples.
public enum WAVEncoding: String, Sendable, CaseIterable {
    /// 32-bit IEEE float: every sample as the model made it, peaks above
    /// full scale included. The default.
    case float32
    /// 24-bit integer PCM; anything past full scale is clipped.
    case pcm24
    /// 16-bit integer PCM, the smallest; anything past full scale is clipped.
    case pcm16

    /// Bits per sample.
    public var bits: Int {
        switch self {
        case .float32: 32
        case .pcm24: 24
        case .pcm16: 16
        }
    }

    /// The encoding for a bit depth: 16, 24 or 32 (float).
    public init?(bits: Int) {
        guard let match = Self.allCases.first(where: { $0.bits == bits }) else { return nil }
        self = match
    }
}

extension GeneratedAudio {

    /// The audio as a WAV file: 32-bit float unless asked otherwise.
    public func wavData(_ encoding: WAVEncoding = .float32) -> Data {
        let bytesPerSample = encoding.bits / 8
        let byteRate = sampleRate * channelCount * bytesPerSample
        let blockAlign = channelCount * bytesPerSample
        let dataSize = samples.count * bytesPerSample
        let isFloat = encoding == .float32
        // Float needs the 18-byte fmt (cbSize 0) and a fact chunk.
        let header = isFloat ? 58 : 44

        var d = Data(capacity: header + dataSize)
        func u32(_ v: UInt32) { var x = v.littleEndian; withUnsafeBytes(of: &x) { d.append(contentsOf: $0) } }
        func u16(_ v: UInt16) { var x = v.littleEndian; withUnsafeBytes(of: &x) { d.append(contentsOf: $0) } }

        d.append(contentsOf: Array("RIFF".utf8)); u32(UInt32(header - 8 + dataSize))
        d.append(contentsOf: Array("WAVE".utf8))
        d.append(contentsOf: Array("fmt ".utf8)); u32(isFloat ? 18 : 16); u16(isFloat ? 3 : 1)
        u16(UInt16(channelCount)); u32(UInt32(sampleRate)); u32(UInt32(byteRate))
        u16(UInt16(blockAlign)); u16(UInt16(encoding.bits))
        if isFloat {
            u16(0)
            d.append(contentsOf: Array("fact".utf8)); u32(4); u32(UInt32(channelCount > 0 ? samples.count / channelCount : 0))
        }
        d.append(contentsOf: Array("data".utf8)); u32(UInt32(dataSize))

        switch encoding {
        case .float32:
            for s in samples { u32(s.bitPattern) }
        case .pcm24:
            for s in samples {
                let v = Int32((max(-1, min(1, s)) * 8_388_607).rounded())
                let bits = UInt32(bitPattern: v)
                d.append(UInt8(bits & 0xFF)); d.append(UInt8((bits >> 8) & 0xFF)); d.append(UInt8((bits >> 16) & 0xFF))
            }
        case .pcm16:
            for s in samples {
                let v = Int16(clamping: Int((max(-1, min(1, s)) * 32767).rounded()))
                u16(UInt16(bitPattern: v))
            }
        }
        return d
    }

    /// Decodes a WAV file: 16- or 24-bit integer PCM, or 32-bit float
    /// (plain or WAVE_FORMAT_EXTENSIBLE). Chunks other than `fmt` and `data`
    /// are skipped.
    public init(wav: Data) throws {
        let b = [UInt8](wav)
        func u32(_ o: Int) -> Int { Int(b[o]) | Int(b[o + 1]) << 8 | Int(b[o + 2]) << 16 | Int(b[o + 3]) << 24 }
        func u16(_ o: Int) -> Int { Int(b[o]) | Int(b[o + 1]) << 8 }

        guard b.count >= 44,
              b[0] == 0x52, b[1] == 0x49, b[2] == 0x46, b[3] == 0x46,      // "RIFF"
              b[8] == 0x57, b[9] == 0x41, b[10] == 0x56, b[11] == 0x45     // "WAVE"
        else { throw AudioGenError.decodingFailed("not a RIFF/WAVE file") }

        var format = 0, channels = 0, rate = 0, bits = 0
        var dataOffset = -1, dataLen = 0
        var i = 12
        while i + 8 <= b.count {
            let id = String(bytes: b[i..<i + 4], encoding: .ascii) ?? ""
            let sz = u32(i + 4)
            let body = i + 8
            if id == "fmt ", body + 16 <= b.count {
                format = u16(body); channels = u16(body + 2); rate = u32(body + 4); bits = u16(body + 14)
                // WAVE_FORMAT_EXTENSIBLE: the real format is the subformat GUID's first two bytes.
                if format == 0xFFFE, sz >= 40, body + 26 <= b.count { format = u16(body + 24) }
            } else if id == "data" {
                dataOffset = body; dataLen = sz
            }
            i = body + sz + (sz & 1)   // chunks are word-aligned
        }

        let encoding: WAVEncoding? = switch (format, bits) {
        case (1, 16): .pcm16
        case (1, 24): .pcm24
        case (3, 32): .float32
        default: nil
        }
        guard dataOffset >= 0, channels > 0, let encoding else {
            throw AudioGenError.decodingFailed("unsupported WAV (need 16- or 24-bit PCM or 32-bit float, with a data chunk)")
        }

        let width = encoding.bits / 8
        let count = min(dataLen, b.count - dataOffset) / width
        var s = [Float](); s.reserveCapacity(count)
        for k in 0..<count {
            let o = dataOffset + k * width
            switch encoding {
            case .pcm16:
                s.append(Float(Int16(bitPattern: UInt16(b[o]) | UInt16(b[o + 1]) << 8)) / 32767)
            case .pcm24:
                let raw = Int32(b[o]) | Int32(b[o + 1]) << 8 | Int32(b[o + 2]) << 16
                s.append(Float((raw << 8) >> 8) / 8_388_607)
            case .float32:
                s.append(Float(bitPattern: UInt32(u32(o))))
            }
        }
        self.init(samples: s, sampleRate: rate, channelCount: channels)
    }
}
