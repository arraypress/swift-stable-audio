//
//  main.swift
//  sa3-mlx
//
//  A driver for StableAudioKitMLX: generate a clip, time each stage, dump
//  every stage to .npy for the parity check against Stability's Python
//  runner, and print token ids.
//
//      sa3-mlx generate --folder MLX/ --model medium --prompt "…" --seconds 10 --seed 3 \
//                       [--steps 8] [--cfg 1] [--apg 1] [--negative "…"] [--precision fp16|fp32] \
//                       [--init-audio in.wav] [--init-noise-level 1] [--inpaint START,END] \
//                       [--noise noise.npy] [--dump DIR] [--keep-loaded] [--repeat N] [--out out.wav]
//      sa3-mlx tokenize --folder MLX/ "prompt" ["prompt" …]       (JSON: one id list per prompt)
//
//  --out writes the raw generation as 16-bit WAV, as Stability's runner
//  does (clipped, ×32767, truncated) — no loop or fade. --folder defaults to
//  $SA3_MLX_FOLDER, then the Hugging Face cache.
//

import Foundation
import MLX
import StableAudioKit
import StableAudioKitMLX

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("sa3-mlx: \(message)\n".utf8))
    exit(2)
}

var arguments = Array(CommandLine.arguments.dropFirst())
guard let command = arguments.first else {
    fail("usage: sa3-mlx generate|tokenize --folder DIR …")
}
arguments.removeFirst()

var options: [String: String] = [:]
var flags = Set<String>()
var positional: [String] = []
var index = 0
while index < arguments.count {
    let argument = arguments[index]
    if argument.hasPrefix("--") {
        let name = String(argument.dropFirst(2))
        if ["keep-loaded"].contains(name) {
            flags.insert(name)
        } else {
            guard index + 1 < arguments.count else { fail("\(argument) needs a value") }
            options[name] = arguments[index + 1]
            index += 1
        }
    } else {
        positional.append(argument)
    }
    index += 1
}

func defaultFolder() -> URL? {
    if let env = ProcessInfo.processInfo.environment["SA3_MLX_FOLDER"] { return URL(fileURLWithPath: env) }
    let snapshots = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent(".cache/huggingface/hub/models--stabilityai--stable-audio-3-optimized/snapshots")
    let revisions = (try? FileManager.default.contentsOfDirectory(atPath: snapshots.path)) ?? []
    return revisions.sorted().map { snapshots.appendingPathComponent($0).appendingPathComponent("MLX") }
        .first { FileManager.default.fileExists(atPath: $0.path) }
}

guard let folder = options["folder"].map({ URL(fileURLWithPath: $0) }) ?? defaultFolder() else {
    fail("no --folder and no Hugging Face cache of stabilityai/stable-audio-3-optimized")
}

let model: StableAudioModel
switch options["model"] ?? "medium" {
case "medium": model = .sa3Medium
case "sm-sfx", "sfx", "small-sfx": model = .sa3SmallSFX
case "sm-music", "music", "small-music": model = .sa3SmallMusic
case let other: fail("unknown model \(other) (medium, sm-sfx, sm-music)")
}

// MARK: - .npy

func writeNPY(_ array: MLXArray, to url: URL) throws {
    let (descr, body): (String, Data)
    switch array.dtype {
    case .float16:
        descr = "<f2"; body = array.asArray(Float16.self).withUnsafeBufferPointer { Data(buffer: $0) }
    case .int32:
        descr = "<i4"; body = array.asArray(Int32.self).withUnsafeBufferPointer { Data(buffer: $0) }
    default:
        descr = "<f4"; body = array.asType(.float32).asArray(Float.self).withUnsafeBufferPointer { Data(buffer: $0) }
    }
    let shape = array.shape.count == 1 ? "(\(array.shape[0]),)" : "(" + array.shape.map(String.init).joined(separator: ", ") + ")"
    var header = "{'descr': '\(descr)', 'fortran_order': False, 'shape': \(shape), }"
    let total = 10 + header.utf8.count + 1
    header += String(repeating: " ", count: (64 - total % 64) % 64) + "\n"
    var data = Data([0x93]) + Data("NUMPY".utf8) + Data([1, 0])
    var length = UInt16(header.utf8.count).littleEndian
    data.append(Data(bytes: &length, count: 2))
    data.append(Data(header.utf8))
    data.append(body)
    try data.write(to: url)
}

func readNPYFloats(_ url: URL) throws -> [Float] {
    let data = try Data(contentsOf: url)
    let headerLength = Int(data[8]) | Int(data[9]) << 8
    let header = String(decoding: data[10 ..< 10 + headerLength], as: UTF8.self)
    let body = data[(10 + headerLength)...]
    if header.contains("<f4") {
        return body.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    } else if header.contains("<f2") {
        return body.withUnsafeBytes { $0.bindMemory(to: Float16.self).map(Float.init) }
    }
    fail("\(url.lastPathComponent): need float16 or float32")
}

// MARK: - Commands

switch command {
case "tokenize":
    let pipeline = try StableAudio3Pipeline(model: model, folder: folder)
    var lists: [[Int32]] = []
    for prompt in positional {
        let (ids, mask) = try pipeline.tokenize(prompt)
        lists.append(Array(ids.prefix(mask.filter { $0 == 1 }.count)))
    }
    let json = try JSONSerialization.data(withJSONObject: lists.map { $0.map(Int.init) })
    print(String(decoding: json, as: UTF8.self))

case "generate":
    let precision: StableAudio3Pipeline.Precision = options["precision"] == "fp32" ? .float32 : .float16
    let pipeline = try StableAudio3Pipeline(model: model, folder: folder, precision: precision,
                                            keepLoaded: flags.contains("keep-loaded"))
    var request = StableAudio3Pipeline.Request(
        prompt: options["prompt"] ?? positional.first ?? "",
        negativePrompt: options["negative"], seconds: Double(options["seconds"] ?? "10") ?? 10,
        steps: Int(options["steps"] ?? "8") ?? 8, cfgScale: Double(options["cfg"] ?? "1") ?? 1,
        apg: Double(options["apg"] ?? "1") ?? 1, seed: UInt64(options["seed"] ?? "0") ?? 0,
        initNoiseLevel: Double(options["init-noise-level"] ?? "1") ?? 1)
    if let path = options["init-audio"] {
        request.initAudio = try GeneratedAudio(wav: Data(contentsOf: URL(fileURLWithPath: path)))
    }
    if let range = options["inpaint"] {
        let parts = range.split(separator: ",").compactMap { Double($0.trimmingCharacters(in: .whitespaces)) }
        guard parts.count == 2, parts[0] < parts[1] else { fail("--inpaint START,END") }
        request.inpaintRange = parts[0] ..< parts[1]
    }
    if let path = options["noise"] {
        request.initialNoise = try readNPYFloats(URL(fileURLWithPath: path))
    }
    let dump = options["dump"].map { URL(fileURLWithPath: $0) }
    if let dump { try FileManager.default.createDirectory(at: dump, withIntermediateDirectories: true) }

    let repeats = Int(options["repeat"] ?? "1") ?? 1
    var audio = MLXArray(0)
    for run in 1 ... repeats {
        Memory.peakMemory = 0
        var stagePeaks: [(String, Int)] = []
        var timings: [(String, Double)] = []
        let start = Date()
        audio = try pipeline.render(request) { name, array in
            if name.hasPrefix("timing:") {
                let stage = String(name.dropFirst(7))
                timings.append((stage, Double(array.item(Float.self))))
                stagePeaks.append((stage, Memory.peakMemory))
                Memory.peakMemory = 0
                return
            }
            guard let dump else { return }
            do { try writeNPY(array, to: dump.appendingPathComponent("\(name).npy")) } catch {
                fail("dump \(name): \(error)")
            }
        }
        let wall = -start.timeIntervalSinceNow
        let peak = stagePeaks.map(\.1).max() ?? 0
        let stages = timings.map { String(format: "%@ %.0f ms", $0.0, $0.1) }.joined(separator: " · ")
        let peaks = stagePeaks.map { String(format: "%@ %.2f", $0.0, Double($0.1) / 1_073_741_824) }
            .joined(separator: " · ")
        print(String(format: "run %d: %.2f s wall for %.1f s audio · MLX peak %.2f GB", run, wall,
                     Double(audio.dim(-1)) / Double(StableAudio3Pipeline.sampleRate), Double(peak) / 1_073_741_824))
        print("  stages: \(stages)")
        print("  peak GB by stage: \(peaks)")
    }
    if let out = options["out"] {
        // As Stability's save_wav: clip, ×32767, truncate to int16, interleave.
        let planar = clip(audio, min: -1, max: 1).asArray(Float.self)
        let frames = planar.count / 2
        var pcm = Data(capacity: planar.count * 2)
        for f in 0..<frames {
            for c in 0..<2 {
                var v = Int16(planar[c * frames + f] * 32767).littleEndian
                pcm.append(Data(bytes: &v, count: 2))
            }
        }
        var header = Data("RIFF".utf8)
        func u32(_ v: Int) { var x = UInt32(v).littleEndian; header.append(Data(bytes: &x, count: 4)) }
        func u16(_ v: Int) { var x = UInt16(v).littleEndian; header.append(Data(bytes: &x, count: 2)) }
        u32(36 + pcm.count); header.append(Data("WAVEfmt ".utf8)); u32(16); u16(1); u16(2)
        u32(StableAudio3Pipeline.sampleRate); u32(StableAudio3Pipeline.sampleRate * 4); u16(4); u16(16)
        header.append(Data("data".utf8)); u32(pcm.count)
        try (header + pcm).write(to: URL(fileURLWithPath: out))
        print("wrote \(out)")
    }

default:
    fail("unknown command \(command) (generate, tokenize)")
}
