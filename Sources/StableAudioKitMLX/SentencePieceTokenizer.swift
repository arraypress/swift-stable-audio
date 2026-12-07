//
//  SentencePieceTokenizer.swift
//  StableAudioKitMLX
//
//  The T5Gemma tokenizer, read from the SentencePiece model Stability ships
//  inside `t5gemma_f16.npz` (`TOKENIZER_MODEL`): a BPE model with byte
//  fallback and the identity normalizer. This is sentencepiece's own
//  algorithm (bpe_model.cc, normalizer.cc, sentencepiece_processor.cc)
//  restated, so the ids are the ones `SentencePieceProcessor.Encode` gives
//  — no BOS, no EOS, as Stability's runner calls it.
//

import Foundation

/// SentencePiece BPE encoding for the model Stable Audio 3's text encoder uses.
public struct SentencePieceTokenizer: Sendable {

    /// Piece types, as `sentencepiece_model.proto` numbers them.
    private enum PieceType: Int { case normal = 1, unknown = 2, control = 3, userDefined = 4, unused = 5, byte = 6 }

    /// Normal, user-defined and unused pieces: what merges may produce.
    private let pieces: [[UInt8]: Int]
    /// Control, unknown and byte pieces: looked up first, never merged into.
    private let reserved: [[UInt8]: Int]
    private let scores: [Float]
    private let userDefined: Set<[UInt8]>
    private let longestUserDefined: Int
    private let unknownID: Int
    private let byteIDs: [Int]
    private let byteFallback: Bool
    private let escapeWhitespace: Bool

    /// The number of pieces.
    public let vocabularySize: Int

    /// Reads a serialized `ModelProto`.
    public init(modelProto: Data) throws {
        let bytes = [UInt8](modelProto)
        var pieces: [[UInt8]: Int] = [:]
        var reserved: [[UInt8]: Int] = [:]
        var scores: [Float] = []
        var userDefined = Set<[UInt8]>()
        var unknownID = -1
        var byteIDs = [Int](repeating: -1, count: 256)
        var modelType = 1                       // unigram is the proto default
        var byteFallback = false
        var normalizerName = "nmt_nfkc"
        var charsMap = 0
        var addDummyPrefix = true, removeExtraWhitespace = true, escapeWhitespace = true

        for field in try ProtoReader.fields(bytes[...]) {
            switch field.number {
            case 1:                             // repeated SentencePiece
                var piece: [UInt8] = []
                var score: Float = 0
                var type = PieceType.normal.rawValue
                for sub in try ProtoReader.fields(field.bytes) {
                    switch sub.number {
                    case 1: piece = Array(sub.bytes)
                    case 2: score = Float(bitPattern: UInt32(truncatingIfNeeded: sub.value))
                    case 3: type = Int(sub.value)
                    default: break
                    }
                }
                let id = scores.count
                scores.append(score)
                switch PieceType(rawValue: type) ?? .normal {
                case .normal, .unused:
                    pieces[piece] = pieces[piece] ?? id
                case .userDefined:
                    pieces[piece] = pieces[piece] ?? id
                    userDefined.insert(piece)
                case .unknown:
                    reserved[piece] = id
                    unknownID = id
                case .control:
                    reserved[piece] = id
                case .byte:
                    reserved[piece] = id
                    // "<0xAB>"
                    if piece.count == 6, let value = UInt8(String(decoding: piece[3...4], as: UTF8.self), radix: 16) {
                        byteIDs[Int(value)] = id
                    }
                }
            case 2:                             // TrainerSpec
                for sub in try ProtoReader.fields(field.bytes) {
                    if sub.number == 3 { modelType = Int(sub.value) }
                    if sub.number == 35 { byteFallback = sub.value != 0 }
                }
            case 3:                             // NormalizerSpec
                for sub in try ProtoReader.fields(field.bytes) {
                    switch sub.number {
                    case 1: normalizerName = String(decoding: sub.bytes, as: UTF8.self)
                    case 2: charsMap = sub.bytes.count
                    case 3: addDummyPrefix = sub.value != 0
                    case 4: removeExtraWhitespace = sub.value != 0
                    case 5: escapeWhitespace = sub.value != 0
                    default: break
                    }
                }
            default: break
            }
        }
        // What T5Gemma's model is. Anything else would need the parts of
        // sentencepiece this does not restate, so it is refused, not guessed.
        guard modelType == 2 else { throw NPZError("tokenizer: model type \(modelType) is not BPE") }
        guard charsMap == 0, !addDummyPrefix, !removeExtraWhitespace else {
            throw NPZError("tokenizer: normalizer \(normalizerName) (dummy prefix \(addDummyPrefix), "
                           + "whitespace folding \(removeExtraWhitespace)) is not the identity normalizer")
        }
        guard unknownID >= 0 else { throw NPZError("tokenizer: no <unk> piece") }
        if byteFallback, byteIDs.contains(-1) { throw NPZError("tokenizer: byte fallback without 256 byte pieces") }

        self.pieces = pieces
        self.reserved = reserved
        self.scores = scores
        self.userDefined = userDefined
        self.longestUserDefined = userDefined.map(\.count).max() ?? 0
        self.unknownID = unknownID
        self.byteIDs = byteIDs
        self.byteFallback = byteFallback
        self.escapeWhitespace = escapeWhitespace
        self.vocabularySize = scores.count
    }

    /// The piece ids for `text`: no BOS, no EOS, not truncated.
    public func encode(_ text: String) -> [Int] {
        // Identity normalizer: only spaces change, to U+2581.
        var normalized: [UInt8] = []
        normalized.reserveCapacity(text.utf8.count)
        for byte in text.utf8 {
            if escapeWhitespace, byte == 0x20 { normalized += [0xE2, 0x96, 0x81] } else { normalized.append(byte) }
        }
        guard !normalized.isEmpty else { return [] }

        // Initial symbols: a whole user-defined piece (frozen), else one character.
        struct Symbol { var start: Int; var length: Int; var prev: Int; var next: Int; var frozen: Bool }
        var symbols: [Symbol] = []
        var position = 0
        while position < normalized.count {
            var length = 0
            var frozen = false
            let remaining = normalized.count - position
            if longestUserDefined > 0 {
                var candidate = min(longestUserDefined, remaining)
                while candidate > 0 {
                    if userDefined.contains(Array(normalized[position ..< position + candidate])) {
                        length = candidate
                        frozen = true
                        break
                    }
                    candidate -= 1
                }
            }
            if length == 0 { length = min(remaining, Self.utf8Length(normalized[position])) }
            let index = symbols.count
            symbols.append(Symbol(start: position, length: length, prev: index - 1,
                                  next: position + length < normalized.count ? index + 1 : -1, frozen: frozen))
            position += length
        }

        // Merge the best-scoring adjacent pair until none is a piece; ties go left.
        var agenda = PairHeap()
        func addPair(_ left: Int, _ right: Int) {
            guard left >= 0, right >= 0, !symbols[left].frozen, !symbols[right].frozen else { return }
            let start = symbols[left].start
            let length = symbols[left].length + symbols[right].length
            guard let id = pieces[Array(normalized[start ..< start + length])] else { return }
            agenda.push(.init(left: left, right: right, score: scores[id], length: length))
        }
        for i in 1 ..< max(1, symbols.count) { addPair(i - 1, i) }
        while let top = agenda.pop() {
            let left = symbols[top.left], right = symbols[top.right]
            // A stale entry: one side merged away since it was queued.
            guard left.length > 0, right.length > 0, left.length + right.length == top.length else { continue }
            symbols[top.left].length += right.length
            symbols[top.left].next = right.next
            if right.next >= 0 { symbols[right.next].prev = top.left }
            symbols[top.right].length = 0
            addPair(symbols[top.left].prev, top.left)
            addPair(top.left, symbols[top.left].next)
        }

        // Ids: reserved first, then pieces; an unknown piece falls back to its bytes.
        var ids: [Int] = []
        var index = symbols.isEmpty ? -1 : 0
        while index != -1 {
            let symbol = symbols[index]
            let piece = Array(normalized[symbol.start ..< symbol.start + symbol.length])
            let id = reserved[piece] ?? pieces[piece] ?? unknownID
            if id == unknownID, byteFallback {
                ids += piece.map { byteIDs[Int($0)] }
            } else {
                ids.append(id)
            }
            index = symbol.next
        }
        return ids
    }

    /// The length of the UTF-8 sequence a lead byte starts (sentencepiece's OneCharLen).
    private static func utf8Length(_ lead: UInt8) -> Int {
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4][Int(lead >> 4)]
    }
}

/// The merge agenda: highest score first, then the leftmost pair.
private struct PairHeap {
    struct Pair { let left: Int; let right: Int; let score: Float; let length: Int }
    private var items: [Pair] = []

    private static func before(_ a: Pair, _ b: Pair) -> Bool {
        a.score > b.score || (a.score == b.score && a.left < b.left)
    }

    mutating func push(_ pair: Pair) {
        items.append(pair)
        var child = items.count - 1
        while child > 0 {
            let parent = (child - 1) / 2
            guard Self.before(items[child], items[parent]) else { break }
            items.swapAt(child, parent)
            child = parent
        }
    }

    mutating func pop() -> Pair? {
        guard let first = items.first else { return nil }
        let last = items.removeLast()
        if !items.isEmpty {
            items[0] = last
            var parent = 0
            while true {
                let left = 2 * parent + 1, right = left + 1
                var best = parent
                if left < items.count, Self.before(items[left], items[best]) { best = left }
                if right < items.count, Self.before(items[right], items[best]) { best = right }
                if best == parent { break }
                items.swapAt(parent, best)
                parent = best
            }
        }
        return first
    }
}

/// Just enough protobuf wire format to read a `ModelProto`.
enum ProtoReader {
    struct Field {
        let number: Int
        /// The varint or fixed value (wire types 0, 1, 5).
        let value: UInt64
        /// The payload (wire type 2).
        let bytes: ArraySlice<UInt8>
    }

    static func fields(_ b: ArraySlice<UInt8>) throws -> [Field] {
        var out: [Field] = []
        var i = b.startIndex
        func varint() throws -> UInt64 {
            var result: UInt64 = 0
            var shift: UInt64 = 0
            while true {
                guard i < b.endIndex, shift < 64 else { throw NPZError("tokenizer: truncated protobuf") }
                let byte = b[i]
                i += 1
                result |= UInt64(byte & 0x7F) << shift
                if byte < 0x80 { return result }
                shift += 7
            }
        }
        func fixed(_ count: Int) throws -> UInt64 {
            guard i + count <= b.endIndex else { throw NPZError("tokenizer: truncated protobuf") }
            var value: UInt64 = 0
            for k in 0..<count { value |= UInt64(b[i + k]) << (8 * UInt64(k)) }
            i += count
            return value
        }
        while i < b.endIndex {
            let key = try varint()
            let number = Int(key >> 3)
            switch key & 7 {
            case 0: out.append(Field(number: number, value: try varint(), bytes: []))
            case 1: out.append(Field(number: number, value: try fixed(8), bytes: []))
            case 5: out.append(Field(number: number, value: try fixed(4), bytes: []))
            case 2:
                let length = Int(try varint())
                guard i + length <= b.endIndex else { throw NPZError("tokenizer: truncated protobuf") }
                out.append(Field(number: number, value: 0, bytes: b[i ..< i + length]))
                i += length
            default:
                throw NPZError("tokenizer: unsupported protobuf wire type \(key & 7)")
            }
        }
        return out
    }
}
