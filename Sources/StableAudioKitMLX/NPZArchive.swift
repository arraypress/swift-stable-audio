//
//  NPZArchive.swift
//  StableAudioKitMLX
//
//  Reads NumPy `.npz` files — the format Stability publishes its MLX
//  weights in — without Python: the zip's central directory (ZIP64 too),
//  then each member's `.npy` header. Every member must be STORED, as
//  `np.savez` writes them, so a tensor is a byte range of the file. The
//  directory is read through a memory map; tensors with `pread`, which stays
//  fast when the file is not in the page cache (faulting a map in is slower).
//

import Darwin
import Foundation
import MLX

/// A NumPy `.npz` archive of uncompressed arrays.
public final class NPZArchive: @unchecked Sendable {

    /// One array in the archive.
    public struct Entry: Sendable, Equatable {
        /// The key (the member name without `.npy`).
        public let name: String
        /// NumPy's type string: `<f2`, `<f4`, `|u1`…
        public let descr: String
        public let shape: [Int]
        /// Where the array's bytes start in the file, and how many there are.
        let offset: Int
        let byteCount: Int
    }

    public let url: URL
    private let entries: [String: Entry]
    private let descriptor: Int32

    /// The keys, in archive order.
    public let names: [String]

    deinit { close(descriptor) }

    /// Opens `url`, reading only the directory and the array headers.
    public init(contentsOf url: URL) throws {
        self.url = url
        let data: Data
        do { data = try Data(contentsOf: url, options: .alwaysMapped) } catch {
            throw NPZError("\(url.lastPathComponent): \(error.localizedDescription)")
        }
        descriptor = open(url.path, O_RDONLY)
        guard descriptor >= 0 else { throw NPZError("\(url.lastPathComponent): \(String(cString: strerror(errno)))") }
        let parsed = try Self.directory(data, file: url.lastPathComponent)
        var entries: [String: Entry] = [:]
        for member in parsed {
            let entry = try Self.npyEntry(data, member: member, file: url.lastPathComponent)
            entries[entry.name] = entry
        }
        self.entries = entries
        self.names = parsed.map { String($0.name.dropLast(4)) }
    }

    public func contains(_ name: String) -> Bool { entries[name] != nil }

    /// The header of array `name`.
    public func entry(_ name: String) throws -> Entry {
        guard let entry = entries[name] else {
            throw NPZError("\(url.lastPathComponent) has no array \(name)")
        }
        return entry
    }

    /// The raw bytes of array `name` (for `uint8` blobs such as a tokenizer).
    public func bytes(_ name: String) throws -> Data {
        let entry = try entry(name)
        return try withContents(of: entry) { Data($0) }
    }

    /// Array `name`, copied into an MLX array of the stored type.
    public func array(_ name: String) throws -> MLXArray {
        let entry = try entry(name)
        guard let dtype = Self.dtype(entry.descr) else {
            throw NPZError("\(url.lastPathComponent): \(name) has unsupported type \(entry.descr)")
        }
        return try withContents(of: entry) { bytes in
            let view = Data(bytesNoCopy: UnsafeMutableRawPointer(mutating: bytes.baseAddress!),
                            count: bytes.count, deallocator: .none)
            return MLXArray(view, entry.shape, dtype: dtype)   // copies into MLX's buffer
        }
    }

    /// Reads `entry`'s bytes with `pread` into anonymous memory that is
    /// unmapped again afterwards — big sequential reads, and nothing left
    /// behind in malloc's cache to count against the process.
    private func withContents<T>(of entry: Entry, _ body: (UnsafeRawBufferPointer) throws -> T) throws -> T {
        let count = max(entry.byteCount, 1)
        guard let buffer = mmap(nil, count, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0),
              buffer != MAP_FAILED else {
            throw NPZError("\(url.lastPathComponent): cannot allocate \(count) bytes for \(entry.name)")
        }
        defer { munmap(buffer, count) }
        var done = 0
        while done < entry.byteCount {
            let n = pread(descriptor, buffer + done, entry.byteCount - done, off_t(entry.offset + done))
            if n < 0, errno == EINTR { continue }
            guard n > 0 else {
                throw NPZError("\(url.lastPathComponent): reading \(entry.name) failed (\(n < 0 ? String(cString: strerror(errno)) : "end of file"))")
            }
            done += n
        }
        return try body(UnsafeRawBufferPointer(start: buffer, count: entry.byteCount))
    }

    // MARK: - Zip

    private struct Member { let name: String; let localHeader: Int; let size: Int }

    private static func directory(_ d: Data, file: String) throws -> [Member] {
        let n = d.count
        guard n >= 22 else { throw NPZError("\(file) is not a zip archive") }
        // End of central directory: the last 0x06054b50 within comment reach.
        var eocd = -1
        var i = n - 22
        let floor = max(0, n - 22 - 65_535)
        while i >= floor {
            if d.u32(i) == 0x0605_4B50 { eocd = i; break }
            i -= 1
        }
        guard eocd >= 0 else { throw NPZError("\(file) is not a zip archive") }
        var count = Int(d.u16(eocd + 10))
        var cdOffset = Int(d.u32(eocd + 16))
        if count == 0xFFFF || cdOffset == 0xFFFF_FFFF {
            // ZIP64: the locator sits just before the classic record.
            let locator = eocd - 20
            guard locator >= 0, d.u32(locator) == 0x0706_4B50 else {
                throw NPZError("\(file): ZIP64 locator missing")
            }
            let record = Int(d.u64(locator + 8))
            guard record + 56 <= n, d.u32(record) == 0x0606_4B50 else {
                throw NPZError("\(file): ZIP64 directory record missing")
            }
            count = Int(d.u64(record + 32))
            cdOffset = Int(d.u64(record + 48))
        }
        var members: [Member] = []
        members.reserveCapacity(count)
        var p = cdOffset
        for _ in 0..<count {
            guard p + 46 <= n, d.u32(p) == 0x0201_4B50 else { throw NPZError("\(file): bad central directory") }
            let method = d.u16(p + 10)
            var compressed = Int(d.u32(p + 20))
            var uncompressed = Int(d.u32(p + 24))
            let nameLength = Int(d.u16(p + 28))
            let extraLength = Int(d.u16(p + 30))
            let commentLength = Int(d.u16(p + 32))
            var local = Int(d.u32(p + 42))
            let name = String(decoding: d[(p + 46) ..< (p + 46 + nameLength)], as: UTF8.self)
            // ZIP64 extra field: only the values saturated above are present, in order.
            var e = p + 46 + nameLength
            let end = e + extraLength
            while e + 4 <= end {
                let id = d.u16(e), size = Int(d.u16(e + 2))
                if id == 0x0001 {
                    var q = e + 4
                    if uncompressed == 0xFFFF_FFFF { uncompressed = Int(d.u64(q)); q += 8 }
                    if compressed == 0xFFFF_FFFF { compressed = Int(d.u64(q)); q += 8 }
                    if local == 0xFFFF_FFFF { local = Int(d.u64(q)) }
                }
                e += 4 + size
            }
            guard method == 0, compressed == uncompressed else {
                throw NPZError("\(file): \(name) is compressed; only stored members are read")
            }
            if name.hasSuffix(".npy") {
                members.append(Member(name: name, localHeader: local, size: uncompressed))
            }
            p += 46 + nameLength + extraLength + commentLength
        }
        return members
    }

    // MARK: - npy

    private static func npyEntry(_ d: Data, member: Member, file: String) throws -> Entry {
        let h = member.localHeader
        guard h + 30 <= d.count, d.u32(h) == 0x0403_4B50 else { throw NPZError("\(file): bad local header for \(member.name)") }
        let start = h + 30 + Int(d.u16(h + 26)) + Int(d.u16(h + 28))
        guard start + 10 <= d.count, d[start] == 0x93, d[start + 1] == 0x4E else {
            throw NPZError("\(file): \(member.name) is not .npy")
        }
        let major = d[start + 6]
        let headerLength = major == 1 ? Int(d.u16(start + 8)) : Int(d.u32(start + 8))
        let headerStart = start + (major == 1 ? 10 : 12)
        let header = String(decoding: d[headerStart ..< headerStart + headerLength], as: UTF8.self)
        guard let descr = field(header, "descr").map({ $0.trimmingCharacters(in: CharacterSet(charactersIn: "'\" ")) }),
              let shapeText = field(header, "shape")
        else { throw NPZError("\(file): \(member.name) has an unreadable header") }
        if field(header, "fortran_order")?.contains("True") == true {
            throw NPZError("\(file): \(member.name) is Fortran-ordered")
        }
        let shape = shapeText.trimmingCharacters(in: CharacterSet(charactersIn: "() "))
            .split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
        let offset = headerStart + headerLength
        let byteCount = member.size - (offset - start)
        let elements = shape.reduce(1, *)
        if let dtype = dtype(descr), elements * dtype.size != byteCount {
            throw NPZError("\(file): \(member.name) holds \(byteCount) bytes for \(shape) \(descr)")
        }
        return Entry(name: String(member.name.dropLast(4)), descr: descr, shape: shape,
                     offset: offset, byteCount: byteCount)
    }

    /// The text of `key`'s value in a `.npy` header dict.
    private static func field(_ header: String, _ key: String) -> String? {
        guard let keyRange = header.range(of: "'\(key)':") else { return nil }
        let rest = header[keyRange.upperBound...]
        if key == "shape" {
            guard let open = rest.firstIndex(of: "("), let close = rest.firstIndex(of: ")") else { return nil }
            return String(rest[open ... close])
        }
        let end = rest.firstIndex(of: ",") ?? rest.firstIndex(of: "}") ?? rest.endIndex
        return String(rest[..<end]).trimmingCharacters(in: .whitespaces)
    }

    static func dtype(_ descr: String) -> DType? {
        switch descr {
        case "<f2": .float16
        case "<f4": .float32
        case "|u1", "<u1": .uint8
        case "|i1", "<i1": .int8
        case "<i4": .int32
        case "<i8": .int64
        case "<u4": .uint32
        case "|b1": .bool
        default: nil
        }
    }
}

/// A `.npz` file that could not be read.
public struct NPZError: Error, CustomStringConvertible, Sendable {
    public let description: String
    init(_ description: String) { self.description = description }
}

private extension Data {
    func u16(_ o: Int) -> UInt16 { withUnsafeBytes { $0.loadUnaligned(fromByteOffset: o, as: UInt16.self).littleEndian } }
    func u32(_ o: Int) -> UInt32 { withUnsafeBytes { $0.loadUnaligned(fromByteOffset: o, as: UInt32.self).littleEndian } }
    func u64(_ o: Int) -> UInt64 { withUnsafeBytes { $0.loadUnaligned(fromByteOffset: o, as: UInt64.self).littleEndian } }
}
