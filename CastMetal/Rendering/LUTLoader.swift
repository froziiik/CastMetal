import Foundation
import Metal

struct ParsedCubeLUT: Sendable {
    let dimension: Int
    /// Interleaved RGBA Float32 data (`dimension^3 * 4` floats).
    let rgbaData: [Float]
}

/// Parses standard Adobe `.cube` 3D LUT files and uploads them to a Metal `type3D` texture.
enum LUTLoader {
    static func parseCube(contents: String) -> ParsedCubeLUT? {
        var dimension = 0
        var values: [Float] = []

        for rawLine in contents.split(whereSeparator: \.isNewline) {
            let trimmed = rawLine.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty || trimmed.hasPrefix("#") { continue }

            let parts = trimmed.split(whereSeparator: \.isWhitespace)
            guard !parts.isEmpty else { continue }

            if parts[0] == "LUT_3D_SIZE", parts.count >= 2, let n = Int(parts[1]), n >= 2, n <= 65 {
                dimension = n
                values.reserveCapacity(n * n * n * 4)
                continue
            }

            if parts[0] == "TITLE" || parts[0] == "DOMAIN_MIN" || parts[0] == "DOMAIN_MAX" || parts[0] == "LUT_1D_SIZE" {
                continue
            }

            if parts.count >= 3,
               let r = Float(parts[0]),
               let g = Float(parts[1]),
               let b = Float(parts[2]) {
                values.append(r)
                values.append(g)
                values.append(b)
                values.append(1.0)
            }
        }

        let expectedFloats = dimension * dimension * dimension * 4
        guard dimension >= 2, values.count == expectedFloats else {
            return nil
        }
        return ParsedCubeLUT(dimension: dimension, rgbaData: values)
    }

    static func loadTexture(fromPath path: String, device: MTLDevice) -> MTLTexture? {
        guard let contents = try? String(contentsOfFile: path, encoding: .utf8),
              let parsed = parseCube(contents: contents) else {
            return nil
        }
        return makeTexture(from: parsed, device: device)
    }

    static func makeTexture(from lut: ParsedCubeLUT, device: MTLDevice) -> MTLTexture? {
        let n = lut.dimension
        let desc = MTLTextureDescriptor()
        desc.textureType = .type3D
        desc.pixelFormat = .rgba32Float
        desc.width = n
        desc.height = n
        desc.depth = n
        desc.usage = [.shaderRead]
        desc.storageMode = .shared

        guard let texture = device.makeTexture(descriptor: desc) else { return nil }

        let bytesPerRow = n * 4 * MemoryLayout<Float>.stride
        let bytesPerImage = bytesPerRow * n

        lut.rgbaData.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            texture.replace(
                region: MTLRegionMake3D(0, 0, 0, n, n, n),
                mipmapLevel: 0,
                slice: 0,
                withBytes: base,
                bytesPerRow: bytesPerRow,
                bytesPerImage: bytesPerImage
            )
        }
        return texture
    }

    /// Creates a 2×2×2 identity 3D LUT texture used as a safe default binding when no `.cube` is loaded.
    static func makeIdentityTexture(device: MTLDevice) -> MTLTexture? {
        var rgba: [Float] = []
        rgba.reserveCapacity(2 * 2 * 2 * 4)
        for b in 0..<2 {
            for g in 0..<2 {
                for r in 0..<2 {
                    rgba.append(Float(r))
                    rgba.append(Float(g))
                    rgba.append(Float(b))
                    rgba.append(1.0)
                }
            }
        }
        return makeTexture(from: ParsedCubeLUT(dimension: 2, rgbaData: rgba), device: device)
    }
}
