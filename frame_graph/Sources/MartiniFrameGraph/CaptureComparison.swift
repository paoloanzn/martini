import CoreGraphics
import Foundation

struct Difference: Codable, Sendable {
    var id: Int?
    var referenceID: Int?
    var changes: [String]
    var label: String
}

struct Comparison: Codable, Sendable {
    var differences: [Difference] = []
    var notes: [String] = []
    var overlappingWork: [String] = []

    static func change(from before: Int, to after: Int) -> String {
        let scale = TimeScale(max(before, after))
        let delta = after - before
        let resolution = [before, after, abs(delta)].filter { $0 > 0 }.min()
        let pair = scale.text(before, resolution: resolution) + " → " + scale.text(after, resolution: resolution)
        guard delta != 0 else { return pair }
        let signed = (delta > 0 ? "+" : "") + scale.text(delta, resolution: resolution)
        return pair + " (" + signed + ")"
    }

    private static func countChange(_ before: String?, _ after: String?, pixels: Bool = false) -> String {
        let unit = pixels ? " px" : ""
        func value(_ raw: String?) -> String {
            guard let raw else { return "unavailable" }
            return (pixels ? raw : Int(raw)?.formatted() ?? raw) + unit
        }
        let pair = value(before) + " → " + value(after)
        guard let a = before.flatMap(Int.init), let b = after.flatMap(Int.init), a >= 0, b >= 0 else { return pair }
        return pair + " (" + (b - a).formatted(.number.sign(strategy: .always())) + unit + ")"
    }

    private struct Role: Hashable {
        let layer: Layer
        let kind: String
        let identity: [String]
        let bindings: [[String]]

        init(_ pass: Pass, precise: Bool) {
            layer = pass.layer
            kind = pass.kind
            if let stable = pass.fields["stable_id"], !stable.isEmpty {
                // A stable capture-defined identity survives changes to the bindings themselves.
                identity = ["stable", stable]
                bindings = []
                return
            }
            var keys = ["role", pass.fields["scene"] ?? ""]
            if precise {
                keys += ["vs", "ps", "cs", "vertex", "fragment", "compute"].map { pass.pipeline[$0] ?? "" }
                if let label = pass.fields["label"] { keys.append(label) }
            }
            identity = keys
            bindings = pass.accesses.map { access in
                [access.fields["requested_access"] ?? access.mode] + ["stage", "slot", "attachment", "role"].map { access.fields[$0] ?? "" }
            }.sorted { $0.lexicographicallyPrecedes($1) }
        }
    }

    /// Candidate and reference IDs belong to different runs. Never join on numeric order,
    /// GPU addresses, command sequence or view IDs. Repeated indistinguishable work stays unmatched.
    static func compare(_ candidate: Capture, frame: Int, to reference: Capture, referenceFrame: Int) throws -> Comparison {
        guard let current = candidate.frames[frame], let baseline = reference.frames[referenceFrame] else {
            throw CaptureError("The selected frame is missing from one capture.")
        }
        var report = Comparison()
        let ids = current.ids
        var unmatched = Set(baseline.ids)
        var pairs: [Int: Int] = [:]
        for precise in [true, false] {
            let candidates = Dictionary(grouping: ids.filter { pairs[$0] == nil }) { Role(candidate.passes[$0], precise: precise) }
            let references = Dictionary(grouping: unmatched) { Role(reference.passes[$0], precise: precise) }
            for (key, members) in candidates where members.count == 1 {
                if let choices = references[key], choices.count == 1 {
                    pairs[members[0]] = choices[0]
                    unmatched.remove(choices[0])
                }
            }
        }
        let after = ProfileWindow(candidate, frame: frame, scope: .frame)
        let before = ProfileWindow(reference, frame: referenceFrame, scope: .frame)
        if !before.anchors.isEmpty && !after.anchors.isEmpty {
            report.notes.append("Frame duration: \(change(from: before.duration, to: after.duration)).")
        }
        func timingNotes(_ old: [String: Int], _ new: [String: Int]) -> [String] {
            old.keys.sorted().compactMap { key in
                guard let a = old[key], let b = new[key] else { return nil }
                return "\(key): \(change(from: a, to: b))."
            }
        }
        if let a = after.encodingCPU, let b = before.encodingCPU {
            report.notes.append("Encoding CPU: \(change(from: b, to: a)).")
        }
        let oldFrame = before.wallTimes, newFrame = after.wallTimes
        report.notes += timingNotes(oldFrame, newFrame)
        let oldWindow = ProfileWindow(reference, frame: referenceFrame, scope: .window(1)).wallTimes
        let newWindow = ProfileWindow(candidate, frame: frame, scope: .window(1)).wallTimes
        if oldWindow != oldFrame || newWindow != newFrame {
            report.overlappingWork = timingNotes(oldWindow, newWindow)
        }
        report.notes.append("\(pairs.count.formatted()) unique matches · \((ids.count - pairs.count).formatted()) unmatched here · \(unmatched.count.formatted()) unmatched in reference. Repeated roles may be ambiguous.")
        if before.incomplete || after.incomplete { report.notes.append("Incomplete timing coverage. Missing events can change the comparison.") }
        if current.fields["draws"] != baseline.fields["draws"] {
            report.notes.append("Submitted draws: " + countChange(baseline.fields["draws"], current.fields["draws"]) + ".")
        }
        var firstImage: String?
        for id in ids {
            try Task.checkCancellation()
            let pass = candidate.passes[id]
            guard let match = pairs[id] else {
                report.differences.append(Difference(id: id, changes: ["No unique reference match"], label: pass.label))
                continue
            }
            let old = reference.passes[match]
            var changes: [String] = []
            if old.status != pass.status { changes.append("Outcome: \(old.status) → \(pass.status)") }
            for key in Set(old.pipeline.keys).union(pass.pipeline.keys).sorted() where old.pipeline[key] != pass.pipeline[key] {
                changes.append("\(key): \(old.pipeline[key] ?? "—") → \(pass.pipeline[key] ?? "—")")
            }
            if signature(old) != signature(pass) { changes.append("Binding layout, formats, ranges or attachment actions changed") }
            for key in ["width", "height", "draws", "dispatches", "pipeline_changes"] where pass.fields[key] != old.fields[key] {
                let label = key.replacingOccurrences(of: "_", with: " ").capitalized
                changes.append(label + ": " + countChange(old.fields[key], pass.fields[key], pixels: key == "width" || key == "height"))
            }
            let lhs = pictures(old), rhs = pictures(pass)
            if lhs.keys.sorted() != rhs.keys.sorted() { changes.append("Preview availability changed") }
            for role in lhs.keys.sorted() {
                guard let a = lhs[role], let b = rhs[role] else { continue }
                if let delta = autoreleasepool(invoking: { pixelChange(a, b) }) {
                    changes.append("\(role): \(delta)")
                    if firstImage == nil && delta != "couldn’t compare images" { firstImage = pass.label }
                }
            }
            if let a = old.gpuNS, let b = pass.gpuNS, a != b, old.source == pass.source {
                changes.append("GPU: \(change(from: a, to: b)) · \(pass.source ?? "unspecified")")
            }
            if !changes.isEmpty { report.differences.append(Difference(id: id, referenceID: match, changes: changes, label: pass.label)) }
        }
        for id in unmatched.sorted() {
            report.differences.append(Difference(referenceID: id, changes: ["No unique candidate match"], label: reference.passes[id].label))
        }
        if let label = firstImage { report.notes.append("First differing matched image: \(label). History or scene changes may also explain a difference.") }
        if let a = baseline.image, let b = current.image {
            report.notes.append("Composed frame \(referenceFrame) → \(frame): \(pixelChange(a, b) ?? "same pixels").")
        } else if let a = reference.finalImage, let b = candidate.finalImage {
            report.notes.append("Run output (not frame-specific): \(pixelChange(a, b) ?? "same pixels").")
        }
        return report
    }

    private static func signature(_ pass: Pass) -> [[String]] {
        let keys = ["stage", "slot", "attachment", "role", "type", "width", "height", "format", "mip", "slice", "offset", "length", "load", "store", "label"]
        return pass.accesses.map { access in [access.mode] + keys.map { access.fields[$0] ?? "" } }
            .sorted { $0.lexicographicallyPrecedes($1) }
    }

    private static func pictures(_ pass: Pass) -> [String: URL] {
        var images: [String: URL] = [:]
        if let url = pass.preview { images["Output"] = url }
        for access in pass.accesses {
            let role = ["stage", "slot", "attachment", "role"].compactMap { key in access.fields[key].map { key + " " + $0 } }.joined(separator: " ")
            guard !role.isEmpty else { continue }
            if let url = access.after, url != pass.preview { images[role] = url }
            if let url = access.before { images[role + " before"] = url }
        }
        return images
    }

    private static func pixelChange(_ a: URL, _ b: URL) -> String? {
        guard let first = PreviewDecoder.image(a, maxPixels: nil), let second = PreviewDecoder.image(b, maxPixels: nil) else { return "couldn’t compare images" }
        let w = first.width, h = first.height
        guard w == second.width && h == second.height else { return "dimensions changed" }
        guard w > 0, h > 0, w <= 64_000_000 / h else { return "couldn’t compare images" }
        func raster(_ image: CGImage) -> [UInt32]? {
            var pixels = [UInt32](repeating: 0, count: w * h)
            let drew = pixels.withUnsafeMutableBytes { bytes in
                guard let context = CGContext(data: bytes.baseAddress, width: w, height: h, bitsPerComponent: 8,
                                              bytesPerRow: w * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                              bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return false }
                context.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
                return true
            }
            return drew ? pixels : nil
        }
        guard let lhs = raster(first), let rhs = raster(second) else { return "couldn’t compare images" }
        var count = 0
        for index in lhs.indices where lhs[index] != rhs[index] { count += 1 }
        return count == 0 ? nil : "\(count.formatted()) of \(lhs.count.formatted()) sRGB pixels differ"
    }
}
