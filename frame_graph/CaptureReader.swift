import Foundation

typealias Fields = [String: String]

enum Layer: String, Codable, CaseIterable, Sendable {
    case guest = "Guest", metal = "Metal", runtime = "Buffers"
}

struct Finding: Codable, Hashable, Sendable {
    enum Severity: Int, Codable, Sendable { case note, warning, error }
    let severity: Severity
    let kind: String
    let message: String
}

struct Access: Codable, Sendable {
    var resource: String
    var allocation: String
    var mode: String
    var fields: Fields = [:]   // access fields; resource metadata as defaults
    var before: URL?
    var after: URL?
    var resolution: String?
    var version: Int?
}

struct Pass: Identifiable, Codable, Sendable {
    let id: Int                // dense, 0-based index within Capture.passes
    var frame: Int
    var layer: Layer
    var kind: String
    var label: String
    var status: String
    var command: Int?
    var queue: String?
    var fields: Fields = [:]   // original pass record including pass ID, trace_path, scene etc
    var pipeline: Fields = [:]
    var operations: [Fields] = []
    var accesses: [Access] = []
    var findings: [Finding] = []
    var gpuNS: Int?
    var gpuStart: Int?
    var source: String?
    var preview: URL?
    var related: [Int] = []    // direct correlations to other layers

    var severity: Finding.Severity? { findings.max { $0.severity.rawValue < $1.severity.rawValue }?.severity }
}

struct Link: Codable, Hashable, Sendable {
    enum Kind: String, Codable, Sendable { case data, sync }
    let from: Int
    let to: Int
    let kind: Kind
    var resource: String? = nil
    var version: Int? = nil
    var evidence: String
}

struct Frame: Identifiable, Codable, Sendable {
    let id: Int
    var ids: [Int] = []
    var stages: [String: Int] = [:]
    var busyNS: Int?
    var image: URL?
    var imagePass: Int?
    var fields: Fields = [:]
}

struct Capture: Sendable {
    var url: URL
    var sources: [URL] = []
    var fields: Fields = [:]
    var notes: [String] = []
    var passes: [Pass] = []
    var links: [Link] = []
    var frames: [Int: Frame] = [:]
    var finalImage: URL?
}

struct CaptureError: LocalizedError {
    var message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

private struct CommandKey: Hashable {
    let frame: Int
    let sequence: Int
}

/// The runtime and both sidecars have separate ID spaces. Only join on explicit IDs.
struct CaptureReader {
    private var result: Capture
    private var commands: [CommandKey: Int] = [:]
    private var passIDs: [Layer: [String: Int]] = [:]
    private var resources: [Layer: [String: Fields]] = [:]
    private var attachments: [(Layer, Fields)] = []
    private var ignored: [String: Int] = [:]
    private var embedded: [Int: [String: URL]] = [:]
    private var sawRuntime = false
    private var runtimeEnded = false
    private var guestCapture = false
    private var guestEnded = false
    private var submissions = Set<CommandKey>()
    private var completions = Set<CommandKey>()
    private let folder: URL

    private init(url: URL, folder: URL) {
        result = Capture(url: url)
        self.folder = folder.resolvingSymlinksInPath()
    }

    static func open(_ url: URL) throws -> Capture {
        let isDirectory = try url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory == true
        let folder = isDirectory ? url : url.deletingLastPathComponent()
        var reader = CaptureReader(url: url, folder: folder)
        var files: [URL] = []
        if isDirectory {
            let entries = try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
            let logs = entries.filter { $0.pathExtension.lowercased() == "jsonl" }
            for name in ["frames.jsonl", "graph.jsonl", "metal.jsonl"] {
                if let file = logs.first(where: { $0.lastPathComponent == name }) { files.append(file) }
            }
            if !files.contains(where: { $0.lastPathComponent == "frames.jsonl" }) {
                let other = logs.filter { !files.contains($0) }
                if let probe = other.first(where: { $0.lastPathComponent == "probe.jsonl" }) {
                    files.insert(probe, at: 0)
                } else if files.isEmpty && other.count == 1 { files = other }
            }
            guard !files.isEmpty else {
                throw CaptureError("Choose a capture folder with frames.jsonl, probe.jsonl, graph.jsonl or metal.jsonl, or open a JSONL file directly.")
            }
        } else {
            files = [url]
        }
        reader.result.sources = files
        for file in files {
            let data = try Data(contentsOf: file, options: [.mappedIfSafe])
            try reader.read(data, file: file)
        }
        return try reader.finish()
    }

    static func decode(_ data: Data, at url: URL) throws -> Capture {
        var reader = CaptureReader(url: url, folder: url.deletingLastPathComponent())
        try reader.read(data, file: url)
        return try reader.finish()
    }

    private mutating func read(_ data: Data, file: URL) throws {
        let name = file.lastPathComponent
        var start = data.startIndex
        var line = 0
        var layer: Layer = name == "metal.jsonl" ? .metal : .guest
        while start < data.endIndex {
            let end = data[start...].firstIndex(of: 10) ?? data.endIndex
            defer { start = end + 1 }
            line += 1
            if line.isMultiple(of: 1024) { try Task.checkCancellation() }
            if end == start { continue }
            do {
                try autoreleasepool {
                    let bytes = data[start..<end]
                    guard !bytes.allSatisfy({ $0 == 13 || $0 == 32 || $0 == 9 }) else { return }
                    guard let row = try JSONSerialization.jsonObject(with: bytes) as? [String: Any],
                          let event = row["event"] as? String else { throw CaptureError("Expected an event object.") }
                    if event == "image" {
                        // Index the row, not its base64 payload. Reopen just this range on demand.
                        guard let key = row["pass"] as? Int, let owner = passIDs[layer]?[String(key)],
                              let number = row["id"] as? Int, number > 0, row["png"] is String,
                              var parts = URLComponents(url: file, resolvingAgainstBaseURL: true) else {
                            throw CaptureError("Image has no valid parent pass, ID or PNG payload.")
                        }
                        let reference = "image:\(number)"
                        guard embedded[owner]?[reference] == nil else { throw CaptureError("Duplicate image ID on pass \(key).") }
                        parts.fragment = "image:\(number):\(key):\(start):\(end - start)"
                        embedded[owner, default: [:]][reference] = parts.url
                        return
                    }
                    if event == "interval" {
                        guard let frame = row["frame"] as? Int, let stage = row["stage"] as? String,
                              let duration = row["duration_ns"] as? Int, duration >= 0 else {
                            throw CaptureError("Invalid CPU interval.")
                        }
                        try stageTime(frame, stage, duration)
                        if let cpu = row["thread_cpu_ns"] as? Int { try stageTime(frame, "thread_cpu", cpu) }
                        return
                    }
                    let fields = row.compactMapValues { value -> String? in
                        if let text = value as? String { return text }
                        if let number = value as? NSNumber { return number.stringValue }
                        guard JSONSerialization.isValidJSONObject(value),
                              let data = try? JSONSerialization.data(withJSONObject: value, options: [.sortedKeys]) else { return nil }
                        return String(decoding: data, as: UTF8.self)
                    }
                    if fields["layer"] == "metal" { layer = .metal }
                    if fields["layer"] == "guest" { layer = .guest }
                    try ingest(event, fields, layer: layer)
                }
            } catch { throw CaptureError("\(name):\(line) — \(error.localizedDescription)") }
        }
    }

    private mutating func stageTime(_ frame: Int, _ stage: String, _ amount: Int) throws {
        let current = result.frames[frame]?.stages[stage] ?? 0
        guard amount >= 0, current <= Int.max - amount else { throw CaptureError("Invalid stage duration.") }
        result.frames[frame, default: Frame(id: frame)].stages[stage] = current + amount
    }

    private mutating func ingest(_ event: String, _ row: Fields, layer: Layer) throws {
        let frame = row["frame"].flatMap(Int.init)
        let sequence = row["command"].flatMap(Int.init)
        switch event {
        case "device", "capture":
            if event == "device" { sawRuntime = true }
            if event == "capture" && layer == .guest { guestCapture = true }
            if layer != .metal, let pid = row["pid"], let old = result.fields["pid"], old != pid {
                throw CaptureError("Guest and runtime process IDs differ. Open the files individually.")
            }
            for (key, value) in row where key != "event" {
                result.fields[layer == .metal ? "metal_" + key : key] = value
            }
        case "end":
            if row["unconfirmed_displays"] != nil { runtimeEnded = true }
            if layer == .guest && row["passes"] != nil { guestEnded = true }
            for key in ["dropped", "unconfirmed_displays"] {
                if let count = row[key], count != "0" { result.notes.append("\(count) \(key.replacingOccurrences(of: "_", with: " ")) — evidence is incomplete.") }
            }
        case "submit", "command_submit", "complete", "command_complete":
            guard let frame, let sequence else { throw CaptureError("Missing frame or command sequence.") }
            let key = CommandKey(frame: frame, sequence: sequence)
            let completion = event.hasSuffix("complete")
            let unique = completion ? completions.insert(key).inserted : submissions.insert(key).inserted
            guard unique else { throw CaptureError("Duplicate \(event) for frame \(frame), command \(sequence).") }
            let id = commands[key] ?? result.passes.count
            let present = event == "submit" || event == "complete"
            if id == result.passes.count {
                commands[key] = id
                result.passes.append(Pass(id: id, frame: frame, layer: .runtime, kind: present ? "present" : "buffer",
                                          label: present ? "Present · \(sequence)" : "Command \(sequence)",
                                          status: "submitted", command: sequence))
            }
            guard (result.passes[id].kind == "present") == present else {
                throw CaptureError("Inconsistent command type for frame \(frame), command \(sequence).")
            }
            if completion {
                switch row["ok"] {
                case "1": result.passes[id].status = "completed"
                case "0": result.passes[id].status = "failed"
                default: result.passes[id].status = "unconfirmed"
                }
                result.passes[id].fields["completed_ns"] = row["ts_ns"]
                if let start = row["gpu_start_ns"].flatMap(Int.init), let end = row["gpu_end_ns"].flatMap(Int.init),
                   start > 0, end >= start {
                    result.passes[id].gpuStart = start
                    result.passes[id].gpuNS = end - start
                    result.passes[id].source = "Live · Metal command buffer"
                }
            } else {
                result.passes[id].fields["submitted_ns"] = row["ts_ns"]
                if present { result.frames[frame, default: Frame(id: frame)].fields.merge(row) { _, value in value } }
            }
            result.passes[id].fields.merge(row.filter { $0.key != "ts_ns" && $0.key != "event" }) { _, value in value }
        case "display", "miss":
            guard let frame else { throw CaptureError("Missing display frame.") }
            result.frames[frame, default: Frame(id: frame)].fields["display"] = event
            result.frames[frame]?.fields["display_event_ns"] = row["ts_ns"]
        case "pass":
            guard let key = row["pass"], passIDs[layer]?[key] == nil else { throw CaptureError("Missing or duplicate pass ID.") }
            let id = result.passes.count
            passIDs[layer, default: [:]][key] = id
            let kind = row["type"] ?? "unknown"
            let label = row["label"] ?? "\(kind.capitalized) \(key)"
            let pass = Pass(id: id, frame: frame ?? -1, layer: layer, kind: kind, label: label,
                            status: row["status"] ?? "unknown", command: sequence, queue: row["queue"], fields: row)
            result.passes.append(pass)
        case "resource":
            guard let id = row["id"] else { throw CaptureError("Missing resource ID.") }
            resources[layer, default: [:]][id] = row
        case "access", "gpu_profile", "pipeline", "operation", "sync", "warning", "error":
            attachments.append((layer, row))
        case "route_start", "route_end": result.fields[event] = row["ts_ns"]
        case "memory": break
        default: ignored[event, default: 0] += 1
        }
    }

    private func image(_ path: String?, pass: Int? = nil) -> URL? {
        guard let path, !path.isEmpty, !path.hasPrefix("/") else { return nil }
        if path.hasPrefix("image:"), let pass { return embedded[pass]?[path] }
        let file = folder.appendingPathComponent(path).standardizedFileURL.resolvingSymlinksInPath()
        guard file.path.hasPrefix(folder.path + "/"),
              (try? file.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true else { return nil }
        return file
    }

    private mutating func attach(_ layer: Layer, _ row: Fields) throws {
        guard let event = row["event"] else { return }
        if event == "sync" {
            guard let from = row["from"].flatMap({ passIDs[layer]?[$0] }),
                  let to = row["to"].flatMap({ passIDs[layer]?[$0] }), from != to else {
                ignored["unresolved sync", default: 0] += 1
                return
            }
            result.links.append(Link(from: from, to: to, kind: .sync, evidence: row["evidence"] ?? "Explicit synchronization"))
            return
        }
        guard let id = row["pass"].flatMap({ passIDs[layer]?[$0] }) else {
            if event == "warning" || event == "error" { result.notes.append(row["message"] ?? row["kind"] ?? event) }
            else { ignored["unresolved \(event)", default: 0] += 1 }
            return
        }
        let extra = row.filter { !["event", "pass", "frame", "command", "layer"].contains($0.key) }
        switch event {
        case "operation": result.passes[id].operations.append(extra)
        case "pipeline": result.passes[id].pipeline.merge(extra) { _, value in value }
        case "access":
            guard let key = row["resource"], let mode = row["access"] else { throw CaptureError("Incomplete access for pass \(id).") }
            let fields = (resources[layer]?[key] ?? [:]).merging(extra) { _, view in view }
            let allocation = fields["allocation"] ?? key
            var access = Access(resource: key, allocation: allocation, mode: mode, fields: fields)
            access.before = image(fields["before"], pass: id)
            access.after = image(fields["after"] ?? fields["preview"], pass: id)
            result.passes[id].accesses.append(access)
            if (mode.contains("write") || fields["attachment"] != nil), result.passes[id].preview == nil {
                result.passes[id].preview = access.after
            }
        case "gpu_profile":
            guard let duration = row["duration_ns"].flatMap(Int.init), duration >= 0 else {
                ignored["invalid profile", default: 0] += 1
                return
            }
            let start = row["start_ns"].flatMap(Int.init)
            result.passes[id].gpuNS = duration
            if let start, start >= 0, start <= Int.max - duration { result.passes[id].gpuStart = start }
            result.passes[id].source = row["source"] ?? "Unspecified profile"
            for (key, value) in extra { result.passes[id].fields["profile_" + key] = value }
        default:
            let kind = row["kind"] ?? event
            let info = extra.keys.sorted().filter { $0 != "kind" }.map { "\($0): \(extra[$0]!)" }.joined(separator: " · ")
            result.passes[id].findings.append(Finding(severity: event == "error" ? .error : .warning,
                                                     kind: kind, message: info.isEmpty ? kind : info))
        }
    }

    // The guest recorder repeats the retirement receipt on each operation.
    // Recover one buffer per command when telemetry is absent. Its clock and
    // outcome belong to the buffer, never to the individual operations.
    private mutating func recoverReceipts() throws {
        for id in result.passes.indices {
            let pass = result.passes[id]
            guard pass.layer == .guest, let sequence = pass.command,
                  let status = pass.fields["command_status"], ["completed", "failed"].contains(status) else { continue }
            let key = CommandKey(frame: pass.frame, sequence: sequence)
            if completions.contains(key) { continue }
            let buffer = commands[key] ?? result.passes.count
            if buffer == result.passes.count {
                commands[key] = buffer
                result.passes.append(Pass(id: buffer, frame: pass.frame, layer: .runtime, kind: "buffer",
                                          label: "Command \(sequence)", status: status, command: sequence, queue: pass.queue))
            }
            let existing = result.passes[buffer].status
            guard existing == "submitted" || existing == status else {
                throw CaptureError("Inconsistent receipts for frame \(pass.frame), command \(sequence).")
            }
            result.passes[buffer].status = status
            result.passes[buffer].fields["receipt"] = "Guest command retirement"
            result.passes[buffer].fields["completed_ns"] = pass.fields["command_retired_ns"]
            if status == "completed", let start = pass.fields["command_gpu_start_ns"].flatMap(Int.init),
               let end = pass.fields["command_gpu_end_ns"].flatMap(Int.init), start > 0, end > start {
                if let recorded = result.passes[buffer].gpuStart,
                   recorded != start || result.passes[buffer].gpuNS != end - start {
                    throw CaptureError("Conflicting intervals for frame \(pass.frame), command \(sequence).")
                }
                result.passes[buffer].gpuStart = start
                result.passes[buffer].gpuNS = end - start
                result.passes[buffer].source = "Live · Metal command buffer"
            }
        }
    }

    private mutating func correlate(_ id: Int) {
        // A compute encoder may change pipelines between dispatches. Keep the
        // ordered commands and show distinct shaders in the encoder summary.
        if !result.passes[id].operations.isEmpty {
            for stage in ["vs", "ps", "cs"] {
                var seen = Set<String>()
                let names = result.passes[id].operations.compactMap { $0[stage] }.filter { seen.insert($0).inserted }
                if !names.isEmpty { result.passes[id].pipeline[stage] = names.joined(separator: ", ") }
            }
        }
        let pass = result.passes[id]
        if pass.layer != .runtime, let command = pass.command,
           let buffer = commands[CommandKey(frame: pass.frame, sequence: command)] {
            result.passes[id].related.append(buffer)
            result.passes[buffer].related.append(id)
            let status = result.passes[buffer].status
            result.passes[id].fields["buffer_status"] = status
            if status == "failed", ["completed", "executed", "succeeded", "success"].contains(pass.status) {
                result.passes[id].status = "unconfirmed"
                result.passes[id].findings.append(Finding(severity: .error, kind: "conflicting_outcome",
                        message: "Pass reports success but its command buffer failed. Output is uncertain."))
            } else if pass.status == "encoded", status == "completed" || status == "failed" {
                result.passes[id].fields["encoding"] = pass.status
                result.passes[id].status = status
            }
        }
        if pass.layer == .metal, let guest = pass.fields["guest_pass"].flatMap({ passIDs[.guest]?[$0] }),
           result.passes[guest].frame == pass.frame, result.passes[guest].command == pass.command {
            result.passes[id].related.append(guest)
            result.passes[guest].related.append(id)
        }
        let status = result.passes[id].status
        let incomplete = ["submitted", "unconfirmed", "unknown"].contains(status)
        let skipped = ["skipped", "deferred"].contains(status)
        if incomplete || skipped || ["failed", "refused", "unsupported"].contains(status) {
            let detail = incomplete ? "Successful completion is not confirmed." : "Recorded outcome: \(status)."
            result.passes[id].findings.append(Finding(severity: skipped || incomplete ? .warning : .error,
                                                     kind: status, message: pass.fields["reason"] ?? detail))
        }
        result.frames[pass.frame, default: Frame(id: pass.frame)].ids.append(id)
        if let message = pass.fields["image_note"] {
            result.passes[id].findings.append(Finding(severity: .note, kind: "Capture image", message: message))
        }
        // A stored attachment is not necessarily the compositor's output. Only an explicit
        // image from a presentation is eligible, never the last draw or a run-wide dump.
        guard pass.kind == "present", let path = pass.fields["frame_image"],
              status == "completed" || (pass.layer == .metal && status == "encoded") else { return }
        guard let url = image(path, pass: id) else {
            result.passes[id].findings.append(Finding(severity: .warning, kind: "Missing frame image",
                                                       message: "Could not resolve \(path) for this presentation."))
            return
        }
        result.passes[id].preview = url
        // Unlabeled traces may contain more than one frame. Keep the individual previews.
        guard pass.frame >= 0 else { return }
        if let previous = result.frames[pass.frame]?.imagePass {
            let old = result.passes[previous]
            // Prefer a live composition to its replay and keep multiple presentations in the strip.
            if old.layer == .guest && pass.layer != .guest { return }
            if old.layer == pass.layer, let a = old.command, let b = pass.command, a > b { return }
        }
        result.frames[pass.frame]?.image = url
        result.frames[pass.frame]?.imagePass = id
    }

    private mutating func finish() throws -> Capture {
        guard !result.passes.isEmpty else { throw CaptureError("No guest passes, Metal commands or runtime buffers found.") }
        for id in result.passes.indices {
            guard let path = result.passes[id].fields["preview"] else { continue }
            let url = image(path, pass: id)
            result.passes[id].preview = url
            if url == nil { ignored["missing preview", default: 0] += 1 }
        }
        for (layer, row) in attachments { try attach(layer, row) }
        attachments.removeAll()
        try recoverReceipts()
        for id in result.passes.indices { correlate(id) }
        if passIDs.isEmpty {
            result.notes.append("Command buffers only. Open a folder with graph.jsonl or metal.jsonl to investigate individual passes and resources.")
        }
        if guestCapture && !guestEnded { result.notes.append("Guest sidecar has no end record. More work may be missing.") }
        if sawRuntime && !runtimeEnded { result.notes.append("Telemetry has no end record. This capture may be incomplete.") }
        for key in ignored.keys.sorted() { result.notes.append("Skipped \(ignored[key]!) \(key) records.") }
        result.finalImage = image("final.ppm") ?? image("final.png")
        for number in Array(result.frames.keys) {
            let ids = result.frames[number]!.ids
            let spans = ids.compactMap { id -> Range<Int>? in
                let pass = result.passes[id]
                guard pass.layer == .runtime, let start = pass.gpuStart, let duration = pass.gpuNS else { return nil }
                return start..<(start + duration)
            }.sorted { $0.lowerBound < $1.lowerBound }
            var end = 0, busy = 0
            for span in spans {
                busy += max(0, span.upperBound - max(span.lowerBound, end))
                end = max(end, span.upperBound)
            }
            if !spans.isEmpty { result.frames[number]?.busyNS = busy }
        }
        try Task.checkCancellation()
        ResourceFlow.analyze(&result)
        return result
    }
}
