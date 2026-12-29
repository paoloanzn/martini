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

    // The translated shader path is independent of whether the dispatch ran.
    var rayPath: String? {
        guard layer == .guest else { return nil }
        switch fields["ray_path"] {
        case "empty_node": return "Empty node (miss only)"
        case "software": return "Software"
        case "metal": return "Metal"
        case "synthetic": return "Synthetic"
        default: return nil
        }
    }

    var dispatchCheck: DispatchCheck? {
        guard layer == .guest, kind == "compute", label == "dispatch", fields["gpu_empty_prefix"] == "1" else { return nil }
        if status == "skipped" { return .skipped }
        guard let grid = indirectGrid else { return .unverified }
        return grid.isEmpty ? .verified : .mismatch
    }

    var indirectGrid: IndirectGrid? {
        guard layer == .guest, status == "completed", fields["metal_groups_x"] != nil,
              pipeline["indirect"] == "1", pipeline["limit"] == "1" else { return nil }
        let operation: IndirectGrid.Operation
        switch (kind, label) {
        case ("render", "mesh"): operation = .mesh
        case ("compute", "dispatch"): operation = .compute
        default: return nil
        }
        func axis(_ key: String) -> UInt32? {
            guard let value = fields[key], value.utf8.allSatisfy({ (48...57).contains($0) }) else { return nil }
            return UInt32(value)
        }
        guard let x = axis("metal_groups_x"), let y = axis("metal_groups_y"), let z = axis("metal_groups_z") else { return nil }
        return IndirectGrid(operation: operation, x: x, y: y, z: z)
    }
}

enum DispatchCheck: String, CaseIterable, Sendable {
    case skipped = "Skipped"
    case verified = "Verified empty"
    case mismatch = "Unexpected live grid"
    case unverified = "Grid unavailable"
}

struct IndirectGrid: Sendable {
    enum Operation: String, CaseIterable, Sendable { case mesh = "Mesh", compute = "Compute" }
    struct Count: Sendable, Equatable {
        var empty = 0
        var measured = 0
    }
    let operation: Operation
    let x, y, z: UInt32
    var isEmpty: Bool { x == 0 || y == 0 || z == 0 }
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

struct TraceSpan: Sendable {
    enum Track: Int, Sendable { case cpu, gpu, gap, stage, queue, operation, detail, memory, guest }
    let track: Track
    let title: String
    let frame: Int
    let start: Int
    let end: Int
    var thread = 0
    var command: Int?
    var pass: Int?
    var cpu: Int?
    var amount: Int?
    var stack: [String] = []
    var length: Int { end - start }
    var startup: Bool { title == "loading" || title == "startup" || title == "first_frame" }
    var name: String {
        switch title {
        case "guest_cpu": return "Guest CPU"
        case "metal_bytes": return "Metal memory"
        case "process_bytes": return "Process memory"
        case "pending_bytes": return "Pending bytes"
        case "uploaded_bytes": return "Uploaded bytes"
        case "missing_gpu": return "Missing GPU samples"
        case "cache_hits": return "Reused slots"
        case "cache_misses": return "Rescanned slots"
        case "descriptor_scan": return "Descriptor scan"
        default:
            if title.hasPrefix("gpu_") { return "GPU " + title.dropFirst(4).capitalized }
            return title.contains("_") || title == title.lowercased() ? title.replacingOccurrences(of: "_", with: " ").capitalized : title
        }
    }
    var waiting: Bool { ["wait", "fence", "lock", "pacing", "guest_wait", "guest_lock", "semaphore"].contains(title) }
}

struct Capture: Sendable {
    var spans: [TraceSpan] = []
    var frameRanges: [Int: Range<Int>] = [:]
    var overhead: Fields = [:]
    var missingGPU = 0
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
        var stacks: [Int: [String]] = [:]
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
                    if event == "profile" {
                        guard let frame = row["frame"] as? Int, let stage = row["stage"] as? String,
                              let start = row["start_ns"] as? Int, let end = row["ts_ns"] as? Int,
                              start >= 0, end >= start else { throw CaptureError("Invalid profiling interval.") }
                        if stage == "missing_gpu" {
                            let missing = row["amount"] as? Int ?? 1
                            guard missing > 0, missing <= Int.max - result.missingGPU else { throw CaptureError("Invalid GPU sample count.") }
                            result.missingGPU += missing
                            return
                        }
                        var stack: [String] = []
                        if let names = row["stack"] as? [String] {
                            stack = Array(names.prefix(96))
                        }
                        if let id = row["stack_id"] as? Int {
                            if let existing = stacks[id] {
                                guard stack.isEmpty else { throw CaptureError("Duplicate profiler stack definition.") }
                                stack = existing
                            } else {
                                guard id > 0, stacks.count < 16384, !stack.isEmpty else {
                                    throw CaptureError("Invalid profiler stack reference.")
                                }
                                stacks[id] = stack
                            }
                        }
                        let gpu = stage.hasPrefix("gpu_")
                        let memory = ["allocation", "release", "transfer", "cache_hits", "cache_misses"].contains(stage)
                        let command = (row["command"] as? Int).flatMap { $0 > 0 ? $0 : nil }
                        result.spans.append(TraceSpan(track: gpu ? .stage : stage == "guest_cpu" ? .guest : memory ? .memory : .detail,
                            title: stage, frame: frame, start: start, end: end,
                            thread: gpu ? 0 : row["thread"] as? Int ?? 0, command: command,
                            cpu: gpu || start == end ? nil : row["cpu_ns"] as? Int,
                            amount: row["amount"] as? Int, stack: stack))
                        return
                    }
                    if event == "interval" {
                        guard let frame = row["frame"] as? Int, let stage = row["stage"] as? String,
                              let duration = row["duration_ns"] as? Int, duration >= 0 else {
                            throw CaptureError("Invalid CPU interval.")
                        }
                        if let end = row["ts_ns"] as? Int, end >= duration {
                            result.spans.append(TraceSpan(track: .cpu, title: stage, frame: frame,
                                start: end - duration, end: end, thread: row["thread"] as? Int ?? 0,
                                command: row["command"] as? Int, cpu: row["thread_cpu_ns"] as? Int))
                        }
                        try stageTime(frame, stage, duration)
                        if let cpu = row["thread_cpu_ns"] as? Int { try stageTime(frame, "thread_cpu", cpu) }
                        return
                    }
                    var fields = row.compactMapValues { value -> String? in
                        if let text = value as? String { return text }
                        if let number = value as? NSNumber { return number.stringValue }
                        guard JSONSerialization.isValidJSONObject(value),
                              let data = try? JSONSerialization.data(withJSONObject: value, options: [.sortedKeys]) else { return nil }
                        return String(decoding: data, as: UTF8.self)
                    }
                    // JSON booleans also bridge to NSNumber, where false looks
                    // like a measured zero. Keep them out of dispatch counts.
                    if event == "pass" {
                        for key in ["metal_groups_x", "metal_groups_y", "metal_groups_z", "gpu_empty_prefix"] {
                            if let value = row[key] as? NSNumber, CFGetTypeID(value) == CFBooleanGetTypeID() {
                                fields[key] = value.boolValue ? "true" : "false"
                            }
                        }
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
        case "overhead":
            result.overhead = row
            if let lost = row["lost"], lost != "0" { result.notes.append("\(lost) profiler events dropped. Timing coverage is incomplete.") }
        case "memory":
            if let time = row["ts_ns"].flatMap(Int.init), time >= 0 {
                for key in ["metal_bytes", "process_bytes", "pending_bytes", "uploaded_bytes"] {
                    if let bytes = row[key].flatMap(Int.init), bytes >= 0 {
                        result.spans.append(TraceSpan(track: .memory, title: key, frame: 0, start: time, end: time, amount: bytes))
                    }
                }
            }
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
        if result.missingGPU > 0 { result.notes.append("\(result.missingGPU.formatted()) GPU measurements unavailable. Command-level timing may still be present.") }
        if guestCapture && !guestEnded { result.notes.append("Guest sidecar has no end record. More work may be missing.") }
        if sawRuntime && !runtimeEnded { result.notes.append("Telemetry has no end record. This capture may be incomplete.") }
        for key in ignored.keys.sorted() { result.notes.append("Skipped \(ignored[key]!.formatted()) \(key) records.") }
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
        for pass in result.passes {
            if pass.layer == .runtime, let begin = pass.gpuStart, let duration = pass.gpuNS, duration > 0 {
                let queue = pass.fields["queue"].flatMap(Int.init) ?? 0
                if let sent = pass.fields["submitted_ns"].flatMap(Int.init), sent >= 0, sent < begin {
                    result.spans.append(TraceSpan(track: .queue, title: "submitted", frame: pass.frame, start: sent,
                        end: begin, thread: queue, command: pass.command, pass: pass.id))
                }
                result.spans.append(TraceSpan(track: .gpu, title: pass.label, frame: pass.frame, start: begin,
                    end: begin + duration, thread: queue, command: pass.command, pass: pass.id))
            } else if pass.layer == .guest, let start = pass.fields["ts_ns"].flatMap(Int.init),
                      let end = pass.fields["end_ns"].flatMap(Int.init), start >= 0, end >= start {
                result.spans.append(TraceSpan(track: .operation, title: pass.label, frame: pass.frame,
                    start: start, end: end, command: pass.command, pass: pass.id, cpu: pass.fields["cpu_ns"].flatMap(Int.init)))
            }
        }
        // The sidebar and timeline share one elapsed range per frame. Background
        // samples can overlap that range but must not extend it.
        for i in result.spans.indices {
            let span = result.spans[i]
            if span.pass == nil, let key = span.command {
                result.spans[i].pass = commands[CommandKey(frame: span.frame, sequence: key)]
            }
            guard span.track != .memory, span.track != .guest, !span.startup else { continue }
            let bounds = result.frameRanges[span.frame] ?? span.start..<span.end
            result.frameRanges[span.frame] = min(bounds.lowerBound, span.start)..<max(bounds.upperBound, span.end)
        }
        result.frameRanges = result.frameRanges.filter { !$0.value.isEmpty }
        result.spans.sort { $0.start == $1.start ? $0.end > $1.end : $0.start < $1.start }
        ResourceFlow.analyze(&result)
        return result
    }
}

/// One continuous gap between recorded GPU commands. Keep the breakdown on
/// the window so captures with millions of ordinary spans pay no storage cost.
struct CommandGap: Sendable {
    enum Activity: String, CaseIterable, Sendable {
        case encoding = "Encoding only"
        case pending = "Work pending"
        case neither = "Neither visible"
    }

    let before: Int
    let after: Int
    private(set) var segments: [(time: Range<Int>, activity: Activity)] = []
    private(set) var durations: [Activity: Int] = [:]

    // Both unions and the gaps are chronological. Consume each range once.
    // If submission and encoding overlap, charge the time to pending work.
    init(before: Int, after: Int, range: Range<Int>, queued: inout ArraySlice<Range<Int>>,
         cpu: inout ArraySlice<Range<Int>>) {
        self.before = before
        self.after = after
        var start = range.lowerBound
        while start < range.upperBound {
            while let next = queued.first, next.upperBound <= start { queued.removeFirst() }
            while let next = cpu.first, next.upperBound <= start { cpu.removeFirst() }
            let activity: Activity
            var end = range.upperBound
            if let pending = queued.first, pending.contains(start) {
                activity = .pending
                end = min(end, pending.upperBound)
            } else {
                if let pending = queued.first { end = min(end, pending.lowerBound) }
                if let encoding = cpu.first, encoding.contains(start) {
                    activity = .encoding
                    end = min(end, encoding.upperBound)
                } else {
                    activity = .neither
                    if let encoding = cpu.first { end = min(end, encoding.lowerBound) }
                }
            }
            segments.append((start..<end, activity))
            durations[activity, default: 0] += end - start
            start = end
        }
    }

    var title: String {
        guard durations.count == 1 else { return "GPU command gap" }
        switch segments[0].activity {
        case .encoding: return "Encoding in progress"
        case .pending: return "Submitted work pending"
        case .neither: return "No encoding or pending work visible"
        }
    }

    var summary: String {
        Activity.allCases.compactMap { activity in
            let label = activity == .neither ? "No encoding or pending work" : activity.rawValue
            return durations[activity].map { "\(label) \(timing($0))" }
        }.joined(separator: " · ")
    }
}

/// Time is in live host uptime. A replay duration can be compared in the cost
/// list, but must never fill a hole in a live command stream.
struct ProfileWindow: Sendable {
    struct Lane: Sendable {
        var name: String
        var track: TraceSpan.Track
        var ids: [Int]
        var level: Int
    }
    struct Edge: Hashable, Sendable {
        let from: Int
        let to: Int
        let reason: String
    }
    struct Anchor: Sendable { let frame: Int; let time: Int }
    var anchors: [Anchor] = []
    var spans: [TraceSpan] = []
    var lanes: [Lane] = []
    var gaps: [Int] = []
    var gapDetails: [Int: CommandGap] = [:]
    var indirectGrids: [IndirectGrid.Operation: IndirectGrid.Count] = [:]
    var dispatchChecks: [DispatchCheck: Int] = [:]
    var links: [Edge] = []
    var chain: [Int] = []
    var findings: [String] = []
    var begin = 0, end = 0, gpu = 0, encoding = 0, overlap = 0, wait = 0
    var duration: Int { max(1, end - begin) }
    var encodingCPU: Int?
    var incomplete = false
    var guestThreads: Set<Int> = []
    var ranking: [Int] = []
    var samples: [[String]] = []

    func visibleRange(_ span: TraceSpan) -> Range<Int> {
        (span.start..<span.end).clamped(to: begin..<end)
    }

    // Keep comparisons and human-readable reports on the same clocks as Tracks.
    var wallTimes: [String: Int] {
        var times: [String: Int] = [:]
        if encoding > 0 { times["Encoding wall time"] = encoding }
        if gpu > 0 { times["GPU commands"] = gpu }
        if encoding > 0 && gpu > 0 { times["Encoding and GPU overlap"] = overlap }
        if wait > 0 { times["Waits"] = wait }
        if let longest = gaps.first { times["Longest recorded GPU gap"] = spans[longest].length }
        return times
    }

    private static func union(_ spans: [TraceSpan], _ bounds: Range<Int>) -> [Range<Int>] {
        var out: [Range<Int>] = []
        for span in spans {
            let start = max(bounds.lowerBound, span.start), end = min(bounds.upperBound, span.end)
            guard end > start else { continue }
            if let last = out.last, last.upperBound >= start {
                out[out.count - 1] = last.lowerBound..<max(last.upperBound, end)
            } else { out.append(start..<end) }
        }
        return out
    }

    enum Scope: Hashable, Sendable {
        case frame
        case window(Int)
    }

    // JSONL window metrics and --profile measure elapsed time, including other
    // work in flight even when just one frame defines the window.
    init(_ capture: Capture, frame: Int, count: Int) {
        self.init(capture, frame: frame, scope: .window(count))
    }

    init(_ capture: Capture, frame: Int, scope: Scope) {
        incomplete = capture.missingGPU > 0 || capture.notes.contains { $0.contains("dropped") || $0.contains("incomplete") }
        let selected: Set<Int>
        switch scope {
        case .frame:
            selected = [frame]
        case .window(let count):
            guard count > 0 else { return }
            selected = Set(capture.frames.keys.filter { $0 >= frame && capture.frames[$0]?.ids.isEmpty == false }.sorted().prefix(count))
        }
        // A grid belongs to one guest pass. Keep the denominator on the
        // selected frame even when its timeline includes neighboring work.
        for id in capture.frames[frame]?.ids ?? [] {
            if let check = capture.passes[id].dispatchCheck { dispatchChecks[check, default: 0] += 1 }
            guard let grid = capture.passes[id].indirectGrid else { continue }
            indirectGrids[grid.operation, default: .init()].measured += 1
            if grid.isEmpty { indirectGrids[grid.operation]?.empty += 1 }
        }
        for number in selected {
            guard let bounds = capture.frameRanges[number] else { continue }
            anchors.append(Anchor(frame: number, time: bounds.lowerBound))
            end = max(end, bounds.upperBound)
        }
        anchors.sort { $0.time < $1.time }
        guard let origin = anchors.first?.time, end > origin else { return }
        begin = origin
        let bounds = begin..<end
        for span in capture.spans {
            if span.start >= end { break }
            if scope == .frame && span.frame != frame { continue }
            if (span.end > begin || (span.length == 0 && span.start >= begin)) && !span.startup {
                if span.track == .guest { guestThreads.insert(span.thread) }
                spans.append(span)
                if !span.stack.isEmpty { samples.append(span.stack) }
            }
        }
        let commands = spans.filter { $0.track == .gpu }
        let encoders = spans.filter { $0.track == .cpu && $0.title == "encoding" }
        // CPU clocks cannot be apportioned when a neighboring interval crosses
        // the viewport boundary. Sum only full intervals of the selected frames.
        let measured = encoders.filter { selected.contains($0.frame) }
        if !measured.isEmpty && measured.allSatisfy({ $0.cpu != nil }) {
            encodingCPU = measured.reduce(0) { $0 &+ ($1.cpu ?? 0) }
        }
        let queued = Self.union(spans.filter { $0.track == .queue }, bounds)
        let work = Self.union(commands, bounds)
        let cpu = Self.union(encoders, bounds)
        gpu = work.reduce(0) { $0 + $1.count }
        encoding = cpu.reduce(0) { $0 + $1.count }
        let waits = spans.filter(\.waiting)
        wait = Self.union(waits, bounds).reduce(0) { $0 + $1.count }
        var i = 0, j = 0
        while i < work.count && j < cpu.count {
            overlap += max(0, min(work[i].upperBound, cpu[j].upperBound) - max(work[i].lowerBound, cpu[j].lowerBound))
            if work[i].upperBound < cpu[j].upperBound { i += 1 } else { j += 1 }
        }
        // Link to the commands at the edges of the union, even if a shorter
        // command on another queue started later but finished earlier.
        var starts: [Int: Int] = [:], ends: [Int: Int] = [:]
        for id in spans.indices where spans[id].track == .gpu {
            starts[spans[id].start] = id
            ends[spans[id].end] = id
        }
        var pending = queued[...], encodingRanges = cpu[...]
        for (a, b) in zip(work, work.dropFirst()) {
            let hole = a.upperBound..<b.lowerBound
            guard let before = ends[hole.lowerBound], let after = starts[hole.upperBound] else { continue }
            let gap = CommandGap(before: before, after: after, range: hole, queued: &pending, cpu: &encodingRanges)
            gapDetails[spans.count] = gap
            gaps.append(spans.count)
            spans.append(TraceSpan(track: .gap, title: gap.title, frame: frame, start: hole.lowerBound, end: hole.upperBound))
        }
        gaps.sort { spans[$0].length > spans[$1].length }
        if let n = gaps.first, let gap = gapDetails[n] {
            let context = scope == .frame ? "this frame’s GPU work" : "recorded GPU work"
            findings.append("The largest gap in \(context) lasted \(timing(spans[n].length)). \(gap.summary). Other GPU work may have been running.")
        }
        if let pause = waits.max(by: { visibleRange($0).count < visibleRange($1).count }), pause.length > 0 {
            let visible = visibleRange(pause).count
            let total = visible < pause.length ? " (\(timing(pause.length)) in total)" : ""
            findings.append("The longest wait in this window was \(pause.name) at \(timing(visible))\(total). Other threads may have been running.")
        }
        let workers = spans.filter { $0.title.hasSuffix("_worker") && $0.cpu != nil && $0.start >= begin && $0.end <= end }
        if !workers.isEmpty {
            let totals = Dictionary(grouping: workers, by: \.thread).values.map { $0.reduce(0) { $0 &+ ($1.cpu ?? 0) } }
            let sum = totals.reduce(0, &+)
            if sum > 0, let most = totals.max() {
                let percent = (Double(most) / Double(sum)).formatted(.percent.precision(.fractionLength(1)))
                findings.append("Worker callbacks used \(timing(sum)) of CPU on \(totals.count) threads. The busiest accounted for \(percent). Includes callbacks run on the submitter.")
            }
        }
        if !guestThreads.isEmpty {
            findings.append("\(guestThreads.count) guest threads recorded CPU use. Bar height shows CPU time as a fraction of each sample window, including host calls on that thread.")
        }
        let scans = spans.filter { $0.title == "descriptor_scan" }
        if scans.count > 1 {
            let hits = spans.filter { $0.title == "cache_hits" }.reduce(0) { $0 &+ ($1.amount ?? 0) }
            let total = scans.reduce(0) { $0 &+ ($1.amount ?? 0) }
            findings.append("\(scans.count.formatted()) descriptor scans · \(hits.formatted()) reused slots of \(total.formatted()). Reuse measures validation work, not permission to skip it.")
        }
        if encoding > 0 && gpu > 0 && overlap < min(encoding, gpu) / 3 {
            findings.append("Limited encoding and GPU overlap. Check dependencies between adjacent commands for work that could start earlier.")
        }
        if !capture.notes.isEmpty { findings += capture.notes.prefix(3) }
        arrange(capture)
    }

    private mutating func arrange(_ capture: Capture) {
        struct Key: Hashable { let track: TraceSpan.Track; let id: Int; let label: String }
        var groups: [Key: [Int]] = [:]
        var threads: [Int: Int] = [:], queues: [Int: Int] = [:]
        let owners = Set(spans.filter { $0.title == "encoding" }.map(\.thread))
        for (i, s) in spans.enumerated() {
            let name: String
            switch s.track {
            case .cpu, .detail, .guest:
                if s.thread == 0 { name = s.name }
                else {
                    if threads[s.thread] == nil { threads[s.thread] = threads.count + 1 }
                    let role = owners.contains(s.thread) ? "Submit" : guestThreads.contains(s.thread) ? "Guest" : "Worker"
                    name = role + " \(threads[s.thread]!)" + (s.track == .guest ? " · CPU" : "")
                }
            case .queue: name = "Pending"
            case .operation: name = "Guest passes"
            case .stage: name = s.name
            case .memory: name = s.name
            case .gpu:
                if queues[s.thread] == nil { queues[s.thread] = queues.count + 1 }
                name = s.thread == 0 ? "GPU" : "GPU \(queues[s.thread]!)"
            case .gap: name = "GPU gaps"
            }
            let track: TraceSpan.Track = s.track == .detail && owners.contains(s.thread) ? .cpu : s.track
            let key = Key(track: track, id: track == .memory || track == .queue ? 0 : s.thread, label: name)
            groups[key, default: []].append(i)
        }
        let keys = groups.keys.sorted {
            $0.track != $1.track ? $0.track.rawValue < $1.track.rawValue : $0.label.localizedStandardCompare($1.label) == .orderedAscending
        }
        for key in keys {
            if key.track == .queue {
                // The pending intervals share one ribbon. Preserve each ID for
                // selection and navigation without pushing GPU tracks offscreen.
                lanes.append(Lane(name: key.label, track: key.track, ids: groups[key]!, level: 0))
                continue
            }
            var rows: [[Int]] = []
            for id in groups[key]! {
                let slot = rows.firstIndex { row in spans[row.last!].end <= spans[id].start } ?? rows.count
                if slot == rows.count { rows.append([]) }
                rows[slot].append(id)
            }
            for (depth, ids) in rows.enumerated() {
                lanes.append(Lane(name: key.label, track: key.track, ids: ids, level: depth))
            }
        }
        ranking = spans.indices.filter { spans[$0].length > 0 && ![.memory, .queue, .guest].contains(spans[$0].track) }
            .sorted { visibleRange(spans[$0]).count > visibleRange(spans[$1]).count }
        // A lower bound, not a speculative hardware schedule. Serialize only
        // known CPU threads, connect encodes by command, and use explicit sync
        // or resource dependencies between temporally disjoint observations.
        var previous: [Int: Int] = [:], byPass: [Int: Int] = [:], encoded: [Int: Int] = [:]
        var incoming: [Int: [Int]] = [:]
        func connect(_ from: Int, _ to: Int, _ reason: String) {
            guard from < to, spans[from].end <= spans[to].start else { return }
            links.append(Edge(from: from, to: to, reason: reason))
            incoming[to, default: []].append(from)
        }
        for (i, s) in spans.enumerated() where s.length > 0 {
            if s.track == .cpu && s.title == "encoding" {
                if s.thread > 0 {
                    if let p = previous[s.thread] { connect(p, i, "Same encoding thread") }
                    previous[s.thread] = i
                }
                if let p = s.pass { encoded[p] = i }
            }
            if let p = s.pass, s.track == .gpu || s.track == .operation {
                byPass[p] = i
                if let e = encoded[p] { connect(e, i, "Encoded command") }
            }
        }
        for link in capture.links {
            if let a = byPass[link.from], let b = byPass[link.to] { connect(a, b, link.evidence) }
        }
        var cost = [Int](repeating: 0, count: spans.count), pred: [Int: Int] = [:]
        for id in Set(incoming.keys).union(incoming.values.joined()).sorted() {
            if let best = incoming[id]?.max(by: { cost[$0] < cost[$1] }) { pred[id] = best; cost[id] = cost[best] }
            cost[id] += min(end, spans[id].end) - max(begin, spans[id].start)
        }
        if var cursor = incoming.keys.max(by: { cost[$0] < cost[$1] }) {
            chain = [cursor]
            while let prior = pred[cursor] { chain.append(prior); cursor = prior }
            chain.reverse()
        }
    }
}
