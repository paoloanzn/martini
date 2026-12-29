import Darwin
import Foundation
import ImageIO

/// One private gpudebug pipe per import. Call off the main actor.
final class MetalTrace {
    private typealias Object = [String: Any]

    private struct Failure: LocalizedError {
        let reason: String
        init(_ reason: String) { self.reason = reason }
        var errorDescription: String? { "Metal trace: " + reason }
    }

    static func extract(trace: URL, destination: URL, previews: Bool) throws {
        let files = FileManager.default
        guard trace.isFileURL, destination.isFileURL,
              trace.pathExtension.lowercased() == "gputrace", files.isReadableFile(atPath: trace.path) else {
            throw Failure("Expected a readable .gputrace and a local output URL.")
        }
        let parent = destination.deletingLastPathComponent().resolvingSymlinksInPath()
        let source = trace.resolvingSymlinksInPath().standardizedFileURL
        guard destination.pathExtension == "jsonl", !destination.hasDirectoryPath,
              !parent.standardizedFileURL.pathComponents.starts(with: source.pathComponents) else {
            throw Failure("Choose a JSONL file outside the trace bundle.")
        }
        // Fail before launching a replayer, including for a dangling symlink.
        let conflict = Failure("Refusing to overwrite \(destination.lastPathComponent). Choose a new JSONL destination.")
        var entry = stat()
        guard lstat(destination.path, &entry) != 0 else { throw conflict }
        guard errno == ENOENT else { throw Failure("Cannot check the output path: \(destination.path).") }
        guard files.isExecutableFile(atPath: "/usr/bin/gpudebug") else {
            throw Failure("/usr/bin/gpudebug is unavailable on this Mac.")
        }
        try Task.checkCancellation()
        let folder = previews ? parent.appendingPathComponent("metal-\(UUID().uuidString)") : nil
        if let folder {
            try files.createDirectory(at: folder, withIntermediateDirectories: false,
                                      attributes: [.posixPermissions: 0o700])
        }
        var publishedImages = false
        defer {
            if let folder, !publishedImages { try? files.removeItem(at: folder) }
        }
        let reader = MetalTrace(folder: folder)
        try reader.run(trace: trace)
        try Task.checkCancellation()
        // Another writer may have created telemetry during import. Publish the
        // completed sibling in one exclusive rename, never a replacing move.
        let staged = parent.appendingPathComponent(".metal-\(UUID().uuidString).tmp")
        let fd = Darwin.open(staged.path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0o600)
        guard fd >= 0 else { throw Failure("Cannot stage JSONL in \(parent.path).") }
        var published = false
        defer { if !published { _ = unlink(staged.path) } }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        try handle.write(contentsOf: reader.output)
        try handle.close()
        try Task.checkCancellation()
        guard renamex_np(staged.path, destination.path, UInt32(RENAME_EXCL)) == 0 else {
            let code = errno
            if code == EEXIST { throw conflict }
            throw Failure("Cannot publish JSONL exclusively: \(String(cString: strerror(code))).")
        }
        published = true
        publishedImages = reader.imageCount > 0
    }

    private let folder: URL?
    private let process = Process()
    private let input = Pipe()
    private let replies = Pipe()
    private var output = Data()
    private var passCount = 0
    private var imageCount = 0
    private var resources = Set<String>()
    private var omitted = 0

    private init(folder: URL?) { self.folder = folder }

    private func run(trace: URL) throws {
        process.executableURL = URL(fileURLWithPath: "/usr/bin/gpudebug")
        var arguments = ["--oneshot", "--json", "-q", "--timeout", "300", "-t", trace.path]
        if let folder {
            process.currentDirectoryURL = folder
            arguments += ["-o", folder.path]
        }
        process.arguments = arguments
        process.standardInput = input
        process.standardOutput = replies
        process.standardError = replies
        let done = DispatchSemaphore(value: 0)
        process.terminationHandler = { _ in done.signal() }
        guard fcntl(input.fileHandleForWriting.fileDescriptor, F_SETNOSIGPIPE, 1) != -1 else {
            throw Failure("Cannot configure debugger input.")
        }
        try process.run()
        var finished = false
        defer {
            if !finished {
                try? input.fileHandleForWriting.close()
                if done.wait(timeout: .now() + 2) == .timedOut, process.isRunning {
                    process.terminate()
                    _ = done.wait(timeout: .now() + 2)
                }
            }
        }
        try readTrace(trace)
        try input.fileHandleForWriting.close() // EOF terminates only this --oneshot session.
        guard done.wait(timeout: .now() + 15) == .success else {
            throw Failure("gpudebug did not shut down.")
        }
        finished = true
        guard process.terminationReason == .exit, process.terminationStatus == 0 else {
            throw Failure("gpudebug exited with status \(process.terminationStatus).")
        }
    }

    // In pipe mode a rejected command does not set the exit status. 'status' is a
    // structured fence even after errors, non-JSON progress, or an empty result.
    // Only failures received up to a complete fence can be recovered from.
    private struct Rejected: Error { let message: String }

    private func request(_ command: String) throws -> [Any] {
        try Task.checkCancellation()
        guard command.utf8.count <= 2048,
              command.utf8.allSatisfy({ (32...126).contains($0) }) else {
            throw Failure("Invalid debugger command.")
        }
        try input.fileHandleForWriting.write(contentsOf: Data("\(command)\nstatus\n".utf8))
        let deadline = ContinuousClock.now.advanced(by: .seconds(180))
        let fd = replies.fileHandleForReading.fileDescriptor
        var watch = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
        var chunk = [UInt8](repeating: 0, count: 16384)
        var bytes = 0
        var documents: [Any] = []
        var part = Data()
        var depth = 0
        var quoted = false
        var escaped = false
        var diagnostic = ""
        var rejection: String?
        while ContinuousClock.now < deadline {
            try Task.checkCancellation()
            let ready = poll(&watch, 1, 200)
            if ready == 0 || (ready < 0 && errno == EINTR) { continue }
            guard ready > 0 else { throw Failure("Could not read gpudebug output.") }
            let n = chunk.withUnsafeMutableBytes { Darwin.read(fd, $0.baseAddress, $0.count) }
            if n < 0 && errno == EINTR { continue }
            guard n > 0 else { throw Failure("gpudebug stopped during '\(command)'. \(diagnostic)") }
            bytes += n
            guard bytes <= 64 * 1024 * 1024 else { throw Failure("Oversized reply to '\(command)'.") }
            for byte in chunk.prefix(n) {
                if depth == 0, part.isEmpty {
                    if byte <= 32 { continue }
                    if byte == 123 || byte == 91 { depth = 1 }
                    part.append(byte)
                    continue
                }
                part.append(byte)
                if depth == 0 {
                    if byte == 10 {
                        diagnostic = String(decoding: part.prefix(512), as: UTF8.self)
                        if diagnostic.lowercased().hasPrefix("error:") { rejection = diagnostic }
                        part.removeAll(keepingCapacity: true)
                    }
                    continue
                }
                if escaped { escaped = false; continue }
                if quoted, byte == 92 { escaped = true; continue }
                if byte == 34 { quoted.toggle(); continue }
                if quoted { continue }
                if byte == 123 || byte == 91 { depth += 1 }
                if byte == 125 || byte == 93 { depth -= 1 }
                guard depth == 0 else { continue }
                guard let value = try? JSONSerialization.jsonObject(with: part) else {
                    throw Failure("Malformed JSON from gpudebug during '\(command)'.")
                }
                part.removeAll(keepingCapacity: true)
                let object = value as? Object
                if object?["replayer"] != nil, object?["trace"] != nil || object?["device"] != nil {
                    if let rejection { throw Rejected(message: "\(command): \(rejection)") }
                    return documents
                }
                if let error = object?["error"], !(error is NSNull) {
                    rejection = String(String(describing: error).prefix(512))
                } else if object?["notification"] == nil {
                    documents.append(value)
                }
            }
        }
        throw Failure("Timed out waiting for gpudebug JSON during '\(command)'. \(diagnostic)")
    }

    private struct Node {
        let name: String
        let path: String
        let row: Object
        var prefix: String { String(name.prefix { $0.isLetter }) }
        func numbered(_ kinds: String...) -> Bool {
            kinds.contains(prefix) && Int(name.dropFirst(prefix.count)) != nil
        }
        var attachment: Bool { name == "depth" || name == "stencil" || numbered("color") }
    }

    private struct Listing {
        let children: [Node]
        let links: Object
    }

    private func scalar(_ value: Any?) -> String? {
        if let text = value as? String { return text }
        if let number = value as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID() {
            return number.stringValue
        }
        if let object = value as? Object { return scalar(object["value"]) }
        return nil
    }

    private func relative(_ url: String) -> String {
        url.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
    }

    // 'go' lists only the first page. Reject a partial list or an ambiguous
    // child rather than attaching the wrong subtree to an encoder.
    private func listing(_ path: String) throws -> Listing {
        func decode(_ replies: [Any]) throws -> Object {
            let lists = replies.compactMap { $0 as? Object }.filter { $0["children"] != nil }
            guard lists.count == 1, let list = lists.first, list["children"] is [Any] else {
                throw Rejected(message: "No structured children at /\(path). Check gpudebug --json output.")
            }
            if let url = list["url"] as? String, relative(url) != path {
                throw Rejected(message: "Expected /\(path), got \(url).")
            }
            return list
        }
        let page = try decode(request("go /\(path)"))
        let first = page["children"] as? [Any] ?? []
        let total = scalar(page["totalCount"]).flatMap(Int.init)
        var list = page
        if total != first.count || first.count >= 20 || page["hasMore"] as? Bool == true {
            list = try decode(request("list --all"))
        }
        let rows = list["children"] as? [Any] ?? []
        guard total == nil || total == rows.count,
              list["totalCount"] == nil || scalar(list["totalCount"]).flatMap(Int.init) == rows.count,
              list["hasMore"] as? Bool != true else {
            throw Rejected(message: "Incomplete listing of /\(path).")
        }
        let columns = list["columns"] as? [Any] ?? []
        var names = Set<String>()
        var children: [Node] = []
        for item in rows {
            var row = item as? Object ?? [:]
            let url = (row["url"] as? String).map(relative)
            guard let name = row["name"] as? String ?? item as? String ?? url?.components(separatedBy: "/").last,
                  name.wholeMatch(of: /[a-zA-Z][a-zA-Z0-9_]*(?:\[[0-9]+\])?/) != nil,
                  names.insert(name).inserted, url == nil || url == name || url == path + "/" + name else {
                throw Rejected(message: "Invalid or duplicate child of /\(path).")
            }
            if let values = row["values"] as? [Any], values.count == columns.count {
                for (column, value) in zip(columns, values) {
                    if let key = column as? String ?? (column as? Object)?["name"] as? String {
                        if row[key] == nil { row[key] = value }
                    }
                }
            }
            children.append(Node(name: name, path: path + "/" + name, row: row))
        }
        var links = page["links"] as? Object ?? [:]
        if let more = list["links"] as? Object { links.merge(more) { _, latest in latest } }
        if let other = list["links"] as? [Any] ?? page["links"] as? [Any] { links["targets"] = other }
        return Listing(children: children, links: links)
    }

    private func emit(_ event: String, _ fields: Object, pass: Int? = nil) throws {
        var row = fields
        row["event"] = event
        row["layer"] = "metal"
        if let pass { row["pass"] = pass }
        var line = try JSONSerialization.data(withJSONObject: row, options: [.withoutEscapingSlashes])
        line.append(10)
        if pass != nil, event != "pass" { details.append(line) } else { output.append(line) }
    }

    private func warn(_ message: String, pass: Int? = nil) throws {
        try emit("warning", ["kind": "gpudebug", "message": message], pass: pass)
    }

    private func compact(_ value: Any) throws -> String {
        let data = try JSONSerialization.data(withJSONObject: value, options: [.withoutEscapingSlashes, .sortedKeys])
        return String(decoding: data, as: UTF8.self)
    }

    private func inspect(_ target: String = "", pass: Int) throws -> [Any] {
        let command = target.isEmpty ? "info" : "info " + target
        do {
            let result = try request(command)
            if !result.isEmpty { return result }
            try warn("No JSON from \(command).", pass: pass)
        } catch let error as Rejected {
            try warn(error.message, pass: pass)
        }
        return []
    }

    private func canonical(_ s: String) -> String {
        s.lowercased().filter { $0.isLetter || $0.isNumber }
    }

    // Accept named fields, labelled info blocks and two-column property rows.
    // Never use position in an unlabelled values array to assign units or roles.
    private func properties(_ input: Any, encoderTiming: Bool = false) -> [String: String] {
        var candidates: [String: Set<String>] = [:]
        func add(_ name: String, _ value: String) {
            let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty { candidates[canonical(name), default: []].insert(trimmed) }
        }
        func visit(_ input: Any) {
            if let array = input as? [Any] {
                for item in array { visit(item) }
            } else if let object = input as? Object {
                // A stage duration isn't an encoder duration, even in a
                // one-stage profile. Exclude sub-tables when reading times.
                if encoderTiming, object["rows"] != nil || object["type"] as? String == "table" { return }
                if let text = object["text"] as? String {
                    for line in text.split(separator: "\n") {
                        let parts = line.split(separator: ":", maxSplits: 1)
                        if parts.count == 2 { add(String(parts[0]), String(parts[1])) }
                    }
                }
                let key = object["key"] as? String ?? object["name"] as? String
                if let title = object["label"] as? String ?? key ?? object["title"] as? String,
                   let value = scalar(object["value"]) ?? scalar(object["text"]) {
                    add(title, value)
                }
                if let rows = object["rows"] as? [[Any]] {
                    for row in rows where row.count == 2 {
                        if let key = scalar(row[0]), let value = scalar(row[1]) { add(key, value) }
                    }
                }
                for (key, value) in object {
                    if let text = scalar(value) { add(key, text) }
                    if encoderTiming, ["stages", "shaders", "commands", "pipelines"].contains(canonical(key)) { continue }
                    if value is Object || value is [Any] { visit(value) }
                }
            }
        }
        visit(input)
        return candidates.compactMapValues { $0.count == 1 ? $0.first : nil }
    }

    private func strings(_ input: Any) -> [String] {
        if let text = input as? String { return [text] }
        if let array = input as? [Any] { return array.flatMap(strings) }
        if let object = input as? Object { return object.values.flatMap(strings) }
        return []
    }

    private func readTrace(_ trace: URL) throws {
        try emit("capture", ["capture": trace.lastPathComponent, "source": "gpudebug"])
        try loadProfile()
        do {
            let root = try listing("commands")
            try walk(root.children, context: [:], depth: 0)
        } catch let error as Rejected {
            throw Failure(error.message)
        }
        guard passCount > 0 else { throw Failure("No supported Metal passes found under /commands.") }
        if profileLoaded, timingCount == 0 {
            try warn("No linked encoder durations with explicit time units in the embedded profile.")
        }
        try emit("end", ["dropped": omitted])
    }

    private func commandBuffer(_ node: Node) throws -> Object {
        var result: Object = ["command_buffer": node.path, "buffer_info": try compact(node.row)]
        let values = strings(node.row)
        let labels = Set(values.flatMap { value in
            value.matches(of: /\bMartini frame=[0-9]+ command=[0-9]+\b/).map { String($0.0) }
        })
        if labels.count == 1, let label = labels.first,
           let pair = label.wholeMatch(of: /Martini frame=([0-9]+) command=([0-9]+)/),
           let frame = Int(pair.1), let sequence = Int(pair.2) {
            result["frame"] = frame
            result["command"] = sequence
        }
        let queues = Set(values.flatMap { $0.matches(of: /@cq[0-9]+\b/).map { String($0.0) } })
        if queues.count == 1 { result["queue"] = queues.first }
        return result
    }

    private func walk(_ nodes: [Node], context: Object, depth: Int) throws {
        guard depth < 64 else { throw Failure("Excessive nesting in command tree.") }
        for node in nodes {
            try Task.checkCancellation()
            if node.numbered("cb", "grp") {
                let branch = try listing(node.path)
                let next = node.numbered("cb") ? try commandBuffer(node) : context
                try walk(branch.children, context: next, depth: depth + 1)
            } else if node.numbered("re", "ce", "be") || node.numbered("present") || node.name == "present" {
                try encoder(node, context: context)
            } else {
                omitted += 1
                try warn("Unsupported Metal command subtree: /\(node.path).")
            }
        }
    }

    // Buffer the detail events of one encoder so the pass itself always comes
    // first in JSONL, including the final attachment preview and draw count.
    private var details = Data()

    private func encoder(_ node: Node, context: Object) throws {
        passCount += 1
        var fields = context
        let type = ["re": "render", "ce": "compute", "be": "blit"][node.prefix] ?? "present"
        fields["trace_path"] = node.path
        fields["type"] = type
        fields["status"] = "encoded"
        let values = node.row["values"] as? [Any] ?? []
        let label = properties(node.row)["label"] ?? values.compactMap(scalar).first
        fields["label"] = label ?? node.name
        fields["encoder_info"] = try compact(node.row)
        // gpudebug documents final encoder attachments, not a versioned
        // drawable at present. Neither a preceding pass nor @texN proves it.
        if type != "present" {
            let branch = try listing(node.path)
            fields["links"] = try compact(branch.links)
            var commands: [Node] = []
            try collect(branch.children, commands: &commands, fields: &fields, depth: 0)
            if type == "render" { fields["draws"] = commands.filter { $0.numbered("draw") }.count }
            if type == "compute" { fields["dispatches"] = commands.filter { $0.numbered("disp") }.count }
            for command in commands {
                if command.numbered("blit") {
                    let info = fields.removeValue(forKey: command.path)
                    try emit("operation", ["kind": "blit", "trace_path": command.path, "command_info": info ?? ""], pass: passCount)
                } else { try readCommand(command) }
            }
            try timing(for: node, links: branch.links, fields: &fields)
        }
        try emit("pass", fields, pass: passCount)
        output.append(details)
        details.removeAll(keepingCapacity: true)
    }

    private func collect(_ nodes: [Node], commands: inout [Node], fields: inout Object, depth: Int) throws {
        guard depth < 64 else { throw Failure("Excessive nesting inside encoder.") }
        for child in nodes where child.attachment { try attachment(child, fields: &fields) }
        // A blit can be inspectable without being navigable. Use its parent
        // while it is still current, before descending into any debug group.
        var blits: [String: [Any]] = [:]
        for child in nodes where child.numbered("blit") {
            blits[child.path] = try inspect(child.name, pass: passCount)
        }
        for child in nodes where !child.attachment {
            if let info = blits[child.path] {
                fields[child.path] = try compact([child.row, info] as [Any])
                commands.append(child)
                try blit(child, info: info)
            } else if child.numbered("draw", "disp") {
                commands.append(child)
            } else if child.numbered("grp") {
                let branch = try listing(child.path)
                try collect(branch.children, commands: &commands, fields: &fields, depth: depth + 1)
            } else {
                omitted += 1
                try warn("Unsupported encoder child: /\(child.path).", pass: passCount)
            }
        }
    }

    private func readCommand(_ node: Node) throws {
        var record: Object = ["kind": node.numbered("draw") ? "draw" : "dispatch", "trace_path": node.path,
                              "command_info": try compact(node.row)]
        do {
            let branch = try listing(node.path)
            let info = try inspect(pass: passCount)
            record["command_info"] = try compact([node.row, info, branch.links] as [Any])
            for child in branch.children {
                if child.name == "pipeline" {
                    let pipeline = try inspect(child.name, pass: passCount)
                    let named = properties(pipeline)
                    record["pipeline_path"] = child.path
                    record["pipeline_info"] = try compact([child.row, pipeline] as [Any])
                    for (stage, key) in [("vertex", "vs"), ("fragment", "ps"), ("compute", "cs")] {
                        record[key] = named[stage + "function"] ?? named[stage + "shader"] ?? named[stage]
                    }
                } else if child.name == "indexBuffer" {
                    try binding(child, stage: "index")
                }
            }
            for stage in branch.children where ["vertex", "fragment", "compute", "mesh", "object", "tile"].contains(stage.name) {
                do {
                    for child in try listing(stage.path).children {
                        if child.name.wholeMatch(of: /(?:tex|buf|sam)\[[0-9]+\]/) != nil {
                            try binding(child, stage: stage.name)
                        }
                    }
                } catch let error as Rejected { try warn(error.message, pass: passCount) }
            }
        } catch let error as Rejected { try warn(error.message, pass: passCount) }
        try emit("operation", record, pass: passCount)
    }

    private func reference(_ input: Any) -> String? {
        let ids = Set(strings(input).flatMap { text in
            text.matches(of: /@(?:tex|buf|sam)[0-9]+\b/).map { String($0.0) }
        })
        return ids.count == 1 ? ids.first : nil
    }

    private func resource(_ id: String) throws {
        guard resources.insert(id).inserted else { return }
        let kind = id.hasPrefix("@tex") ? "texture" : (id.hasPrefix("@sam") ? "sampler" : "buffer")
        let values = try inspect(id, pass: passCount)
        var row: Object = ["id": id, "type": kind, "info": try compact(values)]
        let named = properties(values)
        row["format"] = named["pixelformat"]
        row["allocation"] = named["allocationid"].flatMap { UInt64($0) }.flatMap { $0 == 0 ? nil : String($0) }
        for key in ["width", "height", "length"] { row[key] = named[key].flatMap(Int.init) }
        if let size = named["dimensions"]?.wholeMatch(of: /([0-9]+)\s*x\s*([0-9]+)(?:x[0-9]+)?/) {
            row["width"] = Int(size.1)
            row["height"] = Int(size.2)
        }
        try emit("resource", row)
    }

    private func access(_ node: Node, id: String?, metadata: Object) throws {
        var fields = metadata
        fields["trace_path"] = node.path
        if let id {
            try resource(id)
            fields["resource"] = id
        } else {
            // Slot numbers, object labels and dimensions are not resource IDs.
            fields["resource"] = node.path
            fields["access"] = "binding"
            fields["evidence"] = "unresolved resource identity (local to this path)"
            try emit("resource", ["id": node.path, "type": "unresolved"])
        }
        try emit("access", fields, pass: passCount)
    }

    private func binding(_ node: Node, stage: String) throws {
        var fields: Object = ["stage": stage, "access": "binding", "evidence": "Metal binding",
                              "binding_info": try compact(node.row)]
        if let match = node.name.firstMatch(of: /\[([0-9]+)\]/) { fields["slot"] = Int(match.1) }
        let named = properties(node.row)
        fields["offset"] = (named["offset"] ?? named["bufferoffset"]).flatMap(Int.init)
        fields["length"] = named["length"].flatMap(Int.init)
        try access(node, id: reference(node.row), metadata: fields)
    }

    private func blit(_ node: Node, info: [Any]) throws {
        let named = properties(info)
        for (role, mode) in [("source", "read"), ("destination", "write")] {
            let argument = named[role + "buffer"] ?? named[role + "texture"]
            if let argument, let id = reference(argument) {
                var fields: Object = ["access": mode, "evidence": "blit \(role) argument"]
                fields["offset"] = named[role + "offset"].flatMap(Int.init)
                fields["mip"] = named[role + "level"].flatMap(Int.init)
                fields["slice"] = named[role + "slice"].flatMap(Int.init)
                try access(node, id: id, metadata: fields)
            }
        }
    }

    private func attachment(_ node: Node, fields: inout Object) throws {
        let info = try inspect(node.name, pass: passCount)
        let named = properties(info)
        let texture = named["texture"].flatMap(reference) ?? reference(node.row)
        let load = canonical(named["loadaction"] ?? named["load"] ?? "")
            .replacingOccurrences(of: "mtlloadaction", with: "")
        let store = canonical(named["storeaction"] ?? named["store"] ?? "")
            .replacingOccurrences(of: "mtlstoreaction", with: "")
        let reads = load == "load"
        let stores = store == "store" || store == "storeandmultisampleresolve"
        var metadata: Object = ["attachment": node.name, "info": try compact([node.row, info] as [Any]),
                                "access": stores ? (reads ? "read_write" : "write") : (reads ? "read" : "binding"),
                                "evidence": "Metal attachment actions (encoded; execution unconfirmed)"]
        if !load.isEmpty { metadata["load"] = load }
        if !store.isEmpty { metadata["store"] = store }
        metadata["mip"] = named["level"].flatMap(Int.init)
        metadata["slice"] = named["slice"].flatMap(Int.init)
        if let file = try preview(node) {
            metadata["preview"] = file
            // Keep every attachment on its access. Prefer color even when
            // color0 is absent or unfetchable and depth was listed first.
            let chosen = fields["preview_attachment"] as? String
            if chosen == nil || node.name == "color0" ||
                (node.numbered("color") && (chosen == "depth" || chosen == "stencil")) {
                fields["preview"] = file
                fields["preview_attachment"] = node.name
                fields["preview_trace_path"] = node.path
            }
        }
        try access(node, id: texture?.hasPrefix("@tex") == true ? texture : nil, metadata: metadata)
    }

    private func preview(_ node: Node) throws -> String? {
        guard let folder else { return nil }
        // Both cwd and -o identify a new, private directory. No path supplied
        // by a label or by the tool's JSON is ever opened or removed here.
        let name = "\(passCount)-\(node.name)-\(UUID().uuidString).png"
        let file = folder.appendingPathComponent(name)
        var accepted = false
        defer {
            // unlink won't recursively remove a directory if the type is wrong.
            if !accepted { _ = unlink(file.path) }
        }
        do {
            _ = try request("fetch \(node.name) --out \(name)")
            let keys: Set<URLResourceKey> = [.isRegularFileKey, .isSymbolicLinkKey]
            guard let attrs = try? file.resourceValues(forKeys: keys),
                  attrs.isRegularFile == true, attrs.isSymbolicLink == false,
                  let image = CGImageSourceCreateWithURL(file as CFURL, nil),
                  CGImageSourceGetType(image) as String? == "public.png",
                  CGImageSourceGetCount(image) == 1, CGImageSourceGetStatus(image) == .statusComplete else {
                throw Rejected(message: "No complete PNG for /\(node.path). Check replay compatibility.")
            }
            accepted = true
            imageCount += 1
            return folder.lastPathComponent + "/" + name
        } catch let error as Rejected {
            try warn(error.message, pass: passCount)
            return nil
        }
    }

    private var profileLoaded = false
    private var timingCount = 0
    private var reverseLinks: [String: Set<String>] = [:]
    private var profileDetails: [String: [Any]] = [:]
    private var ranking: [String: Node] = [:]

    private func loadProfile() throws {
        do {
            let sessions = try request("profile list")
            if let list = sessions.first as? Object, let embedded = list["sessions"] as? [Any], embedded.isEmpty {
                try warn("No embedded GPU profile. Metal encoder costs are unknown.")
                return
            }
            // No 'profile run' or 'profile embed': only open an existing session.
            _ = try request("profile load")
            for path in ["performance/encoders", "performance/timeline/encoders"] {
                do {
                    for row in try listing(path).children {
                        ranking[row.path] = row
                        for url in strings(row.row["links"] ?? [:]).map(relative) where url.hasPrefix("commands/") {
                            reverseLinks[url, default: []].insert(row.path)
                        }
                        if nanoseconds(properties(row.row, encoderTiming: true), names: ["duration", "gputime"]) == nil {
                            do { profileDetails[row.path] = try request("info \(row.name)") }
                            catch is Rejected { continue } // Keep the listing, report missing durations at the pass.
                        }
                    }
                } catch let error as Rejected { try warn(error.message) }
            }
            profileLoaded = !ranking.isEmpty
            if !profileLoaded { try warn("No embedded encoder profile could be loaded.") }
        } catch let error as Rejected { try warn(error.message) }
    }

    private func nanoseconds(_ fields: [String: String], names: [String]) -> Int? {
        let factors = ["ns": 1.0, "us": 1e3, "µs": 1e3, "μs": 1e3, "ms": 1e6, "s": 1e9]
        for name in names {
            for unit in ["ns", "us", "ms", "s", ""] {
                guard let text = fields[name + unit],
                      let match = text.wholeMatch(of: /([0-9]+(?:\.[0-9]+)?)\s*(ns|us|µs|μs|ms|s)?/) else { continue }
                let suffix = match.2.map { String($0) } ?? unit
                guard unit.isEmpty || suffix == unit, let scale = factors[suffix] else { continue }
                if suffix == "ns", let exact = Int(match.1) { return exact }
                if let value = Double(match.1), let ns = Int(exactly: (value * scale).rounded()) { return ns }
            }
        }
        return nil
    }

    private func timing(for encoder: Node, links: Object, fields: inout Object) throws {
        guard profileLoaded else { return }
        // Rankings are sorted by cost and timeline rows by start time. Neither
        // order nor a coincidentally equal suffix associates them to a pass.
        let targets = Set(strings(links).map(relative)).union(reverseLinks[encoder.path] ?? [])
        let rows = targets.compactMap { ranking[$0] }
        for prefix in ["performance/timeline/encoders/", "performance/encoders/"] {
            let matches = rows.filter { $0.path.hasPrefix(prefix) }
            guard matches.count == 1, let row = matches.first else { continue }
            let detail = profileDetails[row.path] ?? []
            fields[row.path] = try compact([row.row, detail] as [Any])
            var named = properties(row.row, encoderTiming: true)
            named.merge(properties(detail, encoderTiming: true)) { old, _ in old }
            guard let duration = nanoseconds(named, names: ["duration", "gputime"]) else { continue }
            var profile: Object = ["duration_ns": duration, "source": "gpudebug embedded profile", "trace_path": row.path]
            if let start = nanoseconds(named, names: ["begin", "start"]),
               let end = nanoseconds(named, names: ["end"]), end >= start, end - start == duration {
                profile["start_ns"] = start
                profile["end_ns"] = end
            }
            try emit("gpu_profile", profile, pass: passCount)
            timingCount += 1
            return
        }
        try warn("No unambiguous linked duration for /\(encoder.path).", pass: passCount)
    }
}
