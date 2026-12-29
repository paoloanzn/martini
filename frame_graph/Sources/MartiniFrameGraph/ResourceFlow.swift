import Foundation

/// Reconstruct only observed data flow. Sync records are evidence for visibility,
/// not resource reads. IDs index the capture in recording order, not GPU time.
final class ResourceFlow {
    private init() {}

    static func analyze(_ capture: inout Capture) {
        var signals: [Int: [Int]] = [:]
        for link in capture.links where link.kind == .sync {
            guard capture.passes.indices.contains(link.from), capture.passes.indices.contains(link.to),
                  capture.passes[link.from].layer == capture.passes[link.to].layer else { continue }
            guard link.from < link.to else {
                capture.passes[link.to].findings.append(Finding(severity: .warning, kind: "sync_order",
                    message: "Sync contradicts recorded pass order; not used to infer visibility."))
                continue
            }
            signals[link.from, default: []].append(link.to)
        }
        // Both object IDs and queues are local to a sidecar, even for matched passes.
        for layer in Layer.allCases {
            let flow = ResourceFlow()
            let ids = capture.passes.indices.filter { capture.passes[$0].layer == layer }
            var last: [Lane: Int] = [:]
            for id in ids { last[Lane(capture.passes[id])] = id }
            var queues: [Lane: Clock] = [:]
            var waits: [Int: Clock] = [:]
            for id in ids {
                let lane = Lane(capture.passes[id])
                var clock = queues.removeValue(forKey: lane) ?? [:]
                let completed = isComplete(capture.passes[id].status)
                if let wait = waits.removeValue(forKey: id), completed {
                    if clock.isEmpty { clock = wait }
                    else { clock.merge(wait, uniquingKeysWith: max) }
                }
                clock[lane] = id
                // Once a lane ends without signaling, no future pass can order
                // this access. Collapse such lanes (notably missing queue IDs).
                let signalsHere = completed ? signals[id] : nil
                let terminal = last[lane] == id && signalsHere == nil
                flow.visit(&capture.passes[id], lane: lane, terminal: terminal, clock: clock, links: &capture.links)
                if last[lane] != id { queues[lane] = clock }
                for target in signalsHere ?? [] {
                    if waits[target] == nil { waits[target] = clock }
                    else { waits[target]?.merge(clock, uniquingKeysWith: max) }
                }
            }
            for write in flow.writes where !write.observed {
                guard let version = write.outcome.version, capture.passes[write.pass].kind != "present" else { continue }
                capture.passes[write.pass].findings.append(Finding(severity: .note, kind: "no_observed_consumer",
                    message: "\(write.resource) v\(version): no confirmed consumer in this capture; later use is possible."))
            }
        }
    }

    private static func isComplete(_ status: String) -> Bool {
        switch status.lowercased() {
        case "completed", "executed", "succeeded", "success": true
        default: false
        }
    }

    // At a signal, forward the sender's queue prefixes, including all earlier
    // waits. A later write on the sender cannot retroactively enter this snapshot.
    private typealias Clock = [Lane: Int]
    private enum Lane: Hashable {
        case queue(String), command(Int, Int), isolated(Int), unreachable

        init(_ pass: Pass) {
            if let queue = pass.queue, !queue.isEmpty, queue.lowercased() != "unknown" {
                self = .queue(queue)
            } else if let command = pass.command, pass.frame >= 0 {
                self = .command(pass.frame, command)
            } else {
                self = .isolated(pass.id)
            }
        }
    }

    // Partition a single allocation at access boundaries. Splitting a mip row
    // shares its slice runs until a write; adjacent equal runs merge again.
    private struct Runs<Value: Equatable>: Equatable {
        private struct Run: Equatable {
            var start: Int
            var value: Value
        }
        private var runs: [Run]
        init(_ value: Value) { runs = [Run(start: 0, value: value)] }

        private mutating func split(at start: Int) -> Int {
            if start == Int.max { return runs.count }
            var lo = 0, hi = runs.count
            while lo < hi {
                let mid = lo + (hi - lo) / 2
                if runs[mid].start < start { lo = mid + 1 } else { hi = mid }
            }
            if lo == runs.count || runs[lo].start != start {
                let prior = runs[lo - 1].value
                runs.insert(Run(start: start, value: prior), at: lo)
            }
            return lo
        }

        mutating func update(_ range: Range<Int>, _ change: (inout Value) -> Void) {
            let first = split(at: range.lowerBound)
            let end = split(at: range.upperBound)
            var kept = first
            for i in first..<end {
                change(&runs[i].value)
                if kept > 0 && runs[kept - 1].value == runs[i].value { continue }
                if kept != i { runs[kept] = runs[i] }
                kept += 1
            }
            let mergeNext = end < runs.count && runs[kept - 1].value == runs[end].value
            if kept < end || mergeNext { runs.removeSubrange(kept..<(mergeNext ? end + 1 : end)) }
        }
    }

    private struct Part: Equatable {
        // Keep all incomparable writers. Even a reader that waits on both
        // cannot tell which won. An ordered overwrite can retire both.
        var writers: Clock = [:]
        var readers: Clock = [:]
        var write: Int?
        var missed: String?
    }

    private struct Region {
        enum Space { case texture, bytes }
        var space: Space?
        var mips = 0..<Int.max
        var elements = 0..<Int.max   // byte interval, or slices in a mip row
        var description = "whole allocation"

        init() {}

        init?(_ fields: Fields) {
            let bytes = fields["offset"] != nil || fields["length"] != nil
            let texture = fields["mip"] != nil || fields["slice"] != nil
            guard !bytes || !texture else { return nil }
            if bytes {
                guard let offset = Int(fields["offset"] ?? "0"), offset >= 0,
                      let length = fields["length"].flatMap(Int.init), length > 0,
                      offset <= Int.max - length else { return nil }
                space = .bytes
                elements = offset..<(offset + length)
                description = "bytes \(elements)"
            } else if texture {
                space = .texture
                if let raw = fields["mip"] {
                    guard let mip = Int(raw), mip >= 0, mip < Int.max else { return nil }
                    mips = mip..<(mip + 1)
                }
                if let raw = fields["slice"] {
                    guard let slice = Int(raw), slice >= 0, slice < Int.max else { return nil }
                    elements = slice..<(slice + 1)
                }
                description = "mip \(fields["mip"] ?? "*"), slice \(fields["slice"] ?? "*")"
            } else {
                switch fields["type"]?.lowercased() {
                case "texture": space = .texture
                case "buffer": space = .bytes
                default: break
                }
            }
        }
    }

    private final class Allocation {
        var space: Region.Space?
        var version: Int?
        private var rows = Runs(Runs(Part()))

        func update(_ region: Region, _ change: (inout Part) -> Void) {
            rows.update(region.mips) { $0.update(region.elements, change) }
        }
    }

    private enum Outcome {
        case stored(Int), discarded, uncertain(String)

        var version: Int? {
            if case let .stored(value) = self { return value }
            return nil
        }

        var description: String {
            switch self {
            case let .stored(version): "stored v\(version)"
            case .discarded: "discarded contents"
            case let .uncertain(reason): reason
            }
        }
    }

    private struct Write {
        let pass: Int
        let frame: Int
        let lane: Lane
        let resource: String
        let fields: Fields
        let evidence: String
        let outcome: Outcome
        var observed = false
    }

    private var allocations: [String: Allocation] = [:]
    private var writes: [Write] = []

    private struct Action {
        var reads: Bool
        var writes: Bool
        var discards = false
        var uncertain = false
        var unknownLoad = false

        init(_ access: Access) {
            let mode = access.mode.lowercased()
            reads = mode == "read" || mode == "read_write"
            writes = mode == "write" || mode == "read_write"
            guard reads || writes else {
                uncertain = true
                writes = true
                return
            }
            // A clear defines the initial contents inside this pass, including
            // for read-modify-write attachments. Neither clear nor dontCare loads.
            switch Self.action(access.fields["load"]) {
            case nil: break
            case "load": reads = true
            case "clear": reads = false; writes = true
            case "dontcare", "discard": reads = false; discards = !writes
            default: reads = false; unknownLoad = true
            }
            switch Self.action(access.fields["store"]) {
            case nil, "store", "storeandmultisampleresolve", "storeandresolve", "customsampledepthstore": break
            case "dontcare", "discard", "multisampleresolve", "resolve": discards = true
            default: uncertain = true
            }
            // Resolve-only discards the MSAA attachment. The resolve target
            // needs its own recorded access; do not manufacture a resource.
            writes = writes || discards || uncertain
        }

        private static func action(_ raw: String?) -> String? {
            guard let raw else { return nil }
            return raw.lowercased().filter { $0.isLetter || $0.isNumber }
                .replacingOccurrences(of: "mtlloadaction", with: "")
                .replacingOccurrences(of: "mtlstoreaction", with: "")
        }
    }

    private struct Request {
        let index: Int
        let allocation: Allocation
        let region: Region
        let action: Action
        let invalid: Bool
        let version: Int?
        let evidence: String
    }

    private func visit(_ pass: inout Pass, lane: Lane, terminal: Bool, clock: Clock, links: inout [Link]) {
        let status = pass.status.lowercased()
        let completed = Self.isComplete(status)
        let skipped = ["refused", "deferred", "unsupported", "skipped"].contains(status)
        if !completed && !pass.accesses.isEmpty && !pass.findings.contains(where: { $0.kind == status }) {
            let severity: Finding.Severity = switch status {
            case "failed", "refused", "unsupported": .error
            case "deferred", "skipped": .warning
            default: .note
            }
            pass.findings.append(Finding(severity: severity, kind: status,
                message: skipped ? "Recorded outcome: \(status); no update." : "\(status): no successful completion recorded."))
        }
        var outputs: [Request] = []
        for i in pass.accesses.indices {
            var access = pass.accesses[i]
            let supplied = access.fields["version"].flatMap(Int.init) ?? access.version
            let badVersion = (access.fields["version"] != nil && supplied == nil) || (supplied ?? 0) < 0
            access.version = nil
            access.resolution = nil
            var intent = access
            if access.mode.lowercased() == "binding" {
                // The recorder downgrades unsuccessful attempts to bindings. Only a
                // resolved, explicit write can invalidate history or mark a missed update.
                guard !completed, access.fields["allocation"] != nil,
                      let requested = access.fields["requested_access"],
                      requested == "write" || requested == "read_write" else {
                    access.resolution = "Binding only; resource use unconfirmed"
                    pass.accesses[i] = access
                    continue
                }
                intent.mode = requested
            }
            let action = Action(intent)
            let key = access.allocation.isEmpty ? access.resource : access.allocation
            let allocation: Allocation
            if let existing = allocations[key] { allocation = existing }
            else {
                allocation = Allocation()
                allocations[key] = allocation
            }
            let region = Region(access.fields)
            let incompatible = allocation.space != nil && region?.space != nil && allocation.space != region?.space
            let invalid = region == nil || incompatible
            if allocation.space == nil { allocation.space = region?.space }
            let scope = incompatible ? Region() : (region ?? Region())
            var evidence = "\(pass.kind) \(access.mode), \(scope.description)"
            for field in ["view", "attachment", "load", "store", "stage", "slot", "evidence"] {
                if let value = access.fields[field] { evidence += ", \(field): \(value)" }
            }
            let request = Request(index: i, allocation: allocation, region: scope, action: action,
                                  invalid: invalid || badVersion, version: supplied, evidence: evidence)
            if invalid || badVersion || action.uncertain || action.unknownLoad {
                let why = if invalid { "invalid or incomparable subresource range" }
                          else if badVersion { "invalid version" }
                          else { "unknown access mode or attachment action" }
                access.resolution = "Unresolved: \(why)"
                pass.findings.append(Finding(severity: .warning, kind: "unresolved_access", message: "\(access.resource): \(why)."))
            }
            if !completed {
                access.resolution = skipped ? "\(status); no access executed" : "\(status); execution not confirmed"
            } else if action.reads && !request.invalid {
                read(request, access: &access, pass: &pass, lane: lane, terminal: terminal, clock: clock, links: &links)
            }
            pass.accesses[i] = access
            if action.writes { outputs.append(request) }
        }
        // Access rows have no intra-pass order. Resolve every input against
        // entry contents before publishing any overlapping output.
        for request in outputs {
            if skipped {
                request.allocation.update(request.region) { $0.missed = status }
            } else {
                publish(request, pass: &pass, completed: completed, lane: lane, terminal: terminal, clock: clock)
            }
        }
    }

    private func publish(_ request: Request, pass: inout Pass, completed: Bool,
                         lane: Lane, terminal: Bool, clock: Clock) {
        let allocation = request.allocation
        var access = pass.accesses[request.index]
        // A read-modify-write reports its input on the link; the access
        // version after the pass is only the stored output.
        let outcome: Outcome
        if !completed {
            outcome = .uncertain("\(pass.status) write; contents uncertain")
        } else if request.invalid || request.action.uncertain {
            outcome = .uncertain("unresolved write")
        } else if request.action.discards {
            outcome = .discarded
        } else if allocation.version == Int.max {
            outcome = .uncertain("version overflow; unresolved write")
        } else {
            let next = allocation.version.map { $0 + 1 } ?? (request.version ?? 1)
            let version = max(next, request.version ?? 0)
            if let supplied = request.version, supplied != version {
                pass.findings.append(Finding(severity: .warning, kind: "version_mismatch",
                    message: "\(access.resource): recorded v\(supplied) conflicts with allocation history; assigned v\(version)."))
            }
            allocation.version = version
            outcome = .stored(version)
        }
        access.version = outcome.version
        if completed { access.resolution = (access.resolution.map { $0 + "; " } ?? "") + outcome.description }
        let index = writes.count
        writes.append(Write(pass: pass.id, frame: pass.frame, lane: lane, resource: access.resource,
                            fields: access.fields, evidence: request.evidence, outcome: outcome))
        var unordered = false, overlapping = false
        allocation.update(request.region) { part in
            let samePass = part.writers.values.contains(pass.id)
            overlapping = overlapping || samePass
            part.writers = part.writers.filter { $0.value != pass.id && $0.value > clock[$0.key, default: -1] }
            part.readers = part.readers.filter { $0.value != pass.id && $0.value > clock[$0.key, default: -1] }
            unordered = unordered || !part.writers.isEmpty || !part.readers.isEmpty
            part.writers[terminal ? .unreachable : lane] = pass.id
            part.write = samePass ? nil : index
            part.missed = nil
        }
        if unordered && completed {
            pass.findings.append(Finding(severity: .warning, kind: "missing_sync",
                message: "\(access.resource): write not ordered after all prior accesses; check queue and synchronization evidence."))
        }
        if overlapping && completed {
            pass.findings.append(Finding(severity: .warning, kind: "overlapping_writes",
                message: "\(access.resource): overlapping outputs in one pass; final version uncertain."))
        }
        pass.accesses[request.index] = access
    }

    private func read(_ request: Request, access: inout Access, pass: inout Pass,
                      lane: Lane, terminal: Bool, clock: Clock, links: inout [Link]) {
        var sources = Set<Int>()
        var external = false, unordered = false, ambiguous = false
        var missed: String?
        request.allocation.update(request.region) { part in
            let reader: Lane = terminal ? .unreachable : lane
            if !terminal || part.readers[reader] == nil { part.readers[reader] = pass.id }
            if let status = part.missed { missed = status }
            if part.writers.isEmpty {
                external = true
            } else if part.writers.contains(where: { $0.value > clock[$0.key, default: -1] }) {
                unordered = true
            } else if part.writers.count == 1, let write = part.write {
                sources.insert(write)
            } else {
                ambiguous = true
            }
        }
        var detail = ""
        if let missed {
            detail = "; potentially stale after \(missed) update"
            pass.findings.append(Finding(severity: .warning, kind: "stale_input",
                message: "\(access.resource): expected \(missed) update did not run; input may be stale."))
        }
        // Each link names a version, not a byte mask. Do not present a
        // partially explained input as a resolved read of the whole range.
        let sorted = sources.sorted()
        let problem: (kind: String, reason: String)?
        if unordered {
            problem = ("missing_sync", "writer visibility not established by queue order or sync")
        } else if ambiguous {
            problem = ("ambiguous_writer", "overlapping writes have no established order")
        } else if let index = sorted.first(where: { writes[$0].outcome.version == nil }) {
            let outcome = writes[index].outcome
            if case .discarded = outcome { problem = ("read_after_discard", outcome.description) }
            else { problem = ("uncertain_writer", outcome.description) }
        } else if external && !sorted.isEmpty {
            problem = ("partial_coverage", "only part of the range has a known producer")
        } else if !request.action.writes, let expected = request.version,
                  sorted.contains(where: { writes[$0].outcome.version != expected }) {
            problem = ("version_mismatch", "recorded read v\(expected) conflicts with the latest visible write")
        } else {
            problem = nil
        }
        if let problem {
            access.resolution = "Unresolved: \(problem.reason)" + detail
            pass.findings.append(Finding(severity: .warning, kind: problem.kind,
                message: "\(access.resource) (\(request.region.description)): \(problem.reason)."))
            return
        }
        if external {
            access.resolution = "External input or uncaptured frame history" + detail
            return
        }
        var resolved: [String] = []
        for index in sorted {
            writes[index].observed = true
            let writer = writes[index]
            guard let version = writer.outcome.version else { continue }
            var source = "\(writer.resource) v\(version)"
            if writer.frame >= 0 && writer.frame < pass.frame { source += " (previous-frame history: \(writer.frame))" }
            if writer.resource != access.resource || writer.fields["view"] != access.fields["view"] {
                source += " via alias of \(access.allocation)"
            }
            if let before = writer.fields["format"], let after = access.fields["format"], before != after {
                pass.findings.append(Finding(severity: .note, kind: "format_change",
                    message: "\(access.resource): \(before) → \(after); check view compatibility."))
            }
            resolved.append(source)
            let order = writer.lane == lane ? "queue/command order" : "explicit sync path"
            let evidence = "\(source): \(writer.evidence) → \(request.evidence) (\(order))" + detail
            links.append(Link(from: writer.pass, to: pass.id, kind: .data, resource: access.resource,
                              version: version, evidence: evidence))
            if sorted.count == 1 { access.version = version }
        }
        access.resolution = "Read " + resolved.joined(separator: ", ") + detail
    }
}
