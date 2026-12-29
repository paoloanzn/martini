import SwiftUI

// Use SwiftUI’s property wrapper even on CLT SDKs that declare the State macro
// without shipping its companion Xcode plug-in.
typealias ViewState<Value> = SwiftUI.State<Value>

func timing(_ ns: Int) -> String {
    if ns < 1_000 { return "\(ns) ns" }
    let scaled = Double(ns) / (ns < 1_000_000 ? 1_000 : 1_000_000)
    let value = scaled.formatted(.number.precision(.fractionLength(0...3)))
    return value + (ns < 1_000_000 ? " µs" : " ms")
}

enum Coloring: String, CaseIterable, Sendable { case type, cost, severity }
enum Detail: String, CaseIterable, Sendable { case scene, pass, command }
enum Workspace: String, CaseIterable { case map = "Graph", costs = "Timeline", images = "Images", changes = "Changes" }

struct MapNode: Identifiable, Sendable {
    var id: Int
    var members: [Int]
    var title: String
    var subtitle: String
    var kind: String
    var status: String
    var gpuNS: Int?
    var severity: Finding.Severity?
    var preview: URL?
    var highlighted: Bool
}

/// One stop per recorded output, not one per draw. Several attachments can
/// belong to the same pass, and pass.preview often aliases its first attachment.
struct CapturedPicture: Identifiable, Hashable, Sendable {
    var id: Self { self }
    let pass: Int
    let url: URL
    let role: String
    let before: URL?
}

extension Pass {
    var pictures: [CapturedPicture] {
        var outputs: [CapturedPicture] = []
        var seen = Set<URL>()
        for access in accesses {
            guard let url = access.after, seen.insert(url).inserted else { continue }
            let attachment = access.fields["attachment"].map { Int($0) == nil ? $0.capitalized : "Color " + $0 }
            let role = attachment ?? access.fields["role"] ?? "Resource " + access.resource
            outputs.append(CapturedPicture(pass: id, url: url, role: role, before: access.before))
        }
        if let preview, !seen.contains(preview) {
            let role = kind == "present" && fields["frame_image"] != nil ? "Composed frame" : "Output"
            outputs.insert(CapturedPicture(pass: id, url: preview, role: role, before: nil), at: 0)
        }
        return outputs
    }
}

struct Projection: Sendable {
    var pictures: [CapturedPicture] = []
    var nodes: [MapNode] = []
    var links: [Link] = []
    var memberToNode: [Int: Int] = [:]
    var visible: [Int] = []
    var ranked: [Int] = []
}

enum FrameOrder: String, CaseIterable, Sendable {
    case number = "Frame Number", cost = "GPU Time", draws = "Draw Count"
}

struct SearchIndex: Sendable {
    var text: [Int: String] = [:]
    var incident: [Int: [Link]] = [:]
    var frames: [Int]
    var byCost: [Int]
    var byDraws: [Int]
    var peakBusyNS: Int
    var layers: [Int: [Layer]] = [:]
    var pictures: [Int: [CapturedPicture]] = [:]
    var firstPicture: [Int: Int] = [:]

    init(_ capture: Capture) {
        frames = capture.frames.values.filter { !$0.ids.isEmpty }.map(\.id).sorted()
        let counts = capture.frames.mapValues { Int($0.fields["draws"] ?? "") ?? -1 }
        byDraws = frames.sorted { (counts[$0] ?? -1) > (counts[$1] ?? -1) }
        byCost = frames.sorted { (capture.frames[$0]?.busyNS ?? -1) > (capture.frames[$1]?.busyNS ?? -1) }
        peakBusyNS = byCost.first.flatMap { capture.frames[$0]?.busyNS } ?? 0
        for number in frames {
            let available = Set(capture.frames[number]!.ids.map { capture.passes[$0].layer })
            layers[number] = Layer.allCases.filter { available.contains($0) }
        }
        for pass in capture.passes {
            let images = pass.pictures
            if !images.isEmpty {
                pictures[pass.id] = images
                if firstPicture[pass.frame] == nil { firstPicture[pass.frame] = pass.id }
            }
            var parts = [pass.label, pass.kind, pass.status, pass.source ?? ""]
            parts += pass.fields.values
            parts += pass.pipeline.values
            for operation in pass.operations { parts += operation.values }
            for access in pass.accesses {
                parts += access.fields.values
                parts.append(access.resolution ?? "")
            }
            for finding in pass.findings { parts += [finding.kind, finding.message] }
            text[pass.id] = parts.joined(separator: " ").lowercased()
        }
        for link in capture.links {
            incident[link.from, default: []].append(link)
            incident[link.to, default: []].append(link)
        }
    }
}

struct Filters: Equatable, Sendable {
    var query = ""
    var kind: String?
    var status: String?
    var issues = false
    var showData = true
    var showSync = true
    var allocation: String?
    var ancestors: Set<Int>?
    var detail = Detail.pass
    var expanded: Set<Int> = []

    func apply(to capture: Capture, index: SearchIndex, names: [Int: String], frame: Int, layer: Layer) throws -> Projection {
        let terms = query.lowercased().split(whereSeparator: \.isWhitespace)
        var output = Projection()
        var previous: String?
        let scope = ancestors?.sorted() ?? capture.frames[frame]?.ids ?? []
        for id in scope {
            if id.isMultiple(of: 512) { try Task.checkCancellation() }
            let pass = capture.passes[id]
            guard pass.layer == layer, kind == nil || kind == pass.kind, status == nil || status == pass.status,
                  !issues || (pass.severity?.rawValue ?? 0) > 0 else { continue }
            if !terms.isEmpty {
                let value = (index.text[id] ?? "") + " " + (names[id]?.lowercased() ?? "")
                if !terms.allSatisfy({ value.contains($0) }) { continue }
            }
            output.visible.append(id)
            if let pictures = index.pictures[id] { output.pictures += pictures }
            let allocationMatch = allocation.map { key in pass.accesses.contains { $0.allocation == key } } ?? false
            let group = grouping(pass)
            if let group, previous == group.key, let last = output.nodes.indices.last,
               !expanded.contains(output.nodes[last].id) {
                output.nodes[last].members.append(id)
                output.nodes[last].title = group.title
                output.nodes[last].subtitle = "\(output.nodes[last].members.count) operations · \(group.origin)"
                if output.nodes[last].status != pass.status { output.nodes[last].status = "mixed" }
                if (pass.severity?.rawValue ?? -1) > (output.nodes[last].severity?.rawValue ?? -1) {
                    output.nodes[last].severity = pass.severity
                }
                output.nodes[last].gpuNS = nil
                if let preview = pass.preview { output.nodes[last].preview = preview }
                if allocationMatch { output.nodes[last].highlighted = true }
                output.memberToNode[id] = output.nodes[last].id
            } else {
                previous = group?.key
                let title = names[id] ?? pass.label
                let info = [pass.command.map { "CB \($0)" }, pass.pipeline["ps"] ?? pass.pipeline["cs"] ?? pass.pipeline["vs"],
                            pass.fields["format"] ?? pass.accesses.first?.fields["format"]].compactMap { $0 }
                let subtitle = info.isEmpty ? (pass.fields["trace_path"] ?? pass.kind.capitalized) : info.joined(separator: " · ")
                output.nodes.append(MapNode(id: id, members: [id], title: title, subtitle: subtitle,
                                            kind: pass.kind, status: pass.status, gpuNS: pass.gpuNS,
                                            severity: pass.severity, preview: pass.preview, highlighted: allocationMatch))
                output.memberToNode[id] = id
            }
        }
        var unique = Set<Link>()
        for id in output.visible {
            for edge in index.incident[id] ?? [] where edge.from == id {
                guard edge.kind == .data ? showData : showSync,
                      let from = output.memberToNode[id], let to = output.memberToNode[edge.to], from != to else { continue }
                let mapped = Link(from: from, to: to, kind: edge.kind, resource: edge.resource,
                                  version: edge.version, evidence: edge.evidence)
                if unique.insert(mapped).inserted { output.links.append(mapped) }
            }
        }
        output.ranked = output.visible.sorted { (capture.passes[$0].gpuNS ?? -1) > (capture.passes[$1].gpuNS ?? -1) }
        return output
    }

    private func grouping(_ pass: Pass) -> (key: String, title: String, origin: String)? {
        guard detail != .command, !expanded.contains(pass.id), pass.layer != .runtime else { return nil }
        if detail == .scene {
            if let scene = pass.fields["scene"] { return ("\(pass.frame):\(scene)", scene, "scene") }
            let shader = pass.pipeline["ps"] ?? pass.pipeline["cs"] ?? pass.pipeline["vs"] ?? ""
            let tag = pass.kind + (shader.isEmpty ? "" : " · " + String(shader.prefix(10)))
            return ("\(pass.frame):\(pass.kind):\(shader)", tag.capitalized, "inferred group")
        }
        if let encoder = pass.fields["encoder"] ?? pass.fields["encoder_path"] {
            return ("\(pass.frame):\(pass.command ?? -1):\(encoder)", encoder, "encoder")
        }
        return nil
    }
}

@MainActor @Observable
final class Investigation {
    private var index: SearchIndex?
    private(set) var generation = 0
    var capture: Capture?
    var reference: Capture?
    var comparison: Comparison?
    var referenceFrame: Int?
    var frame = 0
    var layer = Layer.guest
    var workspace = Workspace.map
    var coloring = Coloring.type
    var filters = Filters()
    var names: [Int: String] = [:]
    var selected: Int?
    var projection = Projection()
    var inspector = true
    var activity: String?
    var errorMessage: String?
    private var operation: Task<Void, Never>?
    private var rendering: Task<Projection, Error>?
    var peakBusyNS: Int { index?.peakBusyNS ?? 0 }
    var picturedFrames: Int { index?.firstPicture.count ?? 0 }
    func firstOutput(in number: Int) -> URL? {
        guard let index, let id = index.firstPicture[number] else { return nil }
        return index.pictures[id]?.first?.url
    }
    func frames(orderedBy order: FrameOrder, matching query: String, imagesOnly: Bool) -> [Int] {
        guard let index else { return [] }
        let sorted = switch order {
        case .number: index.frames
        case .cost: index.byCost
        case .draws: index.byDraws
        }
        let visible = imagesOnly ? sorted.filter { index.firstPicture[$0] != nil } : sorted
        return query.isEmpty ? visible : visible.filter { String($0).contains(query) }
    }
    var layers: [Layer] { index?.layers[frame] ?? [] }
    var links: [Link] { selected.flatMap { index?.incident[$0] } ?? [] }
    var current: Frame? { capture?.frames[frame] }
    var difference: Difference? { comparison?.differences.first { $0.id == selected } }

    func start<T: Sendable>(_ title: String, work: @escaping @Sendable () throws -> T,
                            finish: @escaping @MainActor (T) -> Void) {
        operation?.cancel()
        activity = title
        operation = Task {
            let job = Task.detached(priority: .userInitiated, operation: work)
            do {
                let value = try await withTaskCancellationHandler { try await job.value } onCancel: { job.cancel() }
                guard !Task.isCancelled else { return }
                activity = nil
                finish(value)
            } catch {
                guard !Task.isCancelled else { return }
                activity = nil
                errorMessage = error.localizedDescription
            }
        }
    }

    func cancel() {
        operation?.cancel()
        activity = nil
    }

    func open(_ url: URL, requested: Int? = nil) {
        start("Reading \(url.lastPathComponent)…") {
            let capture = try CaptureReader.open(url)
            if let requested, capture.frames[requested]?.ids.isEmpty != false {
                throw CaptureError("The capture has no recorded work for frame \(requested).")
            }
            return (capture, SearchIndex(capture))
        } finish: { [self] capture, index in
            rendering?.cancel()
            projection = Projection()
            selected = nil
            generation += 1
            self.index = index
            self.capture = capture
            names = [:]
            comparison = nil
            reference = nil
            referenceFrame = nil
            let rich = index.frames.first { index.layers[$0]?.contains(.guest) == true || index.layers[$0]?.contains(.metal) == true }
            let rendered = index.frames.last { capture.frames[$0]?.fields["draws"] != nil }
            let pictured = index.frames.first { index.firstPicture[$0] != nil }
            let initial = requested ?? pictured ?? rich ?? rendered ?? index.frames[0]
            workspace = index.firstPicture[initial] != nil ? .images : .map
            showFrame(initial)
            if workspace == .map && layer == .runtime { workspace = .costs }
        }
    }

    func showFrame(_ number: Int) {
        guard let available = index?.layers[number], let first = available.first else { return }
        if frame != number { projection = Projection() }
        frame = number
        layer = first
        comparison = nil
        filters = Filters()
        if workspace == .images, let capture, let id = current?.imagePass ?? index?.firstPicture[number] {
            layer = capture.passes[id].layer
            selected = id
        } else {
            selected = initialSelection(in: first)
        }
        if workspace == .changes { workspace = first == .runtime ? .costs : .map }
    }

    private func initialSelection(in target: Layer) -> Int? {
        guard let capture, let ids = current?.ids else { return nil }
        let work = ids.lazy.filter { capture.passes[$0].layer == target }
        if target == .runtime {
            return work.max { (capture.passes[$0].gpuNS ?? -1) < (capture.passes[$1].gpuNS ?? -1) }
        }
        return work.first
    }

    func switchLayer(_ target: Layer) {
        guard let capture else { return }
        let related = selected.flatMap { capture.passes[$0].related.first { capture.passes[$0].layer == target } }
        selected = related ?? current?.ids.first { capture.passes[$0].layer == target }
        filters = Filters()
        layer = target
        if workspace == .images {
            selected = current?.ids.first { capture.passes[$0].layer == target && index?.pictures[$0] != nil } ?? selected
        } else { workspace = target == .runtime ? .costs : .map }
    }

    func select(_ id: Int) {
        guard let capture, capture.passes.indices.contains(id) else { return }
        let pass = capture.passes[id]
        if frame != pass.frame && filters.ancestors?.contains(id) != true { showFrame(pass.frame) }
        if layer != pass.layer { switchLayer(pass.layer) }
        if projection.memberToNode[id] == nil { filters = Filters() }
        selected = id
        inspector = true
    }

    func trace(_ id: Int) {
        select(id)
        var seen = Set([id]), stack = [id]
        while let next = stack.popLast() {
            for link in index?.incident[next] ?? [] where link.kind == .data && link.to == next {
                if seen.insert(link.from).inserted { stack.append(link.from) }
            }
        }
        filters = Filters(ancestors: seen, detail: .command)
        workspace = .map
    }

    func expand(_ nodeID: Int) {
        guard let node = projection.nodes.first(where: { $0.id == nodeID }) else { return }
        filters.expanded.formUnion(node.members)
        select(nodeID)
    }

    func project() async {
        guard let capture, let index else { return }
        rendering?.cancel()
        let revision = generation
        let snapshot = filters
        if !snapshot.query.isEmpty { try? await Task.sleep(for: .milliseconds(120)) }
        guard !Task.isCancelled else { return }
        let job = Task.detached(priority: .userInitiated) { [names, frame, layer] in
            try snapshot.apply(to: capture, index: index, names: names, frame: frame, layer: layer)
        }
        rendering = job
        guard let value = try? await job.value, !Task.isCancelled, !job.isCancelled, revision == generation else { return }
        projection = value
        if selected.flatMap({ value.memberToNode[$0] }) == nil { selected = value.visible.first }
    }

    func compare(with url: URL, number: Int? = nil) {
        guard let capture else { return }
        let numberHere = frame
        let loaded = reference?.url == url && number != nil ? reference : nil
        start("Comparing captures…") {
            let other = try loaded ?? CaptureReader.open(url)
            let target = number ?? numberHere
            let match = other.frames[target]?.ids.isEmpty == false
            let changes = match ? try Comparison.compare(capture, frame: numberHere, to: other, referenceFrame: target) : nil
            return (other, target, changes)
        } finish: { [self] other, target, changes in
            guard numberHere == frame else { return }
            reference = other
            referenceFrame = changes == nil ? nil : target
            comparison = changes
            workspace = .changes
        }
    }
}

/// Draw in the row's assigned bounds without measuring a table cell during layout.
struct SpanMark: Shape {
    var start: Double = 0
    var length: Double

    func path(in rect: CGRect) -> Path {
        let width = min(rect.width, max(1, rect.width * length))
        let x = min(rect.maxX - width, rect.minX + rect.width * start)
        return Path(roundedRect: CGRect(x: x, y: rect.minY, width: width, height: rect.height), cornerRadius: 3)
    }
}

/// The scale belongs to a single clock and measurement source. Rows for overlapping work
/// share an origin; ranks are durations, never an estimate of presentation latency.
struct CostTimeline: View {
    let study: Investigation
    let capture: Capture
    @ViewState private var ranked = true
    @ViewState private var showStages = false

    private struct Scale {
        var start: Int = .max
        var end: Int = 0
        var peak: Int = 0
    }

    var body: some View {
        let ids = ranked ? study.projection.ranked : study.projection.visible
        let scales = ids.reduce(into: [String: Scale]()) { values, id in
            let pass = capture.passes[id]
            guard let duration = pass.gpuNS, let source = pass.source else { return }
            var scale = values[source] ?? Scale()
            if let start = pass.gpuStart {
                scale.start = min(start, scale.start)
                scale.end = max(start + duration, scale.end)
            }
            scale.peak = max(duration, scale.peak)
            values[source] = scale
        }
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                VStack(alignment: .leading, spacing: 3) {
                    Text(study.layer == .runtime ? "Command buffers" : "GPU intervals").font(.title3.bold())
                    Text(scales.isEmpty ? "No GPU measurements for this selection" : scales.keys.sorted().joined(separator: " · "))
                        .foregroundStyle(.secondary).font(.callout).lineLimit(2)
                }
                Spacer()
                Picker("Order", selection: $ranked) {
                    Text("Cost").tag(true)
                    Text("Sequence").tag(false)
                }.labelsHidden().pickerStyle(.segmented).fixedSize()
                Button("CPU Intervals", systemImage: "cpu") { showStages.toggle() }
                    .labelStyle(.iconOnly).help("Show recorded CPU intervals for this frame")
                    .disabled(study.current?.stages.isEmpty != false)
                    .popover(isPresented: $showStages) { stages }
            }.padding()
            Divider()
            ScrollViewReader { reader in
                List(ids, id: \.self, selection: Binding(get: { study.selected }, set: { if let id = $0 { study.select(id) } })) { id in
                    let pass = capture.passes[id]
                    HStack(spacing: 10) {
                        VStack(alignment: .leading, spacing: 3) {
                            Text(study.names[id] ?? pass.label).fontWeight(.medium).lineLimit(1)
                            Text(pass.status).font(.caption).foregroundStyle(.secondary)
                        }.frame(minWidth: 105, idealWidth: 150, maxWidth: 185, alignment: .leading)
                        if let source = pass.source, let scale = scales[source], let ns = pass.gpuNS {
                            interval(pass, ns, scale)
                                .help(source + (pass.gpuStart == nil ? " · Duration only" : " · Shared time axis"))
                            Text(timing(ns)).monospacedDigit().frame(minWidth: 80, alignment: .trailing)
                        } else {
                            Spacer()
                            Text("Not measured").foregroundStyle(.secondary)
                        }
                    }.padding(.vertical, 4).tag(id)
                }
                .listStyle(.inset)
                .onChange(of: ranked) {
                    if let id = study.selected { reader.scrollTo(id) }
                }
            }
            Divider()
            VStack(alignment: .leading, spacing: 4) {
                if let busy = study.current?.busyNS {
                    Text("\(timing(busy)) live GPU time · full frame, overlaps counted once").fontWeight(.medium)
                }
                Text("Solid bars share a clock within each source. Outlines show duration only. Cost doesn’t establish presentation delay.")
                    .foregroundStyle(.secondary)
            }.font(.callout).padding()
        }
    }

    private func interval(_ pass: Pass, _ ns: Int, _ scale: Scale) -> some View {
        let measured = pass.gpuStart != nil
        let span = max(1, measured ? scale.end - scale.start : scale.peak)
        let offset = pass.gpuStart.map { Double($0 - scale.start) / Double(span) } ?? 0
        let color: Color = pass.kind == "present" ? .green : .accentColor
        return ZStack {
            Rectangle().fill(.quaternary).frame(height: 1)
            SpanMark(start: offset, length: Double(ns) / Double(span))
                .fill(measured ? color.opacity(0.75) : .clear)
                .stroke(color, lineWidth: 1)
                .frame(height: 13)
        }.frame(minWidth: 60, minHeight: 24).accessibilityHidden(true)
    }

    private var stages: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("CPU intervals").font(.headline)
            let times = study.current?.stages ?? [:]
            ForEach(times.keys.sorted(), id: \.self) { key in
                LabeledContent(key.replacingOccurrences(of: "_", with: " ").capitalized,
                               value: timing(times[key] ?? 0)).monospacedDigit()
            }
            Text("Summed by stage. Concurrent work can exceed wall time. Thread CPU is separate from encoding wall time.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }.padding().frame(width: 290)
    }
}
