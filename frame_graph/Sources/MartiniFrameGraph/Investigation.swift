import SwiftUI

// Use SwiftUI’s property wrapper even on CLT SDKs that declare the State macro
// without shipping its companion Xcode plug-in.
typealias ViewState<Value> = SwiftUI.State<Value>

// Choose once for related values (a ruler or comparison), independently for durations.
struct TimeScale {
    private let divisor: Double
    private let unit: String

    init(_ ns: Int) {
        switch ns.magnitude {
        case 1_000_000_000...: (divisor, unit) = (1e9, "s")
        case 1_000_000...: (divisor, unit) = (1e6, "ms")
        case 1_000...: (divisor, unit) = (1e3, "µs")
        default: (divisor, unit) = (1, "ns")
        }
    }

    func text(_ ns: Int, resolution: Int? = nil) -> String {
        // Preserve small differences even when comparing two long durations.
        let digits = resolution.map { max(3, Int(ceil(log10(divisor / Double(max(1, $0)))))) } ?? 3
        let value = (Double(ns) / divisor).formatted(.number.precision(.fractionLength(0...digits)))
        return value + " " + unit
    }
}

func timing(_ ns: Int) -> String { TimeScale(ns).text(ns) }

func storageSize(_ bytes: Int) -> String {
    guard bytes >= 1024 else { return "\(bytes) B" }
    var size = Double(bytes)
    for unit in ["KiB", "MiB", "GiB", "TiB", "PiB", "EiB"] {
        size /= 1024
        if size < 1024 { return size.formatted(.number.precision(.fractionLength(0...2))) + " " + unit }
    }
    return "\(bytes) B"
}

enum Coloring: String, CaseIterable, Sendable { case type, cost, severity }
enum Detail: String, CaseIterable, Sendable { case scene, pass, command }
enum GridFilter: String, CaseIterable, Sendable {
    case all = "All Passes", onlyEmpty = "Only Empty Grids", hideEmpty = "Hide Empty Grids"
}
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
    var queue: String?
    var passNumber: String?
    var frame: Int = -1
    var composed = false
    var emptyGrids: [IndirectGrid] = []

    var gridLabel: String? {
        guard !emptyGrids.isEmpty else { return nil }
        return members.count == 1 ? "Empty grid" : "\(emptyGrids.count.formatted()) empty"
    }

    var gridDescription: String? {
        guard let grid = emptyGrids.first else { return nil }
        if members.count == 1 {
            return "Empty Metal grid \(grid.x) × \(grid.y) × \(grid.z). Zero threadgroups launched."
        }
        return "\(emptyGrids.count.formatted()) of \(members.count.formatted()) operations have measured empty Metal grids. Expand for dimensions."
    }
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
    // Positions are independent of pass IDs, which also index hidden layers.
    var position: [Int: Int] = [:]
    var presentation: Int?
    var presentationPinned = false
    var tracing = false

    func neighbor(of id: Int?, offset: Int) -> Int? {
        let next = id.flatMap { position[$0] }.map { $0 + offset } ?? (offset > 0 ? 0 : nodes.count - 1)
        return nodes.indices.contains(next) ? nodes[next].id : nil
    }
}

enum FrameOrder: String, CaseIterable, Sendable {
    case number = "Frame Number", duration = "Frame Duration", draws = "Draw Count"
}

struct SearchIndex: Sendable {
    var text: [Int: String] = [:]
    var incident: [Int: [Link]] = [:]
    var frames: [Int]
    var byDuration: [Int]
    var byDraws: [Int]
    var peakDurationNS: Int
    var layers: [Int: [Layer]] = [:]
    var pictures: [Int: [CapturedPicture]] = [:]
    var firstPicture: [Int: Int] = [:]

    init(_ capture: Capture) {
        frames = capture.frames.values.filter { !$0.ids.isEmpty }.map(\.id).sorted()
        let counts = capture.frames.mapValues { Int($0.fields["draws"] ?? "") ?? -1 }
        byDraws = frames.sorted { (counts[$0] ?? -1) > (counts[$1] ?? -1) }
        let durations = capture.frameRanges.mapValues(\.count)
        byDuration = frames.sorted { (durations[$0] ?? 0) > (durations[$1] ?? 0) }
        peakDurationNS = byDuration.first.flatMap { durations[$0] } ?? 0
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
    var grids = GridFilter.all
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
        output.tracing = ancestors != nil
        if !output.tracing && frame >= 0 {
            output.presentation = capture.frames[frame]?.ids.last {
                let pass = capture.passes[$0]
                return pass.layer == layer && pass.kind == "present"
            }
        }
        var previous: String?
        let scope = ancestors?.sorted() ?? capture.frames[frame]?.ids ?? []
        for id in scope {
            if id.isMultiple(of: 512) { try Task.checkCancellation() }
            let pass = capture.passes[id]
            guard pass.layer == layer, kind == nil || kind == pass.kind, status == nil || status == pass.status,
                  !issues || (pass.severity?.rawValue ?? 0) > 0 else { previous = nil; continue }
            if !terms.isEmpty {
                let value = (index.text[id] ?? "") + " " + (names[id]?.lowercased() ?? "")
                if !terms.allSatisfy({ value.contains($0) }) { previous = nil; continue }
            }
            let empty = pass.indirectGrid.flatMap { $0.isEmpty ? $0 : nil }
            if (grids == .onlyEmpty && empty == nil) || (grids == .hideEmpty && empty != nil) {
                previous = nil
                continue
            }
            output.visible.append(id)
            if let pictures = index.pictures[id] { output.pictures += pictures }
            let allocationMatch = allocation.map { key in pass.accesses.contains { $0.allocation == key } } ?? false
            let group = grouping(pass)
            if let group, previous == group.key, let last = output.nodes.indices.last,
               output.nodes[last].queue == pass.queue, !expanded.contains(output.nodes[last].id) {
                output.nodes[last].members.append(id)
                output.nodes[last].title = group.title
                output.nodes[last].subtitle = "\(output.nodes[last].members.count.formatted()) operations · \(group.origin)"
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
                                            severity: pass.severity, preview: pass.preview, highlighted: allocationMatch,
                                            queue: pass.queue, passNumber: pass.fields["pass"], frame: pass.frame,
                                            composed: capture.frames[pass.frame]?.imagePass == id))
                output.memberToNode[id] = id
            }
            if let empty { output.nodes[output.nodes.count - 1].emptyGrids.append(empty) }
        }
        // A sidecar can retire unrelated work after presentation. Pin only
        // the actual presentation, leaving recorded order and links intact.
        if let terminal = output.presentation, let i = output.nodes.firstIndex(where: { $0.id == terminal }),
           i + 1 < output.nodes.count {
            let node = output.nodes.remove(at: i)
            output.nodes.append(node)
            output.presentationPinned = true
        }
        for (i, node) in output.nodes.enumerated() { output.position[node.id] = i }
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
        guard detail != .command, !expanded.contains(pass.id), pass.layer != .runtime, pass.kind != "present" else { return nil }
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
    var workspace = Workspace.map {
        didSet {
            if workspace != .costs {
                timelinePage = .tracks
                focusedInterval = nil
            }
        }
    }
    var timelinePage = ProfilerPage.tracks
    var focusedInterval: TimelineSelection?
    var inspectingTracks: Bool { workspace == .costs && timelinePage == .tracks }
    // Following an interval must not navigate away from a multi-frame window
    // or change the layer and filters of the graph underneath it.
    var inspectedID: Int? { inspectingTracks ? focusedInterval?.span.pass : selected }
    var coloring = Coloring.type
    var filters = Filters()
    var names: [Int: String] = [:]
    var selected: Int?
    var projection = Projection()
    var inspector = false
    var activity: String?
    var errorMessage: String?
    private var operation: Task<Void, Never>?
    private var rendering: Task<Projection, Error>?
    var peakDurationNS: Int { index?.peakDurationNS ?? 0 }
    var picturedFrames: Int { index?.firstPicture.count ?? 0 }
    func firstOutput(in number: Int) -> URL? {
        guard let index, let id = index.firstPicture[number] else { return nil }
        return index.pictures[id]?.first?.url
    }
    func frames(orderedBy order: FrameOrder, matching query: String, imagesOnly: Bool) -> [Int] {
        guard let index else { return [] }
        let sorted = switch order {
        case .number: index.frames
        case .duration: index.byDuration
        case .draws: index.byDraws
        }
        let visible = imagesOnly ? sorted.filter { index.firstPicture[$0] != nil } : sorted
        return query.isEmpty ? visible : visible.filter { String($0).contains(query) }
    }
    var layers: [Layer] { index?.layers[frame] ?? [] }
    var links: [Link] { inspectedID.flatMap { index?.incident[$0] } ?? [] }
    var current: Frame? { capture?.frames[frame] }
    var difference: Difference? { comparison?.differences.first { $0.id == inspectedID } }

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
            inspector = false
            timelinePage = .tracks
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
        focusedInterval = nil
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
        if inspectingTracks { timelinePage = .costs }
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
                            Text(timing(ns)).monospacedDigit().frame(minWidth: 80, alignment: .trailing).help("\(ns) ns")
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

enum ProfilerPage: String, CaseIterable {
    case tracks = "Tracks", findings = "Insights", stacks = "Stacks", costs = "Passes"
}

/// The toolbar changes the period, never the meaning of the underlying clocks.
struct ProcessorTimeline<Costs: View>: View {
    @Bindable var study: Investigation
    let capture: Capture
    @ViewBuilder let costs: () -> Costs
    @ViewState private var scope = ProfileWindow.Scope.frame
    @ViewState private var window: ProfileWindow?
    @ViewState private var focus: Int?
    @ViewState private var path = false
    @ViewState private var allTracks = false
    @ViewState private var detailsShown = false
    @ViewState private var scale = 1.0
    @ViewState private var offset = 0.0
    @Environment(\.accessibilityReduceTransparency) private var opaque

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                ViewThatFits(in: .horizontal) {
                    analysisPicker.pickerStyle(.segmented).fixedSize()
                    analysisPicker.pickerStyle(.menu).labelsHidden()
                }
                Spacer(minLength: 4)
                if study.timelinePage != .costs {
                    Picker("Frame Range", selection: $scope) {
                        Text("This Frame").tag(ProfileWindow.Scope.frame)
                        Text("With Overlap").tag(ProfileWindow.Scope.window(1))
                        Divider()
                        ForEach([3, 5, 10], id: \.self) { count in
                            Text("Up to \(count) Frames").tag(ProfileWindow.Scope.window(count))
                        }
                    }.pickerStyle(.menu).labelsHidden().fixedSize()
                        .help("Isolate the selected frame or include overlapping work in a window starting here")
                    Button("Capture Details", systemImage: window?.incomplete == true ? "exclamationmark.triangle.fill" : "info.circle") { detailsShown.toggle() }
                        .buttonStyle(.borderless).labelStyle(.iconOnly).foregroundStyle(window?.incomplete == true ? Color.orange : Color.accentColor)
                        .help(window?.incomplete == true ? "Timing coverage is incomplete. See details." : "Clock sources, missing data and recording cost")
                        .popover(isPresented: $detailsShown) { about }
                }
            }.padding(.horizontal, 12).padding(.vertical, 9)
            Divider()
            if study.timelinePage == .costs { costs() }
            else if let window {
                if window.anchors.isEmpty && study.timelinePage == .findings && !window.indirectGrids.isEmpty {
                    insights(window)
                } else if window.anchors.isEmpty {
                    ContentUnavailableView {
                        Label("No Live Intervals", systemImage: "waveform.path.ecg")
                    } description: { Text("Open a capture with runtime telemetry, or inspect recorded pass costs.") }
                    actions: { Button("Show Passes") { study.timelinePage = .costs } }
                } else {
                    switch study.timelinePage {
                    case .tracks:
                        let overview = window.overview
                        HStack {
                            summary(window)
                            if overview.lanes.count < window.lanes.count {
                                Button(allTracks ? "Show Fewer Tracks" : "Show All \(window.lanes.count) Tracks") {
                                    allTracks.toggle()
                                    if !allTracks {
                                        path = false
                                        if let focus, !overview.containsTrack(for: focus) { self.focus = nil }
                                    }
                                }.buttonStyle(.link).fixedSize().padding(.trailing, 14)
                            }
                        }.background(.background)
                        Divider()
                        tracks(allTracks ? window : overview)
                    case .findings:
                        summary(window)
                        Divider()
                        insights(window)
                    case .stacks: FlameChart(samples: window.samples)
                    case .costs: EmptyView()
                    }
                }
            } else { ProgressView("Aligning tracks…").frame(maxWidth: .infinity, maxHeight: .infinity) }
        }
        .task(id: Request(frame: study.frame, scope: scope)) {
            study.focusedInterval = nil
            focus = nil; scale = 1; offset = 0; path = false; window = nil
            let job = Task.detached(priority: .userInitiated) { [capture, frame = study.frame, scope] in
                ProfileWindow(capture, frame: frame, scope: scope)
            }
            let analysis = await withTaskCancellationHandler { await job.value } onCancel: { job.cancel() }
            if !Task.isCancelled { window = analysis }
        }
    }

    private struct Request: Equatable {
        let frame: Int
        let scope: ProfileWindow.Scope
    }

    private var analysisPicker: some View {
        Picker("Analysis", selection: $study.timelinePage) {
            ForEach(ProfilerPage.allCases, id: \.self) { Text($0.rawValue).tag($0) }
        }.labelsHidden()
    }

    private var about: some View {
        VStack(alignment: .leading, spacing: 9) {
            Label("Capture Details", systemImage: "clock").font(.headline)
            Text(scope == .frame
                 ? "Only work attributed to this frame is shown. Other frames can run during gaps. Choose With Overlap to see everything recorded during this frame."
                 : "The timeline includes all work recorded during the selected range, even from neighboring frames. Encoding CPU only sums the selected frames’ submitter clocks.")
            Text("CPU and Metal share system uptime. Wall time counts overlapping intervals once. GPU time measures command duration, not utilization. Overlap is the share of encoding covered by GPU commands. Replay times appear only in Passes.")
            if !capture.overhead.isEmpty {
                Divider()
                ForEach(["records", "samples", "lost", "producer_ns", "writer_cpu_ns"], id: \.self) { key in
                    if let n = capture.overhead[key].flatMap(Int.init) {
                        LabeledContent(key.replacingOccurrences(of: "_ns", with: "").replacingOccurrences(of: "_", with: " ").capitalized,
                                       value: key.hasSuffix("ns") ? timing(n) : n.formatted()).monospacedDigit()
                    }
                }
                Text("Producer cost sums record writes and stack collection; writer CPU covers draining details. These exclude image capture and are not an estimate of the frame time penalty.").foregroundStyle(.secondary)
            } else { Text("Deep profiler overhead wasn’t recorded.").foregroundStyle(.secondary) }
            ForEach(capture.notes.prefix(4), id: \.self) { Text($0).foregroundStyle(.secondary) }
        }.font(.callout).padding().frame(width: 336).fixedSize(horizontal: false, vertical: true)
    }

    private func summary(_ w: ProfileWindow) -> some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 22) {
                metric(scope == .frame ? "Frame duration" : "Window duration", timing(w.duration), .primary)
                if w.encoding > 0 { metric("Encoding wall time", timing(w.encoding), .blue) }
                if w.gpu > 0 { metric("GPU commands", timing(w.gpu), .teal) }
                if study.timelinePage == .findings {
                    if let cpu = w.encodingCPU { metric("Encoding CPU", timing(cpu), .primary) }
                    if w.encoding > 0 && w.gpu > 0 {
                        metric("Encoding overlapped", (Double(w.overlap) / Double(w.encoding)).formatted(.percent.precision(.fractionLength(1))), .primary)
                    }
                    if let gap = w.gaps.first { metric("Longest gap", timing(w.spans[gap].length), .orange) }
                }
            }.padding(.horizontal, 14).padding(.vertical, 10)
        }.background(.background)
    }

    private func metric(_ key: String, _ value: String, _ tint: Color) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(key).font(.caption).foregroundStyle(.secondary)
            Text(value).font(.system(.body, design: .rounded).weight(.semibold)).foregroundStyle(tint).monospacedDigit()
        }.accessibilityElement(children: .combine)
    }

    @ViewBuilder private func tools(_ w: ProfileWindow) -> some View {
        let buttons = HStack(spacing: 12) {
            Button("Zoom Out", systemImage: "minus.magnifyingglass") { zoom(0.5) }.disabled(scale == 1)
                .keyboardShortcut("-").help("Zoom out (⌘−)")
            Button("Fit to Window") { scale = 1; offset = 0 }.labelStyle(.titleOnly).help("Show the entire period (⌘0)").keyboardShortcut("0")
            Button("Zoom In", systemImage: "plus.magnifyingglass") { zoom(2) }.disabled(scale >= 128)
                .keyboardShortcut("=").help("Zoom in (⌘=)")
            Divider().frame(height: 15)
            Toggle("Critical Chain", systemImage: "point.topleft.down.to.point.bottomright.curvepath", isOn: $path)
                .toggleStyle(.button).disabled(w.chain.isEmpty).help("Highlight longest observed dependency chain")
                .onChange(of: path) { if path { allTracks = true } }
        }.font(.callout).labelStyle(.iconOnly).buttonStyle(.borderless).padding(.horizontal, 13).padding(.vertical, 7)
        if #available(macOS 26, *), !opaque { buttons.glassEffect(.regular, in: Capsule()) }
        else if opaque { buttons.background(Color(nsColor: .controlBackgroundColor), in: Capsule()).overlay(Capsule().stroke(.separator)) }
        else { buttons.background(.regularMaterial, in: Capsule()) }
    }

    private func zoom(_ factor: Double) {
        let center = offset + 0.5 / scale
        scale = min(128, max(1, scale * factor))
        offset = min(1 - 1 / scale, max(0, center - 0.5 / scale))
    }

    private func reveal(_ id: Int, in w: ProfileWindow) {
        if !allTracks && !w.overview.containsTrack(for: id) { allTracks = true }
        focus = id; study.timelinePage = .tracks
        let visible = w.visibleRange(w.spans[id])
        if !visible.isEmpty { scale = min(128, max(1, Double(w.duration) / Double(visible.count) / 4)) }
        let t = Double(visible.lowerBound - w.begin) + Double(visible.count) * 0.5
        offset = min(1 - 1 / scale, max(0, t / Double(w.duration) - 0.5 / scale))
    }

    private func tracks(_ w: ProfileWindow) -> some View {
        VStack(spacing: 0) {
            ScrollViewReader { reader in
                ScrollView(.vertical) {
                    TrackPlot(window: w, scale: scale, offset: offset, path: path, focus: $focus)
                        .frame(height: 32 + CGFloat(w.lanes.count) * 32)
                        .overlay(alignment: .top) {
                            VStack(spacing: 0) {
                                Color.clear.frame(height: 32)
                                ForEach(w.lanes.indices, id: \.self) { i in
                                    Color.clear.frame(height: 32).id(i)
                                }
                            }.allowsHitTesting(false).accessibilityHidden(true)
                        }
                    Color.clear.frame(height: 38)
                }
                .overlay(alignment: .bottomTrailing) { tools(w).padding(10) }
                .onChange(of: focus, initial: true) { _, value in
                    study.focusedInterval = value.map {
                        TimelineSelection(span: w.spans[$0], origin: w.begin, gap: w.gapDetails[$0], frameOnly: scope == .frame,
                                          visibleLength: w.visibleRange(w.spans[$0]).count)
                    }
                    guard let id = value, let row = w.lanes.firstIndex(where: { $0.ids.contains(id) }) else { return }
                    reader.scrollTo(row)
                    let item = w.spans[id]
                    let start = Double(item.start - w.begin) / Double(w.duration)
                    let end = Double(item.end - w.begin) / Double(w.duration)
                    if end < offset || start > offset + 1 / scale {
                        offset = min(1 - 1 / scale, max(0, (start + end - 1 / scale) / 2))
                    }
                }
            }
            if scale > 1 {
                Slider(value: $offset, in: 0...(1 - 1 / scale)) { Text("Timeline position") }
                    .labelsHidden().controlSize(.small).padding(.horizontal, 12).padding(.vertical, 4)
            }
            Divider()
            if let focus, w.spans.indices.contains(focus) {
                selection(w, focus)
            } else {
                HStack {
                    Text("Select an interval to inspect it.").foregroundStyle(.secondary)
                    Spacer()
                    if let gap = w.gaps.first { Button("Largest Gap") { reveal(gap, in: w) } }
                }.font(.callout).padding(12)
            }
        }
    }

    private func selection(_ w: ProfileWindow, _ id: Int) -> some View {
        let s = w.spans[id]
        return VStack(alignment: .leading, spacing: 5) {
            HStack {
                Text(s.name).fontWeight(.semibold).lineLimit(1).help(s.title)
                Spacer()
                if let gap = w.gapDetails[id] {
                    boundaryButton(gap.before, in: w, before: true)
                    boundaryButton(gap.after, in: w, before: false)
                }
                if !study.inspector {
                    Button("Inspect", systemImage: "sidebar.trailing") { study.inspector = true }
                }
                Button("Zoom to Selection", systemImage: "scope") { reveal(id, in: w) }.labelStyle(.iconOnly)
                Button("Clear Selection", systemImage: "xmark.circle.fill") { focus = nil }.labelStyle(.iconOnly).buttonStyle(.plain)
            }
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 12) {
                    if s.frame > 0 && s.track != .gap { Text("Frame \(String(s.frame))") }
                    if let command = s.command { Text("Command \(String(command))") }
                    if s.thread > 0 && [.cpu, .detail, .guest].contains(s.track) { Text("Thread \(String(s.thread))") }
                    let visible = w.visibleRange(s).count
                    if visible < s.length {
                        Text("In window \(timing(visible))")
                        Text("Total \(timing(s.length))")
                    } else if s.length > 0 { Text("Duration \(timing(s.length))") }
                    if let gap = w.gapDetails[id] {
                        ForEach(CommandGap.Activity.allCases, id: \.self) { activity in
                            if let duration = gap.durations[activity] {
                                Label {
                                    Text("\(activity.rawValue) \(timing(duration))")
                                } icon: {
                                    Image(systemName: activity.symbol).foregroundStyle(activity.tint)
                                }
                            }
                        }
                    }
                    if let n = s.measuredCPU { Text("CPU \(timing(n))") }
                    if let measurement = s.measurement { Text(measurement) }
                    ForEach(w.links.filter { $0.to == id || $0.from == id }.prefix(8), id: \.self) { edge in
                        Button(edge.reason, systemImage: edge.to == id ? "arrow.left" : "arrow.right") {
                            reveal(edge.to == id ? edge.from : edge.to, in: w)
                        }.buttonStyle(.link)
                    }
                }.font(.callout).monospacedDigit().foregroundStyle(.secondary)
            }
        }.padding(12).controlSize(.small)
    }

    private func boundaryButton(_ id: Int, in w: ProfileWindow, before: Bool) -> some View {
        let s = w.spans[id]
        let name = s.command.map { "Command \(String($0))" } ?? s.name
        let title = before ? "Command before gap" : "Command after gap"
        return Button(title, systemImage: before ? "arrow.left.to.line" : "arrow.right.to.line") {
            reveal(id, in: w)
        }.labelStyle(.iconOnly).help("\(title) · \(name) · Frame \(String(s.frame))")
    }

    private func insights(_ w: ProfileWindow) -> some View {
        List {
            if !w.dispatchChecks.isEmpty {
                Section("Dispatch checks · Frame \(String(study.frame))") {
                    ForEach(DispatchCheck.allCases, id: \.self) { check in
                        if let count = w.dispatchChecks[check] {
                            LabeledContent {
                                Text(count, format: .number).monospacedDigit()
                            } label: {
                                if check == .mismatch {
                                    Label(check.rawValue, systemImage: "exclamationmark.triangle.fill").foregroundStyle(.orange)
                                } else {
                                    Text(check.rawValue)
                                }
                            }
                        }
                    }
                    Text("Verification compares predicted empty dispatches with measured grids. Skipped passes have no measured grid.")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            if !w.indirectGrids.isEmpty {
                Section("Empty indirect grids · Frame \(String(study.frame))") {
                    ForEach(IndirectGrid.Operation.allCases, id: \.self) { operation in
                        if let count = w.indirectGrids[operation] {
                            LabeledContent(operation.rawValue) {
                                Text("\(count.empty) of \(count.measured)").monospacedDigit()
                                Text(Double(count.empty) / Double(count.measured), format: .percent.precision(.fractionLength(1)))
                                    .monospacedDigit().foregroundStyle(.secondary)
                            }
                        }
                    }
                    Text("Completed guest passes with a measured single-record grid. An empty grid launched zero Metal threadgroups.")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            if !w.anchors.isEmpty {
                Section("Observations") {
                    ForEach(w.findings.indices, id: \.self) { i in
                        Label(w.findings[i], systemImage: "waveform.path.ecg").font(.callout).padding(.vertical, 4)
                    }
                    if w.findings.isEmpty { Text("No gaps or waits identified in this range.").foregroundStyle(.secondary) }
                }
            }
            if !w.gaps.isEmpty {
                Section("Gaps between recorded GPU commands") { rows(w, Array(w.gaps.prefix(20))) }
            }
            if !w.chain.isEmpty {
                Section("Longest observed chain") {
                    Text("A lower bound from linked work and thread order. Missing dependencies can change the critical path.").font(.callout).foregroundStyle(.secondary)
                    rows(w, w.chain)
                }
            }
            if !w.ranking.isEmpty {
                Section("Intervals by duration in window") { rows(w, w.ranking) }
            }
        }.listStyle(.inset(alternatesRowBackgrounds: true))
    }

    private func rows(_ w: ProfileWindow, _ ids: [Int]) -> some View {
        ForEach(ids, id: \.self) { id in
            let s = w.spans[id]
            Button {
                reveal(id, in: w)
            } label: {
                HStack {
                    Image(systemName: s.track == .gap ? "pause.circle" : "scope").foregroundStyle(s.tint)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(s.name).lineLimit(1)
                        if let gap = w.gapDetails[id], gap.durations.count > 1 {
                            Text(gap.summary).font(.caption).foregroundStyle(.secondary).monospacedDigit()
                        }
                    }
                    Spacer()
                    if s.frame > 0 && s.track != .gap { Text("#\(String(s.frame))").foregroundStyle(.secondary) }
                    Text(timing(w.visibleRange(s).count)).monospacedDigit()
                }.contentShape(Rectangle())
            }.buttonStyle(.plain).help("Show on timeline")
        }
    }
}

struct TimelineSelection {
    let span: TraceSpan
    let origin: Int
    var gap: CommandGap?
    var frameOnly = false
    var visibleLength: Int?

    private var scale: TimeScale { TimeScale(max(abs(span.start - origin), abs(span.end - origin))) }
    private var resolution: Int? {
        [abs(span.start - origin), abs(span.end - origin), span.length].filter { $0 > 0 }.min()
    }
    var startText: String { scale.text(span.start - origin, resolution: resolution) }
    var endText: String { scale.text(span.end - origin, resolution: resolution) }
}

extension CommandGap.Activity {
    var tint: Color {
        switch self {
        case .encoding: return .blue
        case .pending: return .orange
        case .neither: return .secondary
        }
    }

    var symbol: String {
        switch self {
        case .encoding: return "cpu"
        case .pending: return "clock"
        case .neither: return "minus.circle"
        }
    }
}

extension TraceSpan {
    // Descriptor scans record elapsed time and slot count, not a thread CPU clock.
    var measuredCPU: Int? { title == "descriptor_scan" && cpu == 0 ? nil : cpu }

    var byteCount: Int? {
        title.hasSuffix("_bytes") || ["allocation", "release", "transfer", "residency"].contains(title) ? amount : nil
    }

    var measurement: String? {
        guard let amount else { return nil }
        if let byteCount { return storageSize(byteCount) }
        if track == .stage { return amount > 0 ? "Sample #\(amount)" : nil }
        let count = amount.formatted()
        switch title {
        case "descriptor_scan", "cache_hits", "cache_misses": return amount == 1 ? "1 slot" : "\(count) slots"
        case "guest_record" where amount > 0: return amount == 1 ? "1 command list" : "\(count) command lists"
        case "queue": return amount == 1 ? "1 segment" : "\(count) segments"
        case "dispatch": return "Batch size: \(count)"
        case "barrier": return "Scope: 0x" + String(amount, radix: 16, uppercase: true)
        case "pacing": return "In-flight limit: \(count)"
        case "fence": return "Fence value: \(amount)"
        default: return amount == 0 ? nil : "Count: " + count
        }
    }

    var readout: String {
        var parts = [name]
        if length > 0 { parts.append(timing(length)) }
        if let measurement { parts.append(measurement) }
        return parts.joined(separator: " · ")
    }

    fileprivate var tint: Color {
        if waiting { return .orange }
        switch track {
        case .cpu: return .blue
        case .detail: return .indigo
        case .guest: return .cyan
        case .operation: return .purple
        case .queue: return .secondary
        case .gpu: return .teal
        case .stage: return .green
        case .memory: return .purple
        case .gap: return .orange
        }
    }
}

extension ProfileWindow {
    // Keep interval IDs and analysis intact so links can reveal a hidden track.
    var overview: Self {
        let primary = lanes.filter { lane in
            lane.track == .gpu || lane.track == .gap || (lane.track == .cpu && lane.level == 0)
        }
        guard !primary.isEmpty else { return self }
        var result = self
        result.lanes = primary
        return result
    }

    func containsTrack(for id: Int) -> Bool {
        lanes.contains { $0.ids.contains(id) }
    }

    func readout(_ id: Int) -> String {
        let span = spans[id]
        let visible = visibleRange(span).count
        let title = span.readout
        if visible < span.length { return title + "\nIn window " + timing(visible) }
        guard let gap = gapDetails[id], gap.durations.count > 1 else { return title }
        return title + "\n" + gap.summary
    }

    func move(_ source: Int?, _ direction: MoveCommandDirection) -> Int? {
        guard let source, let lane = lanes.firstIndex(where: { $0.ids.contains(source) }),
              let index = lanes[lane].ids.firstIndex(of: source) else { return lanes.first?.ids.first }
        switch direction {
        case .left: return lanes[lane].ids[max(0, index - 1)]
        case .right: return lanes[lane].ids[min(lanes[lane].ids.count - 1, index + 1)]
        case .up, .down:
            let row = lane + (direction == .up ? -1 : 1)
            guard lanes.indices.contains(row) else { return source }
            let time = spans[source].start + spans[source].length / 2
            func distance(_ id: Int) -> Int { max(0, spans[id].start - time, time - spans[id].end) }
            return lanes[row].ids.min { distance($0) < distance($1) }
        @unknown default: return source
        }
    }
}

struct TrackPlot: View {
    let window: ProfileWindow
    let scale: Double
    let offset: Double
    let path: Bool
    @Binding var focus: Int?
    @ViewState private var hover: Int?
    @Environment(\.colorSchemeContrast) private var contrast
    @Environment(\.accessibilityDifferentiateWithoutColor) private var distinct
    private let gutter: CGFloat = 114
    private let pitch: CGFloat = 32

    private func x(_ ns: Int, _ width: CGFloat) -> CGFloat {
        gutter + (Double(ns - window.begin) / Double(window.duration) - offset) * scale * max(1, width - gutter)
    }

    private func hit(_ p: CGPoint, _ width: CGFloat) -> Int? {
        let lane = Int(p.y / pitch) - 1
        guard p.x >= gutter, window.lanes.indices.contains(lane) else { return nil }
        return window.lanes[lane].ids.last { id in
            let s = window.spans[id]
            return p.x >= x(s.start, width) - 1 && p.x <= max(x(s.end, width), x(s.start, width) + 3)
        }
    }

    var body: some View {
        GeometryReader { proxy in
            Canvas { context, size in paint(&context, size) }
                .contentShape(Rectangle())
                .onTapGesture { focus = hit($0, proxy.size.width) }
                .onContinuousHover { phase in
                    if case .active(let p) = phase { hover = hit(p, proxy.size.width) } else { hover = nil }
                }
                .help(hover.flatMap { window.spans.indices.contains($0) ? window.readout($0) : nil } ?? "Choose an interval to see details")
                .focusable()
                .onMoveCommand { direction in focus = window.move(focus, direction) }
                .accessibilityLabel("Timeline. Use arrow keys to inspect intervals. Insights lists durations and gaps.")
                .accessibilityValue(focus.map { window.readout($0) } ?? "No selection")
        }.background(Color(nsColor: .textBackgroundColor))
    }

    private func paint(_ context: inout GraphicsContext, _ size: CGSize) {
        let width = size.width, range = max(1, width - gutter)
        let divisions = max(1, Int(range / 104))
        let visibleNS = scale <= 1 ? window.duration : Int(Double(window.duration) / scale)
        let ruler = TimeScale(visibleNS)
        let chain = path ? Set(window.chain) : []
        var rects: [Int: CGRect] = [:]
        for step in 0..<divisions {
            let fraction = Double(step) / Double(divisions)
            let point = gutter + fraction * range
            let elapsed = Int(Double(window.duration) * (offset + fraction / scale))
            context.fill(Path(CGRect(x: point, y: 0, width: 1, height: size.height)), with: .color(.secondary.opacity(0.16)))
            context.draw(Text(ruler.text(elapsed, resolution: visibleNS / divisions)).font(.caption.monospacedDigit()).foregroundStyle(.secondary),
                         at: CGPoint(x: point + 4, y: 9), anchor: .leading)
        }
        var last: CGFloat = -100
        for anchor in window.anchors {
            let at = x(anchor.time, width)
            guard at >= gutter && at < width else { continue }
            context.fill(Path(CGRect(x: at, y: pitch, width: 1, height: size.height)), with: .color(.accentColor.opacity(0.5)))
            if at - last > 56, at + 50 < width {
                context.draw(Text("#\(String(anchor.frame))").font(.caption2.weight(.medium)).foregroundStyle(Color.accentColor), at: CGPoint(x: at + 4, y: 24), anchor: .leading)
                last = at
            }
        }
        for (i, lane) in window.lanes.enumerated() {
            let y = CGFloat(i + 1) * pitch
            if i.isMultiple(of: 2) { context.fill(Path(CGRect(x: 0, y: y, width: width, height: pitch)), with: .color(.secondary.opacity(0.055))) }
            let text = lane.level > 0 ? "↳ \(lane.name)" : lane.name
            context.draw(Text(text).font(.caption.weight(.medium)), in: CGRect(x: 9, y: y + 9, width: gutter - 12, height: 15))
            let maximum = lane.track == .memory ? lane.ids.compactMap { window.spans[$0].amount }.max() ?? 1 : 1
            var line = Path()
            for id in lane.ids {
                let s = window.spans[id]
                let left = x(s.start, width), right = x(s.end, width)
                if left > width { break }
                if right < gutter { continue }
                let low = max(gutter, left), high = min(width, right)
                var box = CGRect(x: low, y: y + 5, width: max(1.5, high - low - 0.6), height: pitch - 10)
                if lane.track == .guest {
                    let height = max(2, min(1, CGFloat(s.cpu ?? 0) / CGFloat(max(1, s.length))) * (pitch - 10))
                    box.origin.y = y + pitch - 5 - height
                    box.size.height = height
                }
                if lane.track == .memory {
                    let value = CGFloat(s.amount ?? 0) / CGFloat(max(1, maximum))
                    box.origin.y = y + pitch - 5 - value * 18
                    box.size = CGSize(width: 3, height: 3)
                    if s.title.hasSuffix("bytes") {
                        if line.isEmpty { line.move(to: box.origin) } else { line.addLine(to: box.origin) }
                    } else { box.size.height += value * 18 }
                }
                let highlighted = focus == id || hover == id || chain.contains(id)
                if highlighted || !window.links.isEmpty { rects[id] = box }
                let shape = Path(roundedRect: box, cornerRadius: min(4, box.width / 3))
                let strength = highlighted ? 0.58 : (path ? 0.11 : contrast == .increased ? 0.44 : 0.28)
                if let gap = window.gapDetails[id] {
                    var clipped = context
                    clipped.clip(to: shape)
                    for segment in gap.segments {
                        let start = max(low, x(segment.time.lowerBound, width))
                        let end = min(high, x(segment.time.upperBound, width))
                        guard end > start else { continue }
                        let area = CGRect(x: start, y: box.minY, width: max(1, end - start), height: box.height)
                        clipped.fill(Path(area), with: .color(segment.activity.tint.opacity(strength)))
                    }
                } else {
                    context.fill(shape, with: .color(s.tint.opacity(strength)))
                }
                if highlighted || (distinct && box.width > 4) {
                    let dash: [CGFloat] = (s.waiting || s.track == .gap) ? [3, 2] : []
                    context.stroke(shape, with: .color(focus == id ? .primary : s.tint), style: StrokeStyle(lineWidth: highlighted ? 1.8 : 1, dash: dash))
                }
                if box.width >= 42 && box.height >= 18 && lane.track != .queue {
                    let visible = window.visibleRange(s).count
                    let label: String
                    if box.width > 150 { label = visible < s.length ? s.name + " · " + timing(visible) : s.readout }
                    else { label = s.track == .gap ? timing(s.length) : s.name }
                    context.draw(Text(label).font(.caption.weight(.medium)), in: box.insetBy(dx: 4, dy: 3))
                }
            }
            context.stroke(line, with: .color(.purple), lineWidth: 1.5)
        }
        for edge in window.links where edge.from == focus || edge.to == focus || (chain.contains(edge.from) && chain.contains(edge.to)) {
            guard let from = rects[edge.from], let to = rects[edge.to] else { continue }
            var curve = Path()
            let center = (from.maxX + to.minX) * 0.5
            curve.move(to: CGPoint(x: from.maxX, y: from.midY))
            curve.addCurve(to: CGPoint(x: to.minX, y: to.midY), control1: CGPoint(x: center, y: from.midY), control2: CGPoint(x: center, y: to.midY))
            curve.addLines([CGPoint(x: to.minX - 4, y: to.midY - 3), CGPoint(x: to.minX, y: to.midY), CGPoint(x: to.minX - 4, y: to.midY + 3)])
            context.stroke(curve, with: .color(.accentColor), lineWidth: 1.6)
        }
    }
}

private struct FlameCell: Identifiable {
    let id: Int
    let depth: Int
    let name: String
    let count: Int
    let first: Int
    let prefix: [String]
}

private struct FlameChart: View {
    let samples: [[String]]
    @ViewState private var prefix = [String]()

    private func cells(_ stacks: [[String]]) -> [FlameCell] {
        var result: [FlameCell] = []
        func walk(_ stacks: [[String]], _ depth: Int, _ offset: Int) {
            let children = Dictionary(grouping: stacks.filter { $0.count > depth }) { $0[depth] }
            var start = offset
            for name in children.keys.sorted() {
                let branch = children[name]!
                result.append(FlameCell(id: result.count, depth: depth - prefix.count, name: name, count: branch.count,
                                        first: start, prefix: Array(branch[0].prefix(depth + 1))))
                walk(branch, depth + 1, start)
                start += branch.count
            }
        }
        walk(stacks, prefix.count, 0)
        return result
    }

    var body: some View {
        if samples.isEmpty {
            ContentUnavailableView("No Stack Samples", systemImage: "square.stack.3d.up",
                description: Text("Record with deep telemetry to sample CPU work at instrumented boundaries."))
        } else {
            let active = samples.filter { $0.starts(with: prefix) }
            let chart = cells(active)
            VStack(alignment: .leading, spacing: 9) {
                HStack {
                    Button("All Samples", systemImage: "arrow.uturn.backward") { prefix = [] }.disabled(prefix.isEmpty)
                    if let name = prefix.last { Text(name).lineLimit(1).truncationMode(.middle).help(name) }
                    Spacer()
                    Text("\(active.count) of \(samples.count) samples").monospacedDigit()
                }
                Text("Width is sample count at CPU boundaries, not duration. Choose a function to isolate its callers and descendants.")
                    .foregroundStyle(.secondary).font(.callout)
                GeometryReader { proxy in
                    ScrollView([.vertical, .horizontal]) {
                        let width = max(proxy.size.width, min(3200, CGFloat(active.count) * 5))
                        let step = width / CGFloat(max(active.count, 1))
                        ZStack(alignment: .topLeading) {
                            ForEach(chart) { cell in
                                let size = max(1, CGFloat(cell.count) * step - 1)
                                Button {
                                    prefix = cell.prefix
                                } label: {
                                    Text(cell.name).font(.caption).lineLimit(1).padding(.horizontal, 4)
                                        .frame(width: size, height: 23, alignment: .leading).clipped()
                                        .background((cell.depth.isMultiple(of: 2) ? Color.orange : .pink).opacity(0.26), in: .rect(cornerRadius: 3))
                                }.buttonStyle(.plain).help("\(cell.name) · \(cell.count) samples")
                                    .accessibilityLabel("\(cell.name), \(cell.count) samples")
                                    .offset(x: CGFloat(cell.first) * step, y: CGFloat(cell.depth * 24))
                            }
                        }.frame(width: width, height: CGFloat(((chart.map(\.depth).max() ?? 0) + 1) * 24), alignment: .topLeading)
                    }
                }
            }.padding(14)
        }
    }
}
